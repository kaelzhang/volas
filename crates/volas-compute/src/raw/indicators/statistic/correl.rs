//! Rolling Pearson correlation kernel with budgeted segment recovery.

use crate::guard::{RowGuard, Slide};
#[cfg(test)]
use crate::guard::{Order, Window};
#[cfg(test)]
use volas_numeric::exact::shift_row;
use volas_numeric::exact::{Anchors, Csum};
use volas_numeric::window::{correl_read_shifted, SlidingCorrel};

/// Rolling Pearson correlation `Σ(x−x̄)(y−ȳ) / sqrt(Σ(x−x̄)²·Σ(y−ȳ)²)` over each window.
/// Row 0 is at absolute position `origin`. Lookback `period-1`.
#[cfg(test)]
pub fn correl(x: &[f64], y: &[f64], period: usize, origin: usize) -> Vec<f64> {
    correl_pass(x, y, period, origin, &mut ())
}

volas_numeric::fma_dispatch! {
/// Batch computation with terminal-state publication.
pub fn correl_pass[S: crate::pass::StateSink](x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    if !crate::missing::same_len(&[x, y]) {
        return Vec::new();
    }
    let n = x.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    let p = period as f64;
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let workspace = states.workspace();
    let live = crate::pass::output_resident(states, &out);
    let spill = match crate::admission::admit_wide_spill(period, workspace.as_ref(), live, "correl recovery") {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return Vec::new();
        }
    };
    let mut s = [Csum::default(); 5];
    let mut anchors = Anchors::from(origin, period);
    let mut k = (x[0], y[0]);
    let mut clean = true;
    let mut recovery = SlidingCorrel::with_budget(Some(&spill));
    let mut level = true;
    for i in 0..n {
        let anchor = anchors.step();
        if anchor {
            k = (x[i], y[i]);
        }
        if i >= period {
            for (a, t) in s.iter_mut().zip(correl_terms(x[i - period], y[i - period], k)) {
                a.sub(t);
            }
        }
        for (a, t) in s.iter_mut().zip(correl_terms(x[i], y[i], k)) {
            a.add(t);
        }
        let full = i + 1 >= period;
        if anchor || (full && !s.iter().all(Csum::is_exact)) {
            level &= volas_numeric::ieee::level(k.0) && volas_numeric::ieee::level(k.1);
            clean &= s.iter().all(|a| a.value().is_finite());
            if clean {
                let rows = (i + 1).saturating_sub(period)..i + 1;
                s = Csum::of_rows(rows.map(|j| correl_terms(x[j], y[j], k)));
                clean = s.iter().all(Csum::is_exact);
            }
        }
        if full {
            let value = match correl_read_shifted(&s, k, p) {
                Some(v) => v,
                None => match recovery.try_step(i, period, x, y, k) {
                    Ok(v) => v,
                    Err(_) => {
                        states.allocation_failed(volas_core::VolasError::Memory(
                            "cannot reserve correl recovery".into(),
                        ));
                        return Vec::new();
                    }
                },
            };
            out[i] = value;
        }
        states.record(i, n, |out| Slide::append_components(out, s, 0, origin + i + 1));
    }
    if clean && s.iter().all(|a| a.value().is_finite()) && (level || (volas_numeric::ieee::slice_is_ordinary(x) && volas_numeric::ieee::slice_is_ordinary(y))) {
        return out;
    }
    correl_nonfinite(x, y, period, origin, states)
}
}

#[cold]
#[inline(never)]
#[allow(dead_code)]
fn correl_nonfinite(x: &[f64], y: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = x.len();
    states.restart();
    let p = period as f64;
    let Some(mut out) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let workspace = states.workspace();
    let live = crate::pass::output_resident(states, &out);
    let spill = match crate::admission::admit_wide_spill(period, workspace.as_ref(), live, "correl recovery") {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return Vec::new();
        }
    };
    let memory = || volas_core::VolasError::Memory("cannot reserve correl recovery".into());
    let mut shifted = volas_numeric::window::SlidingShiftedSums::<5>::with_budget(Some(&spill));
    let mut anchors = Anchors::from(origin, period);
    let mut k = (x[0], y[0]);
    let mut guard = crate::guard::NonFiniteRows::default();
    let mut recovery = SlidingCorrel::with_budget(Some(&spill));
    let is_ok = |j: usize| x[j].is_finite() && y[j].is_finite();
    for i in 0..n {
        let anchor = anchors.step();
        if anchor {
            k = (x[i], y[i]);
        }
        let leaving = (i >= period && guard.leave(is_ok(i - period)))
            .then(|| correl_terms(x[i - period], y[i - period], k));
        let entering = guard.enter(is_ok(i)).then(|| correl_terms(x[i], y[i], k));
        let full = i + 1 >= period;
        let start = (i + 1).saturating_sub(period);
        let cur_sums = match shifted.try_step(anchor, full, start..=i, leaving, entering, |j| {
            is_ok(j).then(|| correl_terms(x[j], y[j], k))
        }) {
            Ok(sums) => sums,
            Err(_) => {
                states.allocation_failed(memory());
                return Vec::new();
            }
        };
        if full && guard.clean() {
            out[i] = match cur_sums.and_then(|s| correl_read_shifted(&s, k, p)) {
                Some(v) => v,
                None => match recovery.try_step(i, period, x, y, k) {
                    Ok(v) => v,
                    Err(_) => {
                        states.allocation_failed(memory());
                        return Vec::new();
                    }
                },
            };
        }
        states.record(i, n, |buf| {
            Slide::append_components(buf, shifted.state_sums(), guard.bad(), origin + i + 1);
        });
    }
    out
}

/// The per-row terms of [`correl`]'s exact sums under the shift `(kx, ky)`.
#[inline(always)]
#[allow(dead_code)]
fn correl_terms(x: f64, y: f64, (kx, ky): (f64, f64)) -> [f64; 5] {
    let (dx, dy) = (x - kx, y - ky);
    [x, y, dx * dx, dy * dy, dx * dy]
}

volas_numeric::fma_dispatch! {
/// One row of [`correl`] at `i`, resumed from `slide` (drop, then add).
#[cfg(test)]
pub(super) fn correl_row(slide: &mut Slide<5>, x: &[f64], y: &[f64], period: usize, i: usize) -> f64 {
    let a = shift_row(i, slide.pos(), period);
    let k = (x[a], y[a]);
    let term = |j: usize| correl_terms(x[j], y[j], k);
    match slide.row_shifted(Order::DropAdd, period, i, |j| (term(j), x[j].is_finite() && y[j].is_finite())) {
        Window::Partial => f64::NAN,
        Window::Sums(s) => correl_read_shifted(&s, k, period as f64).unwrap_or_else(|| {
            let start = i + 1 - period;
            SlidingCorrel::with_budget(None)
                .try_step(period - 1, period, &x[start..=i], &y[start..=i], k)
                .unwrap()
        }),
        Window::Bad => f64::NAN,
    }
}
}
