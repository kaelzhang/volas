//! Rolling slope of adjacent-price returns.

#[cfg(test)]
use crate::guard::state_after;
use crate::guard::{Order, Slide, Window};
use std::cell::Cell;
use volas_numeric::algebra::{relative_change, relative_change_rounded};
#[cfg(test)]
use volas_numeric::exact::{anchors_at, shift_row};
use volas_numeric::exact::{deviation, Anchors, Csum};
use volas_numeric::quotient::{centered_quotient_ratio, Quotient};
use volas_numeric::wide::Wide;

/// Rolling beta of `x` against `y` over `period` (TA-Lib BETA): the slope
/// `Σ(rx−r̄x)(ry−r̄y) / Σ(rx−r̄x)²` of the two series' one-bar **returns**
/// `(p[i]−p[i-1])/p[i-1]` (a zero prior price gives a 0 return), from exact sums of the
/// returns shifted by the window's anchor-row returns ([`volas_numeric::exact`]'s second
/// moments). A window whose `x` returns are constant (zero variance, tested exactly)
/// gives 0 — TA-Lib's result, reached there through an absolute `1e-14` threshold
/// instead. Row 0 is at absolute position `origin` (return `j`, of bar `j + 1`, at
/// `origin + j`). First value at index `period` (lookback = period).
#[cfg(test)]
pub fn beta(x: &[f64], y: &[f64], period: usize, origin: usize) -> Vec<f64> {
    beta_pass(x, y, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn beta_pass<S: crate::pass::StateSink>(
    x: &[f64],
    y: &[f64],
    period: usize,
    origin: usize,
    states: &mut S,
) -> Vec<f64> {
    let Some(n) = (x.len() == y.len()).then_some(x.len()) else {
        return Vec::new();
    };
    if period == 0 || period >= n || origin.checked_add(n - 1).is_none() {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    let mut pass = BetaPass {
        sums: [Csum::default(); 4],
        y_peak: 0.0,
        anchors: Anchors::from(origin, period),
        shift: beta_returns::<false>(x, y, 0),
        prev: (x[0], y[0]),
        next_slot: 0,
    };
    let Some(mut out) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let Some(mut ring) =
        crate::pass::scratch::<(f64, f64)>(states, period, crate::pass::output_resident(states, &out))
    else {
        return Vec::new();
    };
    ring.resize(period, (0.0, 0.0));
    states.record(0, n, |out| pass.append_state(out, origin));
    let mut from = 0;
    while from < n - 1 {
        let end = states.next_end(from + 2, n) - 1;
        if !beta_span(
            &mut pass,
            from,
            &x[from + 1..=end],
            &y[from + 1..=end],
            &mut ring,
            &mut out,
        ) {
            return beta_careful(x, y, period, origin, states);
        }
        states.record(end, n, |out| pass.append_state(out, origin + end));
        from = end;
    }
    // Retiring the final return can overflow the state after a valid reading.
    if pass.sums.iter().all(|a| a.value().is_finite()) {
        return out;
    }
    beta_careful(x, y, period, origin, states)
}

/// The numerical state between two publication boundaries of a batch pass.
#[derive(Clone, Copy)]
struct BetaPass {
    sums: [Csum; 4],
    y_peak: f64,
    anchors: Anchors,
    shift: (f64, f64),
    prev: (f64, f64),
    next_slot: usize,
}

impl BetaPass {
    fn append_state(&self, out: &mut Vec<f64>, pos: usize) {
        Slide::append_components(out, self.sums, 0, pos);
        out.push(self.y_peak);
    }
}

volas_numeric::fma_dispatch! {
/// One numerical loop for both capturing and value-only passes. Add, read,
/// then retire the stored return that the next window loses.
#[inline(never)]
fn beta_span(pass: &mut BetaPass, from: usize, x: &[f64], y: &[f64], ring: &mut [(f64, f64)], out: &mut [f64]) -> bool {
    let BetaPass { mut sums, mut y_peak, mut anchors, mut shift, mut prev, mut next_slot } = *pass;
    let period = ring.len();
    let p = period as f64;
    for (offset, (&xp, &yp)) in x.iter().zip(y).enumerate() {
        let j = from + offset;
        let r = (beta_return::<false>([prev.0, xp]), beta_return::<false>([prev.1, yp]));
        prev = (xp, yp);
        ring[next_slot] = r;
        next_slot += 1;
        if next_slot == period {
            next_slot = 0;
        }
        let anchor = anchors.step();
        if anchor {
            shift = r;
        }
        let (terms, y_square) = beta_terms(r, shift);
        y_peak = y_peak.max(y_square);
        for (sum, term) in sums.iter_mut().zip(terms) {
            sum.add(term);
        }
        let full = j + 1 >= period;
        if anchor || (full && !sums.iter().all(Csum::is_exact)) {
            let start = if full { next_slot } else { 0 };
            let used = (j + 1).min(period);
            (sums, y_peak) = beta_rebuild(&ring[..used], start, shift, if anchor { 0.0 } else { y_peak });
            if !sums.iter().all(Csum::is_exact) {
                return false;
            }
        }
        if !full {
            continue;
        }
        let Some(value) = beta_of_sums(&sums, shift, p, y_peak) else {
            return false;
        };
        out[j + 1] = value;
        for (sum, term) in sums.iter_mut().zip(beta_terms(ring[next_slot], shift).0) {
            sum.sub(term);
        }
    }
    *pass = BetaPass { sums, y_peak, anchors, shift, prev, next_slot };
    true
}
}

#[cold]
#[inline(never)]
fn beta_rebuild(ring: &[(f64, f64)], start: usize, k: (f64, f64), y_peak: f64) -> ([Csum; 4], f64) {
    let (head, tail) = ring.split_at(start);
    let peak = Cell::new(y_peak);
    let sums = Csum::of_rows(tail.iter().chain(head).map(|&r| {
        let (terms, square) = beta_terms(r, k);
        peak.set(peak.get().max(square));
        terms
    }));
    (sums, peak.get())
}

#[cold]
#[inline(never)]
fn beta_careful(
    x: &[f64],
    y: &[f64],
    period: usize,
    origin: usize,
    states: &mut impl crate::pass::StateSink,
) -> Vec<f64> {
    let n = x.len();
    let n_ret = n - 1;
    let p = period as f64;
    states.restart();
    let Some(mut out) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let workspace = states.workspace();
    let live = crate::pass::output_resident(states, &out);
    let spill = match crate::admission::admit_wide_spill(period, workspace.as_ref(), live, "beta recovery") {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return Vec::new();
        }
    };
    let memory = || volas_core::VolasError::Memory("cannot reserve beta recovery".into());
    let mut shifted = volas_numeric::window::SlidingShiftedSums::<4>::with_budget(Some(&spill));
    let mut y_peak = 0.0_f64;
    let mut bad = 0usize;
    let mut anchors = Anchors::from(origin, period);
    let mut k = beta_returns::<true>(x, y, 0);
    let mut peak_win = volas_numeric::window::PeakWindow::with_budget(Some(&spill));
    let mut amort = volas_numeric::window::SlidingBetaState::with_budget(Some(&spill));
    let plain_ret = |t: usize| {
        let ok = complete(x, y, t);
        if ok {
            let (rx, ry) = beta_returns::<true>(x, y, t);
            (rx, ry, true)
        } else {
            (f64::NAN, f64::NAN, false)
        }
    };
    let wide_ret = |t: usize| (wide_return([x[t], x[t + 1]]), wide_return([y[t], y[t + 1]]));
    states.record(0, n, |buf| {
        Slide::append_components(buf, shifted.state_sums(), bad, origin);
        buf.push(y_peak);
    });
    for j in 0..n_ret {
        let anchor = anchors.step();
        if anchor {
            k = beta_returns::<true>(x, y, j);
            y_peak = 0.0;
        }
        let raw_r = beta_returns::<true>(x, y, j);
        let (terms, sq) = beta_terms(raw_r, k);
        if !anchor {
            y_peak = y_peak.max(sq);
        }
        let ok = complete(x, y, j);
        let entering = if ok {
            if !anchor && peak_win.try_advance(j, period, sq).is_err() {
                states.allocation_failed(memory());
                return Vec::new();
            }
            Some(terms)
        } else {
            bad += 1;
            if !anchor && peak_win.try_advance(j, period, 0.0).is_err() {
                states.allocation_failed(memory());
                return Vec::new();
            }
            None
        };
        let full = j + 1 >= period;
        let start = (j + 1).saturating_sub(period);
        let peak_cell = Cell::new(y_peak);
        let cur_sums = match shifted.try_step(anchor, full, start..=j, None, entering, |t| {
            let (t_terms, t_sq) = beta_terms(beta_returns::<true>(x, y, t), k);
            if anchor {
                peak_cell.set(peak_cell.get().max(t_sq));
            }
            complete(x, y, t).then_some(t_terms)
        }) {
            Ok(sums) => sums,
            Err(_) => {
                states.allocation_failed(memory());
                return Vec::new();
            }
        };
        if anchor {
            y_peak = peak_cell.get();
            if peak_win
                .try_rebuild(start, j, |t| {
                    let (_, b, ok_t) = plain_ret(t);
                    if ok_t {
                        let dy = b - k.1;
                        dy * dy
                    } else {
                        0.0
                    }
                })
                .is_err()
            {
                states.allocation_failed(memory());
                return Vec::new();
            }
        }
        if full {
            if bad == 0
                && amort
                    .try_advance_passthrough(j, period, n_ret, &plain_ret, &wide_ret)
                    .is_err()
            {
                states.allocation_failed(memory());
                return Vec::new();
            }
            let v = if bad != 0 {
                f64::NAN
            } else if let Some(value) = cur_sums.and_then(|sums| {
                beta_of_sums(&sums, k, p, y_peak)
                    .or_else(|| beta_of_sums(&sums, k, p, peak_win.peak()))
            }) {
                value
            } else {
                match amort.try_step(j, period, n_ret, &plain_ret, &wide_ret) {
                    Ok(value) => value,
                    Err(_) => {
                        states.allocation_failed(memory());
                        return Vec::new();
                    }
                }
            };
            out[j + 1] = v;
            let old = j + 1 - period;
            if complete(x, y, old) {
                if shifted
                    .try_retire(beta_terms(beta_returns::<true>(x, y, old), k).0)
                    .is_err()
                {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
            } else {
                bad -= 1;
            }
        }
        states.record(j + 1, n, |buf| {
            Slide::append_components(buf, shifted.state_sums(), bad, origin + j + 1);
            buf.push(y_peak);
        });
    }
    out
}

/// The one-bar return of `arr` at bar `i` (`>= 1`); 0 after a zero price (tested exactly:
/// TA-Lib's `|price| < 1e-14` would zero every return of prices below it). A
/// missing price on either side is a missing return: the zero-price branch reads the
/// current price too (the division carries a missing value by itself).
#[inline(always)]
fn beta_return<const RECOVER: bool>([prev, current]: [f64; 2]) -> f64 {
    if prev == 0.0 {
        return zero_base_return(current);
    }
    if RECOVER {
        relative_change(current, prev)
    } else {
        relative_change_rounded(current, prev)
    }
}

#[cold]
#[inline(never)]
fn zero_base_return(current: f64) -> f64 {
    if current.is_finite() {
        0.0
    } else {
        f64::NAN
    }
}

/// The returns `(rx, ry)` of return `j` (bar `j + 1`).
#[inline(always)]
fn beta_returns<const RECOVER: bool>(x: &[f64], y: &[f64], j: usize) -> (f64, f64) {
    (
        beta_return::<RECOVER>([x[j], x[j + 1]]),
        beta_return::<RECOVER>([y[j], y[j + 1]]),
    )
}

/// Shifted terms and the y square used to bound cross-product error.
#[inline(always)]
fn beta_terms((rx, ry): (f64, f64), (kx, ky): (f64, f64)) -> ([f64; 4], f64) {
    let (dx, dy) = (rx - kx, ry - ky);
    ([rx, ry, dx * dx, dx * dy], dy * dy)
}

/// Admit the original prices. An overflowing return still participates in the window.
#[inline(always)]
fn complete(x: &[f64], y: &[f64], j: usize) -> bool {
    x[j].is_finite() & x[j + 1].is_finite() & y[j].is_finite() & y[j + 1].is_finite()
}

/// Read the cross moment against a bound on its absolute terms, including the
/// centring correction. Cauchy–Schwarz bounds each by √(Σdx²·Σdy²), even when
/// the shift makes the two series' largest deviations occur on different rows.
#[inline(always)]
fn beta_of_sums(s: &[Csum; 4], (kx, ky): (f64, f64), p: f64, y_peak: f64) -> Option<f64> {
    let dx = deviation(&s[0], p, kx);
    let dy = deviation(&s[1], p, ky);
    let sum_xx = s[2].value();
    let cxx = sum_xx - dx * dx / p;
    let cxy = s[3].value() - dx * dy / p;
    const ERROR_FACTOR: f64 = 64.0 * f64::EPSILON;
    // The largest square observed under this anchor bounds every current
    // square. Retired rows can only make the bound more conservative.
    let bound_squared = sum_xx * (ERROR_FACTOR * ERROR_FACTOR) * p * y_peak;
    if volas_numeric::ieee::trusted(cxx) && cxy * cxy > bound_squared && cxy.is_finite() {
        return Some(cxy / cxx);
    }
    if cxx.is_finite() && cxy.is_finite() && (cxx <= 0.0 || y_peak == 0.0) {
        return Some(0.0);
    }
    None
}

/// Tighten an inconclusive carried bound using only the current window.
#[cold]
#[inline(never)]
fn beta_settle(
    s: &[Csum; 4],
    k: (f64, f64),
    bar: impl Fn(usize) -> [f64; 2],
    j: usize,
    period: usize,
) -> f64 {
    let peak = beta_y_peak_at(|i| bar(i)[1], k.1, j, period);
    beta_of_sums(s, k, period as f64, peak).unwrap_or_else(|| beta_recover_at(bar, j, period))
}

fn beta_y_peak_at(y: impl Fn(usize) -> f64, ky: f64, j: usize, period: usize) -> f64 {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work((j + 1).min(period));
    ((j + 1).saturating_sub(period)..=j).fold(0.0_f64, |max, i| {
        let dy = beta_return::<true>([y(i), y(i + 1)]) - ky;
        max.max(dy * dy)
    })
}

/// Keep the usual rounded returns that fit in f64. Retain the exact quotient
/// and return offset wherever the return does not fit in float64.
fn wide_return(prices @ [prev, current]: [f64; 2]) -> Quotient {
    let value = beta_return::<true>(prices);
    if value.is_finite() {
        Quotient::of(value)
    } else {
        Quotient::ratio_offset(Wide::of(current), Wide::of(prev), -1.0)
    }
}

#[cold]
#[inline(never)]
fn beta_recover_at(bar: impl Fn(usize) -> [f64; 2], j: usize, period: usize) -> f64 {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(period);
    let spill = crate::admission::admit_wide_spill(period, None, 0, "beta quotient recovery")
        .expect("beta quotient recovery budget");
    let rows = j + 1 - period..=j;
    centered_quotient_ratio(
        rows.map(|i| {
            let [x0, y0] = bar(i);
            let [x1, y1] = bar(i + 1);
            (wide_return([x0, x1]), wide_return([y0, y1]))
        }),
        Some(&spill),
    )
    .expect("beta quotient recovery within budget")
}

volas_numeric::fma_dispatch! {
/// One row of [`beta`] over return `j`, resumed from `slide` (add, read, drop).
fn beta_row(slide: &mut Slide<4>, y_peak: &mut f64, bar: impl Fn(usize) -> [f64; 2], period: usize, j: usize,
    anchor: (usize, bool),
) -> f64 {
    let (anchor_row, rebuild) = anchor;
    let returns = |t| {
        let [x0, y0] = bar(t);
        let [x1, y1] = bar(t + 1);
        (beta_return::<true>([x0, x1]), beta_return::<true>([y0, y1]))
    };
    let admits = |t| bar(t).into_iter().chain(bar(t + 1)).all(f64::is_finite);
    let k = returns(anchor_row);
    let term = |t| {
        let (terms, square) = beta_terms(returns(t), k);
        (terms, square, admits(t))
    };
    if rebuild {
        *slide = Slide::at(slide.pos());
        *y_peak = 0.0;
        for t in (j + 1).saturating_sub(period)..j {
            let (terms, square, valid) = term(t);
            *y_peak = y_peak.max(square);
            slide.enter((terms, valid));
        }
    }
    let incoming = term(j);
    *y_peak = y_peak.max(incoming.1);
    let window = slide.row(Order::AddReadDrop, period, j, |t| {
        let (terms, _, valid) = if t == j { incoming } else { term(t) };
        (terms, valid)
    });
    match window {
        Window::Partial | Window::Bad => f64::NAN,
        Window::Sums(s) => beta_of_sums(&s, k, period as f64, *y_peak)
            .unwrap_or_else(|| beta_settle(&s, k, bar, j, period)),
    }
}
}

pub(crate) const BETA_STATE: usize = Slide::<4>::STATE + 1;

/// [`beta`]'s state after the rows of `x` / `y`: the [`Slide`] of its exact sums,
/// followed by the largest squared y deviation observed under the current anchor.
#[cfg(test)]
pub fn beta_state(x: &[f64], y: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if x.len() != y.len() || period == 0 {
        return None;
    }
    let mut initial = Slide::<4>::initial(origin);
    initial.push(0.0);
    state_after(initial, x.len(), |row, prev, next| {
        beta_step(x, y, period, row, prev, next)
    })
}

/// Whether `state` has exactly the layout [`beta_state`] writes: the exact-sum
/// [`Slide`] words followed by a non-negative largest squared y deviation.
pub fn beta_state_admits(period: usize, state: &[f64]) -> bool {
    state.len() == BETA_STATE
        && state.split_last().is_some_and(|(&peak, words)| {
            peak >= 0.0 && Slide::<4>::from_state_for(Order::AddReadDrop, period, words).is_some()
        })
}

/// One row of [`beta`] at `row`, from `state` into `next`.
#[cfg(test)]
pub fn beta_step(
    x: &[f64],
    y: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if x.len() != y.len()
        || period == 0
        || row >= x.len()
        || next.len() != BETA_STATE
        || state.len() != next.len()
    {
        return None;
    }
    beta_step_at(
        period,
        row,
        0,
        |j| [x[j], y[j]],
        state,
        next,
        |j, pos| (shift_row(j, pos, period), anchors_at(pos, period)),
    )
}

pub(crate) fn beta_step_at(
    period: usize,
    row: usize,
    first: usize,
    bar: impl Fn(usize) -> [f64; 2],
    state: &[f64],
    next: &mut [f64],
    anchor: impl FnOnce(usize, usize) -> (usize, bool),
) -> Option<f64> {
    let (&peak, words) = state.split_last()?;
    if peak.is_nan() || peak < 0.0 {
        return None;
    }
    let slide = Slide::<4>::from_state_for(Order::AddReadDrop, period, words)?;
    if row == 0 {
        next.copy_from_slice(state);
        return Some(f64::NAN);
    }
    let (words, tail) = next.split_at_mut(Slide::<4>::STATE);
    if row == first {
        // A physical gap ends the preceding run of adjacent prices.
        Slide::<4>::at(row).write_state(words);
        tail[0] = 0.0;
        return Some(f64::NAN);
    }
    let j = row - first - 1;
    let bar = |t| bar(first + t);
    let mut slide = slide.counting(Order::AddReadDrop, period, j, |t| {
        bar(t).into_iter().chain(bar(t + 1)).all(f64::is_finite)
    })?;
    let mut y_peak = peak;
    let shift = anchor(j, slide.pos());
    let out = beta_row(&mut slide, &mut y_peak, bar, period, j, shift);
    slide.write_state(words);
    tail[0] = y_peak;
    Some(out)
}
