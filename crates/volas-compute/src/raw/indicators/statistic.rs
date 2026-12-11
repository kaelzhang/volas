use crate::guard::RowGuard;
use crate::guard::Slide;
#[cfg(test)]
use crate::guard::state_after;
#[cfg(test)]
pub use admits::*;
pub(crate) use beta::beta_pass;
#[cfg(test)]
use volas_numeric::exact::shift_row;
use volas_numeric::exact::shifted_terms;
use volas_numeric::exact::{deviation, spread, Accumulator, Anchors, Csum};
use volas_numeric::window::FlatRun;

mod admits;
mod beta;
mod correl;
pub(crate) mod linreg_recovery;
#[cfg(test)]
mod test_steps;

pub use beta::beta_state_admits;
#[cfg(test)]
pub use beta::{beta, beta_state, beta_step};
pub(crate) use beta::{beta_step_at, BETA_STATE};
#[cfg(test)]
pub use correl::{correl, correl_pass};
#[cfg(test)]
use correl::correl_row;
#[cfg(test)]
pub use test_steps::{correl_state, correl_step, var_state, var_step};

// ---------------------------------------------------------------------------
// Statistic — rolling regression & dispersion
// ---------------------------------------------------------------------------

fn linreg_fit_pass<const BOUNDED: bool, const SELECTED: bool>(data: &[f64], period: usize, rows: RegressionRows<'_>, states: &mut impl crate::pass::StateSink, line: LinregLine, project: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let (out, finite) = linreg_fit_with::<BOUNDED, SELECTED>(data, period, rows, states, line, &project);
    if finite { out } else {
        linreg_nonfinite::<SELECTED>(data, period, rows, states, line, &project)
    }
}

#[derive(Clone, Copy)]
struct RegressionRows<'a> {
    origin: usize,
    selected: &'a [usize],
}

impl<'a> RegressionRows<'a> {
    fn anchors<const SELECTED: bool>(self, period: usize) -> impl FnMut(usize) -> bool + 'a {
        let mut contiguous = Anchors::from(self.origin, period);
        let mut previous_block = None;
        move |i| {
            if !SELECTED { return contiguous.step(); }
            // Each physical block contains at most one window of observations.
            // Its first residual still lies inside any full fit in that block.
            let block = (self.origin + self.selected[i]) / period;
            previous_block.replace(block) != Some(block)
        }
    }
}

#[cold]
#[inline(never)]
fn linreg_nonfinite<const SELECTED: bool>(data: &[f64], period: usize, input_rows: RegressionRows<'_>, states: &mut impl crate::pass::StateSink, line: LinregLine, project: &impl Fn(f64, f64) -> f64) -> Vec<f64> {
    states.restart();
    let n = data.len();
    let p = period as f64;
    let (sum_x, divisor) = linreg_x_sums(period);
    let Some(mut out) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let workspace = states.workspace();
    let live = crate::pass::output_resident(states, &out);
    let spill = match crate::admission::admit_wide_spill(
        period,
        workspace.as_ref(),
        live,
        "linear regression recovery",
    ) {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return Vec::new();
        }
    };
    let memory = || volas_core::VolasError::Memory("cannot reserve linear regression recovery".into());
    let mut anchors = input_rows.anchors::<SELECTED>(period);
    let mut k = data[0];
    let mut bad = 0usize;
    let mut flat_run = 0;
    let (mut sum_d, mut sum_ad) = (Csum::default(), Csum::default());
    let mut amort: Option<volas_numeric::window::SlidingLinearState<'_>> = None;
    for i in 0..n {
        flat_run = if data[i].is_finite() {
            crate::raw::kernels::flat_run_length(data, i, flat_run, period)
        } else {
            0
        };
        if anchors(i) {
            k = data[i];
        }
        let entering = data[i];
        let came_in = entering.is_finite();
        if !came_in {
            bad += 1;
        }
        let leaving = (i >= period).then(|| data[i - period]);
        let went_out = leaving.is_some_and(f64::is_finite);
        if leaving.is_some() && !went_out {
            bad -= 1;
        }
        if amort.is_none() {
            linreg_slide(&mut sum_d, &mut sum_ad, p, came_in.then_some(entering), leaving.filter(|_| went_out));
        }
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if let Some(a) = &mut amort {
            if full && a.try_step(i, period, data).is_err() {
                states.allocation_failed(memory());
                return Vec::new();
            }
        } else if full && !(sum_d.is_exact() && sum_ad.is_exact()) {
            (sum_d, sum_ad) = linreg_sums(rows, f64::is_finite);
            if !(sum_d.is_exact() && sum_ad.is_exact()) {
                let mut a = volas_numeric::window::SlidingLinearState::with_budget(Some(&spill));
                if a.try_step(i, period, data).is_err() {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
                amort = Some(a);
            }
        }
        let (sd, sad) = match amort.as_ref() {
            Some(a) => match a.try_csum_states() {
                Ok(pair) => pair,
                Err(_) => {
                    states.allocation_failed(memory());
                    return Vec::new();
                }
            },
            None => (sum_d, sum_ad),
        };
        states.record_sized(i, n, LINREG_STATE, |buf| {
            Slide::append_components(buf, [sd, sad], bad, (i + 1).min(period));
            buf.push((input_rows.origin + i + 1) as f64);
            buf.push(flat_run as f64);
        });
        if !full {
            continue;
        }
        let value = if bad != 0 {
            project(f64::NAN, f64::NAN)
        } else if flat_run == period && period > 1 {
            project(0.0, entering)
        } else {
            let fit = linreg_fit_of::<false>(p, sum_x, divisor, k, &sd, &sad);
            let projected = project(fit.0, fit.1);
            if linreg_projection_fits(fit, projected, line, period, k, &sd, &sad) {
                projected
            } else {
                let a = match &mut amort {
                    Some(a) => a,
                    None => {
                        let mut a = volas_numeric::window::SlidingLinearState::with_budget(Some(&spill));
                        if a.try_step(i, period, data).is_err() {
                            states.allocation_failed(memory());
                            return Vec::new();
                        }
                        amort.insert(a)
                    }
                };
                let recovered = if fit_is_finite(fit) {
                    a.with_sums(|sy, sxy| {
                        linreg_recovery::try_linreg_exact_with_unit(sy, sxy, period, line, 1.0, Some(&spill))
                    })
                } else {
                    linreg_recovery::read_sliding(a, period, line, k, (sum_x, divisor), Some(&spill), project)
                };
                match recovered {
                    Ok(value) => value,
                    Err(_) => {
                        states.allocation_failed(memory());
                        return Vec::new();
                    }
                }
            }
        };
        // SAFETY: `i < n`, the buffer's length.
        out[i] = value;
    }
    out
}

volas_numeric::fma_dispatch! {
/// Speculatively slide the regression fit, reporting any non-finite intermediate.
/// The exact running sums are `Σy` and `Σ age·y` (newest age zero, products
/// from [`Csum::add_prod`]). Updating the weighted sum adds the old `Σy` and
/// removes `period·leaving` before updating `Σy`. The fit shifts both at the
/// window anchor ([`linreg_fit_of`]) to preserve the trend through cancellation.
/// The pass also reports whether its running sums and fits stayed finite.
fn linreg_fit_with[const BOUNDED: bool, const SELECTED: bool]::[BOUNDED, SELECTED](data: &[f64], period: usize, input_rows: RegressionRows<'_>, states: &mut impl crate::pass::StateSink, line: LinregLine, project: &impl Fn(f64, f64) -> f64) -> (Vec<f64>, bool) {
    let n = data.len();
    if period == 0 || period > n || input_rows.origin.checked_add(n).is_none() {
        return (states.output(n, project(f64::NAN, f64::NAN)).unwrap_or_default(), true);
    }
    let p = period as f64;
    let (sum_x, divisor) = linreg_x_sums(period);
    let Some(mut out) = states.output(n, f64::NAN) else { return (Vec::new(), true); };
    let mut anchors = input_rows.anchors::<SELECTED>(period);
    let mut k = data[0];
    let mut finite = true;
    let mut flat_run = 0;
    let (mut sum_d, mut sum_ad) = (Csum::default(), Csum::default());
    for i in 0..n {
        flat_run = crate::raw::kernels::flat_run_length(data, i, flat_run, period);
        if anchors(i) {
            k = data[i];
        }
        let entering = data[i];
        let leaving = (i >= period).then(|| data[i - period]);
        linreg_slide(&mut sum_d, &mut sum_ad, p, Some(entering), leaving);
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if full && !(sum_d.is_exact() && sum_ad.is_exact()) {
            // The fast pass stops once a non-finite row has poisoned it (the careful
            // pass recomputes every row); the careful pass always re-sums.
            if !BOUNDED { finite &= sum_d.value().is_finite() && sum_ad.value().is_finite(); }
            if finite {
                (sum_d, sum_ad) = linreg_sums(rows, |_| true);
                if !BOUNDED { finite &= sum_d.is_exact() && sum_ad.is_exact(); }
            }
        }
        states.record_sized(i, n, LINREG_STATE, |out| {
            Slide::append_components(out, [sum_d, sum_ad], 0, (i + 1).min(period));
            out.push((input_rows.origin + i + 1) as f64);
            out.push(flat_run as f64);
        });
        if !full {
            continue;
        }
        let value = if flat_run == period && period > 1 {
            project(0.0, entering)
        } else {
            let fit = linreg_fit_of::<BOUNDED>(p, sum_x, divisor, k, &sum_d, &sum_ad);
            let value = project(fit.0, fit.1);
            finite &= linreg_projection_fits(fit, value, line, period, k, &sum_d, &sum_ad);
            value
        };
        out[i] = value;
    }
    let finite = finite && sum_d.value().is_finite() && sum_ad.value().is_finite();
    (out, finite)
}
}

/// The fit sums `(Σy, Σ age·y)` of one window's `rows` (oldest first, the newest at age
/// 0), of the rows `admit` keeps — every re-sum, and a window holding a bad row (out of
/// the slide's loop).
#[cold]
#[inline(never)]
fn linreg_sums(rows: &[f64], admit: impl Fn(f64) -> bool) -> (Csum, Csum) {
    linreg_sums_by(rows, |y| admit(y).then_some(y))
}

/// [`linreg_sums`] over all rows scaled by `2^-scale_exp` (no intermediate allocation).
#[cold]
#[inline(never)]
#[cfg(test)]
fn linreg_sums_shifted(rows: &[f64], scale_exp: i32) -> (Csum, Csum) {
    linreg_scaled_sums(rows.iter().copied(), rows.len(), scale_exp)
}

fn linreg_sums_by(rows: &[f64], term: impl Fn(f64) -> Option<f64>) -> (Csum, Csum) {
    linreg_sums_iter(rows.iter().copied().map(&term), rows.len())
}

fn linreg_scaled_sums(rows: impl Iterator<Item = f64> + Clone, period: usize, scale_exp: i32) -> (Csum, Csum) {
    linreg_sums_iter(rows.map(|value| Some(volas_numeric::ieee::shift(value, -scale_exp))), period)
}

fn linreg_sums_iter(rows: impl Iterator<Item = Option<f64>> + Clone, period: usize) -> (Csum, Csum) {
    let [sum_y, sum_xy] = Csum::settle(linreg_sums_in(rows.clone(), period), || {
        linreg_sums_in(rows, period)
    });
    (sum_y, sum_xy)
}

volas_numeric::fma_dispatch! {
/// [`linreg_sums`] over an [`Accumulator`].
fn linreg_sums_in[A: Accumulator]::[A](rows: impl Iterator<Item = Option<f64>>, period: usize) -> [A; 2] {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(period);
    let (mut sum_y, mut sum_xy) = (A::default(), A::default());
    for (j, value) in rows.enumerate() {
        if let Some(v) = value {
            sum_y.add(v);
            sum_xy.add_prod((period - 1 - j) as f64, v);
        }
    }
    [sum_y, sum_xy]
}
}

/// The fit `(m, b)` of a window of `p` rows from its exact sums `Σy`, `Σ age·y`
/// (`sum_x`, `divisor` from [`linreg_x_sums`]), read on the data shifted by `k`, the
/// window's anchor-row value ([`deviation`]): `m = (p·Σ age·(y − k) − Σage·Σ(y − k)) /
/// divisor`, `b = k + (Σ(y − k) − m·Σage) / p` — within `90·2⁻⁵³·R/(p + 1) + 2⁻⁵³·|m|`
/// of the exact slope for a window of range `R`, exactly 0 for a flat window. A window
/// holding a non-finite value reads its IEEE value.
#[inline(always)]
fn linreg_fit_of<const BOUNDED: bool>(p: f64, sum_x: f64, divisor: f64, k: f64, sum_y: &Csum, sum_xy: &Csum) -> (f64, f64) {
    let total = sum_y.value();
    let total_xy = sum_xy.value();
    // Self-subtraction is zero exactly for finite sums; unlike is_finite this
    // needs no integer infinity threshold materialized on each full window.
    #[allow(clippy::eq_op)]
    let finite = total - total == 0.0;
    if !BOUNDED && !finite {
        return linreg_ieee_fit(p, sum_x, divisor, total, total_xy);
    }
    let dy = deviation(sum_y, p, k);
    let m = (p * deviation(sum_xy, sum_x, k) - sum_x * dy) / divisor;
    (m, k + (dy - m * sum_x) / p)
}

#[inline(always)]
fn fit_is_finite(fit: (f64, f64)) -> bool {
    // Self-subtraction is zero exactly for a finite value.
    #[allow(clippy::eq_op)]
    { (fit.0 - fit.0 == 0.0) & (fit.1 - fit.1 == 0.0) }
}

#[inline(always)]
fn linreg_projection_fits(
    fit: (f64, f64), value: f64, line: LinregLine, period: usize, k: f64,
    sum: &Csum, weighted: &Csum,
) -> bool {
    if period == 1 {
        return true;
    }
    if !fit_is_finite(fit) || !value.is_finite() || !sum.is_exact() || !weighted.is_exact() {
        return false;
    }
    let (m, b) = fit;
    let n = period as f64;
    // Only a window of exact zeros is level zero: a tiny sum can underflow its
    // per-row level to zero although the fit it implies does not vanish.
    if k == 0.0 && sum.value() == 0.0 && weighted.value() == 0.0 {
        return true;
    }
    let level = k.abs().max(sum.value().abs() / n)
        .max(weighted.value().abs() / (n * n));
    if level <= volas_numeric::ieee::MOMENT_LOWEST {
        return false;
    }
    // A projection involving nearly opposite fit terms inherits their errors.
    let noise = level * (32.0 * f64::EPSILON);
    match line {
        LinregLine::Slope | LinregLine::Angle => m.abs() > noise / n,
        LinregLine::Intercept => b.abs() > noise,
        LinregLine::Value | LinregLine::Forecast => value.abs() > noise,
    }
}

#[cold]
#[inline(never)]
fn linreg_ieee_fit(p: f64, sum_x: f64, divisor: f64, total: f64, total_xy: f64) -> (f64, f64) {
    let m = (p * total_xy - sum_x * total) / divisor;
    (m, (total - m * sum_x) / p)
}

/// The fit's closed-form `x` sums over ages `0..period`: `(Σx, Σx·Σx − period·Σx²)`.
/// `Σx² = (period−1)·period·(2·period−1)/6` is formed in `u128` — exact for every
/// period a series can have (in `usize` it overflows from period 2,097,153) — and
/// rounded to `f64` once. Past 2⁴² the product leaves `u128` too: a period no series
/// meets, whose sums are formed in `f64` so the function stays total.
fn linreg_x_sums(period: usize) -> (f64, f64) {
    let p = period as f64;
    let sum_x = p * period.saturating_sub(1) as f64 * 0.5;
    let q = period as u128;
    let sum_x_sqr = q
        .checked_mul(q.saturating_sub(1))
        .and_then(|v| v.checked_mul((2 * q).saturating_sub(1)))
        .map_or_else(|| (p - 1.0) * p * (2.0 * p - 1.0) / 6.0, |v| (v / 6) as f64);
    (sum_x, sum_x * sum_x - p * sum_x_sqr)
}

/// Slide `(Σy, Σ age·y)` one bar: every retained point ages by one (`Σ age·y` gains
/// the old `Σy`), the leaving point (if it was in the sums) drops its `period·y`, then
/// `Σy` takes the entering point and drops the leaving one.
#[inline(always)]
fn linreg_slide(sum_y: &mut Csum, sum_xy: &mut Csum, p: f64, entering: Option<f64>, leaving: Option<f64>) {
    sum_xy.add_sum(sum_y);
    if let Some(l) = leaving {
        sum_xy.sub_prod(p, l);
    }
    if let Some(e) = entering {
        sum_y.add(e);
    }
    if let Some(l) = leaving {
        sum_y.sub(l);
    }
}

/// Linear regression value at the current bar: `b + m·(period-1)` (TA-Lib LINEARREG).
#[cfg(test)]
pub fn linearreg(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Value, origin, &mut ())
}

/// Linear regression slope `m` (TA-Lib LINEARREG_SLOPE).
#[cfg(test)]
pub fn linearreg_slope(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Slope, origin, &mut ())
}

/// Linear regression intercept `b` (TA-Lib LINEARREG_INTERCEPT).
#[cfg(test)]
pub fn linearreg_intercept(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Intercept, origin, &mut ())
}

/// Linear regression angle in degrees: `atan(m)·180/π` (TA-Lib LINEARREG_ANGLE).
#[cfg(test)]
pub fn linearreg_angle(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Angle, origin, &mut ())
}

/// Time series forecast — regression value one bar ahead: `b + m·period` (TA-Lib TSF).
#[cfg(test)]
pub fn tsf(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    linreg_pass(data, period, LinregLine::Forecast, origin, &mut ())
}

/// Rolling population variance over `period`: `(Σd² − (Σd)²/p) / p` on the data shifted
/// by the window's anchor-row value (`d = x − K`, see [`volas_numeric::exact`]'s second moments),
/// O(n) via sliding exact sums of `x` and `d²` in TA-Lib's operation order (add the
/// current row, read, drop the trailing one) — within `(36p + 2)·2⁻⁵³` of the exact
/// variance however the window's level dwarfs its spread, never negative, exactly zero
/// for a flat window (TA-Lib's one-pass `Σx²/p − (Σx/p)²` instead cancels to rounding
/// noise, which can be negative). NaN during warm-up. Shared by `var` and
/// `stddev`. Window-local: a non-finite row affects only the windows holding it (a
/// window holding one is NaN — see [`crate::guard`]).
fn rolling_var(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, stddev: Option<f64>) -> Vec<f64> {
    // the fast pass reads variances; a deviation is read from each afterwards
    let (mut out, finite) = rolling_var_with(data, period, origin, states);
    if !finite {
        return var_nonfinite(data, period, origin, states, stddev);
    }
    if stddev.is_some() {
        for v in &mut out {
            *v = var_read(*v, stddev);
        }
    }
    out
}

/// Variance batch pass with terminal-state publication.
#[cfg(test)]
pub fn var_pass(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    rolling_var(data, period, origin, states, None)
}

/// Standard-deviation batch pass ([`stddev`]) with terminal-state publication: the
/// variance pass, each row read as `nbdev` standard deviations.
pub fn stddev_pass(data: &[f64], period: usize, nbdev: f64, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    rolling_var(data, period, origin, states, Some(nbdev))
}

#[cold]
#[inline(never)]
fn var_nonfinite(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink, stddev: Option<f64>) -> Vec<f64> {
    states.restart();
    let n = data.len();
    let p = period as f64;
    let Some(mut out) = states.output(n, f64::NAN) else {
        return Vec::new();
    };
    let workspace = states.workspace();
    let live = crate::pass::output_resident(states, &out);
    let spill = match crate::admission::admit_wide_spill(period, workspace.as_ref(), live, "variance recovery") {
        Ok(spill) => spill,
        Err(err) => {
            states.allocation_failed(err);
            return Vec::new();
        }
    };
    let memory = || volas_core::VolasError::Memory("cannot reserve variance recovery".into());
    let mut shifted = volas_numeric::window::SlidingShiftedSums::<2>::with_budget(Some(&spill));
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut guard = crate::guard::NonFiniteRows::default();
    let mut run = FlatRun::default();
    let mut amort = volas_numeric::window::SlidingVariance::anchored(origin, Some(&spill));
    let row = |j: usize| data[j];
    for i in 0..n {
        let x = data[i];
        let anchor = anchors.step();
        if anchor {
            k = x;
        }
        let entering = guard.enter(x.is_finite()).then(|| shifted_terms(x, k));
        let full = i + 1 >= period;
        let start = (i + 1).saturating_sub(period);
        let cur_sums = match shifted.try_step(anchor, full, start..=i, None, entering, |j| {
            let v = data[j];
            (v.is_finite()).then(|| shifted_terms(v, k))
        }) {
            Ok(sums) => sums,
            Err(_) => {
                states.allocation_failed(memory());
                return Vec::new();
            }
        };
        if !full {
            states.record(i, n, |buf| {
                Slide::append_components(buf, shifted.state_sums(), guard.bad(), origin + i + 1);
            });
            continue;
        }
        if guard.clean() && amort.try_advance_passthrough(i, period, &row).is_err() {
            states.allocation_failed(memory());
            return Vec::new();
        }
        let mut recover_err = false;
        let mut recover = || match amort
            .try_step(i, period, &row)
            .and_then(|()| amort.try_read_var_stat(stddev))
        {
            Ok(v) => v,
            Err(_) => {
                recover_err = true;
                f64::NAN
            }
        };
        let value = if !guard.clean() {
            f64::NAN
        } else if let Some(sums) = cur_sums {
            var_of_sums(&sums, k, p, stddev, |c| {
                if c.is_finite() && volas_numeric::window::constant(k, || run.equal(i, period, k, row)) {
                    var_read(c / p, stddev)
                } else {
                    recover()
                }
            })
        } else {
            recover()
        };
        if recover_err {
            states.allocation_failed(memory());
            return Vec::new();
        }
        let old = data[i + 1 - period];
        if guard.leave(old.is_finite()) && shifted.try_retire(shifted_terms(old, k)).is_err() {
            states.allocation_failed(memory());
            return Vec::new();
        }
        states.record(i, n, |buf| {
            Slide::append_components(buf, shifted.state_sums(), guard.bad(), origin + i + 1);
        });
        // SAFETY: `i < n`, the buffer's length.
        out[i] = value;
    }
    out
}

volas_numeric::fma_dispatch! {
/// A speculative variance slide over `[Σx, Σ(x − K)²]`, with an exactness report.
/// Rebuild the sums at each absolute period boundary (where `K` changes) or
/// when a sum goes inexact. See [`shift_row`] and [`var_read`].
fn rolling_var_with(data: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> (Vec<f64>, bool) {
    let n = data.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return (states.output(n, f64::NAN).unwrap_or_default(), true);
    }
    let p = period as f64;
    let mut sums = [Csum::default(); 2];
    let mut anchors = Anchors::from(origin, period);
    let mut k = data[0];
    let mut finite = true;
    let mut level = true;
    let Some(mut out) = states.output(n, f64::NAN) else { return (Vec::new(), true); };
    for i in 0..n {
        let x = data[i];
        let anchor = anchors.step();
        if anchor {
            k = x;
        }
        for (s, t) in sums.iter_mut().zip(shifted_terms(x, k)) {
            s.add(t);
        }
        let full = i + 1 >= period;
        let rows = &data[(i + 1).saturating_sub(period)..=i];
        if anchor || (full && !sums.iter().all(Csum::is_exact)) {
            level &= volas_numeric::ieee::level(k);
            // the fast pass stops re-summing once poisoned (see `linreg_fit_with`)
            finite &= sums.iter().all(|s| s.value().is_finite());
            if finite {
                sums = Csum::of_rows(rows.iter().map(|&x| shifted_terms(x, k)));
                finite &= sums.iter().all(Csum::is_exact);
            }
        }
        if !full {
            states.record(i, n, |out| Slide::append_components(out, sums, 0, origin + i + 1));
            continue;
        }
        let (_, c) = spread(p, &sums[0], k, &sums[1]);
        finite &= c.is_finite();
        let value = c / p;
        let old = data[i + 1 - period];
        for (s, t) in sums.iter_mut().zip(shifted_terms(old, k)) {
            s.sub(t);
        }
        states.record(i, n, |out| Slide::append_components(out, sums, 0, origin + i + 1));
        out[i] = value;
    }
    let finite = finite && sums.iter().all(|s| s.value().is_finite());
    (out, finite && (level || volas_numeric::ieee::slice_is_ordinary(data)))
}
}

/// The statistic a variance kernel emits for the population variance `variance`: the
/// variance itself, or with `Some(nbdev)` that many standard deviations (0 for a flat
/// window, whose variance is not positive).
#[inline(always)]
fn var_read(variance: f64, stddev: Option<f64>) -> f64 {
    match stddev {
        None => variance,
        Some(_) if variance.is_nan() => f64::NAN,
        Some(nbdev) if variance > 0.0 => variance.sqrt() * nbdev,
        Some(_) => 0.0,
    }
}

/// The variance statistic ([`var_read`]) of a window of `p` rows from its exact sums
/// `[Σx, Σ(x − k)²]` ([`shifted_terms`]): `(Σd² − (Σd)²/p) / p` where that centred sum
/// is in the trusted range ([`volas_numeric::window`]), else whatever `doubt` settles it as.
#[inline(always)]
fn var_of_sums([sum, sq]: &[Csum; 2], k: f64, p: f64, stddev: Option<f64>, doubt: impl FnOnce(f64) -> f64) -> f64 {
    let c = spread(p, sum, k, sq).1;
    if volas_numeric::ieee::trusted(c) { var_read(c / p, stddev) } else { doubt(c) }
}

/// The population variance of a window holding a non-finite row, on its own rows: its
/// exact sums' reading (the IEEE value of that window: NaN).
#[cfg(test)]
fn var_of_window(rows: &[f64], k: f64, p: f64) -> f64 {
    let [sum, sq] = Csum::of_rows(rows.iter().map(|&x| shifted_terms(x, k)));
    spread(p, &sum, k, &sq).1 / p
}

/// The variance statistic of the window of finite rows ending at `i` whose centred sum
/// `c` read outside the trusted range: a constant window's reading stands; any other is
/// read from its rows scaled into range ([`volas_numeric::window`]) and scaled back — a standard
/// deviation is a number wherever the variance it is the root of leaves the range.
#[cold]
#[inline(never)]
#[cfg(test)]
fn var_doubted(data: &[f64], i: usize, period: usize, k: f64, c: f64, stddev: Option<f64>, run: &mut FlatRun) -> f64 {
    let p = period as f64;
    if c.is_finite() && volas_numeric::window::constant(k, || run.equal(i, period, k, |j| data[j])) {
        return var_read(c / p, stddev);
    }
    volas_numeric::window::window_shifted_var_stat(
        data[i + 1 - period..=i].iter().copied(),
        k,
        period,
        stddev,
    )
}

/// Rolling population variance over `period` (TA-Lib VAR). Lookback period-1.
/// (TA-Lib's `nbdev` parameter is a no-op on the variance; it is dropped here.)
#[cfg(test)]
pub fn var(data: &[f64], period: usize, origin: usize) -> Vec<f64> {
    var_pass(data, period, origin, &mut ())
}

/// Rolling standard deviation: `nbdev · sqrt(variance)` over `period` (TA-Lib STDDEV),
/// the variance of [`rolling_var`]; a flat window (zero variance) yields 0. Lookback
/// period-1.
pub fn stddev(data: &[f64], period: usize, nbdev: f64, origin: usize) -> Vec<f64> {
    stddev_pass(data, period, nbdev, origin, &mut ())
}

// ---------------------------------------------------------------------------
// Statistic — two-series relationships
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

/// Which value of the least-squares fit a linear-regression command emits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinregLine {
    /// `b + m·(period-1)` ([`linearreg`]).
    Value,
    /// `m` ([`linearreg_slope`]).
    Slope,
    /// `b` ([`linearreg_intercept`]).
    Intercept,
    /// `atan(m)` in degrees ([`linearreg_angle`]).
    Angle,
    /// `b + m·period` ([`tsf`]).
    Forecast,
}

/// The length of [`linreg_fit_pass`]'s resumable state: `[Σy, Σage·y]` (each a [`Csum`]),
/// the non-finite rows in the window, the rows of the first window seen, the absolute
/// position of the next row (for re-anchoring), and the trailing run of equal values.
pub const LINREG_STATE: usize = 2 * Csum::STATE + 4;

/// [`linreg_fit_pass`]'s state after the rows of `data` (shared by the whole family).
#[cfg(test)]
pub fn linreg_state(data: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 || !crate::guard::origin_in_range(origin, data.len()) { return None; }
    let mut init = vec![0.0; LINREG_STATE];
    init[6] = origin as f64;
    state_after(init, data.len(), |row, prev, next| {
        linreg_step(data, period, LinregLine::Slope, row, prev, next)
    })
}

#[cfg(test)]
pub(crate) fn read_linreg_state(period: usize, state: &[f64]) -> Option<(Csum, Csum, usize, usize, usize, usize)> {
    if period == 0 || state.len() != LINREG_STATE {
        return None;
    }
    let sum_d = Csum::from_state(&state[..2])?;
    let sum_ad = Csum::from_state(&state[2..4])?;
    let bad = crate::guard::decode_state_count(state[4])?;
    let seen = crate::guard::decode_state_count(state[5])?;
    let pos = crate::guard::decode_state_count(state[6])?;
    let flat_run = crate::guard::decode_state_count(state[7])?;
    if seen > period || bad > seen || seen > pos || flat_run > seen - bad {
        return None;
    }
    Some((sum_d, sum_ad, bad, seen, pos, flat_run))
}

volas_numeric::fma_dispatch! {
/// One row of the linear-regression `line` at `row` — the careful [`linreg_nonfinite`]
/// loop's row — from `state` into `next`.
#[cfg(test)]
pub fn linreg_step(
    data: &[f64],
    period: usize,
    line: LinregLine,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if row >= data.len() || next.len() != LINREG_STATE {
        return None;
    }
    let (mut sum_d, mut sum_ad, mut bad, seen, pos, flat_run) = read_linreg_state(period, state)?;
    if pos >= crate::guard::EXACT_POS_LIMIT || !crate::guard::holds_window(row, seen, period) {
        return None;
    }
    let p = period as f64;
    let (sum_x, divisor) = linreg_x_sums(period);
    let read = |j: usize| {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(1);
        data[j]
    };
    let k = read(shift_row(row, pos, period));
    let y = read(row);
    let flat_run = if y.is_finite() {
        crate::raw::kernels::flat_run_length(data, row, flat_run, period)
    } else {
        0
    };
    let leaving = (seen >= period).then(|| read(row - period));
    if leaving.is_some_and(|value| !value.is_finite()) {
        // a state counting no non-finite row against one leaving is not this window's
        bad = bad.checked_sub(1)?;
    }
    if !y.is_finite() {
        bad += 1;
    }
    linreg_slide(&mut sum_d, &mut sum_ad, p, y.is_finite().then_some(y), leaving.filter(|value| value.is_finite()));
    let full = seen + 1 >= period;
    let rows = &data[(row + 1).saturating_sub(period)..=row];
    if full && !(sum_d.is_exact() && sum_ad.is_exact()) {
        #[cfg(all(test, volas_test_work))]
        volas_numeric::exact::work::count_statistic_work(rows.len());
        (sum_d, sum_ad) = linreg_sums(rows, f64::is_finite);
    }
    let value = if !full || bad != 0 {
        f64::NAN
    } else {
        let fit = if flat_run == period && period > 1 { (0.0, y) }
            else { linreg_fit_of::<false>(p, sum_x, divisor, k, &sum_d, &sum_ad) };
        let project = |m: f64, b| match line {
            LinregLine::Value => linreg_point(m, b, period.saturating_sub(1) as f64),
            LinregLine::Slope => m,
            LinregLine::Intercept => b,
            LinregLine::Angle => m.atan() * (180.0 / std::f64::consts::PI),
            LinregLine::Forecast => linreg_point(m, b, p),
        };
        let value = project(fit.0, fit.1);
        if flat_run == period || linreg_projection_fits(fit, value, line, period, k, &sum_d, &sum_ad) {
            value
        } else if fit_is_finite(fit) {
            #[cfg(all(test, volas_test_work))]
            volas_numeric::exact::work::count_statistic_work(rows.len());
            linreg_recovery::exact_projection(rows, line)
        } else {
            #[cfg(all(test, volas_test_work))]
            volas_numeric::exact::work::count_statistic_work(rows.len());
            linreg_recovery::read(rows, line, k, sum_x, divisor, project)
        }
    };
    next[..2].copy_from_slice(&sum_d.state());
    next[2..4].copy_from_slice(&sum_ad.state());
    next[4] = bad as f64;
    next[5] = (seen + 1).min(period) as f64;
    next[6] = (pos + 1) as f64;
    next[7] = flat_run as f64;
    Some(value)
}
}

/// The fitted line `b + m·x` at age `x` (LINEARREG at `period − 1`, TSF at `period`), the
/// one owner for the batch pass and the step: a fit of finite `m`, `b` whose point
/// overflows on the way although it is a number is formed scaled into range.
#[inline(always)]
fn linreg_point(m: f64, b: f64, x: f64) -> f64 {
    let value = b + m * x;
    if value.is_finite() { value } else { linreg_point_wide(m, b, x) }
}

#[cold]
#[inline(never)]
fn linreg_point_wide(m: f64, b: f64, x: f64) -> f64 {
    volas_numeric::scale::widened([m, b], 1, |[m, b]| b + m * x)
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn linreg_borrowed(
    rows: impl Iterator<Item = f64> + Clone, period: usize, line: LinregLine, anchor: f64, sum: &Csum, age_sum: &Csum,
) -> f64 {
    let project = |slope: f64, intercept: f64| match line {
        LinregLine::Value => linreg_point(slope, intercept, (period - 1) as f64),
        LinregLine::Slope => slope,
        LinregLine::Intercept => intercept,
        LinregLine::Angle => slope.atan() * (180.0 / std::f64::consts::PI),
        LinregLine::Forecast => linreg_point(slope, intercept, period as f64),
    };
    if period == 1 {
        return project(0.0, anchor);
    }
    let (sum_x, divisor) = linreg_x_sums(period);
    let fit = linreg_fit_of::<false>(period as f64, sum_x, divisor, anchor, sum, age_sum);
    let value = project(fit.0, fit.1);
    if linreg_projection_fits(fit, value, line, period, anchor, sum, age_sum) {
        return value;
    }
    linreg_recovery::read_borrowed(rows, period, line, anchor, sum_x, divisor, project)
}

}

/// Linear-regression batch pass with the same fit and terminal-state publication.
#[cfg(test)]
pub fn linreg_pass(data: &[f64], period: usize, line: LinregLine, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    linreg_pass_with(data, period, line, origin, false, states)
}

/// Linear regression with prices known bounded when `bounded` is true.
pub fn linreg_pass_with(data: &[f64], period: usize, line: LinregLine, origin: usize, bounded: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if bounded { linreg_project::<true>(data, period, line, origin, states) }
    else { linreg_project::<false>(data, period, line, origin, states) }
}

/// Fit selected residuals using their absolute bar positions for the anchor phase.
pub(super) fn linreg_residuals(data: &[f64], period: usize, origin: usize, selected: &[usize], bounded: bool,
    states: &mut impl crate::pass::StateSink,
) -> Vec<f64> {
    let rows = RegressionRows { origin, selected };
    let end = period.saturating_sub(1) as f64;
    if bounded {
        linreg_fit_pass::<true, true>(data, period, rows, states, LinregLine::Value, |m, b| {
            b + m * end
        })
    } else {
        linreg_fit_pass::<false, true>(data, period, rows, states, LinregLine::Value, |m, b| {
            linreg_point(m, b, end)
        })
    }
}

fn linreg_project<const BOUNDED: bool>(data: &[f64], period: usize, line: LinregLine, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let rows = RegressionRows { origin, selected: &[] };
    let point = |m, b, x| {
        if BOUNDED { b + m * x } else { linreg_point(m, b, x) }
    };
    match line {
        LinregLine::Value => {
            linreg_fit_pass::<BOUNDED, false>(data, period, rows, states, line, |m, b| {
                point(m, b, period.saturating_sub(1) as f64)
            })
        }
        LinregLine::Slope => {
            linreg_fit_pass::<BOUNDED, false>(data, period, rows, states, line, |m, _| m)
        }
        LinregLine::Intercept => {
            linreg_fit_pass::<BOUNDED, false>(data, period, rows, states, line, |_, b| b)
        }
        LinregLine::Angle => {
            linreg_fit_pass::<BOUNDED, false>(data, period, rows, states, line, |m, _| {
                m.atan() * (180.0 / std::f64::consts::PI)
            })
        }
        LinregLine::Forecast => {
            linreg_fit_pass::<BOUNDED, false>(data, period, rows, states, line, |m, b| {
                point(m, b, period as f64)
            })
        }
    }
}
