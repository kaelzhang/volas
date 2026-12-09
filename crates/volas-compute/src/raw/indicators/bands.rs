
use crate::guard::{state_after, Order, Slide};
use crate::raw::kernels;
use volas_numeric::wide::Wide;

// ---------------------------------------------------------------------------
// Support / resistance
// ---------------------------------------------------------------------------

/// Bollinger middle band (= MA).
pub fn boll(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    kernels::sma(close, period, origin)
}

/// Bollinger upper band (`ma + times * std`, population std).
pub fn boll_upper(close: &[f64], period: usize, times: f64, origin: usize) -> Vec<f64> {
    boll_band_pass(close, period, times, BollLine::Upper, origin, &mut ())
}

/// Bollinger lower band (`ma - times * std`, population std).
pub fn boll_lower(close: &[f64], period: usize, times: f64, origin: usize) -> Vec<f64> {
    boll_band_pass(close, period, times, BollLine::Lower, origin, &mut ())
}

fn boll_project(mean: f64, std: f64, times: f64, line: BollLine) -> f64 {
    match line {
        BollLine::Upper => mean + times * std,
        BollLine::Lower => mean + (-times) * std,
        BollLine::Width => bbw_value(mean, std),
    }
}

fn boll_needs_wide(mean: f64, std: f64, times: f64, line: BollLine) -> bool {
    if mean.is_nan() || std.is_nan() || (!matches!(line, BollLine::Width) && !times.is_finite()) {
        return false;
    }
    if !std.is_finite() || !mean.is_finite() || std < volas_numeric::ieee::MOMENT_LOWEST
        || mean.abs() <= f64::MIN_POSITIVE
    {
        return true;
    }
    if matches!(line, BollLine::Width) {
        return false;
    }
    let width = times * std;
    let edge = boll_project(mean, std, times, line);
    volas_numeric::algebra::product_needs_recovery(width, times, std)
        || edge.abs() <= mean.abs().max(width.abs()) * (4.0 * f64::EPSILON)
}

fn boll_project_wide(mean: Wide, std: Wide, times: f64, line: BollLine) -> f64 {
    match line {
        BollLine::Upper => std.mul_add(Wide::of(times), mean).value(),
        BollLine::Lower => std.mul_add(Wide::of(-times), mean).value(),
        BollLine::Width => ((std * 4.0) / mean).value(),
    }
}

pub(crate) fn project_bollinger(
    mean: f64, std: f64, times: f64, line: BollLine,
    rows: impl Iterator<Item = f64> + Clone, period: usize, flat: bool,
) -> f64 {
    if flat || !boll_needs_wide(mean, std, times, line) || rows.clone().any(|value| !value.is_finite()) {
        return boll_project(mean, std, times, line);
    }
    let (mean, moment) = super::exact_window_moment(rows, period);
    boll_project_wide(mean, moment.sqrt() / Wide::of(period as f64), times, line)
}

/// Bollinger Band Width (`4 * std / ma`).
pub fn bbw(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    boll_band_pass(close, period, 0.0, BollLine::Width, origin, &mut ())
}

/// Bollinger band projection with optional continuation-state publication.
pub fn boll_band_pass(close: &[f64], period: usize, times: f64, line: BollLine, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    kernels::rolling_dispersion_projected(
        close, period, origin, states,
        |m, s| boll_project(m, s, times, line),
        |m, s| boll_needs_wide(m, s, times, line),
        |m, s| boll_project_wide(m, s, times, line),
    )
}

/// Bollinger Band Width from a window's mean and standard deviation.
#[inline]
pub fn bbw_value(mean: f64, std: f64) -> f64 {
    volas_numeric::algebra::product_ratio(std, 4.0, mean)
}

/// Historical Volatility: the sample (ddof = 1) standard deviation of the one-bar log
/// returns `ln(close_t / close_{t-1})` over `period` bars, times `annualization` — the
/// square root of the bars per year, which the caller derives from the bar's time frame.
pub fn hv(close: &[f64], period: usize, annualization: f64, origin: usize) -> Vec<f64> {
    hv_pass(close, period, annualization, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn hv_pass<S: crate::pass::StateSink>(close: &[f64], period: usize, annualization: f64, origin: usize, states: &mut S) -> Vec<f64> {
    let live = states.resident_bytes();
    let Some(mut returns) = crate::pass::scratch::<f64>(states, close.len(), live) else { return Vec::new(); };
    returns.extend((0..close.len()).map(|i| log_return(close, i)));
    states.with_resident(returns.capacity() as u128 * 8, |states| {
        kernels::rolling_dispersion_pass(&returns, period, 1, origin, states, |_, s| s * annualization)
    })
}

/// Historical volatility's return column and output.
#[doc(hidden)]
pub fn hv_workset(rows: usize) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, rows)
}

#[doc(hidden)]
pub const HV_STATE_WORDS: usize = kernels::MEAN_STD_STATE;

/// An outer band's unsmoothed terms and output.
#[doc(hidden)]
pub fn accbands_workset(rows: usize) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, rows)
}

#[doc(hidden)]
pub const ACCBANDS_STATE_WORDS: usize = kernels::SMA_STATE;

/// The raw (pre-SMA) Acceleration Band edge for each bar: `high·(1 + 4·(h-l)/(h+l))`
/// for the upper edge, `low·(1 − 4·(h-l)/(h+l))` for the lower. A zero `high+low`
/// (tested exactly; TA-Lib's `|h+l| < 1e-14` would take every bar of prices below
/// about `1e-14` for one) falls back to the bare high/low (TA-Lib's guard).
#[inline(never)]
fn accbands_raw<const BOUNDED: bool>(high: &[f64], low: &[f64], upper: bool, raw: &mut Vec<f64>) -> bool {
    let mut witness = crate::missing::Finiteness::default();
    raw.extend((0..high.len()).map(|i| {
        let edge = accband_edge::<BOUNDED>(high[i], low[i], upper);
        if !BOUNDED { witness.record(edge); }
        edge
    }));
    witness.all_finite()
}

#[inline(always)]
fn accband_base_factor<const BOUNDED: bool>(high: f64, low: f64, upper: bool) -> (f64, f64) {
    let [h, l] = if BOUNDED {
        [high, low]
    } else if [high, low].iter().any(|x| *x != 0.0 && x.abs() < 2.0 * f64::MIN_POSITIVE) {
        return accband_small_pair(high, low, upper);
    } else {
        volas_numeric::algebra::fitted::<2, _>([high, low])
    };
    let sum = h + l;
    let factor = if BOUNDED {
        if sum == 0.0 { 0.0 } else { 4.0 * (h - l) / sum }
    } else if sum == 0.0 || sum.is_subnormal() {
        accband_small_sum(high, low)
    } else {
        volas_numeric::algebra::product_ratio(h - l, 4.0, sum)
    };
    if upper { (high, 1.0 + factor) } else { (low, 1.0 - factor) }
}

#[cold]
#[inline(never)]
fn accband_small_pair(high: f64, low: f64, upper: bool) -> (f64, f64) {
    let sum = Wide::of(high) + Wide::of(low);
    let width = if sum.is_zero() { 0.0 } else { ((Wide::difference(high, low) * 4.0) / sum).value() };
    if upper { (high, 1.0 + width) } else { (low, 1.0 - width) }
}

#[cold]
#[inline(never)]
fn accband_small_sum(high: f64, low: f64) -> f64 {
    let sum = high + low;
    if sum == 0.0 { 0.0 } else { volas_numeric::algebra::product_ratio(high - low, 4.0, sum) }
}

#[inline]
fn accband_edge<const BOUNDED: bool>(high: f64, low: f64, upper: bool) -> f64 {
    let (base, factor) = accband_base_factor::<BOUNDED>(high, low, upper);
    base * factor
}

fn accband_wide(high: f64, low: f64, upper: bool) -> volas_numeric::wide::Wide {
    use volas_numeric::wide::Wide;
    let (base, factor) = accband_base_factor::<false>(high, low, upper);
    let value = base * factor;
    if value.is_finite() { Wide::of(value) } else { Wide::of(base) * Wide::of(factor) }
}

/// Batch pass for either outer edge. Use a proven input magnitude band
/// when the caller already has one, so every intermediate stays in range.
#[allow(clippy::too_many_arguments)]
pub fn accbands_band_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], period: usize, origin: usize, upper: bool, within_band: bool, states: &mut S) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    let live = states.resident_bytes();
    let Some(mut raw) = crate::pass::scratch::<f64>(states, high.len(), live) else { return Vec::new(); };
    let finite = if within_band {
        accbands_raw::<true>(high, low, upper, &mut raw)
    } else {
        accbands_raw::<false>(high, low, upper, &mut raw)
    };
    let mut out = states.with_resident(raw.capacity() as u128 * 8, |states| {
        kernels::sma_internal_pass(&raw, period, origin, states)
    });
    drop(raw);
    if !finite {
        volas_numeric::window::repair_wide_means(&mut out, period, |i| accband_wide(high[i], low[i], upper));
    }
    out
}

/// Acceleration Bands middle (TA-Lib ACCBANDS middle) — the SMA of close, identical
/// to the Bollinger middle band. Lookback `period-1`.
pub fn accbands_middle(close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    kernels::sma(close, period, origin)
}

/// Acceleration Bands upper (TA-Lib ACCBANDS upper) — SMA of the raw upper edge.
pub fn accbands_upper(high: &[f64], low: &[f64], period: usize, origin: usize) -> Vec<f64> {
    accbands_upper_pass(high, low, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn accbands_upper_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    accbands_band_pass(high, low, period, origin, true, false, states)
}

/// Acceleration Bands lower (TA-Lib ACCBANDS lower) — SMA of the raw lower edge.
pub fn accbands_lower(high: &[f64], low: &[f64], period: usize, origin: usize) -> Vec<f64> {
    accbands_lower_pass(high, low, period, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn accbands_lower_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], period: usize, origin: usize, states: &mut S) -> Vec<f64> {
    accbands_band_pass(high, low, period, origin, false, false, states)
}

// ---------------------------------------------------------------------------
// Resumable forms: the running sums of each full computation, in its exact operation
// order, so a resume of one row at a time is bit-identical to recomputing the column.
// ---------------------------------------------------------------------------

/// Which band a Bollinger-family command emits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BollLine {
    /// `ma + times·std` ([`boll_upper`]).
    Upper,
    /// `ma − times·std` ([`boll_lower`]).
    Lower,
    /// `4·std / ma` ([`bbw`]).
    Width,
}

#[doc(hidden)]
pub const BOLL_STATE_WORDS: usize = kernels::MEAN_STD_STATE + 1;

/// The rolling dispersion and exact constant-run witness after the rows of `close`.
pub fn boll_band_state(close: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    let mut initial = Slide::<2>::initial(origin);
    initial.push(0.0);
    state_after(initial, close.len(), |row, prev, next| {
        boll_band_step(close, period, 2.0, BollLine::Width, row, prev, next)
    })
}

/// One row of the Bollinger `line` (band multiple `times`) at `row`, from `state` into
/// `next`.
pub fn boll_band_step(
    close: &[f64],
    period: usize,
    times: f64,
    line: BollLine,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 || row >= close.len() || state.len() != BOLL_STATE_WORDS || next.len() != BOLL_STATE_WORDS {
        return None;
    }
    let read = |j: usize| {
        #[cfg(test)]
        volas_numeric::exact::work::count_statistic_work(1);
        close[j]
    };
    let (words, witness) = state.split_at(kernels::MEAN_STD_STATE);
    let mut slide = Slide::<2>::from_state(words)?.counting(Order::AddDrop, period, row, |j| !crate::missing::is_nan(read(j)))?;
    let run = crate::guard::decode_state_count(witness[0]).filter(|&run| run <= period.min(slide.pos()))?;
    let run = kernels::flat_run_length(close, row, run, period);
    let flat = run == period;
    let (ma, std) = kernels::mean_std_row(&mut slide, period, 0, row, flat, read);
    slide.write_state(&mut next[..kernels::MEAN_STD_STATE]);
    next[kernels::MEAN_STD_STATE] = run as f64;
    Some(if !flat && boll_needs_wide(ma, std, times, line) {
        kernels::project_dispersion_wide(close, period, row, &mut None,
            |m, s| boll_project_wide(m, s, times, line))
    } else {
        boll_project(ma, std, times, line)
    })
}

/// The one-bar log return of `close` at `i` that [`hv`] takes the deviation of.
fn log_return(close: &[f64], i: usize) -> f64 {
    if i == 0 { f64::NAN } else { log_return_value(close[i], close[i - 1]) }
}

pub(crate) fn log_return_value(now: f64, prior: f64) -> f64 {
    if prior > 0.0 && now > 0.0 {
        let ratio = now / prior;
        if ratio.is_normal() { ratio.ln() } else { log_return_wide(now, prior) }
    } else {
        f64::NAN
    }
}

#[cold]
fn log_return_wide(now: f64, prior: f64) -> f64 {
    if now.is_finite() && prior.is_finite() { now.ln() - prior.ln() } else { f64::NAN }
}

/// [`hv`]'s state after the rows of `close`: the deviation's [`Slide`] of `[Σr, Σr²]`
/// (shifted, see [`kernels::mean_std_row`]).
pub fn hv_state(close: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period <= 1 { return None; }
    state_after(Slide::<2>::initial(origin), close.len(), |row, prev, next| {
        hv_step(close, period, 1.0, row, prev, next)
    })
}

/// One row of [`hv`] at `row`, from `state` into `next`.
pub fn hv_step(
    close: &[f64],
    period: usize,
    annualization: f64,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period <= 1 || row >= close.len() || next.len() != kernels::MEAN_STD_STATE {
        return None;
    }
    let mut slide = Slide::<2>::from_state(state)?.counting(Order::AddDrop, period, row, |j| !crate::missing::is_nan(log_return(close, j)))?;
    let (_, std) = kernels::mean_std_row(&mut slide, period, 1, row, false, |j| log_return(close, j));
    slide.write_state(next);
    Some(std * annualization)
}

/// [`accbands_upper`] / [`accbands_lower`]'s state after the rows: the SMA's of the raw
/// edge (the middle band is [`super::ma_state`]'s).
pub fn accbands_band_state(
    high: &[f64],
    low: &[f64],
    period: usize,
    upper: bool,
    origin: usize,
) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    if high.len() != low.len() { return None; }
    state_after(Slide::<1>::initial(origin), high.len(), |row, prev, next| {
        accbands_band_step(high, low, period, upper, row, prev, next)
    })
}

volas_numeric::fma_dispatch! {
/// One row of the upper (`upper`) or lower acceleration band at `row`, from `state` into
/// `next`.
pub fn accbands_band_step(
    high: &[f64],
    low: &[f64],
    period: usize,
    upper: bool,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if high.len() != low.len() { return None; }
    if row >= high.len() {
        return None;
    }
    accbands_step_at(period, upper, row, |j| [high[j], low[j]], state, next)
}
}

pub(crate) fn accbands_step_at(
    period: usize, upper: bool, row: usize, get: impl Fn(usize) -> [f64; 2], state: &[f64], next: &mut [f64],
) -> Option<f64> {
    let value = kernels::sma_step(period, row, |j| {
        let [high, low] = get(j);
        accband_edge::<false>(high, low, upper)
    }, state, next)?;
    Some(if value.is_finite() || row + 1 < period { value } else {
        volas_numeric::wide::wide_mean((row + 1 - period..=row).map(|j| {
            let [high, low] = get(j);
            accband_wide(high, low, upper)
        }), period).value()
    })
}

#[doc(hidden)]
pub fn boll_band_state_admits(period: usize, state: &[f64]) -> bool {
    let Some((word, words)) = state.split_last() else { return false; };
    let Some(slide) = Slide::<2>::from_state_for(Order::AddDrop, period, words) else { return false; };
    crate::guard::decode_state_count(*word).is_some_and(|run| run <= period.min(slide.pos()))
}
#[doc(hidden)]
pub fn hv_state_admits(period: usize, state: &[f64]) -> bool {
    period > 1 && Slide::<2>::from_state_for(Order::AddDrop, period, state).is_some()
}
#[doc(hidden)]
pub fn accbands_band_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(Order::AddDrop, period, state).is_some()
}

#[cfg(test)]
mod one_sample_tests {
    use super::*;

    #[test]
    fn a_one_sample_lower_band_is_the_value_itself() {
        let close: Vec<_> = (0..500).map(|row| 100.0 + f64::from(row % 17) / 7.0).collect();
        let band = boll_lower(&close, 1, 2.0, 0);
        assert_eq!(band.len(), close.len());
        assert!(band.iter().zip(&close).all(|(band, close)| (band - close).abs() <= 1e-9 * close.abs()));
    }
}
