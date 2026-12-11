
use crate::guard::{Order, Slide};
use crate::raw::kernels;
use volas_numeric::wide::Wide;

// ---------------------------------------------------------------------------
// Support / resistance
// ---------------------------------------------------------------------------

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

/// An outer band's unsmoothed terms and output.
pub fn accbands_workset(rows: usize) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, rows)
}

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
        let live = crate::pass::output_resident(states, &out);
        let spill = crate::admission::require_workspace(states.workspace(), "accbands recovery")
            .and_then(|ws| crate::admission::admit_wide_spill(period, &ws, live, "accbands recovery"));
        match spill {
            Ok(spill) => {
                if volas_numeric::window::try_repair_wide_means(
                    &mut out,
                    period,
                    &spill,
                    |i| accband_wide(high[i], low[i], upper),
                ).is_err() {
                    states.allocation_failed(volas_core::VolasError::Memory(
                        "cannot reserve accbands recovery".into(),
                    ));
                    return Vec::new();
                }
            }
            Err(error) => {
                states.allocation_failed(error);
                return Vec::new();
            }
        }
    }
    out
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
    now.ln() - prior.ln()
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

pub fn accbands_band_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(Order::AddDrop, period, state).is_some()
}

#[cfg(test)]
mod one_sample_tests {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};

    #[test]
    fn a_one_sample_lower_band_is_the_value_itself() {
        let close: Vec<_> = (0..500).map(|row| 100.0 + f64::from(row % 17) / 7.0).collect();
        let band = values(prod::boll_lower(&col(&close), 1, 2.0, 0, prop_options(), &mut budget()).unwrap());
        assert_eq!(band.len(), close.len());
        assert!(band.iter().zip(&close).all(|(band, close)| (band - close).abs() <= 1e-9 * close.abs()));
    }
}
