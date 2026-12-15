//! Kaufman Adaptive Moving Average (KAMA) and its adaptive smoothing constant.

use volas_numeric::exact::Csum;
use volas_numeric::scale::{ScalePower, Magnitude};
use volas_numeric::wide::Wide;
use volas_numeric::{SpillBudget, SpillExhausted};
use crate::raw::smoothing;

/// Batch KAMA admitted under `workspace`.
pub fn kama_pass(
    data: &[f64],
    period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    if volas_core::missing::input_fact(data).is_bounded() {
        kama_pass_rows::<true>(data, period, workspace)
    } else {
        kama_pass_rows::<false>(data, period, workspace)
    }
}

fn kama_pass_rows<const BOUNDED: bool>(
    data: &[f64],
    period: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let start = if BOUNDED { 0 } else { data.iter().position(|x| !x.is_nan()).unwrap_or(n) };
    let tail = &data[start..];
    if period == 0 || period >= tail.len() {
        return Ok(out);
    }
    let spill = crate::admission::admit_wide_spill(tail.len().min(period), workspace, out.capacity() as u128 * 8)?;
    // The caller runs KAMA on the complete rows of its input (see `crate::missing`).
    let mut k = KamaState::seed(tail, period);
    out[start + period] = kama_bar::<BOUNDED>(tail, period, period, &mut k, &spill)
        .map_err(|_| crate::admission::spill_error(workspace, "KAMA volatility"))?;
    let changes = tail.array_windows().zip(tail[period..].array_windows());
    for (offset, ((&[old_prev, old], &[prev, price]), result)) in
        changes.zip(&mut out[start + period + 1..]).enumerate()
    {
        let slide = [price_change(old_prev, old), price_change(prev, price)];
        *result = kama_update::<BOUNDED>(&mut k, [old, price], Some(slide), || {
            &tail[offset + 1..=offset + period + 1]
        }, &spill)
        .map_err(|_| crate::admission::spill_error(workspace, "KAMA volatility"))?;
    }
    Ok(out)
}

/// KAMA's running state as of a bar: the KAMA value and the sum of the window's 1-bar
/// changes.
#[derive(Clone, Copy, Debug)]
struct KamaState {
    kama: f64,
    sum_roc1: Csum,
}

/// The length of a KAMA state: `[kama, sum, comp]`.
pub(super) const KAMA_STATE: usize = 1 + Csum::STATE;

impl KamaState {
    /// The state before bar `period` (the first KAMA): the prior KAMA seeded with
    /// yesterday's price, the sum not yet formed (the first bar forms it).
    fn seed(data: &[f64], period: usize) -> Self {
        KamaState { kama: data[period - 1], sum_roc1: Csum::default() }
    }

    fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let [kama, sum, comp] = *state else { return None };
        let sum_roc1 = Csum::from_state(&[sum, comp])?;
        if (COMPLETE && !kama.is_finite()) || (sum_roc1.is_exact() && sum_roc1.value() < 0.0) {
            return None;
        }
        Some(KamaState { kama, sum_roc1 })
    }

    fn write_state(&self, out: &mut [f64]) {
        out[0] = self.kama;
        out[1..3].copy_from_slice(&self.sum_roc1.state());
    }

}

/// The 1-bar change `|price[j] − price[j−1]|` KAMA sums.
#[inline(always)]
fn change(data: &[f64], j: usize) -> f64 {
    price_change(data[j - 1], data[j])
}

#[inline(always)]
fn price_change(prev: f64, next: f64) -> f64 {
    (next - prev).abs()
}

/// Advance KAMA over bar `today` (`>= period`): slide the sum of 1-bar changes (drop
/// the oldest, add the newest — or form it from the window at the first bar and where
/// the sum could not hold itself exactly), then step the recurrence. Returns the KAMA at
/// `today`.
#[inline]
fn kama_bar<const BOUNDED: bool>(
    data: &[f64], period: usize, today: usize, k: &mut KamaState, budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let start = today - period;
    let slide = (start != 0).then(|| [change(data, start), change(data, today)]);
    kama_update::<BOUNDED>(k, [data[start], data[today]], slide, || &data[start..=today], budget)
}

// Keep the compensated sum and EMA activity in registers across the batch loop.
#[inline(always)]
fn kama_update<'a, const BOUNDED: bool>(
    k: &mut KamaState, [old, price]: [f64; 2], slide: Option<[f64; 2]>, window: impl Fn() -> &'a [f64],
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    advance_volatility(&mut k.sum_roc1, slide, || {
        window().array_windows().map(|&[prev, price]| price_change(prev, price))
    }, budget)?;
    k.kama = kama_step::<BOUNDED>(k.kama, price, old, k.sum_roc1.value(), || kama_sc_wide(window()));
    Ok(k.kama)
}

/// Dimensionless adaptive smoothing constant from the endpoint change and volatility sum.
#[inline(always)]
pub(crate) fn kama_sc_for<const BOUNDED: bool>(
    x: f64, old: f64, sum_roc1: f64, wide: impl FnOnce() -> f64,
) -> f64 {
    let period_roc = x - old;
    if BOUNDED || (sum_roc1.is_finite() && period_roc.is_finite()) {
        kama_sc(period_roc, sum_roc1)
    } else {
        wide()
    }
}

/// Dimensionless adaptive smoothing constant from extended-exponent distance and volatility.
#[inline(always)]
pub(crate) fn kama_sc_wide_values(distance: Wide, volatility: Wide) -> f64 {
    kama_sc_ratio(if volatility <= distance { 1.0 } else { (distance / volatility).value() })
}

/// Single-step KAMA update under `ScalePower` for both batch scaled stepping and resume.
#[inline(always)]
pub(crate) fn kama_step_scaled(
    previous: f64, units: ScalePower, newest: f64, alpha: f64, elapsed: usize,
) -> (f64, ScalePower) {
    let next_units = units.for_step(Magnitude::of(previous), Magnitude::of(newest));
    let prev = if next_units == units { previous } else { next_units.convert(previous, units) };
    let input = next_units.input(newest);
    let value = if elapsed == 1 {
        smoothing::ema_blend(prev, input, alpha)
    } else {
        let old = (1.0 - alpha).powf(elapsed as f64);
        ((Wide::of(prev) * old + Wide::of(input) * alpha) / (old + alpha)).value()
    };
    (value, next_units)
}

/// Single-step composed KAMA update with `ScalePower::LOWERED` overflow fallback.
#[inline(always)]
pub(crate) fn kama_step_wide(
    prior_in_units: f64, prior_physical_finite: bool, units: ScalePower,
    prior_at: impl FnOnce(ScalePower) -> f64, input: Wide, alpha: f64, elapsed: usize,
) -> (f64, Wide, ScalePower) {
    let alpha = if elapsed > 1 {
        alpha / ((1.0 - alpha).powf(elapsed as f64) + alpha)
    } else {
        alpha
    };
    let desired = if !input.value().is_finite() || !prior_physical_finite {
        ScalePower::LOWERED
    } else if units == ScalePower::LOWERED {
        units
    } else {
        units.for_step(Magnitude::of(prior_in_units), Magnitude::of(input.value()))
    };
    let value = smoothing::ema_blend(prior_at(desired), input.at(-desired.exponent()), alpha);
    let wide = desired.to_wide(value);
    if desired == ScalePower::LOWERED && wide.exponent().is_some_and(|e| e < 1012) {
        (wide.value(), wide, ScalePower::PLAIN)
    } else {
        (value, wide, desired)
    }
}

/// Advance the adaptive average once its window's change sum has been updated.
/// The full pass, scalar resumes and the period bank use the same efficiency and EMA.
#[inline(always)]
fn kama_step<const BOUNDED: bool>(
    prev: f64, x: f64, old: f64, sum_roc1: f64, wide: impl FnOnce() -> f64,
) -> f64 {
    let sc = kama_sc_for::<BOUNDED>(x, old, sum_roc1, wide);
    // TA-Lib's `((price − prev)·sc) + prev`: the EMA step with the adaptive constant.
    // The volatility sum bounds the endpoint change up to float rounding,
    // so SC stays below 1 and a bounded series keeps the EMA projection finite.
    if BOUNDED { smoothing::ema_blend_plain(prev, x, sc) } else { smoothing::ema_blend(prev, x, sc) }
}

/// Advance the compensated change sum, rebuilding from the same window if
/// the outgoing and incoming changes could not be represented exactly.
fn advance_volatility<I: Iterator<Item = f64> + Clone>(
    sum: &mut Csum, slide: Option<[f64; 2]>, terms: impl FnOnce() -> I,
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
    if let Some([outgoing, incoming]) = slide {
        sum.slide(outgoing, incoming);
    }
    if slide.is_none() || !sum.is_exact() {
        *sum = Csum::try_of(terms(), Some(budget))?;
    }
    Ok(())
}

/// Fit each difference and their sum before reading the scale-free efficiency.
#[cold]
#[inline(never)]
fn kama_sc_wide(window: &[f64]) -> f64 {
    kama_sc_wide_by(window.len(), |i| window[i])
}

#[cold]
#[inline(never)]
fn kama_sc_wide_by(len: usize, at: impl Fn(usize) -> f64) -> f64 {
    let scale = volas_numeric::algebra::fit(2 * (len - 1));
    let price = |i: usize| at(i) * scale;
    let period_roc = price(len - 1) - price(0);
    let mut sum = Csum::default();
    for i in 1..len {
        sum.add((price(i) - price(i - 1)).abs());
    }
    kama_sc(period_roc, sum.value())
}

/// KAMA's adaptive smoothing constant `SC = (ER·(fast−slow) + slow)²` from the period
/// ROC and the sliding sum of 1-bar changes, with `ER` clamped to 1 where the sum is no
/// larger than the absolute ROC (TA-Lib's guard; the exact sum is zero only with the ROC, so its
/// zero needs no test of its own — TA-Lib's `< 1e-14` would clamp every window of prices
/// below about `1e-14`) (`fast = 2/3`, `slow = 2/31`), in `ta_KAMA.c`'s order
/// `sc = (er·diff) + max; sc *= sc`, unfused.
#[inline(always)]
pub(crate) fn kama_sc(period_roc: f64, sum_roc1: f64) -> f64 {
    let change = period_roc.abs();
    kama_sc_ratio(if sum_roc1 <= change { 1.0 } else { change / sum_roc1 })
}

#[inline(always)]
fn kama_sc_ratio(er: f64) -> f64 {
    const CONST_MAX: f64 = 2.0 / (30.0 + 1.0); // slow smoothing constant
    let const_diff = 2.0 / (2.0 + 1.0) - CONST_MAX; // fast − slow
    let sc = er * const_diff + CONST_MAX;
    sc * sc
}

/// Final KAMA state `[kama, sum_roc1, comp]` as of the last row. `None` if KAMA
/// never seeds (`period+1 > n`, or a leading-NaN prefix leaves too few finite values).
pub(crate) fn kama_final_state(
    data: &[f64], period: usize, budget: &SpillBudget,
) -> Result<Option<[f64; KAMA_STATE]>, SpillExhausted> {
    let n = data.len();
    if period == 0 || period >= n {
        return Ok(None);
    }
    // Mirror `kama`'s leading-NaN skip: seed over the first finite values.
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if start > 0 {
        return kama_final_state(&data[start..], period, budget);
    }
    let mut k = KamaState::seed(data, period);
    for today in period..n {
        kama_bar::<false>(data, period, today, &mut k, budget)?;
    }
    let mut words = [0.0; KAMA_STATE];
    k.write_state(&mut words);
    Ok(Some(words))
}

/// Single new-row [`kama`] resume: the KAMA value at `row` from `state` (as of
/// `row-1`), the state as of `row` written into `next`, with NO allocation.
pub(crate) fn kama_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
    budget: &SpillBudget,
) -> Result<Option<f64>, SpillExhausted> {
    let n = data.len();
    if period == 0 || row <= period || row >= n || next.len() != KAMA_STATE {
        return Ok(None);
    }
    let Some(mut k) = KamaState::from_state_in::<false>(state) else { return Ok(None); };
    let value = kama_bar::<false>(data, period, row, &mut k, budget)?;
    k.write_state(next);
    Ok(Some(value))
}

/// Update KAMA's raw-price volatility window and compute its dimensionless `sc`.
#[inline]
fn kama_window_step(
    prior: &[f64], newest: f64, state: &[f64], budget: &SpillBudget,
) -> Result<Option<(KamaState, f64)>, SpillExhausted> {
    let Some((&oldest, window)) = prior.split_first() else { return Ok(None); };
    let (Some(&start), Some(&last)) = (window.first(), window.last()) else { return Ok(None); };
    let Some(mut k) = KamaState::from_state_in::<true>(state) else { return Ok(None); };
    let newest_change = price_change(last, newest);
    advance_volatility(&mut k.sum_roc1, Some([price_change(oldest, start), newest_change]), || {
        window.array_windows().map(|&[a, b]| price_change(a, b)).chain(std::iter::once(newest_change))
    }, budget)?;
    let sc = kama_sc_for::<false>(newest, start, k.sum_roc1.value(), || {
        kama_sc_wide_by(window.len() + 1, |i| window.get(i).copied().unwrap_or(newest))
    });
    Ok(Some((k, sc)))
}

fn kama_seed_window(
    prior: &[f64], newest: f64, budget: &SpillBudget,
) -> Result<Option<(KamaState, f64)>, SpillExhausted> {
    let (Some(&start), Some(&seed_price)) = (prior.first(), prior.last()) else { return Ok(None); };
    let newest_change = price_change(seed_price, newest);
    let mut sum_roc1 = Csum::default();
    advance_volatility(&mut sum_roc1, None, || {
        prior.array_windows().map(|&[a, b]| price_change(a, b)).chain(std::iter::once(newest_change))
    }, budget)?;
    let sc = kama_sc_for::<false>(newest, start, sum_roc1.value(), || {
        kama_sc_wide_by(prior.len() + 1, |i| prior.get(i).copied().unwrap_or(newest))
    });
    Ok(Some((KamaState { kama: seed_price, sum_roc1 }, sc)))
}

/// Advance a PPO price leg in native units using the same change sum as its scaled path.
pub(super) fn kama_step_plain(
    prior: &[f64], newest: f64, state: Option<&[f64]>, next: &mut [f64], budget: &SpillBudget,
) -> Result<Option<f64>, SpillExhausted> {
    let activity = match state {
        Some(state) => kama_window_step(prior, newest, state, budget)?,
        None => kama_seed_window(prior, newest, budget)?,
    };
    let Some((mut activity, sc)) = activity else { return Ok(None); };
    activity.kama = smoothing::ema_blend(activity.kama, newest, sc);
    activity.write_state(next);
    Ok(Some(activity.kama))
}

/// Seed KAMA with its volatility window in raw price units and `kama` under `ScalePower`.
#[cold]
#[inline(never)]
pub(super) fn kama_seed_scaled(
    prior: &[f64], newest: f64, kernel: &mut [f64; KAMA_STATE], budget: &SpillBudget,
) -> Result<Option<(f64, ScalePower)>, SpillExhausted> {
    let Some((mut activity, sc)) = kama_seed_window(prior, newest, budget)? else { return Ok(None); };
    let (value, scale) = kama_step_scaled(activity.kama, ScalePower::PLAIN, newest, sc, 1);
    activity.kama = value;
    activity.write_state(kernel);
    Ok(Some((value, scale)))
}

/// Step one KAMA row with the volatility window in raw price units and `kama` under `ScalePower`.
#[cold]
#[inline(never)]
pub(super) fn kama_step_one_scaled(
    prior: &[f64], newest: f64, state: &[f64], scale: ScalePower, next: &mut [f64],
    budget: &SpillBudget,
) -> Result<Option<(f64, ScalePower)>, SpillExhausted> {
    let Some((mut k, sc)) = kama_window_step(prior, newest, state, budget)? else { return Ok(None); };
    let (kama, desired) = kama_step_scaled(k.kama, scale, newest, sc, 1);
    k.kama = kama;
    k.write_state(next);
    Ok(Some((k.kama, desired)))
}

pub fn kama_state_admits(state: &[f64]) -> bool { KamaState::from_state_in::<true>(state).is_some() }
