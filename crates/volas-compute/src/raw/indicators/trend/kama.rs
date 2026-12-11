//! Kaufman Adaptive Moving Average (KAMA) and its adaptive smoothing constant.

use volas_numeric::exact::Csum;
use volas_numeric::ieee::compensated_add;
use volas_numeric::scale::{ScalePower, Magnitude};
use volas_numeric::wide::{Wide, WideSum};
use crate::raw::smoothing;

/// Kaufman Adaptive Moving Average (TA-Lib KAMA). The smoothing constant adapts each
/// bar via the efficiency ratio `ER = |price[i]-price[i-period]| / Σ|1-bar changes|`:
/// `SC = (ER·(fast−slow) + slow)²` with fast `=2/3`, slow `=2/31`; then
/// `KAMA[i] = KAMA[i-1] + SC·(price[i] − KAMA[i-1])`, seeded `KAMA[period-1] =
/// price[period-1]`. First value at index `period` (lookback = period). TA-Lib's
/// sliding-sum recurrence, the sum of 1-bar changes exact ([`Csum`], re-summed where it
/// could not hold its sum) so a window's efficiency ratio is its own however long the
/// slide — which is also why it does not depend on `_origin`, the frame's position
/// every kernel takes. Every path — this, [`kama_final_state`], [`kama_resume`],
/// [`kama_resume_one`] — advances by the same [`kama_update`].
#[cfg(test)]
pub fn kama(data: &[f64], period: usize, _origin: usize) -> Vec<f64> {
    kama_pass(data, period, _origin, &mut ())
}

/// Batch KAMA with terminal recurrence states.
pub fn kama_pass(data: &[f64], period: usize, _origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if volas_core::missing::input_fact(data).is_bounded() {
        kama_pass_rows::<true, _>(data, period, states)
    } else {
        kama_pass_rows::<false, _>(data, period, states)
    }
}

fn kama_pass_rows<const BOUNDED: bool, S: crate::pass::StateSink>(data: &[f64], period: usize, states: &mut S) -> Vec<f64> {
    let n = data.len();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let start = if BOUNDED { 0 } else { data.iter().position(|x| !x.is_nan()).unwrap_or(n) };
    let tail = &data[start..];
    if period == 0 || period >= tail.len() {
        return out;
    }
    // The caller runs KAMA on the complete rows of its input (see `crate::missing`).
    let mut k = KamaState::seed(tail, period);
    let mut record = |today, k: KamaState| {
        states.record_sized(start + today, n, KAMA_STATE, |out| {
            let at = out.len();
            out.resize(at + KAMA_STATE, 0.0);
            k.write_state(&mut out[at..]);
        });
    };
    out[start + period] = kama_bar::<BOUNDED>(tail, period, period, &mut k);
    record(period, k);
    let changes = tail.array_windows().zip(tail[period..].array_windows());
    for (offset, ((&[old_prev, old], &[prev, price]), result)) in
        changes.zip(&mut out[start + period + 1..]).enumerate()
    {
        let slide = [price_change(old_prev, old), price_change(prev, price)];
        *result = kama_update::<BOUNDED>(&mut k, [old, price], Some(slide), || {
            &tail[offset + 1..=offset + period + 1]
        });
        record(offset + period + 1, k);
    }
    out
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

    fn to_vec(self) -> Vec<f64> {
        let mut v = vec![0.0; KAMA_STATE];
        self.write_state(&mut v);
        v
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
fn kama_bar<const BOUNDED: bool>(data: &[f64], period: usize, today: usize, k: &mut KamaState) -> f64 {
    let start = today - period;
    let slide = (start != 0).then(|| [change(data, start), change(data, today)]);
    kama_update::<BOUNDED>(k, [data[start], data[today]], slide, || &data[start..=today])
}

// Keep the compensated sum and EMA activity in registers across the batch loop.
#[inline(always)]
fn kama_update<'a, const BOUNDED: bool>(
    k: &mut KamaState, [old, price]: [f64; 2], slide: Option<[f64; 2]>, window: impl Fn() -> &'a [f64],
) -> f64 {
    if let Some([outgoing, incoming]) = slide {
        k.sum_roc1.slide(outgoing, incoming);
    }
    if slide.is_none() || !k.sum_roc1.is_exact() {
        k.sum_roc1 = volatility(window());
    }
    k.kama = kama_step::<BOUNDED>(k.kama, price, old, k.sum_roc1.value(), || kama_sc_wide(window()));
    k.kama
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

fn volatility(window: &[f64]) -> Csum {
    Csum::of(window.array_windows().map(|&[prev, price]| price_change(prev, price)))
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
    let sum = Csum::of((1..len).map(|i| (price(i) - price(i - 1)).abs()));
    kama_sc(period_roc, sum.value())
}

/// Advance a composed KAMA without imposing the average's units on its volatility window.
pub(super) fn kama_chained_wide(
    len: usize, at: impl Fn(usize) -> Wide, value: f64,
    from: ScalePower, next: &mut [f64],
) -> (Wide, ScalePower) {
    let newest = at(len - 1);
    let raw = newest.value();
    let mut sum = Csum::default();
    for i in 1..len {
        sum.add(price_change(at(i - 1).value(), at(i).value()));
    }
    let start = at(0);
    let sc = kama_sc_for::<false>(raw, start.value(), sum.value(), || {
        let mut volatility = WideSum::default();
        for i in 1..len {
            volatility.add(at(i).combine(at(i - 1), |a, b| a - b).abs());
        }
        kama_sc_wide_values(newest.combine(start, |a, b| a - b).abs(), volatility.rounded_wide())
    });
    let (stored, wide, scale) = kama_step_wide(
        value, from.unscale(value).is_finite(), from, |desired| desired.convert(value, from),
        newest, sc, 1,
    );
    KamaState { kama: stored, sum_roc1: sum }.write_state(next);
    (if stored.is_finite() { wide } else { Wide::of(stored) }, scale)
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

/// Advance a KAMA bank over complete inputs. Each lane carries its own average
/// and compensated volatility, and its window reads from the shared price series.
pub(super) fn advance_periods(
    lo: usize, lookback: usize, data: &[f64], cursor: Option<usize>, bounded: bool,
    states: &mut [f64],
) {
    if bounded {
        advance_as::<true>(lo, lookback, data, cursor, states);
    } else {
        advance_as::<false>(lo, lookback, data, cursor, states);
    }
}

#[inline(never)]
fn advance_as<const BOUNDED: bool>(
    lo: usize, lookback: usize, data: &[f64], cursor: Option<usize>, states: &mut [f64],
) {
    let [mut averages, mut sums, mut comps]: [Vec<_>; KAMA_STATE] =
        std::array::from_fn(|s| states.chunks_exact(KAMA_STATE).map(|entry| entry[s]).collect());
    let hi = lo + averages.len() - 1;
    let from = cursor.unwrap_or_else(|| {
        let mut bad = false;
        for row in lookback - hi + 1..=lookback {
            let start = (lookback + 1 - row).saturating_sub(lo);
            let x = change(data, row);
            for (sum, comp) in sums[start..].iter_mut().zip(&mut comps[start..]) {
                let (s, c, ok) = compensated_add(*sum, *comp, x);
                *sum = s;
                *comp = if ok { c } else { f64::NAN };
                bad |= !ok;
            }
        }
        averages.fill(data[lookback - 1]);
        let start = lookback - hi;
        let oldest = &data[start..=lookback - lo];
        if bad {
            repair_row(&mut averages, &mut sums, &mut comps, data, lookback, lo);
        } else {
            advance_row::<BOUNDED>(&mut averages, &sums, &comps, data[lookback], oldest,
                || &data[start..=lookback]);
        }
        lookback + 1
    });
    for row in from..data.len() {
        let x = data[row];
        let newest = change(data, row);
        let start = row - hi;
        let oldest = &data[start..=row - lo];
        let prior = &data[start - 1..row - lo];
        let mut bad = false;
        for (((sum, comp), &old), &prev) in sums.iter_mut().zip(&mut comps).zip(oldest.iter().rev()).zip(prior.iter().rev()) {
            let (s, c, exact) = Csum::slide_words(*sum, *comp, price_change(prev, old), newest);
            *sum = s;
            *comp = if exact { c } else { f64::NAN };
            bad |= !exact;
        }
        if bad {
            repair_row(&mut averages, &mut sums, &mut comps, data, row, lo);
        } else {
            advance_row::<BOUNDED>(&mut averages, &sums, &comps, x, oldest, || &data[start..=row]);
        }
    }
    for (i, state) in states.chunks_exact_mut(KAMA_STATE).enumerate() {
        let sum_roc1 = Csum::from_parts(sums[i], comps[i], !comps[i].is_nan());
        KamaState { kama: averages[i], sum_roc1 }.write_state(state);
    }
}

#[inline(always)]
fn advance_row<'a, const BOUNDED: bool>(
    averages: &mut [f64], sums: &[f64], comps: &[f64], x: f64, oldest: &[f64],
    window: impl FnOnce() -> &'a [f64],
) {
    let lanes = averages.iter_mut().zip(sums).zip(comps).zip(oldest.iter().rev());
    if BOUNDED {
        // Without a window index, the bounded updates can vectorize across periods.
        for (((prev, sum), comp), &old) in lanes {
            *prev = kama_step::<true>(*prev, x, old, sum + comp, || unreachable!());
        }
    } else {
        let window = window();
        let last = oldest.len() - 1;
        for (i, (((prev, sum), comp), &old)) in lanes.enumerate() {
            *prev = kama_step::<false>(*prev, x, old, sum + comp, || kama_sc_wide(&window[last - i..]));
        }
    }
}

#[cold]
#[inline(never)]
fn repair_row(
    averages: &mut [f64], sums: &mut [f64], comps: &mut [f64], data: &[f64], row: usize, lo: usize,
) {
    let x = data[row];
    for (i, ((prev, sum), comp)) in averages.iter_mut().zip(sums).zip(comps).enumerate() {
        let period = lo + i;
        let total = if comp.is_nan() {
            let v = volatility(&data[row - period..=row]);
            [*sum, *comp] = v.state();
            v.value()
        } else {
            *sum + *comp
        };
        let start = row - period;
        *prev = kama_step::<false>(*prev, x, data[start], total, || kama_sc_wide(&data[start..=row]));
    }
}

/// Final KAMA state `[kama, sum_roc1, comp]` as of the last row: the KAMA value at
/// `n−1` and the exact sum of 1-bar changes for that row's window (`_origin`, the
/// frame's position, does not enter it). `None` if KAMA
/// never seeds (`period+1 > n`, or a leading-NaN prefix leaves too few finite values →
/// all-NaN, keep the fallback).
pub(crate) fn kama_final_state(data: &[f64], period: usize, _origin: usize) -> Option<Vec<f64>> {
    let n = data.len();
    if period == 0 || period >= n {
        return None;
    }
    // Mirror `kama`'s leading-NaN skip: seed over the first finite values.
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if start > 0 {
        return kama_final_state(&data[start..], period, 0);
    }
    let mut k = KamaState::seed(data, period);
    for today in period..n {
        kama_bar::<false>(data, period, today, &mut k);
    }
    Some(k.to_vec())
}

/// Single new-row [`kama`] resume: the KAMA value at `row` from `state` (as of
/// `row-1`), the state as of `row` written into `next`, with NO allocation.
pub(crate) fn kama_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let n = data.len();
    if period == 0 || row <= period || row >= n || next.len() != KAMA_STATE {
        return None;
    }
    let mut k = KamaState::from_state_in::<false>(state)?;
    let value = kama_bar::<false>(data, period, row, &mut k);
    k.write_state(next);
    Some(value)
}

/// Update KAMA's raw-price volatility window and compute its dimensionless `sc`.
#[inline]
fn kama_window_step(prior: &[f64], newest: f64, state: &[f64]) -> Option<(KamaState, f64)> {
    let (&oldest, window) = prior.split_first()?;
    let (&start, &last) = (window.first()?, window.last()?);
    let mut k = KamaState::from_state_in::<true>(state)?;
    let newest_change = price_change(last, newest);
    k.sum_roc1.slide(price_change(oldest, start), newest_change);
    if !k.sum_roc1.is_exact() {
        k.sum_roc1 = Csum::of(window.windows(2).map(|pair| price_change(pair[0], pair[1])).chain(std::iter::once(newest_change)));
    }
    let sc = kama_sc_for::<false>(newest, start, k.sum_roc1.value(), || {
        kama_sc_wide_by(window.len() + 1, |i| window.get(i).copied().unwrap_or(newest))
    });
    Some((k, sc))
}

/// Continue the same window with a newest row still held separately by its stage.
pub(super) fn kama_append(prior: &[f64], newest: f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let (mut k, sc) = kama_window_step(prior, newest, state)?;
    k.kama = smoothing::ema_blend(k.kama, newest, sc);
    k.write_state(next);
    Some(k.kama)
}

/// Seed KAMA with its volatility window in raw price units and `kama` under `ScalePower`.
#[cold]
#[inline(never)]
pub(super) fn kama_seed_scaled(
    seed_prior: &[f64], newest: f64, kernel: &mut [f64; KAMA_STATE],
) -> Option<(f64, ScalePower)> {
    let (&start, &seed_price) = (seed_prior.first()?, seed_prior.last()?);
    let newest_change = price_change(seed_price, newest);
    let sum_roc1 = Csum::of(
        seed_prior.windows(2).map(|pair| price_change(pair[0], pair[1])).chain(std::iter::once(newest_change)),
    );
    let sc = kama_sc_for::<false>(newest, start, sum_roc1.value(), || {
        kama_sc_wide_by(seed_prior.len() + 1, |i| seed_prior.get(i).copied().unwrap_or(newest))
    });
    let (kama, desired) = kama_step_scaled(seed_price, ScalePower::PLAIN, newest, sc, 1);
    KamaState { kama, sum_roc1 }.write_state(kernel);
    Some((kama, desired))
}

/// Step one KAMA row with the volatility window in raw price units and `kama` under `ScalePower`.
#[cold]
#[inline(never)]
pub(super) fn kama_step_one_scaled(
    prior: &[f64], newest: f64, state: &[f64], scale: ScalePower, next: &mut [f64],
) -> Option<(f64, ScalePower)> {
    let (mut k, sc) = kama_window_step(prior, newest, state)?;
    let (kama, desired) = kama_step_scaled(k.kama, scale, newest, sc, 1);
    k.kama = kama;
    k.write_state(next);
    Some((k.kama, desired))
}

pub fn kama_state_admits(state: &[f64]) -> bool { KamaState::from_state_in::<true>(state).is_some() }
