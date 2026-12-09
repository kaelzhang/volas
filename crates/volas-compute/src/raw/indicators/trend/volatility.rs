//! True-range volatility: TR / ATR / NATR and the ATR state-carry resume.

use crate::missing;
use crate::raw::smoothing;
use volas_numeric::ieee::near_decay;
use volas_numeric::scale::{Magnitude, ScalePower, ScaledState, lower, raise, widened};
use volas_numeric::wide::Wide;

/// True Range (TA-Lib TRANGE): [`tr_at`] at every row; row 0 has no prior close, so
/// it has no TR (NaN).
pub fn tr(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    tr_with(high, low, close, false)
}

/// Batch TR with a remembered fact, or admission folded into its existing reads.
pub fn tr_with(high: &[f64], low: &[f64], close: &[f64], complete: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    missing::map_terms(high.len(), 1, complete, |i| [high[i], low[i], close[i - 1]], |_, inputs| tr_value(inputs))
}

/// The true range of bar `i >= 1`: `max(high − low, |high − prev close|, |low − prev
/// close|)`. The one owner of the TR term — TR, ATR / NATR, CHOP, Vortex, ULTOSC and
/// the live resumes all read it here. It reads `high[i]`, `low[i]` and `close[i - 1]`,
/// and is missing when one of them is (see [`crate::missing::term`]). Otherwise follow
/// `ta_TRANGE.c`: start with high − low, then replace it only when either distance
/// from the prior close is greater. Unlike `f64::max`, this preserves an arithmetic
/// NaN from `inf − inf`, and the initial range's signed zero on a tie.
#[inline]
pub fn tr_at(high: &[f64], low: &[f64], close: &[f64], i: usize) -> f64 {
    if i == 0 || i >= high.len() || !crate::missing::same_len(&[high, low, close]) { return f64::NAN; }
    tr_at_aligned(high, low, close, i)
}

#[inline]
pub(crate) fn tr_at_aligned(high: &[f64], low: &[f64], close: &[f64], i: usize) -> f64 {
    let value = tr_at_complete(high, low, close, i);
    missing::term(&[high[i], low[i], close[i - 1]], value)
}

/// ATR's fixed seed and recurrence, shared by the full output and state capture.
/// Input missing rows are removed by the public wrapper; a NaN *computed* by TR is
/// part of the seed, not a missing price bar. Period 1 is TR itself (`ta_ATR.c`).
fn atr_fold_with<const BOUNDED: bool>(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mut row: impl FnMut(usize, Atr),
) -> Option<Atr> {
    let n = high.len();
    if period == 0 || period >= n {
        return None;
    }
    let average = smoothing::Wilder::new(period);
    let step = |value: Atr, reads| {
        if BOUNDED { Atr::plain(average.plain(value.stored(), tr_value(reads))) } else { value.step(average, reads) }
    };
    if average.is_identity() {
        let mut value = Atr::plain(f64::NAN);
        for i in 1..n {
            value = step(value, [high[i], low[i], close[i - 1]]);
            row(i, value);
        }
        return Some(value);
    }
    let mut value = 0.0;
    for i in 1..=period {
        value += if BOUNDED { tr_at_complete(high, low, close, i) } else { tr_at_aligned(high, low, close, i) };
    }
    let value = if !BOUNDED && value.is_infinite() {
        atr_seed_wide(high, low, close, period)
    } else if near_decay(value) {
        atr_seed_small(value, period)
    } else {
        Atr::plain(value / period as f64)
    };
    row(period, value);
    Some(atr_walk::<BOUNDED>([high, low, close], period + 1, average, value, row))
}

/// A nonnegative Wilder average retains at least half its value each step.
/// Prove the decay floor stays out of reach for a whole span before running
/// its original loop. Overflow and missing values still use the raw rules.
#[inline]
fn atr_walk<const BOUNDED: bool>(
    [high, low, close]: [&[f64]; 3], mut start: usize, average: smoothing::Wilder,
    mut value: Atr, mut read: impl FnMut(usize, Atr),
) -> Atr {
    while start < close.len() {
        let end = close.len().min(start.saturating_add(ScalePower::SPAN));
        if !average.is_identity() && value.plain_span() {
            let mut plain = value.stored();
            let mut next_row = start;
            let bars = high[start..end].iter().zip(&low[start..end]).zip(&close[start - 1..end - 1]);
            for (offset, ((&high, &low), &prior)) in bars.enumerate() {
                let reads = [high, low, prior];
                let tr = tr_value(reads);
                let tr = if BOUNDED { tr } else { missing::term(&reads, tr) };
                let next = average.plain(plain, tr);
                if !BOUNDED && next.is_infinite() {
                    break;
                }
                plain = next;
                read(start + offset, Atr::plain(plain));
                next_row = start + offset + 1;
            }
            value = Atr::plain(plain);
            if next_row < end {
                value = atr_decay_span([high, low, close], next_row..end, average, value, &mut read);
            }
        } else {
            value = atr_decay_span([high, low, close], start..end, average, value, &mut read);
        }
        start = end;
    }
    value
}

#[cold]
#[inline(never)]
fn atr_decay_span(
    [high, low, close]: [&[f64]; 3], rows: std::ops::Range<usize>,
    average: smoothing::Wilder, mut value: Atr, read: &mut impl FnMut(usize, Atr),
) -> Atr {
    for row in rows {
        value = value.step(average, [high[row], low[row], close[row - 1]]);
        read(row, value);
    }
    value
}

/// Average True Range — TA-Lib semantics: SMA-seeded Wilder smoothing of TR (the
/// first ATR, at index `period`, is the SMA of the first `period` TRs; thereafter
/// `ATR[i] = (ATR[i-1]*(period-1) + TR[i]) / period`). Kept out of line: inlined into
/// the directive's dispatch arm it compiles to a slower loop.
#[inline(never)]
pub fn atr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    VolatilityCodec::atr(period).pass([high, low, close], false, &mut ())
}

/// ATR with a caller's proof that every price is inside the input magnitude limit.
#[doc(hidden)]
#[inline(never)]
pub fn atr_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    VolatilityCodec::atr(period).pass([high, low, close], bounded, &mut ())
}

#[cold]
#[inline(never)]
fn atr_seed_wide(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Atr {
    let sum = volas_numeric::exact::Csum::of((1..=period).map(|i| tr_lowered([high[i], low[i], close[i - 1]])));
    Atr::from_lowered(sum.mean(period as f64))
}

/// Lift a small sum before dividing it. The sum's original evaluation order
/// is unchanged, and a true zero seeds in ordinary units.
#[cold]
#[inline(never)]
fn atr_seed_small(sum: f64, period: usize) -> Atr {
    let scale = ScalePower::PLAIN.for_step(Magnitude::ZERO, Magnitude::of(sum));
    Atr(ScaledState::scaled([scale.input(sum) / period as f64], scale))
}

/// The shared ATR recurrence and its projection-specific reads.
#[derive(Clone, Copy)]
pub(crate) struct Atr(ScaledState<1>);

pub(crate) const ATR_WORDS: usize = ScaledState::<1>::WORDS;

impl Atr {
    pub(crate) fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        if state.len() != ATR_WORDS { return None; }
        let data = ScaledState::<1>::from_nonneg_state_in::<COMPLETE>(state)?;
        let [word] = data.words();
        let scale = data.scale();
        if !COMPLETE && !word.is_finite() && scale.is_plain() {
            return Some(Self(data));
        }
        if word.is_infinite()
            || (scale == ScalePower::LOWERED && !(word <= 2.0 * lower(f64::MAX) && raise(word).is_infinite()))
            || (scale != ScalePower::LOWERED && !scale.is_decay())
        {
            return None;
        }
        Some(Self(data))
    }

    #[inline(always)]
    fn plain(value: f64) -> Self {
        Self(ScaledState::plain([value]))
    }

    #[inline(always)]
    fn from_lowered(lowered: f64) -> Self {
        let value = raise(lowered);
        // Keep the lowered units only for a finite quantity outside the f64 range.
        if lowered.is_finite() && value.is_infinite() {
            Self(ScaledState::scaled([lowered], ScalePower::LOWERED))
        } else {
            Self::plain(value)
        }
    }

    #[inline(always)]
    fn scale(self) -> ScalePower {
        self.0.scale()
    }

    #[inline(always)]
    fn stored(self) -> f64 {
        self.0.words()[0]
    }

    #[inline(always)]
    fn value(self) -> f64 {
        self.scale().unscale(self.stored())
    }

    fn wide(self) -> Wide {
        self.scale().to_wide(self.stored())
    }

    pub(crate) fn words(self) -> [f64; ATR_WORDS] {
        let [lo, hi] = self.scale().encode();
        [self.stored(), lo, hi]
    }

    /// Read a ratio before the ATR is rounded. If lowering would lose bits of the
    /// divisor, keep its exponent and the factor's power-of-two scale separate.
    #[inline]
    fn read_ratio(self, divisor: f64, factor: [f64; 2], read: impl Fn(f64, f64) -> f64) -> f64 {
        if self.scale() == ScalePower::LOWERED {
            self.read_ratio_wide(divisor, factor, read)
        } else {
            read(self.stored(), divisor)
        }
    }

    #[cold]
    #[inline(never)]
    fn read_ratio_wide(self, divisor: f64, [factor, scale]: [f64; 2], read: impl Fn(f64, f64) -> f64) -> f64 {
        let lowered = lower(divisor);
        if divisor == 0.0 || !divisor.is_finite() || !factor.is_finite() || lowered.is_normal() {
            read(self.stored(), lowered)
        } else {
            volas_numeric::algebra::scaled_ratio_product(self.stored(), divisor, factor, 1.0, raise(scale))
        }
    }

    #[inline]
    fn plain_span(self) -> bool {
        self.scale().is_plain() && ScalePower::within_span(self.stored())
    }

    #[inline(always)]
    fn step(self, average: smoothing::Wilder, reads: [f64; 3]) -> Self {
        let tr = missing::term(&reads, tr_value(reads));
        let next = average.plain(self.stored(), tr);
        if !self.scale().is_plain() || next.is_infinite() || near_decay(next)
            || (next == 0.0 && near_decay(tr))
        {
            self.step_scaled(average, reads, tr)
        } else {
            Self::plain(next)
        }
    }

    #[cold]
    fn advance_positions(self, period: usize, reads: [f64; 3], elapsed: usize) -> Self {
        if period == 1 { return self.step(smoothing::Wilder::new(period), reads); }
        let alpha = 1.0 / period as f64;
        let old = (1.0 - alpha).powf(elapsed as f64);
        let value = (self.wide() * old + tr_wide(reads) * alpha) / (old + alpha);
        if value.is_finite() && value.exponent().is_some_and(|power| power > 1023) {
            Self::from_lowered(value.scale_pow2(-64).value())
        } else {
            Self::plain(value.value())
        }
    }

    #[inline(never)]
    fn step_scaled(self, average: smoothing::Wilder, reads: [f64; 3], tr: f64) -> Self {
        let from = self.scale();
        let retained = if average.is_identity() { Magnitude::ZERO } else { Magnitude::of(self.stored()) };
        if average.is_identity() && !tr.is_infinite() {
            let scale = ScalePower::PLAIN.for_step(retained, Magnitude::of(tr));
            return Self(ScaledState::scaled([scale.input(tr)], scale));
        }
        if from != ScalePower::LOWERED && tr.is_finite() {
            let desired = from.for_step(retained, Magnitude::of(tr));
            let prev = desired.convert(self.stored(), from);
            let next = average.plain(prev, desired.input(tr));
            if next.is_nan() {
                return Self::plain(next);
            }
            if !next.is_infinite() {
                return Self(ScaledState::scaled([next], desired));
            }
        }
        let prev = ScalePower::LOWERED.convert(self.stored(), from);
        Self::from_lowered(average.step(prev, tr_lowered(reads)))
    }
}

#[inline]
fn tr_lowered(reads: [f64; 3]) -> f64 {
    missing::term(&reads, tr_value(reads.map(lower)))
}

mod codec;
mod ratios;
pub use codec::{VolatilityCodec, VolatilityState};
pub(crate) use codec::ChannelActivity;
pub use ratios::*;

/// One row's NATR from its ATR and close: `ATR/close · 100`, and 0 where the close is
/// exactly zero (TA-Lib's guard, applied at the current row; TA-Lib's `TA_IS_ZERO` is an
/// absolute epsilon, volas tests exact zero as for PPO). An ATR still warming up stays
/// NaN. The one owner of the rule for the full computation and every resume.
#[inline]
pub fn natr_value(atr: f64, close: f64) -> f64 {
    if close == 0.0 && !atr.is_nan() {
        0.0
    } else {
        volas_numeric::algebra::ratio_product(atr, close, 100.0)
    }
}

/// Capture ATR after it has seeded.
pub fn atr_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    VolatilityCodec::atr(period).raw_state([high, low, close])
}

/// Restore the ATR snapshot and append its values over `[from, n)`.
pub fn atr_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize,
    from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    VolatilityCodec::atr(period).raw_resume([high, low, close], from, state, out)
}

/// Restore the ATR snapshot, advance one row, and write the next snapshot.
pub fn atr_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize,
    row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    VolatilityCodec::atr(period).raw_step([high, low, close], row, state, next)
}

/// TR over prices already admitted as finite, retaining the original comparison loop.
pub fn tr_complete(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    tr_with(high, low, close, true)
}

#[inline]
fn tr_at_complete(high: &[f64], low: &[f64], close: &[f64], i: usize) -> f64 {
    tr_value([high[i], low[i], close[i - 1]])
}

#[inline(always)]
pub(crate) fn tr_value([h, l, prev_close]: [f64; 3]) -> f64 {
    let mut range = h - l;
    let high_gap = (prev_close - h).abs();
    if high_gap > range {
        range = high_gap;
    }
    let low_gap = (prev_close - l).abs();
    if low_gap > range {
        range = low_gap;
    }
    range
}

/// Wide-exponent twin of [`tr_value`]: start with signed `high − low`, then replace
/// only when `|prev_close − high|` or `|prev_close − low|` is strictly greater.
#[cold]
#[inline(never)]
pub(crate) fn tr_wide(reads @ [h, l, prev_close]: [f64; 3]) -> volas_numeric::wide::Wide {
    if reads.iter().any(|value| !value.is_finite()) {
        return Wide::of(missing::term(&reads, tr_value(reads)));
    }
    let mut range = Wide::difference(h, l);
    let high_gap = Wide::difference(prev_close.max(h), prev_close.min(h));
    if range < high_gap {
        range = high_gap;
    }
    let low_gap = Wide::difference(prev_close.max(l), prev_close.min(l));
    if range < low_gap {
        range = low_gap;
    }
    range
}

/// Form the true range in the caller's scale after admitting the original prices.
#[inline(always)]
pub(crate) fn tr_scaled(reads: [f64; 3], scale: f64) -> f64 {
    missing::term(&reads, tr_value(reads.map(|x| x * scale)))
}

/// Keltner Channel band (modern convention): `EMA(close, ema_period) ± mult · ATR(atr_period)`.
/// `upper` selects the `+` band. The middle line is just `EMA(close)`, so callers emit that
/// via `ema` directly. Source: StockCharts ChartSchool — Keltner Channels.
pub fn keltner_band(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
    mult: f64,
    upper: bool,
) -> Vec<f64> {
    VolatilityCodec::keltner(ema_period, atr_period, mult, upper).pass([high, low, close], false, &mut ())
}

/// Keltner Channel Width from the row's EMA and ATR.
#[inline]
pub fn kcw_value(ema: f64, atr: f64, mult: f64) -> f64 {
    if ema == 0.0 { return f64::NAN; }
    let factor = 2.0 * mult;
    let product = volas_numeric::algebra::checked_product(atr, factor);
    if product.is_finite() { product / ema } else { kcw_value_wide(ema, atr, mult) }
}

#[cold]
#[inline(never)]
fn kcw_value_wide(ema: f64, atr: f64, mult: f64) -> f64 {
    use volas_numeric::wide::Wide;
    ((Wide::of(atr) * Wide::new(mult, 1)) / Wide::of(ema)).value()
}

#[inline]
fn band_value(atr: Atr, ema: f64, multiplier: f64) -> f64 {
    if atr.scale().is_plain() {
        let band = ema + multiplier * atr.stored();
        if band.is_finite() {
            return band;
        }
    }
    band_value_scaled(atr, ema, multiplier)
}

#[cold]
#[inline(never)]
fn band_value_scaled(atr: Atr, ema: f64, multiplier: f64) -> f64 {
    let scale = atr.scale();
    if scale.exponent() > 0 {
        let width = atr.wide() * Wide::of(multiplier);
        return (Wide::of(ema) + width).value();
    }
    if multiplier == 0.0 && scale == ScalePower::LOWERED {
        return ema;
    }
    let a = atr.stored();
    let e = scale.input(ema);
    let band = e + multiplier * a;
    let band = if band.is_finite() {
        band
    } else {
        widened([e, a], 1, |[e, a]| e + multiplier * a)
    };
    scale.unscale(band)
}

/// Keltner band state after a full compute, or `None` before both recurrences seed.
/// The EMA and ATR each contribute their significand and binary exponent.
pub fn keltner_band_final_state(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
) -> Option<Vec<f64>> {
    VolatilityCodec::keltner(ema_period, atr_period, 0.0, true).raw_state([high, low, close])
}

/// Resume a Keltner band over `[from, n)` by composing the EMA and ATR resumes — bit-identical
/// to a full recompute. `None` at `from == 0` (the ATR resume declines).
// One parameter per series/state the resume reads; a struct would only repackage them.
#[allow(clippy::too_many_arguments)]
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn keltner_band_resume(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
    mult: f64,
    upper: bool,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    VolatilityCodec::keltner(ema_period, atr_period, mult, upper)
        .raw_resume([high, low, close], from, state, out)
}

/// Width of a checkpoint containing both scaled Keltner recurrences.
pub const KELTNER_BAND_WORDS: usize = super::SmoothingCodec::WORDS + ATR_WORDS;

/// Scalar single-row twin of [`keltner_band_resume`]: the Keltner band at `row` =
/// `EMA(close)_{row} + sign·mult·ATR_{row}`, composed from the EMA and ATR scalar
/// twins without allocation. `upper` selects the `+` band, `!upper` the `−` band.
/// The state as of `row` is written into `next`. Declines an invalid row or checkpoint.
#[allow(clippy::too_many_arguments)]
pub fn keltner_band_resume_one(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
    mult: f64,
    upper: bool,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    VolatilityCodec::keltner(ema_period, atr_period, mult, upper)
        .raw_step([high, low, close], row, state, next)
}

#[doc(hidden)]
pub fn atr_state_admits(state: &[f64]) -> bool {
    VolatilityCodec::atr(1).decode::<true>(state, 0.0).is_some()
}

#[doc(hidden)]
pub fn keltner_band_state_admits(state: &[f64]) -> bool {
    VolatilityCodec::keltner(1, 1, 0.0, true).decode::<true>(state, 0.0).is_some()
}

#[cfg(test)]
mod tests {
    use super::Atr;

    #[test]
    fn lowered_atr_ratio_keeps_a_subnormal_divisors_bits() {
        // The physical ATR is 2^1025. Lowering a 2^-1000 divisor would lose
        // precision, but the factor 2^-1074 brings the final ratio into range.
        let atr = Atr::from_lowered(2.0_f64.powi(961));
        let factor = f64::from_bits(1);
        let value = atr.read_ratio(2.0_f64.powi(-1000), [factor, 1.0], |a, d| (a / d) * factor);
        assert_eq!(value.to_bits(), 2.0_f64.powi(951).to_bits());
    }
}
