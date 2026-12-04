//! True-range volatility: TR / ATR / NATR and the ATR state-carry resume.

use crate::missing;
use crate::range;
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
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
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
    if i == 0 || i >= high.len() || !crate::raw::indicators::same_len(&[high, low, close]) { return f64::NAN; }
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
pub(crate) fn atr_fold(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    row: impl FnMut(usize, Atr),
) -> Option<Atr> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    atr_fold_with::<false>(high, low, close, period, row)
}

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
    atr_project(high, low, close, period, |_, value| value.value())
}

/// ATR with a caller's proof that every price is inside the input magnitude limit.
#[doc(hidden)]
#[inline(never)]
pub fn atr_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !bounded {
        return atr(high, low, close, period);
    }
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    // Even a usize-sized sum of differences of bounded prices fits in f64.
    let mut out = vec![f64::NAN; high.len()];
    atr_fold_with::<true>(high, low, close, period, |i, value| out[i] = value.value());
    out
}

/// Publish an ATR-derived line before the ATR itself is rounded to infinity.
fn atr_project(high: &[f64], low: &[f64], close: &[f64], period: usize, read: impl Fn(usize, Atr) -> f64) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    atr_fold(high, low, close, period, |i, value| out[i] = read(i, value));
    out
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
        if value.is_infinite() {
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
        [self.stored(), self.scale().encode()]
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

mod ratios;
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

// --- ATR / NATR state-carry (additive; the full-recompute fallback stays correct) ---
//
// ATR is the SMA-seeded Wilder *average* of True Range, and NATR rescales it by price.
// The carried state is the running ATR and its scale. `tr` at bar `i` reads the prior
// close, so a resume reads only `high/low/close[from-1..]`; the steady-state step is the
// exact Wilder step of [`smoothing::Wilder`]. A resume at `from == 0` (no prior bar)
// returns `None` and falls back. `*_final_state` returns `None` before ATR seeds (the
// column is all-NaN), so the caller keeps the correct fallback.

/// Final ATR continuation words after a full [`atr`] compute, or `None` if ATR never seeds:
/// the full kernel's own fixed seed and recurrence ([`atr_fold`]). An arithmetic NaN
/// is still a seeded state, and period 1 carries the last TR even when it is NaN.
pub fn atr_final_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
) -> Option<Vec<f64>> {
    if high.len() != low.len() || high.len() != close.len() { return None; }
    Some(atr_fold(high, low, close, period, |_, _| {})?.words().to_vec())
}

/// Resume [`atr`] from `state = [atr_{from-1}, scale]` over rows `[from, n)`. `None` at
/// `from == 0`. Reads only `high/low/close[from-1..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn atr_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    atr_resume_project([high, low, close], period, from, state, out, |_, atr| atr.value())
}

/// Continue the underlying ATR and project each new row before rounding it.
pub(crate) fn atr_resume_project(
    [high, low, close]: [&[f64]; 3],
    period: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
    mut read: impl FnMut(usize, Atr) -> f64,
) -> Option<Vec<f64>> {
    if period == 0 || from == 0 || from > high.len() || high.len() != low.len() || high.len() != close.len() {
        return None;
    }
    let n = high.len();
    let average = smoothing::Wilder::new(period);
    let atr = Atr::from_state_in::<false>(state)?;
    out.reserve(n.saturating_sub(from));
    let atr = atr_walk::<false>([high, low, close], from, average, atr, |row, value| out.push(read(row, value)));
    Some(atr.words().to_vec())
}

/// Scalar single-row twin of [`atr_resume`]: the Wilder ATR at `row` continued from
/// `state = [atr_{row-1}, scale]`, with the state as of `row` (`[atr_row, scale]`) written into `next`
/// — no allocation. Used by the single-bar append / live forming-row refresh.
/// Bit-identical to `atr_resume` (the same step). `None` at `row == 0`, empty
/// `state`, `next` not two words, or `row` out of range.
pub fn atr_resume_one(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    Some(atr_resume_at([high, low, close], period, row, state, next)?.value())
}

/// Scalar continuation for projections that need the ATR's carried scale.
pub(crate) fn atr_resume_at(
    [high, low, close]: [&[f64]; 3], period: usize, row: usize, state: &[f64], next: &mut [f64],
) -> Option<Atr> {
    if period == 0 || row == 0 || row >= high.len() || high.len() != low.len() || high.len() != close.len() {
        return None;
    }
    let next: &mut [f64; ATR_WORDS] = next.try_into().ok()?;
    let atr = Atr::from_state_in::<false>(state)?.step(smoothing::Wilder::new(period), [high[row], low[row], close[row - 1]]);
    *next = atr.words();
    Some(atr)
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
pub(crate) fn tr_wide([h, l, prev_close]: [f64; 3]) -> volas_numeric::wide::Wide {
    use volas_numeric::wide::Wide;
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

/// Recover a window sum of true ranges before it is rounded back to the price scale.
#[cold]
#[inline(never)]
pub(crate) fn tr_window_sum(
    [h, l, c]: [&[f64]; 3], rows: std::ops::RangeInclusive<usize>,
) -> (volas_numeric::exact::Csum, f64) {
    let ([tr], scale) = range::difference_sums(rows, |i, scale| [tr_scaled([h[i], l[i], c[i - 1]], scale)]);
    (tr, scale)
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
    let ema = super::ema(close, ema_period);
    let multiplier = if upper { mult } else { -mult };
    atr_project(high, low, close, atr_period, |i, atr| band_value(atr, ema[i], multiplier))
}

/// Keltner Channel Width from the row's EMA and ATR.
#[inline]
pub fn kcw_value(ema: f64, atr: f64, mult: f64) -> f64 {
    if ema == 0.0 { return f64::NAN; }
    let factor = 2.0 * mult;
    let product = range::checked_product(atr, factor);
    if product.is_finite() { product / ema } else { kcw_value_wide(ema, atr, mult) }
}

#[cold]
#[inline(never)]
fn kcw_value_wide(ema: f64, atr: f64, mult: f64) -> f64 {
    use volas_numeric::wide::Wide;
    ((Wide::of(atr) * Wide::new(mult, 1)) / Wide::of(ema)).value()
}

#[inline]
pub(crate) fn band_value(atr: Atr, ema: f64, multiplier: f64) -> f64 {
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

/// Keltner band state `[ema, atr, scale]` after a full compute, or `None` before both seed. The
/// middle line reuses `ema_final_state`. Source: StockCharts ChartSchool — Keltner Channels.
pub fn keltner_band_final_state(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
) -> Option<Vec<f64>> {
    let mut state = super::ema_final_state(close, ema_period)?;
    state.extend(atr_final_state(high, low, close, atr_period)?);
    Some(state)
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
    let multiplier = if upper { mult } else { -mult };
    keltner_resume([high, low, close], [ema_period, atr_period], from, state, out,
                   |atr, ema| band_value(atr, ema, multiplier))
}

fn read_keltner_state<const COMPLETE: bool>(state: &[f64]) -> Option<(f64, Atr)> {
    let (&ema, atr) = state.split_first()?;
    if COMPLETE && !ema.is_finite() {
        return None;
    }
    Some((ema, Atr::from_state_in::<COMPLETE>(atr)?))
}

fn keltner_resume(
    [high, low, close]: [&[f64]; 3], [ema_period, atr_period]: [usize; 2], from: usize,
    state: &[f64], out: &mut Vec<f64>, read: impl Fn(Atr, f64) -> f64,
) -> Option<Vec<f64>> {
    let (ema, _) = read_keltner_state::<false>(state)?;
    if ema_period == 0 || atr_period == 0 || from == 0 || from > close.len()
        || high.len() != close.len() || low.len() != close.len()
    {
        return None;
    }
    let mut ema_rows = Vec::new();
    let mut e_state = super::ema_resume(close, ema_period, from, &[ema], &mut ema_rows)?;
    let a_state = atr_resume_project([high, low, close], atr_period, from, &state[1..], out,
                                     |row, atr| read(atr, ema_rows[row - from]))?;
    e_state.extend(a_state);
    Some(e_state)
}

/// Scalar single-row twin of [`keltner_band_resume`]: the Keltner band at `row` =
/// `EMA(close)_{row} + sign·mult·ATR_{row}`, composed from the EMA and ATR scalar
/// twins — no allocation. `upper` selects the `+` band, `!upper` the `−` band. State is
/// `[ema_{row-1}, atr_{row-1}, atr_scale]`; the state as of `row` is written into `next`.
/// Bit-identical to `keltner_band_resume` (the same `ema_resume_one` / `atr_resume_one`
/// steps and the same `ema + sign·mult·atr` combine). `None` at `row == 0` (the ATR twin
/// declines), a `state` / `next` that is not three words, or out of range.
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
    let multiplier = if upper { mult } else { -mult };
    keltner_resume_at([high, low, close], [ema_period, atr_period], row, state, next,
                      |atr, ema| band_value(atr, ema, multiplier))
}

fn keltner_resume_at(
    bars: [&[f64]; 3], [ema_period, atr_period]: [usize; 2], row: usize,
    state: &[f64], next: &mut [f64], read: impl Fn(Atr, f64) -> f64,
) -> Option<f64> {
    if ema_period == 0 || read_keltner_state::<false>(state).is_none() || next.len() != 1 + ATR_WORDS {
        return None;
    }
    let (ne, na) = next.split_at_mut(1);
    let atr = atr_resume_at(bars, atr_period, row, &state[1..], na)?;
    let ema = super::ema_resume_one(bars[2], ema_period, row, &state[0..1], ne)?;
    Some(read(atr, ema))
}

#[doc(hidden)]
pub fn atr_state_admits(state: &[f64]) -> bool {
    Atr::from_state_in::<true>(state).is_some()
}

#[doc(hidden)]
pub fn keltner_band_state_admits(state: &[f64]) -> bool {
    read_keltner_state::<true>(state).is_some()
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
