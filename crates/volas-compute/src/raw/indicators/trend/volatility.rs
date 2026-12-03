//! True-range volatility: TR / ATR / NATR and the ATR state-carry resume.

use crate::missing;
use crate::range;
use crate::raw::smoothing;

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
        if BOUNDED { Atr(average.plain(value.0, tr_value(reads))) } else { value.step(average, reads) }
    };
    if average.is_identity() {
        let mut value = Atr(f64::NAN);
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
    let mut value = if !BOUNDED && value.is_infinite() {
        atr_seed_wide(high, low, close, period)
    } else {
        Atr(value / period as f64)
    };
    row(period, value);
    for i in period + 1..n {
        value = step(value, [high[i], low[i], close[i - 1]]);
        row(i, value);
    }
    Some(value)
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
    atr_fold_with::<true>(high, low, close, period, |i, value| out[i] = value.0);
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
    let sum = crate::accum::Csum::of((1..=period).map(|i| tr_lowered([high[i], low[i], close[i - 1]])));
    Atr::from_lowered(sum.mean(period as f64))
}

/// True range is nonnegative. Negative words carry a range that is larger than
/// f64::MAX, scaled by 2⁻⁶⁴. Keeping the scale until projection lets NATR and
/// Keltner read the range and lets a later Wilder step return to ordinary f64.
#[derive(Clone, Copy)]
pub(crate) struct Atr(pub(crate) f64);

impl Atr {
    fn from_state(word: f64) -> Option<Self> {
        if word < 0.0 {
            let scaled = -word;
            if scaled > 2.0 * range::lower(f64::MAX) || range::raise(scaled).is_finite() {
                return None;
            }
        }
        Some(Self(word))
    }

    #[inline(always)]
    fn from_lowered(lowered: f64) -> Self {
        let value = range::raise(lowered);
        Self(if value.is_infinite() { -lowered } else { value })
    }

    #[inline(always)]
    fn value(self) -> f64 {
        if self.0 < 0.0 { f64::INFINITY } else { self.0 }
    }

    /// Read a degree-one expression at the ATR's carried price scale.
    #[inline(always)]
    fn read_band(self, basis: f64, read: impl Fn(f64, f64) -> f64) -> f64 {
        if self.0 < 0.0 {
            range::raise(read(-self.0, range::lower(basis)))
        } else {
            read(self.0, basis)
        }
    }

    /// Read a ratio before the ATR is rounded. If lowering would lose bits of the
    /// divisor, keep its exponent and the factor's power-of-two scale separate.
    #[inline]
    fn read_ratio(self, divisor: f64, factor: [f64; 2], read: impl Fn(f64, f64) -> f64) -> f64 {
        if self.0 < 0.0 {
            self.read_ratio_wide(divisor, factor, read)
        } else {
            read(self.0, divisor)
        }
    }

    #[cold]
    #[inline(never)]
    fn read_ratio_wide(self, divisor: f64, [factor, scale]: [f64; 2], read: impl Fn(f64, f64) -> f64) -> f64 {
        let lowered = range::lower(divisor);
        if divisor == 0.0 || !divisor.is_finite() || lowered.is_normal() {
            read(-self.0, lowered)
        } else {
            range::scaled_ratio_product(-self.0, divisor, factor, 1.0, range::raise(scale))
        }
    }

    #[inline(always)]
    fn step(self, average: smoothing::Wilder, reads: [f64; 3]) -> Self {
        let tr = missing::term(&reads, tr_value(reads));
        let next = average.plain(self.0, tr);
        if (self.0 < 0.0) | next.is_infinite() {
            self.step_wide(average, reads, tr)
        } else {
            Self(next)
        }
    }

    #[cold]
    #[inline(never)]
    fn step_wide(self, average: smoothing::Wilder, reads: [f64; 3], tr: f64) -> Self {
        if average.is_identity() && !tr.is_infinite() {
            return Self(tr);
        }
        let prev = if self.0 < 0.0 { -self.0 } else { range::lower(self.0) };
        Self::from_lowered(average.step(prev, tr_lowered(reads)))
    }
}

#[inline]
fn tr_lowered(reads: [f64; 3]) -> f64 {
    missing::term(&reads, tr_value(reads.map(range::lower)))
}

/// Normalized Average True Range — `ATR/close · 100` (TA-Lib NATR), expressing ATR
/// as a percentage of price. Lookback = period (same as ATR).
pub fn natr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    atr_project(high, low, close, period, |i, atr| atr.read_ratio(close[i], [100.0, 1.0], natr_value))
}

/// One row's NATR from its ATR and close: `ATR/close · 100`, and 0 where the close is
/// exactly zero (TA-Lib's guard, applied at the current row; TA-Lib's `TA_IS_ZERO` is an
/// absolute epsilon, volas tests exact zero as for PPO). An ATR still warming up stays
/// NaN. The one owner of the rule for the full computation and every resume.
#[inline]
pub fn natr_value(atr: f64, close: f64) -> f64 {
    if close == 0.0 && !atr.is_nan() {
        0.0
    } else {
        range::ratio_product(atr, close, 100.0)
    }
}

// --- ATR / NATR state-carry (additive; the full-recompute fallback stays correct) ---
//
// ATR is the SMA-seeded Wilder *average* of True Range, and NATR rescales it by price.
// The carried state is the running ATR's encoded word. `tr` at bar `i` reads the prior
// close, so a resume reads only `high/low/close[from-1..]`; the steady-state step is the
// exact Wilder step of [`smoothing::Wilder`]. A resume at `from == 0` (no prior bar)
// returns `None` and falls back. `*_final_state` returns `None` before ATR seeds (the
// column is all-NaN), so the caller keeps the correct fallback.

/// Final ATR continuation word after a full [`atr`] compute, or `None` if ATR never seeds:
/// the full kernel's own fixed seed and recurrence ([`atr_fold`]). An arithmetic NaN
/// is still a seeded state, and period 1 carries the last TR even when it is NaN.
pub fn atr_final_state(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
) -> Option<Vec<f64>> {
    if high.len() != low.len() || high.len() != close.len() { return None; }
    Some(vec![atr_fold(high, low, close, period, |_, _| {})?.0])
}

/// Resume [`atr`] from `state = [atr_{from-1}]` over rows `[from, n)`. `None` at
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
    let [word] = *state else { return None };
    let n = high.len();
    let average = smoothing::Wilder::new(period);
    let mut atr = Atr::from_state(word)?;
    out.reserve(n.saturating_sub(from));
    for i in from..n {
        atr = atr.step(average, [high[i], low[i], close[i - 1]]);
        out.push(read(i, atr));
    }
    Some(vec![atr.0])
}

/// Scalar single-row twin of [`atr_resume`]: the Wilder ATR at `row` continued from
/// `state = [atr_{row-1}]`, with the state as of `row` (`[atr_row]`) written into `next`
/// — no allocation. Used by the single-bar append / live forming-row refresh.
/// Bit-identical to `atr_resume` (the same step). `None` at `row == 0`, empty
/// `state`, `next` not one value, or `row` out of range.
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
    let ([word], [slot]) = (state, next) else { return None };
    let atr = Atr::from_state(*word)?.step(smoothing::Wilder::new(period), [high[row], low[row], close[row - 1]]);
    *slot = atr.0;
    Some(atr)
}

/// Normalized ATR for a single resumed row.
pub fn natr_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    let atr = atr_resume_at([high, low, close], period, row, state, next)?;
    Some(atr.read_ratio(close[row], [100.0, 1.0], natr_value))
}

/// Resume [`natr`] from `state = [atr_{from-1}]` over rows `[from, n)`: the ATR resume,
/// rescaled per row by `atr/close·100`. `None` at `from == 0`. Reads only
/// `high/low/close[from-1..]`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn natr_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    atr_resume_project([high, low, close], period, from, state, out, |i, atr| atr.read_ratio(close[i], [100.0, 1.0], natr_value))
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
) -> (crate::accum::Csum, f64) {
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

/// Keltner Channel Width (TradingView `ta.kcw`): the channel span normalized by
/// the basis, `(upper - lower) / middle = 2·mult·ATR(atr_period) / EMA(ema_period)`.
/// This is the width of volas's OWN Keltner Channel (EMA basis + ATR range), so
/// `kcw` is the span of the bands before they are rounded to float64. Pine's `ta.kcw` uses an EMA-of-range basis instead of ATR — a
/// documented divergence that keeps volas's Keltner family internally consistent.
pub fn kcw(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
    mult: f64,
) -> Vec<f64> {
    let ema = super::ema(close, ema_period);
    atr_project(high, low, close, atr_period, |i, atr| width_value(atr, ema[i], mult))
}

#[inline]
fn width_value(atr: Atr, ema: f64, mult: f64) -> f64 {
    atr.read_ratio(ema, [mult, 2.0], |a, e| kcw_value(e, a, mult))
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
    use volas_core::float::Wide;
    Wide::of(atr).mul(Wide::new(mult, 1)).div(Wide::of(ema)).value()
}

#[inline]
pub(crate) fn band_value(atr: Atr, ema: f64, multiplier: f64) -> f64 {
    if multiplier == 0.0 && atr.0 < 0.0 {
        return ema;
    }
    atr.read_band(ema, |a, e| {
        let band = e + multiplier * a;
        if band.is_finite() {
            band
        } else {
            range::widened([e, a], 1, |[e, a]| e + multiplier * a)
        }
    })
}

/// Keltner band state `[ema, atr word]` after a full compute, or `None` before both seed. The
/// middle line reuses `ema_final_state`. Source: StockCharts ChartSchool — Keltner Channels.
pub fn keltner_band_final_state(
    close: &[f64],
    high: &[f64],
    low: &[f64],
    ema_period: usize,
    atr_period: usize,
) -> Option<Vec<f64>> {
    let e = super::ema_final_state(close, ema_period)?;
    let a = atr_final_state(high, low, close, atr_period)?;
    Some(vec![e[0], a[0]])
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

/// Continue the Keltner channel width with the same EMA and ATR states as its bands.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume(
    close: &[f64], high: &[f64], low: &[f64], ema_period: usize, atr_period: usize,
    mult: f64, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    keltner_resume([high, low, close], [ema_period, atr_period], from, state, out,
                   |atr, ema| width_value(atr, ema, mult))
}

fn keltner_resume(
    [high, low, close]: [&[f64]; 3], [ema_period, atr_period]: [usize; 2], from: usize,
    state: &[f64], out: &mut Vec<f64>, read: impl Fn(Atr, f64) -> f64,
) -> Option<Vec<f64>> {
    let [ema, atr] = state else { return None };
    if ema_period == 0 || atr_period == 0 || from == 0 || from > close.len()
        || high.len() != close.len() || low.len() != close.len()
    {
        return None;
    }
    let mut ema_rows = Vec::new();
    let e_state = super::ema_resume(close, ema_period, from, std::array::from_ref(ema), &mut ema_rows)?;
    let a_state = atr_resume_project([high, low, close], atr_period, from, std::array::from_ref(atr), out,
                                     |row, atr| read(atr, ema_rows[row - from]))?;
    Some(vec![e_state[0], a_state[0]])
}

/// Scalar single-row twin of [`keltner_band_resume`]: the Keltner band at `row` =
/// `EMA(close)_{row} + sign·mult·ATR_{row}`, composed from the EMA and ATR scalar
/// twins — no allocation. `upper` selects the `+` band, `!upper` the `−` band. State is
/// `[ema_{row-1}, atr_{row-1}]`; the state as of `row` is written into `next`.
/// Bit-identical to `keltner_band_resume` (the same `ema_resume_one` / `atr_resume_one`
/// steps and the same `ema + sign·mult·atr` combine). `None` at `row == 0` (the ATR twin
/// declines), a `state` / `next` that is not two values, or out of range.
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

/// Single-row continuation of the Keltner channel width.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume_one(
    close: &[f64], high: &[f64], low: &[f64], ema_period: usize, atr_period: usize,
    mult: f64, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    keltner_resume_at([high, low, close], [ema_period, atr_period], row, state, next,
                      |atr, ema| width_value(atr, ema, mult))
}

fn keltner_resume_at(
    bars: [&[f64]; 3], [ema_period, atr_period]: [usize; 2], row: usize,
    state: &[f64], next: &mut [f64], read: impl Fn(Atr, f64) -> f64,
) -> Option<f64> {
    if ema_period == 0 || state.len() != 2 || next.len() != 2 {
        return None;
    }
    let (ne, na) = next.split_at_mut(1);
    let atr = atr_resume_at(bars, atr_period, row, &state[1..2], na)?;
    let ema = super::ema_resume_one(bars[2], ema_period, row, &state[0..1], ne)?;
    Some(read(atr, ema))
}
