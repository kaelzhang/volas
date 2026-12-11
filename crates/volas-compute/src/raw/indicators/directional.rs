// ---------------------------------------------------------------------------
// Directional movement — Wilder's +DM/-DM/TR, ±DI, DX, ADX, ADXR
// ---------------------------------------------------------------------------
//
// All seven derive from one-period directional movement and true range, smoothed by
// Wilder's *sum* recurrence (not the SMA-seeded average used by ATR): the seed is the
// sum of the first `period-1` one-period values, then `s = s - s/period + term`.
// Faithful port of TA-Lib 0.6.4 (`ta_PLUS_DM.c`, `ta_DX.c`, `ta_ADX.c`) in its own
// evaluation order — sums, ratios and the ADX average alike — so finite values agree to
// the last bit at ordinary magnitudes. Finite-input overflow is carried in a wider scale.
// TA-Lib's zero guards (`TA_IS_ZERO`, |x| < 1e-14) hold too — on the TR sum relative to
// the bar's price level below 1 ([`negligible_scaled_tr`]): ±DI is 0 on a ~0 TR sum;
// DX keeps its previous value on a ~0 TR sum or a ~0 DI sum, and ADX leaves its average
// untouched there. Every sum steps with Wilder's running sum ([`smoothing::wilder_sum`]);
// ADX averages DX with Wilder's average ([`smoothing::Wilder`]) — TA-Lib's arithmetic,
// owned there.

use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;
use crate::raw::smoothing;

/// The larger positive move wins. A tie admits neither move.
#[inline(always)]
pub(crate) fn dm_values<const BOUNDED: bool>([h, prev_h, l, prev_l]: [f64; 4]) -> [f64; 2] {
    let up = h - prev_h;
    let down = prev_l - l;
    if up > 0.0 && up > down { [up, 0.0] }
    else if down > 0.0 && down > up { [0.0, down] }
    else if !BOUNDED && up == f64::INFINITY && down == f64::INFINITY && [h, prev_h, l, prev_l].iter().all(|x| x.is_finite()) {
        // Both moves overflowed. The winner is only known in the lowered scale.
        [up, down]
    } else { [0.0, 0.0] }
}

#[inline(always)]
#[cfg(test)]
fn dm_at<const BOUNDED: bool>([h, l]: [&[f64]; 2], i: usize, scale: f64) -> [f64; 2] {
    dm_values::<BOUNDED>([h[i], h[i - 1], l[i], l[i - 1]].map(|x| x * scale))
}

#[inline(always)]
#[cfg(test)]
fn dm_tr_at<const BOUNDED: bool>([h, l, c]: [&[f64]; 3], i: usize, scale: f64) -> [f64; 3] {
    let [up, down] = dm_at::<BOUNDED>([h, l], i, scale);
    let reads = [h[i], l[i], c[i - 1]];
    let tr = if BOUNDED { super::tr_value(reads) } else { super::tr_scaled(reads, scale) };
    [up, down, tr]
}

/// The bar a Wilder sum over `period` seeds at: `period - 1`, but never bar 0 — the
/// one-period term reads the prior bar, so bar 0 has none. Period 1 therefore seeds
/// at bar 1 with that bar's own term (TA-Lib `PLUS_DM` / `MINUS_DM`: lookback 1, the
/// raw one-bar movement). `None` for period 0. The one owner of that boundary — the
/// ±DM kernels, their resumes and their lookback all read it.
pub fn wilder_seed_bar(period: usize) -> Option<usize> {
    (period > 0).then(|| (period - 1).max(1))
}

/// Run `$body` with `$step` bound to [`smoothing::wilder_sum`] for `$period`, the choice made
/// once: each arm is its own monomorphic fold, so a full computation's hot loop carries
/// no per-bar period test.
#[allow(unused_macros)]
macro_rules! with_wilder_step {
    ($period:expr, |$step:ident| $body:expr) => {{
        let pf = $period as f64;
        if pf == 1.0 {
            let $step = |s: f64, term: f64| smoothing::wilder_sum(s, 1.0, term);
            $body
        } else {
            let $step = |s: f64, term: f64| smoothing::wilder_sum(s, pf, term);
            $body
        }
    }};
}

/// Wilder's running sum from its row-ordered seed through the steady recurrence.
#[cfg(test)]
fn dm_fold<const LINE: usize>(
    bars: [&[f64]; 2], period: usize, bounded: bool, row: impl FnMut(usize, ScaledState<1>),
) -> Option<ScaledState<1>> {
    if !crate::missing::same_len(&bars) { return None; }
    dm_walk::<LINE>(bars, period, bounded, row)
}

#[cfg(test)]
fn dm_walk<const LINE: usize>(
    bars: [&[f64]; 2], period: usize, bounded: bool, mut row: impl FnMut(usize, ScaledState<1>),
) -> Option<ScaledState<1>> {
    let n = bars[0].len();
    let seed = wilder_seed_bar(period).filter(|&s| s < n)?;
    let mut sum = ScaledState::plain([0.0]);
    for i in 1..=seed {
        wilder_advance(
            &mut sum, [dm_term::<LINE>(bars, i, bounded)],
            |units| [dm_at::<false>(bars, i, units)[LINE]], |s, term| s + term,
        );
    }
    row(seed, sum);
    with_wilder_step!(period, |step| {
        for i in seed + 1..n {
            dm_step::<LINE>(&mut sum, bars, i, period, bounded, step);
            row(i, sum);
        }
    });
    Some(sum)
}

#[inline(always)]
#[cfg(test)]
fn dm_step<const LINE: usize>(
    sum: &mut ScaledState<1>, bars: [&[f64]; 2], i: usize, period: usize, bounded: bool, step: impl Fn(f64, f64) -> f64,
) {
    if period == 1 {
        // The identity step reads only the current term, down to subnormal precision.
        *sum = ScaledState::plain([0.0]);
    }
    wilder_advance(
        sum, [dm_term::<LINE>(bars, i, bounded)],
        |units| [dm_at::<false>(bars, i, units)[LINE]], step,
    );
}

#[inline(always)]
#[cfg(test)]
fn dm_term<const LINE: usize>(bars: [&[f64]; 2], i: usize, bounded: bool) -> f64 {
    if bounded { dm_at::<true>(bars, i, 1.0)[LINE] } else { dm_at::<false>(bars, i, 1.0)[LINE] }
}

#[inline]
pub(crate) fn wilder_advance<const N: usize>(
    carry: &mut ScaledState<N>, terms: [f64; N], rebuild: impl Fn(f64) -> [f64; N],
    step: impl Fn(f64, f64) -> f64,
) {
    carry.adopt_scale(carry.decay_step_scale(&terms), &terms);
    let scale = carry.scale();
    if scale.is_upper_range() {
        carry.advance(|words, units| {
            let terms = if units == 1.0 { terms } else { rebuild(units) };
            std::array::from_fn(|i| step(words[i], terms[i]))
        });
    } else {
        let words = carry.words();
        *carry = ScaledState::scaled(
            std::array::from_fn(|i| step(words[i], scale.input(terms[i]))),
            scale,
        );
    }
}

#[cfg(test)]
fn dm<const LINE: usize>(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; high.len()];
    dm_fold::<LINE>([high, low], period, bounded, |i, sum| out[i] = sum.value());
    out
}

/// Wilder-smoothed +DM (TA-Lib PLUS_DM). Lookback `period-1`, and 1 at period 1.
#[cfg(test)]
pub fn plus_dm(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    plus_dm_with(high, low, period, false)
}

/// plus_dm using a known price bound.
#[cfg(test)]
pub fn plus_dm_with(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    dm::<0>(high, low, period, bounded)
}

/// Wilder-smoothed -DM (TA-Lib MINUS_DM). Lookback `period-1`, and 1 at period 1.
#[cfg(test)]
pub fn minus_dm(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    minus_dm_with(high, low, period, false)
}

/// minus_dm using a known price bound.
#[cfg(test)]
pub fn minus_dm_with(high: &[f64], low: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    dm::<1>(high, low, period, bounded)
}

/// TA-Lib tests the TR in price units, with the bound scaled by the bar's
/// level while that level is below one. Keep the comparison in the sum's units
/// until either operand would round outside the normal range.
#[inline(always)]
fn negligible_scaled_tr(tr: f64, level: f64, scale: ScalePower) -> bool {
    if tr == 0.0 {
        return true;
    }
    let level = level.abs().min(1.0);
    let limit = scale.input(level) * TA_ZERO;
    if limit.is_normal() {
        tr.abs() < limit
    } else {
        scale.to_wide(tr.abs()) < Wide::product(level, TA_ZERO)
    }
}

#[cfg(test)]
fn negligible_tr(tr: f64, level: f64) -> bool {
    negligible_scaled_tr(tr, level, ScalePower::PLAIN)
}

/// TA-Lib's absolute zero bound, `TA_IS_ZERO`'s `0.00000000000001`.
const TA_ZERO: f64 = 1e-14;

#[inline(always)]
pub(crate) fn di_read<const LINE: usize>(sums: ScaledState<3>, period: usize, level: f64) -> f64 {
    let words = sums.words();
    let (dm, tr) = (words[LINE], words[2]);
    if (period == 1 && dm == 0.0) || negligible_scaled_tr(tr, level, sums.scale()) {
        0.0
    } else {
        volas_numeric::algebra::ratio_product(dm, tr, 100.0)
    }
}

/// Preserve the two ratios and TA-Lib's evaluation order on ordinary rows.
#[inline(always)]
pub(crate) fn dx_read(sums: ScaledState<3>, level: f64) -> Option<f64> {
    let [plus, minus, tr] = sums.words();
    if negligible_scaled_tr(tr, level, sums.scale()) {
        return None;
    }
    let minus_di = 100.0 * (minus / tr);
    let plus_di = 100.0 * (plus / tr);
    let sum = minus_di + plus_di;
    if !sum.is_finite() && plus.is_finite() && minus.is_finite() && tr.is_finite() {
        return Some(dx_without_di(plus, minus));
    }
    if sum.abs() < TA_ZERO { None } else { Some(100.0 * ((minus_di - plus_di).abs() / sum)) }
}

/// An overflowing DI sum already passes the dimensionless zero test. The
/// common TR cancels, and the wide DM sum cannot overflow.
#[cold]
fn dx_without_di(plus: f64, minus: f64) -> f64 {
    let (p, m) = (Wide::of(plus), Wide::of(minus));
    ((p - m).abs() / (p + m) * 100.0).value()
}

/// A guarded bar keeps the previous DX (zero on the first row).
#[inline]
#[cfg(test)]
fn dx_out(prev: f64, sums: ScaledState<3>, level: f64) -> f64 {
    dx_read(sums, level).unwrap_or(prev)
}

/// ADX's average after a bar with DX `dx`: one step of Wilder's average `avg`
/// (`((adx·(p − 1)) + dx) / p`), and unchanged on a guarded bar (TA-Lib `TA_ADX` updates
/// it only when both guards pass).
#[inline]
pub(crate) fn adx_next(adx: f64, avg: smoothing::Wilder, dx: Option<f64>) -> f64 {
    // DX is in [0, 100]: its average cannot leave the range (no rescue)
    match dx {
        Some(d) => avg.plain(adx, d),
        None => adx,
    }
}

/// Traverse the three Wilder sums together. Rows start at `period`, after
/// the ordered sum of the first `period - 1` terms.
#[cfg(test)]
fn dm_tr_fold(
    high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool,
    row: impl FnMut(usize, ScaledState<3>),
) -> Option<ScaledState<3>> {
    if !crate::missing::same_len(&[high, low, close]) { return None; }
    dm_tr_walk([high, low, close], period, bounded, row)
}

#[cfg(test)]
fn dm_tr_walk(
    [high, low, close]: [&[f64]; 3], period: usize, bounded: bool,
    mut row: impl FnMut(usize, ScaledState<3>),
) -> Option<ScaledState<3>> {
    let n = high.len();
    if period == 0 || period >= n {
        return None;
    }
    let bars = [high, &low[..n], &close[..n - 1]];
    let mut sums = ScaledState::plain([0.0; 3]);
    for i in 1..period {
        wilder_advance(&mut sums, dm_tr_term(bars, i, bounded), |units| dm_tr_at::<false>(bars, i, units), |s, x| s + x);
    }
    with_wilder_step!(period, |step| {
        for i in period..n {
            dm_tr_step(&mut sums, bars, i, period, bounded, step);
            row(i, sums);
        }
    });
    Some(sums)
}

#[inline(always)]
#[cfg(test)]
fn dm_tr_step(
    sums: &mut ScaledState<3>, bars: [&[f64]; 3], i: usize, period: usize, bounded: bool,
    step: impl Fn(f64, f64) -> f64,
) {
    if period == 1 {
        *sums = ScaledState::plain([0.0; 3]);
    }
    wilder_advance(sums, dm_tr_term(bars, i, bounded), |units| dm_tr_at::<false>(bars, i, units), step);
}

#[inline(always)]
#[cfg(test)]
fn dm_tr_term(bars: [&[f64]; 3], i: usize, bounded: bool) -> [f64; 3] {
    if bounded { dm_tr_at::<true>(bars, i, 1.0) } else { dm_tr_at::<false>(bars, i, 1.0) }
}

/// +DI (TA-Lib PLUS_DI). Lookback `period`.
#[cfg(test)]
pub fn plus_di(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    plus_di_with(high, low, close, period, false)
}

/// plus_di using a known price bound.
#[cfg(test)]
pub fn plus_di_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    dm_tr_fold(high, low, close, period, bounded, |i, sums| out[i] = di_read::<0>(sums, period, high[i]));
    out
}

/// -DI (TA-Lib MINUS_DI). Lookback `period`.
#[cfg(test)]
pub fn minus_di(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    minus_di_with(high, low, close, period, false)
}

/// minus_di using a known price bound.
#[cfg(test)]
pub fn minus_di_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    dm_tr_fold(high, low, close, period, bounded, |i, sums| out[i] = di_read::<1>(sums, period, high[i]));
    out
}

/// Directional Movement Index `DX = 100·|+DI − −DI| / (+DI + −DI)` (TA-Lib DX); a bar
/// TA-Lib's guards stop repeats the previous DX ([`dx_out`]). Lookback `period`.
#[cfg(test)]
pub fn dx(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    dx_with(high, low, close, period, false)
}

/// dx using a known price bound.
#[cfg(test)]
pub fn dx_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; high.len()];
    let mut prev = 0.0;
    dm_tr_fold(high, low, close, period, bounded, |i, sums| {
        prev = dx_out(prev, sums, high[i]);
        out[i] = prev;
    });
    out
}

/// The ADX of every bar from its seed (`2·period − 1`), handed to `row(i, [sp, sm, st],
/// adx)` with the sums it came from: the seed is the mean of the DX of bars
/// `[period, 2·period)` (a guarded bar adds nothing, as in TA-Lib), then [`adx_next`].
/// The one owner of ADX's seed and recurrence for the full computation and the states
/// the resumes start from. Folded in the sums' traversal ([`dm_tr_fold`]).
#[cfg(test)]
fn adx_fold(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    bounded: bool,
    mut row: impl FnMut(usize, ScaledState<3>, f64),
) {
    // Saturating: a first row past `usize` is one no series reaches.
    let (pf, first) = (period as f64, period.saturating_mul(2).saturating_sub(1));
    let average = smoothing::Wilder::new(period);
    let (mut sum, mut avg) = (0.0, 0.0);
    dm_tr_walk([high, low, close], period, bounded, |i, sums| {
        let dx = dx_read(sums, high[i]);
        if i > first {
            avg = adx_next(avg, average, dx);
        } else {
            sum += dx.unwrap_or(0.0);
            if i < first {
                return;
            }
            avg = sum / pf;
        }
        row(i, sums, avg);
    });
}

/// Average Directional Movement Index (TA-Lib ADX, [`adx_fold`]). Lookback
/// `2·period-1`.
#[cfg(test)]
pub fn adx(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    adx_with(high, low, close, period, false)
}

/// adx using a known price bound.
#[cfg(test)]
pub fn adx_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let warm = if period == 0 { high.len() } else { period.saturating_mul(2).saturating_sub(1) };
    let mut out = crate::buf::OutBuf::warmup(high.len(), warm);
    // SAFETY: `adx_fold` emits rows it read from `high` (`bars[0][i]`), so `i < high.len()`.
    adx_fold(high, low, close, period, bounded, |i, _, adx| unsafe { out.set(i, adx) });
    out.finish()
}

/// Average Directional Movement Index Rating: `(ADX[i] + ADX[i−(period−1)]) / 2`
/// (TA-Lib ADXR). Lookback `3·period-2`.
#[cfg(test)]
pub fn adxr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    adxr_with(high, low, close, period, false)
}

/// adxr using a known price bound.
#[cfg(test)]
pub fn adxr_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool) -> Vec<f64> {
    let a = adx_with(high, low, close, period, bounded);
    let n = a.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 {
        return out;
    }
    let off = period - 1;
    // saturating: a first row past `usize` is one no series reaches
    for i in period.saturating_mul(3).saturating_sub(2)..n {
        out[i] = (a[i] + a[i - off]) / 2.0;
    }
    out
}

/// The requested projection of Wilder's directional activity.
#[derive(Clone, Copy)]
pub enum DirectionalLine {
    PlusMovement,
    MinusMovement,
    PlusIndicator,
    MinusIndicator,
    Dx,
    Adx,
    Adxr,
}

impl DirectionalLine {
    pub(crate) fn movement(self) -> bool {
        matches!(self, Self::PlusMovement | Self::MinusMovement)
    }

    pub(crate) fn tag(self) -> usize {
        match self {
            Self::PlusMovement => 0,
            Self::MinusMovement => 1,
            Self::PlusIndicator => 2,
            Self::MinusIndicator => 3,
            Self::Dx => 4,
            Self::Adx => 5,
            Self::Adxr => 6,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tas_zero_is_its_own_at_ordinary_levels_and_scales_below_one() {
        // at a level of 1 or more: TA-Lib's `|x| < 1e-14`
        for level in [1.0, -3.0, 1e300, f64::NAN] {
            assert!(negligible_tr(9e-15, level) && negligible_tr(-9e-15, level) && negligible_tr(0.0, level));
            assert!(!negligible_tr(1e-14, level) && !negligible_tr(f64::NAN, level));
        }
        // below: relative to the level, a zero always negligible
        assert!(!negligible_tr(9e-15, 0.5) && negligible_tr(4e-15, 0.5));
        assert!(negligible_tr(0.0, 0.0) && !negligible_tr(1e-320, 0.0) && !negligible_tr(1e-310, 1e-300));
        assert!(negligible_tr(1e-315, 1e-300));
    }
}
