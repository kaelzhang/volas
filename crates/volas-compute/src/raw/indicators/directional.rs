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
        let negligible = |tr, level| negligible_scaled_tr(tr, level, ScalePower::PLAIN);
        // at a level of 1 or more: TA-Lib's `|x| < 1e-14`
        for level in [1.0, -3.0, 1e300, f64::NAN] {
            assert!(negligible(9e-15, level) && negligible(-9e-15, level) && negligible(0.0, level));
            assert!(!negligible(1e-14, level) && !negligible(f64::NAN, level));
        }
        // below: relative to the level, a zero always negligible
        assert!(!negligible(9e-15, 0.5) && negligible(4e-15, 0.5));
        assert!(negligible(0.0, 0.0) && !negligible(1e-320, 0.0) && !negligible(1e-310, 1e-300));
        assert!(negligible(1e-315, 1e-300));
    }
}
