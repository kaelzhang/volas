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

use volas_core::budget::MemoryReservation;
use volas_core::Result;
use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;
use crate::raw::indicators::tr_value;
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

#[inline(always)]
fn dx_read_plain(plus: f64, minus: f64, tr: f64, level: f64) -> Option<f64> {
    if negligible_scaled_tr(tr, level, ScalePower::PLAIN) {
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

/// Dense directional pass for `+DM`, `-DM`, `+DI`, `-DI`, `DX`, `ADX`, and `ADXR`.
/// Preserves Wilder sum (`s - s / pf + term`), ADX (`(adx * (p - 1) + dx) / p`),
/// `negligible_scaled_tr`, and `100.0 * (minus / tr)` evaluation order bit-for-bit.
pub(crate) fn directional_pass(
    line: DirectionalLine,
    period: usize,
    inputs: [&[f64]; 3],
    within_band: bool,
    bounded: bool,
    res: &mut MemoryReservation,
) -> Result<Vec<f64>> {
    let [high, low, close] = inputs;
    let len = high.len();
    let movement = line.movement();
    if low.len() != len || (!movement && close.len() != len) {
        return Ok(Vec::new());
    }
    let mut out = crate::buf::alloc_filled(res, len, f64::NAN, "indicator column bytes")?;
    if period == 0 {
        return Ok(out);
    }
    let lookback = match line {
        DirectionalLine::PlusMovement | DirectionalLine::MinusMovement => (period - 1).max(1),
        DirectionalLine::PlusIndicator | DirectionalLine::MinusIndicator | DirectionalLine::Dx => period,
        DirectionalLine::Adx => period.saturating_mul(2).saturating_sub(1),
        DirectionalLine::Adxr => period.saturating_mul(3).saturating_sub(2),
    };
    if len <= lookback {
        return Ok(out);
    }
    let in_band = within_band && bounded;
    if period == 1 {
        directional_period_one(line, high, low, close, in_band, bounded, &mut out);
        return Ok(out);
    }
    if movement {
        directional_movement_pass(
            matches!(line, DirectionalLine::PlusMovement),
            period,
            high,
            low,
            in_band,
            &mut out,
        );
    } else {
        directional_full_pass(line, period, high, low, close, in_band, &mut out);
    }
    Ok(out)
}

#[inline]
fn step_movement_fallback(
    sums: &mut ScaledState<3>,
    poisoned: &mut bool,
    plus_movement: bool,
    period: usize,
    reads: [f64; 4],
    seeding: bool,
    pf: f64,
) {
    *poisoned = (period > 1 && *poisoned) || crate::missing::any_of(&reads);
    let is_poisoned = *poisoned;
    let terms = |units: f64| {
        let [h, ph, l, pl] = reads.map(|value| value * units);
        let [mut plus, mut minus] = dm_values::<false>([h, ph, l, pl]);
        if plus_movement {
            minus = 0.0;
        } else {
            plus = 0.0;
        }
        if is_poisoned { [f64::NAN; 3] } else { [plus, minus, 0.0] }
    };
    if period == 1 {
        *sums = ScaledState::plain([0.0; 3]);
    }
    wilder_advance(sums, terms(1.0), terms, |sum, term| {
        if seeding {
            sum + term
        } else {
            smoothing::wilder_sum(sum, pf, term)
        }
    });
}

#[inline]
fn step_full_fallback(
    sums: &mut ScaledState<3>,
    poisoned: &mut bool,
    period: usize,
    reads: [f64; 5],
    seeding: bool,
    pf: f64,
) {
    *poisoned = (period > 1 && *poisoned) || crate::missing::any_of(&reads);
    let is_poisoned = *poisoned;
    let terms = |units: f64| {
        let [h, ph, l, pl, pc] = reads.map(|value| value * units);
        let [plus, minus] = dm_values::<false>([h, ph, l, pl]);
        let tr = tr_value([h, l, pc]);
        if is_poisoned { [f64::NAN; 3] } else { [plus, minus, tr] }
    };
    if period == 1 {
        *sums = ScaledState::plain([0.0; 3]);
    }
    wilder_advance(sums, terms(1.0), terms, |sum, term| {
        if seeding {
            sum + term
        } else {
            smoothing::wilder_sum(sum, pf, term)
        }
    });
}

fn directional_period_one(
    line: DirectionalLine,
    high: &[f64],
    low: &[f64],
    close: &[f64],
    in_band: bool,
    bounded: bool,
    out: &mut [f64],
) {
    use DirectionalLine::*;
    let len = high.len();
    match line {
        PlusMovement | MinusMovement => {
            let plus_movement = matches!(line, PlusMovement);
            if bounded {
                for row in 1..len {
                    let [dp, dm] = dm_values::<true>([high[row], high[row - 1], low[row], low[row - 1]]);
                    out[row] = if plus_movement { dp } else { dm };
                }
            } else {
                let mut sums = ScaledState::plain([0.0; 3]);
                let mut poisoned = false;
                let channel = usize::from(!plus_movement);
                for row in 1..len {
                    step_movement_fallback(
                        &mut sums,
                        &mut poisoned,
                        plus_movement,
                        1,
                        [high[row], high[row - 1], low[row], low[row - 1]],
                        row == 1,
                        1.0,
                    );
                    out[row] = sums.values()[channel];
                }
            }
        }
        PlusIndicator | MinusIndicator | Dx | Adx | Adxr => {
            let mut sums = ScaledState::plain([0.0; 3]);
            let mut poisoned = false;
            let mut dx = 0.0;
            let mut adx = 0.0;
            for row in 1..len {
                let h = high[row];
                let l = low[row];
                if in_band {
                    let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
                    let tr = tr_value([h, l, close[row - 1]]);
                    sums = ScaledState::plain([dp, dm, tr]);
                } else {
                    step_full_fallback(
                        &mut sums,
                        &mut poisoned,
                        1,
                        [h, high[row - 1], l, low[row - 1], close[row - 1]],
                        false,
                        1.0,
                    );
                }
                out[row] = match line {
                    PlusIndicator => di_read::<0>(sums, 1, h),
                    MinusIndicator => di_read::<1>(sums, 1, h),
                    Dx => {
                        dx = dx_read(sums, h).unwrap_or(dx);
                        dx
                    }
                    Adx => {
                        let d = dx_read(sums, h);
                        adx = if row == 1 { d.unwrap_or(0.0) } else { d.unwrap_or(adx) };
                        adx
                    }
                    Adxr => {
                        let d = dx_read(sums, h);
                        adx = if row == 1 { d.unwrap_or(0.0) } else { d.unwrap_or(adx) };
                        (adx + adx) / 2.0
                    }
                    PlusMovement | MinusMovement => unreachable!(),
                };
            }
        }
    }
}

fn directional_movement_pass(
    plus_movement: bool,
    period: usize,
    high: &[f64],
    low: &[f64],
    in_band: bool,
    out: &mut [f64],
) {
    let len = high.len();
    let pf = period as f64;
    let channel = usize::from(!plus_movement);
    let mut sums = ScaledState::plain([0.0; 3]);
    let mut poisoned = false;
    if in_band {
        let mut s = 0.0;
        for row in 1..period {
            let [dp, dm] = dm_values::<true>([high[row], high[row - 1], low[row], low[row - 1]]);
            s += if plus_movement { dp } else { dm };
        }
        sums = if plus_movement {
            ScaledState::plain([s, 0.0, 0.0])
        } else {
            ScaledState::plain([0.0, s, 0.0])
        };
    } else {
        for row in 1..period {
            step_movement_fallback(
                &mut sums,
                &mut poisoned,
                plus_movement,
                period,
                [high[row], high[row - 1], low[row], low[row - 1]],
                true,
                pf,
            );
        }
    }
    out[period - 1] = sums.values()[channel];
    let mut start = period;
    while start < len {
        let end = len.min(start.saturating_add(ScalePower::SPAN));
        let s0 = sums.words()[channel];
        if in_band && sums.scale().is_plain() && (s0 == 0.0 || ScalePower::within_span(s0)) {
            let mut s = s0;
            for row in start..end {
                let [dp, dm] = dm_values::<true>([high[row], high[row - 1], low[row], low[row - 1]]);
                let term = if plus_movement { dp } else { dm };
                s = s - s / pf + term;
                out[row] = s;
            }
            sums = if plus_movement {
                ScaledState::plain([s, 0.0, 0.0])
            } else {
                ScaledState::plain([0.0, s, 0.0])
            };
        } else {
            for row in start..end {
                step_movement_fallback(
                    &mut sums,
                    &mut poisoned,
                    plus_movement,
                    period,
                    [high[row], high[row - 1], low[row], low[row - 1]],
                    false,
                    pf,
                );
                out[row] = sums.values()[channel];
            }
        }
        start = end;
    }
}

#[inline(always)]
fn plain_sums_ready(sums: ScaledState<3>) -> bool {
    let [p, m, t] = sums.words();
    sums.scale().is_plain()
        && (p == 0.0 || ScalePower::within_span(p))
        && (m == 0.0 || ScalePower::within_span(m))
        && (t == 0.0 || ScalePower::within_span(t))
}

fn directional_full_pass(
    line: DirectionalLine,
    period: usize,
    high: &[f64],
    low: &[f64],
    close: &[f64],
    in_band: bool,
    out: &mut [f64],
) {
    use DirectionalLine::*;
    let len = high.len();
    let pf = period as f64;
    let mut sums = ScaledState::plain([0.0; 3]);
    let mut poisoned = false;
    if in_band {
        let (mut plus, mut minus, mut tr) = (0.0, 0.0, 0.0);
        for row in 1..period {
            let h = high[row];
            let l = low[row];
            let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
            plus += dp;
            minus += dm;
            tr += tr_value([h, l, close[row - 1]]);
        }
        sums = ScaledState::plain([plus, minus, tr]);
    } else {
        for row in 1..period {
            step_full_fallback(
                &mut sums,
                &mut poisoned,
                period,
                [high[row], high[row - 1], low[row], low[row - 1], close[row - 1]],
                true,
                pf,
            );
        }
    }
    match line {
        PlusIndicator => directional_di_loop::<0>(period, high, low, close, in_band, sums, poisoned, out),
        MinusIndicator => directional_di_loop::<1>(period, high, low, close, in_band, sums, poisoned, out),
        Dx => {
            let mut dx = 0.0;
            let mut start = period;
            while start < len {
                let end = len.min(start.saturating_add(ScalePower::SPAN));
                if in_band && plain_sums_ready(sums) {
                    let [mut plus, mut minus, mut tr] = sums.words();
                    for row in start..end {
                        let h = high[row];
                        let l = low[row];
                        let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
                        let tr_term = tr_value([h, l, close[row - 1]]);
                        plus = plus - plus / pf + dp;
                        minus = minus - minus / pf + dm;
                        tr = tr - tr / pf + tr_term;
                        dx = dx_read_plain(plus, minus, tr, h).unwrap_or(dx);
                        out[row] = dx;
                    }
                    sums = ScaledState::plain([plus, minus, tr]);
                } else {
                    for row in start..end {
                        step_full_fallback(
                            &mut sums,
                            &mut poisoned,
                            period,
                            [high[row], high[row - 1], low[row], low[row - 1], close[row - 1]],
                            false,
                            pf,
                        );
                        dx = dx_read(sums, high[row]).unwrap_or(dx);
                        out[row] = dx;
                    }
                }
                start = end;
            }
        }
        Adx | Adxr => {
            let adx_seed_end = period * 2;
            let mut adx = 0.0;
            let mut start = period;
            while start < adx_seed_end {
                let end = adx_seed_end.min(start.saturating_add(ScalePower::SPAN));
                if in_band && plain_sums_ready(sums) {
                    let [mut plus, mut minus, mut tr] = sums.words();
                    for row in start..end {
                        let h = high[row];
                        let l = low[row];
                        let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
                        let tr_term = tr_value([h, l, close[row - 1]]);
                        plus = plus - plus / pf + dp;
                        minus = minus - minus / pf + dm;
                        tr = tr - tr / pf + tr_term;
                        adx += dx_read_plain(plus, minus, tr, h).unwrap_or(0.0);
                    }
                    sums = ScaledState::plain([plus, minus, tr]);
                } else {
                    for row in start..end {
                        step_full_fallback(
                            &mut sums,
                            &mut poisoned,
                            period,
                            [high[row], high[row - 1], low[row], low[row - 1], close[row - 1]],
                            false,
                            pf,
                        );
                        adx += dx_read(sums, high[row]).unwrap_or(0.0);
                    }
                }
                start = end;
            }
            adx /= pf;
            out[adx_seed_end - 1] = adx;
            let avg = smoothing::Wilder::new(period);
            let mut start = adx_seed_end;
            while start < len {
                let end = len.min(start.saturating_add(ScalePower::SPAN));
                if in_band
                    && plain_sums_ready(sums)
                    && (adx == 0.0 || ScalePower::within_span(adx))
                {
                    let [mut plus, mut minus, mut tr] = sums.words();
                    for row in start..end {
                        let h = high[row];
                        let l = low[row];
                        let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
                        let tr_term = tr_value([h, l, close[row - 1]]);
                        plus = plus - plus / pf + dp;
                        minus = minus - minus / pf + dm;
                        tr = tr - tr / pf + tr_term;
                        if let Some(d) = dx_read_plain(plus, minus, tr, h) {
                            adx = avg.plain(adx, d);
                        }
                        out[row] = adx;
                    }
                    sums = ScaledState::plain([plus, minus, tr]);
                } else {
                    for row in start..end {
                        step_full_fallback(
                            &mut sums,
                            &mut poisoned,
                            period,
                            [high[row], high[row - 1], low[row], low[row - 1], close[row - 1]],
                            false,
                            pf,
                        );
                        adx = adx_next(adx, avg, dx_read(sums, high[row]));
                        out[row] = adx;
                    }
                }
                start = end;
            }
            if matches!(line, Adxr) {
                let adx_start = adx_seed_end - 1;
                let adxr_start = adx_start + period - 1;
                let lag = period - 1;
                for row in (adxr_start..len).rev() {
                    out[row] = (out[row] + out[row - lag]) / 2.0;
                }
                out[adx_start..adxr_start].fill(f64::NAN);
            }
        }
        PlusMovement | MinusMovement => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn directional_di_loop<const LINE: usize>(
    period: usize,
    high: &[f64],
    low: &[f64],
    close: &[f64],
    in_band: bool,
    mut sums: ScaledState<3>,
    mut poisoned: bool,
    out: &mut [f64],
) {
    let len = high.len();
    let pf = period as f64;
    let mut start = period;
    while start < len {
        let end = len.min(start.saturating_add(ScalePower::SPAN));
        if in_band && plain_sums_ready(sums) {
            let [mut plus, mut minus, mut tr] = sums.words();
            for row in start..end {
                let h = high[row];
                let l = low[row];
                let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
                let tr_term = tr_value([h, l, close[row - 1]]);
                plus = plus - plus / pf + dp;
                minus = minus - minus / pf + dm;
                tr = tr - tr / pf + tr_term;
                let dm_sum = if LINE == 0 { plus } else { minus };
                out[row] = if negligible_scaled_tr(tr, h, ScalePower::PLAIN) {
                    0.0
                } else {
                    volas_numeric::algebra::ratio_product(dm_sum, tr, 100.0)
                };
            }
            sums = ScaledState::plain([plus, minus, tr]);
        } else {
            for row in start..end {
                step_full_fallback(
                    &mut sums,
                    &mut poisoned,
                    period,
                    [high[row], high[row - 1], low[row], low[row - 1], close[row - 1]],
                    false,
                    pf,
                );
                out[row] = di_read::<LINE>(sums, period, high[row]);
            }
        }
        start = end;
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
