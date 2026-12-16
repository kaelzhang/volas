//! ASI, Wilder's Accumulative Swing Index: the swing increment and its running total.

use volas_numeric::algebra::ratio_needs_recovery;
use volas_numeric::wide::{Wide, WideSum};

/// One Wilder Swing Index increment: `SI = 50·(N/R)·(K/T)`, or zero where R is zero.
/// An overflowing divisor can hide the problem by producing a finite zero.
#[inline(always)]
fn asi_si<const WITHIN_BAND: bool>(bars: [f64; 6], t: f64) -> f64 {
    let (n, r, k) = asi_parts::<WITHIN_BAND>(bars);
    if WITHIN_BAND {
        return std::hint::select_unpredictable(r == 0.0, 0.0, 50.0 * (n / r) * (k / t));
    }
    const TINY: f64 = 4.0 * f64::MIN_POSITIVE;
    if bars.iter().any(|&x| x != 0.0 && x.abs() < TINY)
        || (n != 0.0 && n.abs() < TINY)
        || (r != 0.0 && r.abs() < TINY)
        || (k != 0.0 && k.abs() < TINY)
    {
        return f64::NAN;
    }
    if r == 0.0 {
        return if bars.iter().all(|x| x.is_finite()) && t.is_finite() && t != 0.0 && bars[4] == bars[5] {
            0.0
        } else {
            f64::NAN
        };
    }
    let (nr, kt) = (n / r, k / t);
    if !r.is_finite() || ratio_needs_recovery(nr, n, r) || ratio_needs_recovery(kt, k, t)
    {
        f64::NAN
    } else {
        50.0 * nr * kt
    }
}

#[cold]
#[inline(never)]
fn asi_si_wide(bars @ [o, h, l, c, op, cp]: [f64; 6], t: f64) -> Wide {
    if !t.is_finite() || t == 0.0 || bars.iter().any(|x| x.is_nan()) {
        return Wide::of(f64::NAN);
    }
    if !bars.iter().all(|x| x.is_finite()) {
        let (n, r, gap) = asi_parts::<false>(bars);
        if r == 0.0 {
            return Wide::of(0.0);
        }
        return Wide::of(50.0 * (n / r) * (gap / t));
    }
    let abs_diff = |a: f64, b: f64| Wide::difference(a.max(b), a.min(b));
    let mut n_sum = WideSum::default();
    n_sum.add(Wide::difference(c, cp));
    n_sum.add(Wide::difference(c, o) * 0.5);
    n_sum.add(Wide::difference(cp, op) * 0.25);
    let n = n_sum.mean(1);

    let (tr1, tr2, tr3) = (abs_diff(h, cp), abs_diff(l, cp), abs_diff(h, l));
    let move_term = abs_diff(cp, op) * 0.25;
    let (gap, small) = if tr2 < tr1 { (tr1, tr2) } else { (tr2, tr1) };
    let r = if gap >= tr3 {
        let mut r_sum = WideSum::default();
        r_sum.add(gap);
        r_sum.add(small * -0.5);
        r_sum.add(move_term);
        r_sum.mean(1)
    } else {
        tr3 + move_term
    };
    if r.is_zero() {
        return Wide::of(0.0);
    }
    Wide::of(50.0) * (n / r) * (gap / Wide::of(t))
}

/// The numerator, divisor and limit move in the original operation order.
#[inline(always)]
fn asi_parts<const WITHIN_BAND: bool>([o, h, l, c, op, cp]: [f64; 6]) -> (f64, f64, f64) {
    let n = (c - cp) + 0.5 * (c - o) + 0.25 * (cp - op);
    let (tr1, tr2, tr3) = ((h - cp).abs(), (l - cp).abs(), (h - l).abs());
    let move_term = 0.25 * (cp - op).abs();
    let gap = tr1.max(tr2);
    let use_gap = gap >= tr3 && (WITHIN_BAND || (!tr1.is_nan() && !tr2.is_nan()));
    let r = std::hint::select_unpredictable(use_gap, gap - 0.5 * tr1.min(tr2), tr3) + move_term;
    (n, r, gap)
}

#[inline(always)]
pub(crate) fn asi_add(state: &mut [f64; 2], bars: [f64; 6], t: f64) -> f64 {
    let increment = asi_si::<false>(bars, t);
    let sum = state[0] + increment;
    if state[1] == 0.0 && sum.is_finite() {
        state[0] = sum;
        sum
    } else {
        asi_add_wide(state, bars, t, increment)
    }
}

#[cold]
#[inline(never)]
fn asi_add_wide(state: &mut [f64; 2], bars: [f64; 6], t: f64, increment: f64) -> f64 {
    let term = if increment.is_finite() { Wide::of(increment) } else { asi_si_wide(bars, t) };
    let sum = Wide::from_words(*state).unwrap_or(Wide::NAN) + term;
    *state = sum.try_words().unwrap_or([sum.value(), 0.0]);
    sum.value()
}
