//! ASI, Wilder's Accumulative Swing Index: the swing increment and its running total.

use crate::pass::StateSink;
use volas_core::float::Wide;

/// One Wilder Swing Index increment: `SI = 50·(N/R)·(K/T)`, or zero where R is zero.
/// An overflowing divisor can hide the problem by producing a finite zero.
#[inline(always)]
fn asi_si<const WITHIN_BAND: bool>(bars: [f64; 6], t: f64) -> f64 {
    let (n, r, k) = asi_parts::<WITHIN_BAND>(bars);
    if WITHIN_BAND {
        return std::hint::select_unpredictable(r == 0.0, 0.0, 50.0 * (n / r) * (k / t));
    }
    if r == 0.0 { return 0.0; }
    let (nr, kt) = (n / r, k / t);
    if !r.is_finite() || (nr.abs() < f64::MIN_POSITIVE && n != 0.0)
        || (kt.abs() < f64::MIN_POSITIVE && k != 0.0)
    {
        f64::NAN
    } else {
        50.0 * nr * kt
    }
}

#[cold]
#[inline(never)]
fn asi_si_wide(bars: [f64; 6], t: f64) -> Wide {
    let (n, r, k) = asi_parts::<false>(bars);
    if !bars.iter().all(|x| x.is_finite()) || !t.is_finite() || t == 0.0 {
        return Wide::of(if r == 0.0 { 0.0 } else { 50.0 * (n / r) * (k / t) });
    }
    let (n, r, k) = if n.is_finite() && r.is_finite() && k.is_finite() {
        (Wide::of(n), Wide::of(r), Wide::of(k))
    } else {
        let (sn, sr, sk) = asi_parts::<false>(crate::range::fitted::<4, _>(bars));
        let part = |plain: f64, fitted| if plain.is_finite() { Wide::of(plain) } else { Wide::new(fitted, 2) };
        (part(n, sn), part(r, sr), part(k, sk))
    };
    n.div(r).mul(Wide::of(50.0)).mul(k.div(Wide::of(t)))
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

/// ASI Accumulative Swing Index (Wilder, 振动升降指标), cumulative: `ASI = Σ SI`, with the
/// Swing Index per [`asi_si`]. `t` is Wilder's limit-move parameter. Source: J. Welles Wilder,
/// *New Concepts in Technical Trading Systems*.
pub fn asi(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64) -> Vec<f64> {
    asi_pass(open, high, low, close, t, &mut ())
}

/// Calculate ASI and publish the requested continuation states from the same fold.
pub fn asi_pass(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64, states: &mut impl StateSink) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[open, high, low, close]) { return Vec::new(); }
    asi_totals(open, high, low, close, t, states).0
}

/// ASI's batch pass, with an overflow witness in its running total.
fn asi_totals(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64, states: &mut impl StateSink) -> (Vec<f64>, [f64; 2]) {
    let n = close.len();
    let (open, high, low) = (&open[..n], &high[..n], &low[..n]);
    let low_limit = volas_core::missing::INPUT_MAGNITUDE_FLOOR;
    let high_limit = volas_core::missing::INPUT_MAGNITUDE_LIMIT;
    // The smallest nonzero input lattice unit is 2^-452. Even after the
    // quarter weights and division by a part as large as 2^403, a nonzero
    // quotient stays normal. The running total still witnesses overflow.
    if (low_limit..=high_limit).contains(&t.abs())
        && [open, high, low, close].into_iter().all(|x| crate::range::within(x, -400, 400))
    {
        asi_fold::<true>([open, high, low, close], t, states)
    } else {
        asi_fold::<false>([open, high, low, close], t, states)
    }
}

fn asi_fold<const WITHIN_BAND: bool>([open, high, low, close]: [&[f64]; 4], t: f64, states: &mut impl StateSink) -> (Vec<f64>, [f64; 2]) {
    let n = close.len();
    let bars = |i: usize| [open[i], high[i], low[i], close[i], open[i - 1], close[i - 1]];
    let mut sum = 0.0;
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return (out, [sum, 0.0]);
    }
    out.push(sum);
    states.record(0, n, |s| s.extend_from_slice(&[sum, 0.0, close[0], open[0]]));
    let mut from = 1;
    while from < n {
        let end = states.next_end(from + 1, n);
        out.extend((from..end).map(|i| {
            sum += asi_si::<WITHIN_BAND>(bars(i), t);
            sum
        }));
        states.record(end - 1, n, |s| s.extend_from_slice(&[sum, 0.0, close[end - 1], open[end - 1]]));
        from = end;
    }
    if sum.is_finite() {
        (out, [sum, 0.0])
    } else {
        states.restart();
        asi_totals_wide(out, bars, t, open, close, states)
    }
}

#[cold]
#[inline(never)]
fn asi_totals_wide(mut out: Vec<f64>, bars: impl Fn(usize) -> [f64; 6], t: f64, open: &[f64], close: &[f64], states: &mut impl StateSink) -> (Vec<f64>, [f64; 2]) {
    let n = out.len();
    let mut state = [0.0; 2];
    states.record(0, n, |s| s.extend_from_slice(&[0.0, 0.0, close[0], open[0]]));
    for (i, value) in out.iter_mut().enumerate().skip(1) {
        *value = asi_add(&mut state, bars(i), t);
        states.record(i, n, |s| s.extend_from_slice(&[state[0], state[1], close[i], open[i]]));
    }
    (out, state)
}

#[inline(always)]
fn asi_add(state: &mut [f64; 2], bars: [f64; 6], t: f64) -> f64 {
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
    let sum = Wide::from_words(*state).add(term);
    *state = sum.words();
    sum.value()
}

/// `[asi, exponent, prev_close, prev_open]` after a full [`asi`] — `None` for an empty series.
pub fn asi_final_state(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    t: f64,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[open, high, low, close]) { return None; }
    let n = close.len();
    if n == 0 {
        return None;
    }
    let [total, exponent] = asi_totals(open, high, low, close, t, &mut ()).1;
    Some(vec![total, exponent, close[n - 1], open[n - 1]])
}

/// Resume [`asi`] from `[asi_{from-1}, exponent, close_{from-1}, open_{from-1}]` over `[from, n)`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
/// Returns `None` without changing `out` if the input extents or periods are invalid.
#[allow(clippy::too_many_arguments)] // one parameter per input, state and output sink
pub fn asi_resume(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    t: f64,
    from: usize,
    state: &[f64; 4],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from > close.len() || !crate::raw::indicators::same_len(&[open, high, low, close]) || !asi_state_admits(state) { return None; }
    let mut total = [state[0], state[1]];
    let (mut pc, mut po) = (state[2], state[3]);
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        out.push(asi_add(&mut total, [open[i], high[i], low[i], close[i], po, pc], t));
        pc = close[i];
        po = open[i];
    }
    Some(vec![total[0], total[1], pc, po])
}

/// Continue ASI for one row, writing its running total and previous prices into `next`.
#[allow(clippy::too_many_arguments)]
pub fn asi_resume_one(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    t: f64,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !asi_state_admits(state) || next.len() != state.len() || row >= close.len()
        || !crate::raw::indicators::same_len(&[open, high, low, close]) {
        return None;
    }
    let (o, c) = (open[row], close[row]);
    let mut total = [state[0], state[1]];
    let value = asi_add(&mut total, [o, high[row], low[row], c, state[3], state[2]], t);
    next.copy_from_slice(&[total[0], total[1], c, o]);
    Some(value)
}

#[doc(hidden)]
pub fn asi_state_admits(state: &[f64]) -> bool {
    matches!(*state, [value, power, pc, po] if Wide::admits_words([value, power]) && pc.is_finite() && po.is_finite())
}
