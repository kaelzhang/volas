//! ASI, Wilder's Accumulative Swing Index: the swing increment and its running total.

use crate::range::Wide;

/// One Wilder Swing Index increment: `SI = 50·(N/R)·(K/T)`, or zero where R is zero.
/// An overflowing divisor can hide the problem by producing a finite zero.
#[inline(always)]
fn asi_si(bars: [f64; 6], t: f64) -> f64 {
    let (n, r, k) = asi_parts(bars);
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
    let (n, r, k) = asi_parts(bars);
    if !bars.iter().all(|x| x.is_finite()) || !t.is_finite() || t == 0.0 {
        return Wide::of(if r == 0.0 { 0.0 } else { 50.0 * (n / r) * (k / t) });
    }
    let (n, r, k) = if n.is_finite() && r.is_finite() && k.is_finite() {
        (Wide::of(n), Wide::of(r), Wide::of(k))
    } else {
        let (sn, sr, sk) = asi_parts(crate::range::fitted::<4, _>(bars));
        let part = |plain: f64, fitted| if plain.is_finite() { Wide::of(plain) } else { Wide::new(fitted, 2) };
        (part(n, sn), part(r, sr), part(k, sk))
    };
    n.div(r).mul(Wide::of(50.0)).mul(k.div(Wide::of(t)))
}

/// The numerator, divisor and limit move in the original operation order.
#[inline(always)]
fn asi_parts([o, h, l, c, op, cp]: [f64; 6]) -> (f64, f64, f64) {
    let n = (c - cp) + 0.5 * (c - o) + 0.25 * (cp - op);
    let (tr1, tr2, tr3) = ((h - cp).abs(), (l - cp).abs(), (h - l).abs());
    let move_term = 0.25 * (cp - op).abs();
    let r = if tr1 >= tr2 && tr1 >= tr3 {
        tr1 - 0.5 * tr2 + move_term
    } else if tr2 >= tr1 && tr2 >= tr3 {
        tr2 - 0.5 * tr1 + move_term
    } else {
        tr3 + move_term
    };
    (n, r, tr1.max(tr2))
}

/// ASI Accumulative Swing Index (Wilder, 振动升降指标), cumulative: `ASI = Σ SI`, with the
/// Swing Index per [`asi_si`]. `t` is Wilder's limit-move parameter. Source: J. Welles Wilder,
/// *New Concepts in Technical Trading Systems*.
pub fn asi(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64) -> Vec<f64> {
    asi_totals(open, high, low, close, t).0
}

/// ASI's batch pass, with an overflow witness in its running total.
fn asi_totals(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64) -> (Vec<f64>, [f64; 2]) {
    let n = close.len();
    let (open, high, low) = (&open[..n], &high[..n], &low[..n]);
    let bars = |i: usize| [open[i], high[i], low[i], close[i], open[i - 1], close[i - 1]];
    let mut sum = 0.0;
    let mut out = Vec::with_capacity(n);
    if n > 0 {
        out.push(sum);
        out.extend((1..n).map(|i| {
            sum += asi_si(bars(i), t);
            sum
        }));
    }
    if sum.is_finite() { (out, [sum, 0.0]) } else { asi_totals_wide(out, bars, t) }
}

#[cold]
#[inline(never)]
fn asi_totals_wide(mut out: Vec<f64>, bars: impl Fn(usize) -> [f64; 6], t: f64) -> (Vec<f64>, [f64; 2]) {
    let mut state = [0.0; 2];
    for (i, value) in out.iter_mut().enumerate().skip(1) {
        *value = asi_add(&mut state, bars(i), t);
    }
    (out, state)
}

#[inline(always)]
fn asi_add(state: &mut [f64; 2], bars: [f64; 6], t: f64) -> f64 {
    let increment = asi_si(bars, t);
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
    let n = close.len();
    if n == 0 {
        return None;
    }
    let [total, exponent] = asi_totals(open, high, low, close, t).1;
    Some(vec![total, exponent, close[n - 1], open[n - 1]])
}

/// Resume [`asi`] from `[asi_{from-1}, exponent, close_{from-1}, open_{from-1}]` over `[from, n)`.
/// Appends rows `[from, n)` to `out` and returns the carried state.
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
) -> Vec<f64> {
    let mut total = [state[0], state[1]];
    let (mut pc, mut po) = (state[2], state[3]);
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        out.push(asi_add(&mut total, [open[i], high[i], low[i], close[i], po, pc], t));
        pc = close[i];
        po = open[i];
    }
    vec![total[0], total[1], pc, po]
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
    if state.len() != 4 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let (o, c) = (open[row], close[row]);
    let mut total = [state[0], state[1]];
    let value = asi_add(&mut total, [o, high[row], low[row], c, state[3], state[2]], t);
    next.copy_from_slice(&[total[0], total[1], c, o]);
    Some(value)
}
