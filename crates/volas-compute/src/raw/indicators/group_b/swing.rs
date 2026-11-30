//! ASI, Wilder's Accumulative Swing Index: the swing index of each bar and its running
//! total ([`Total`]).

use crate::range::Total;

/// One Wilder Swing Index increment. `op` / `cp` are the prior bar's open / close; `t` is the
/// limit-move scaling. `SI = 50·(N/R)·(K/T)` with Wilder's R selected by the largest of
/// `|H−Cp|`, `|L−Cp|`, `|H−L|`; `SI = 0` where `R = 0`.
fn asi_si(o: f64, h: f64, l: f64, c: f64, op: f64, cp: f64, t: f64) -> f64 {
    let si = asi_si_of::<false>([o, h, l, c, op, cp], t);
    // finite prices whose differences overflow: formed scaled into range
    if si.is_finite() { si } else { asi_si_wide([o, h, l, c, op, cp], t) }
}

#[cold]
#[inline(never)]
fn asi_si_wide(bars: [f64; 6], t: f64) -> f64 {
    let value = asi_si_of::<true>(bars, t);
    if value.is_finite() { value } else { crate::range::widened(bars, 1, |bars| asi_si_of::<true>(bars, t)) }
}

/// [`asi_si`] in plain arithmetic.
#[inline(always)]
fn asi_si_of<const RECOVER: bool>([o, h, l, c, op, cp]: [f64; 6], t: f64) -> f64 {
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
    let k = tr1.max(tr2);
    // A bar with no range and no gap from the bar before has `R = 0` (and `N = 0`):
    // no swing — never `0 / 0`, which would stay in the cumulative sum for good.
    if r == 0.0 {
        return 0.0;
    }
    let value = 50.0 * (n / r) * (k / t);
    if RECOVER && !value.is_finite() && t != 0.0 && [n, r, k, t].iter().all(|x| x.is_finite()) {
        crate::range::scaled_ratio_product(n, r, k, t, 50.0)
    } else {
        value
    }
}

/// ASI Accumulative Swing Index (Wilder, 振动升降指标), cumulative: `ASI = Σ SI`, with the
/// Swing Index per [`asi_si`]. `t` is Wilder's limit-move parameter. Source: J. Welles Wilder,
/// *New Concepts in Technical Trading Systems*.
pub fn asi(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64) -> Vec<f64> {
    asi_totals(open, high, low, close, t).0
}

/// ASI's batch pass and its total as of the last row ([`crate::range::totals`]).
fn asi_totals(open: &[f64], high: &[f64], low: &[f64], close: &[f64], t: f64) -> (Vec<f64>, Total) {
    let n = close.len();
    // every input as long as the closes: the loop's reads need no bound checks
    let (open, high, low) = (&open[..n], &high[..n], &low[..n]);
    let bars = |i: usize| [open[i], high[i], low[i], close[i], open[i - 1], close[i - 1]];
    crate::range::totals(n, 0.0, false, |i| asi_si_of::<false>(bars(i), t), |acc, i| {
        let [o, h, l, c, op, cp] = bars(i);
        acc.add(asi_si(o, h, l, c, op, cp, t));
    })
}

/// `[asi, prev_close, prev_open]` after a full [`asi`] — `None` for an empty series.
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
    Some(asi_totals(open, high, low, close, t).1.state_with(&[close[n - 1], open[n - 1]]))
}

/// Resume [`asi`] from `[asi_{from-1}, close_{from-1}, open_{from-1}]` over `[from, n)`.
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
    let mut acc = Total::from_state(state);
    let (mut pc, mut po) = (state[2], state[3]);
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        acc.add(asi_si(open[i], high[i], low[i], close[i], po, pc, t));
        out.push(acc.value());
        pc = close[i];
        po = open[i];
    }
    acc.state_with(&[pc, po])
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
    if state.len() != Total::WORDS + 2 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let (o, c) = (open[row], close[row]);
    let mut total = Total::from_state(state);
    total.add(asi_si(o, high[row], low[row], c, state[3], state[2], t));
    total.write_state(&[c, o], next);
    Some(total.value())
}
