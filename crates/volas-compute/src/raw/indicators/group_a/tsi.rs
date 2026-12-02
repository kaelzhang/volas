//! True Strength Index: the signed and absolute momentum EMA cascades.
use crate::range::{self, Scaled};
use crate::raw::smoothing;

type Averages = Scaled<4>;
const STATE: usize = Averages::WORDS + 1;

fn momentum(close: &[f64], scale: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(close.len());
    if !close.is_empty() {
        out.push(f64::NAN);
        out.extend(close.windows(2).map(|p| p[1] * scale - p[0] * scale));
    }
    out
}

fn has_overflow(close: &[f64], momentum: &[f64]) -> bool {
    momentum.iter().skip(1).zip(close.windows(2)).any(|(m, p)| {
        m.is_infinite() && p[0].is_finite() && p[1].is_finite()
    })
}

fn cascades(momentum: &[f64], long: usize, short: usize) -> [Vec<f64>; 4] {
    let absolute: Vec<_> = momentum.iter().map(|x| x.abs()).collect();
    let inner = super::super::ema(momentum, long);
    let abs_inner = super::super::ema(&absolute, long);
    let outer = super::super::ema(&inner, short);
    let abs_outer = super::super::ema(&abs_inner, short);
    [inner, outer, abs_inner, abs_outer]
}

#[inline(always)]
fn percent(num: f64, den: f64) -> f64 {
    let product = 100.0 * num;
    if product.is_infinite() {
        range::widened([num, den], 0, |[n, d]| 100.0 * n / d)
    } else {
        product / den
    }
}

/// TSI = `100 * EMA_short(EMA_long(m)) / EMA_short(EMA_long(|m|))`,
/// where `m = close - previous close`. Source: StockCharts — True Strength Index.
pub fn tsi(close: &[f64], long: usize, short: usize) -> Vec<f64> {
    tsi_with(close, long, short, false)
}

/// TSI with the caller's existing upper bound on the input magnitudes.
pub fn tsi_with(close: &[f64], long: usize, short: usize, bounded: bool) -> Vec<f64> {
    let m = momentum(close, 1.0);
    if !bounded && has_overflow(close, &m) {
        return wide_series(close, long, short, m).0;
    }
    let [_, num, _, den] = cascades(&m, long, short);
    if bounded {
        num.into_iter().zip(den).map(|(n, d)| 100.0 * n / d).collect()
    } else {
        num.into_iter().zip(den).map(|(n, d)| percent(n, d)).collect()
    }
}

/// The four EMA stages, their common scale, and the previous close.
pub fn tsi_final_state(close: &[f64], long: usize, short: usize) -> Option<Vec<f64>> {
    tsi_final_state_with(close, long, short, false)
}

/// Capture TSI's state with the caller's existing magnitude bound.
pub fn tsi_final_state_with(close: &[f64], long: usize, short: usize, bounded: bool) -> Option<Vec<f64>> {
    let m = momentum(close, 1.0);
    if !bounded && has_overflow(close, &m) {
        return wide_series(close, long, short, m).1;
    }
    let absolute: Vec<_> = m.iter().map(|x| x.abs()).collect();
    let inner = super::super::ema(&m, long);
    let abs_inner = super::super::ema(&absolute, long);
    let outer = super::super::ema_final_state(&inner, short)?;
    let abs_outer = super::super::ema_final_state(&abs_inner, short)?;
    let words = [*inner.last()?, outer[0], *abs_inner.last()?, abs_outer[0]];
    Some(Averages::plain(words).state_with(&[*close.last()?]))
}

#[cold]
#[inline(never)]
fn wide_series(close: &[f64], long: usize, short: usize, plain: Vec<f64>) -> (Vec<f64>, Option<Vec<f64>>) {
    let mut out = vec![f64::NAN; close.len()];
    let seed = long.saturating_add(short);
    if long == 0 || short == 0 || seed > close.len() {
        return (out, None);
    }
    let warmup = &close[..seed];
    let mut averages = if has_overflow(warmup, &plain[..seed]) {
        let m = momentum(warmup, range::lower(1.0));
        Averages::lowered(cascades(&m, long, short).map(|stage| stage[seed - 1]))
    } else {
        Averages::plain(cascades(&plain[..seed], long, short).map(|stage| stage[seed - 1]))
    };
    out[seed - 1] = averages.read_unitless(|[_, n, _, d]| percent(n, d));
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    for row in seed..close.len() {
        out[row] = advance(&mut averages, factors, close[row], close[row - 1]);
    }
    (out, close.last().map(|&prior| averages.state_with(&[prior])))
}

#[inline(always)]
fn advance(averages: &mut Averages, [kl, ks]: [f64; 2], current: f64, prior: f64) -> f64 {
    if kl == 1.0 && ks == 1.0 {
        *averages = Averages::plain([0.0; 4]);
    }
    averages.advance(|[inner, outer, abs_inner, abs_outer], scale| {
        let change = current * scale - prior * scale;
        let inner = smoothing::ema(inner, change, kl);
        let abs_inner = smoothing::ema(abs_inner, change.abs(), kl);
        [inner, smoothing::ema(outer, inner, ks),
         abs_inner, smoothing::ema(abs_outer, abs_inner, ks)]
    });
    averages.read_unitless(|[_, n, _, d]| percent(n, d))
}

/// Append TSI over the new closes and return the continued state.
pub fn tsi_resume(close: &[f64], long: usize, short: usize, from: usize, state: &[f64; STATE], out: &mut Vec<f64>) -> Vec<f64> {
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    let mut averages = Averages::from_state(state);
    let mut prior = state[Averages::WORDS];
    out.reserve(close.len().saturating_sub(from));
    for &current in &close[from.min(close.len())..] {
        out.push(advance(&mut averages, factors, current, prior));
        prior = current;
    }
    averages.state_with(&[prior])
}

/// Scalar TSI continuation from the same EMA state as the batch resume.
pub fn tsi_resume_one(close: &[f64], long: usize, short: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row == 0 || row >= close.len() || state.len() != STATE || next.len() != STATE {
        return None;
    }
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    let mut averages = Averages::from_state(state);
    let current = close[row];
    let value = advance(&mut averages, factors, current, state[Averages::WORDS]);
    averages.write_state(&[current], next);
    Some(value)
}
