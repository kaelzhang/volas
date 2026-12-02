//! True Strength Index: the signed and absolute momentum EMA cascades.
use crate::range::{self, Scaled};
use crate::raw::smoothing;

type Averages = Scaled<4>;
const STATE: usize = Averages::WORDS + 1;

fn momentum<const LOWERED: bool>(close: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(close.len());
    if !close.is_empty() {
        out.push(f64::NAN);
        let price = |x| if LOWERED { range::lower(x) } else { x };
        out.extend(close.windows(2).map(|p| price(p[1]) - price(p[0])));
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
    let m = momentum::<false>(close);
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
    let m = momentum::<false>(close);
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
    if long == 0 || short == 0 {
        return (out, None);
    }
    // Momentum has its own leading NaN, plus any warm-up from missing prices.
    let lead = plain.iter().take_while(|x| x.is_nan()).count();
    let seed = lead.saturating_add(long - 1).saturating_add(short);
    if seed > close.len() {
        return (out, None);
    }
    let warmup = &close[..seed];
    let mut averages = if has_overflow(warmup, &plain[..seed]) {
        let m = momentum::<true>(warmup);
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
    averages.advance(|words, scale| {
        cascade_step(words, [kl, ks], current * scale - prior * scale, smoothing::ema, smoothing::ema)
    });
    averages.read_unitless(|[_, n, _, d]| percent(n, d))
}

#[inline(always)]
fn cascade_step(
    [inner, outer, abs_inner, abs_outer]: [f64; 4],
    [kl, ks]: [f64; 2],
    change: f64,
    inner_step: impl Fn(f64, f64, f64) -> f64,
    outer_step: impl Fn(f64, f64, f64) -> f64,
) -> [f64; 4] {
    let inner = inner_step(inner, change, kl);
    let abs_inner = inner_step(abs_inner, change.abs(), kl);
    [inner, outer_step(outer, inner, ks), abs_inner, outer_step(abs_outer, abs_inner, ks)]
}

/// Append TSI over the new closes and return the continued state.
pub fn tsi_resume(close: &[f64], long: usize, short: usize, from: usize, state: &[f64; STATE], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    tsi_resume_with(close, long, short, from, state, false, out)
}

/// Resume with the source column's established price bound when available.
#[doc(hidden)]
pub fn tsi_resume_with(
    close: &[f64], long: usize, short: usize, from: usize, state: &[f64; STATE],
    bounded: bool, out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    use volas_core::missing::INPUT_MAGNITUDE_LIMIT;

    if long == 0 || short == 0 { return None; }
    let tail = close.get(from..)?;
    let [inner, outer, abs_inner, abs_outer, scale, prior] = *state;
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    if tail.len() > 1 {
        if long == 1 && short == 1 {
            // Identities can recover after a single overflowing change: the last
            // row cannot witness it. Prove the differences and percent products
            // in range before using the independent-row loop.
            if prior.abs() <= INPUT_MAGNITUDE_LIMIT
                && matches!(scale, 0.0 | 1.0)
                && (bounded || volas_core::missing::input_fact(tail).is_bounded())
            {
                return Some(resume_identity(tail, prior, out));
            }
        } else if scale == 0.0 {
            let words = [inner, outer, abs_inner, abs_outer];
            let identity = |_, x, _| smoothing::ema_identity(x);
            let blend = smoothing::ema_blend_plain;
            let plain = if long == 1 {
                resume_plain::<false>(tail, factors, words, prior, out, identity, blend)
            } else if short == 1 {
                resume_plain::<false>(tail, factors, words, prior, out, blend, identity)
            } else {
                // Price differences are at most twice the price bound. Both EMA
                // weights are below one, so a bounded carried state keeps the
                // cascade and its percentage product well inside float64.
                if bounded && long > 1 && short > 1 && prior.abs() <= INPUT_MAGNITUDE_LIMIT
                    && words.iter().all(|&word| word.abs() <= 4.0 * INPUT_MAGNITUDE_LIMIT)
                {
                    resume_plain::<true>(tail, factors, words, prior, out, blend, blend)
                } else {
                    resume_plain::<false>(tail, factors, words, prior, out, blend, blend)
                }
            };
            if let Some(state) = plain {
                return Some(state);
            }
        }
    }
    resume_scaled(tail, factors, state, out)
}

fn resume_identity(tail: &[f64], mut prior: f64, out: &mut Vec<f64>) -> Vec<f64> {
    let mut change = 0.0;
    out.extend(tail.iter().map(|&current| {
        // Match the canonical zero from advancing the reset state.
        change = (current - prior) + 0.0;
        prior = current;
        100.0 * change / change.abs()
    }));
    Averages::plain([change, change, change.abs(), change.abs()]).state_with(&[prior])
}

fn resume_plain<const BOUNDED: bool>(
    tail: &[f64], factors: [f64; 2], mut words: [f64; 4], mut prior: f64, out: &mut Vec<f64>,
    inner_step: impl Fn(f64, f64, f64) -> f64,
    outer_step: impl Fn(f64, f64, f64) -> f64,
) -> Option<Vec<f64>> {
    let start = out.len();
    let mut peak = 0.0_f64;
    out.extend(tail.iter().map(|&current| {
        words = cascade_step(words, factors, current - prior, &inner_step, &outer_step);
        prior = current;
        let product = 100.0 * words[1];
        if !BOUNDED { peak = peak.max(product.abs()); }
        product / words[3]
    }));
    // A non-finite value in a plain EMA cannot disappear. A percent product
    // can overflow and recover independently, so witness its peak separately.
    if BOUNDED || (peak.is_finite() && words.into_iter().all(f64::is_finite)) {
        Some(Averages::plain(words).state_with(&[prior]))
    } else {
        out.truncate(start);
        None
    }
}

#[cold]
#[inline(never)]
fn resume_scaled(tail: &[f64], factors: [f64; 2], state: &[f64; STATE], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    let mut averages = Averages::from_state(state)?;
    let mut prior = state[Averages::WORDS];
    out.reserve(tail.len());
    for &current in tail {
        out.push(advance(&mut averages, factors, current, prior));
        prior = current;
    }
    Some(averages.state_with(&[prior]))
}

/// Scalar TSI continuation from the same EMA state as the batch resume.
pub fn tsi_resume_one(close: &[f64], long: usize, short: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if long == 0 || short == 0 { return None; }
    if row == 0 || row >= close.len() || state.len() != STATE || next.len() != STATE {
        return None;
    }
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    let mut averages = Averages::from_state(state)?;
    let current = close[row];
    let value = advance(&mut averages, factors, current, state[Averages::WORDS]);
    averages.write_state(&[current], next);
    Some(value)
}
