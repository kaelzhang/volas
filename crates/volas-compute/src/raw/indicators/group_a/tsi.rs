//! True Strength Index: the signed and absolute momentum EMA cascades.
use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;
use crate::raw::smoothing;

use volas_numeric::ieee::near_decay;
const STATE: usize = ScaledState::<4>::WORDS + 1;

fn momentum(close: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(close.len());
    if !close.is_empty() {
        out.push(f64::NAN);
        out.extend(close.windows(2).map(|p| p[1] - p[0]));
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
    let ema_at = |data: &[f64], start: usize, period: usize| {
        let start = start.min(data.len());
        let mut output = super::super::ema(&data[start..], period);
        let observed = output.len();
        output.resize(observed + start, f64::NAN);
        output.copy_within(..observed, start);
        output[..start].fill(f64::NAN);
        output
    };
    let start = momentum.iter().position(|value| !value.is_nan()).unwrap_or(momentum.len());
    let inner = ema_at(momentum, start, long);
    let abs_inner = ema_at(&absolute, start, long);
    let outer_start = if long == 0 { momentum.len() } else { start.saturating_add(long - 1) };
    let outer = ema_at(&inner, outer_start, short);
    let abs_outer = ema_at(&abs_inner, outer_start, short);
    [inner, outer, abs_inner, abs_outer]
}

#[inline(always)]
pub(crate) fn tsi_percent(num: f64, den: f64) -> f64 {
    let product = 100.0 * num;
    if product.is_infinite() {
        volas_numeric::scale::widened([num, den], 0, |[n, d]| 100.0 * n / d)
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
    let m = momentum(close);
    if !bounded && has_overflow(close, &m) {
        return wide_series(close, long, short, m).0;
    }
    let stages = cascades(&m, long, short);
    if decay_seen(&m, &stages) {
        return wide_series(close, long, short, m).0;
    }
    let [_, num, _, den] = stages;
    if bounded {
        num.into_iter().zip(den).map(|(n, d)| 100.0 * n / d).collect()
    } else {
        num.into_iter().zip(den).map(|(n, d)| tsi_percent(n, d)).collect()
    }
}

/// The four EMA stages, their common scale, and the previous close.
pub fn tsi_final_state(close: &[f64], long: usize, short: usize) -> Option<Vec<f64>> {
    tsi_final_state_with(close, long, short, false)
}

/// Capture TSI's state with the caller's existing magnitude bound.
pub fn tsi_final_state_with(close: &[f64], long: usize, short: usize, bounded: bool) -> Option<Vec<f64>> {
    let m = momentum(close);
    if !bounded && has_overflow(close, &m) {
        return wide_series(close, long, short, m).1;
    }
    let stages = cascades(&m, long, short);
    if decay_seen(&m, &stages) {
        return wide_series(close, long, short, m).1;
    }
    cascade_seed_end(&m, long, short)?;
    let words = stages.map(|line| line[m.len() - 1]);
    Some(ScaledState::<4>::plain(words).state_with(&[*close.last()?]))
}

fn cascade_seed_end(input: &[f64], first_period: usize, second_period: usize) -> Option<usize> {
    if first_period == 0 || second_period == 0 {
        return None;
    }
    let first = input.iter().position(|value| !value.is_nan())?;
    let end = first.checked_add(first_period)?.checked_add(second_period - 1)?;
    (end <= input.len()).then_some(end)
}

fn decay_seen(inputs: &[f64], stages: &[Vec<f64>; 4]) -> bool {
    inputs.iter().chain(stages.iter().flatten()).copied().any(near_decay)
}

#[cold]
#[inline(never)]
fn wide_series(close: &[f64], long: usize, short: usize, plain: Vec<f64>) -> (Vec<f64>, Option<Vec<f64>>) {
    let mut out = vec![f64::NAN; close.len()];
    let Some(seed) = cascade_seed_end(&plain, long, short) else {
        return (out, None);
    };
    let momentum = |row| {
        if row == 0 { Wide::NAN } else { Wide::difference(close[row], close[row - 1]) }
    };
    let periods = [long, short];
    let Some((num_seed, [inner, outer])) = crate::raw::kernels::cascade_warmup_wide((0..seed).map(momentum), periods, false) else {
        return (out, None);
    };
    let Some((den_seed, [abs_inner, abs_outer])) = crate::raw::kernels::cascade_warmup_wide((0..seed).map(|i| momentum(i).abs()), periods, false) else {
        return (out, None);
    };
    if num_seed != den_seed || num_seed + 1 != seed {
        return (out, None);
    }
    let mut averages = ScaledState::from_wide_decay([inner, outer, abs_inner, abs_outer]);
    let [_, n, _, d] = averages.words();
    out[seed - 1] = tsi_percent(n, d);
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    for row in seed..close.len() {
        out[row] = advance(&mut averages, factors, close[row], close[row - 1]);
    }
    (out, close.last().map(|&prior| averages.state_with(&[prior])))
}

#[inline(always)]
fn advance(averages: &mut ScaledState<4>, [kl, ks]: [f64; 2], current: f64, prior: f64) -> f64 {
    if kl == 1.0 && ks == 1.0 {
        *averages = ScaledState::<4>::plain([0.0; 4]);
    }
    averages.advance_signed_decay(current - prior, || volas_numeric::scale::lower(current) - volas_numeric::scale::lower(prior), |words, change| {
        cascade_step(words, [kl, ks], change, smoothing::ema, smoothing::ema)
    });
    let [_, n, _, d] = averages.words();
    tsi_percent(n, d)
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

    if long == 0 || short == 0 || from == 0 { return None; }
    let tail = close.get(from..)?;
    let (averages, prior) = read_tsi_state_in::<false>(state)?;
    let scale = averages.scale();
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    if tail.len() > 1 {
        if long == 1 && short == 1 {
            // Identities can recover after a single overflowing change: the last
            // row cannot witness it. Prove the differences and percent products
            // in range before using the independent-row loop.
            if prior.abs() <= INPUT_MAGNITUDE_LIMIT
                && scale.is_upper_range()
                && (bounded || volas_core::missing::input_fact(tail).is_bounded())
                && std::iter::once(&prior).chain(tail).zip(tail).all(|(&a, &b)| !near_decay(b - a))
            {
                return Some(resume_identity(tail, prior, out));
            }
        } else if scale.is_plain() {
            let words = averages.words();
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
    ScaledState::<4>::plain([change, change, change.abs(), change.abs()]).state_with(&[prior])
}

fn resume_plain<const BOUNDED: bool>(
    tail: &[f64], factors: [f64; 2], mut words: [f64; 4], mut prior: f64, out: &mut Vec<f64>,
    inner_step: impl Fn(f64, f64, f64) -> f64,
    outer_step: impl Fn(f64, f64, f64) -> f64,
) -> Option<Vec<f64>> {
    let start = out.len();
    let mut peak = 0.0_f64;
    let mut decay = false;
    for span in tail.chunks(ScalePower::SPAN) {
        if !ordinary_span(span, prior, words) {
            out.truncate(start);
            return None;
        }
        out.extend(span.iter().map(|&current| {
            words = cascade_step(words, factors, current - prior, &inner_step, &outer_step);
            prior = current;
            decay |= words.into_iter().any(near_decay);
            let product = 100.0 * words[1];
            if !BOUNDED { peak = peak.max(product.abs()); }
            product / words[3]
        }));
    }
    // A non-finite value in a plain EMA cannot disappear. A percent product
    // can overflow and recover independently, so witness its peak separately.
    if !decay && (BOUNDED || (peak.is_finite() && words.into_iter().all(f64::is_finite))) {
        Some(ScaledState::<4>::plain(words).state_with(&[prior]))
    } else {
        out.truncate(start);
        None
    }
}

/// New momentum in the ordinary band selects plain units immediately. In a
/// flat span, each nonzero stage can also be shown safe if the signed stages
/// agree on sign, so the cascade cannot cancel one of those carried values.
fn ordinary_span(tail: &[f64], prior: f64, words: [f64; 4]) -> bool {
    let mut changes = std::iter::once(&prior).chain(tail).zip(tail).map(|(&a, &b)| b - a);
    if changes.clone().all(ScalePower::ordinary_input) {
        return words.into_iter().all(|word| word == 0.0 || ScalePower::within_span(word.abs()));
    }
    let same_sign = words[0] == 0.0 || words[1] == 0.0
        || words[0].is_sign_positive() == words[1].is_sign_positive();
    same_sign && words.into_iter().all(|x| x == 0.0 || ScalePower::within_span(x.abs()))
        && changes.all(|x| x == 0.0)
}

#[cold]
#[inline(never)]
fn resume_scaled(tail: &[f64], factors: [f64; 2], state: &[f64; STATE], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    let (mut averages, mut prior) = read_tsi_state_in::<false>(state)?;
    out.reserve(tail.len());
    for &current in tail {
        out.push(advance(&mut averages, factors, current, prior));
        prior = current;
    }
    Some(averages.state_with(&[prior]))
}

fn read_tsi_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<(ScaledState<4>, f64)> {
    if state.len() != STATE { return None; }
    let averages = ScaledState::<4>::from_decay_state_in::<COMPLETE>(state)?;
    let [_, _, abs_inner, abs_outer] = averages.words();
    let prior = state[ScaledState::<4>::WORDS];
    if abs_inner < 0.0 || abs_outer < 0.0 || (COMPLETE && !prior.is_finite()) {
        return None;
    }
    Some((averages, prior))
}

/// Scalar TSI continuation from the same EMA state as the batch resume.
pub fn tsi_resume_one(close: &[f64], long: usize, short: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if long == 0 || short == 0 { return None; }
    if row == 0 || row >= close.len() || next.len() != STATE {
        return None;
    }
    let factors = [smoothing::ema_k(long), smoothing::ema_k(short)];
    let (mut averages, prior) = read_tsi_state_in::<false>(state)?;
    let current = close[row];
    let value = advance(&mut averages, factors, current, prior);
    averages.write_state_with(&[current], next);
    Some(value)
}

/// Validate the momentum-cascade scale and layout before admitting a checkpoint.
#[doc(hidden)]
pub fn tsi_state_admits(state: &[f64]) -> bool {
    read_tsi_state_in::<true>(state).is_some()
}
