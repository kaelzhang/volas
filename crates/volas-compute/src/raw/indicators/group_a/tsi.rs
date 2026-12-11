//! True Strength Index: the signed and absolute momentum EMA cascades.

#[cfg(test)]
use volas_numeric::scale::ScaledState;
#[cfg(test)]
use volas_numeric::wide::Wide;
#[cfg(test)]
use crate::raw::smoothing;
#[cfg(test)]
use volas_numeric::ieee::near_decay;

#[cfg(test)]
fn momentum(close: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(close.len());
    if !close.is_empty() {
        out.push(f64::NAN);
        out.extend(close.windows(2).map(|p| p[1] - p[0]));
    }
    out
}

#[cfg(test)]
fn has_overflow(close: &[f64], momentum: &[f64]) -> bool {
    momentum.iter().skip(1).zip(close.windows(2)).any(|(m, p)| {
        m.is_infinite() && p[0].is_finite() && p[1].is_finite()
    })
}

#[cfg(test)]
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
#[cfg(test)]
pub fn tsi(close: &[f64], long: usize, short: usize) -> Vec<f64> {
    tsi_with(close, long, short, false)
}

/// TSI with the caller's existing upper bound on the input magnitudes.
#[cfg(test)]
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

#[cfg(test)]
fn cascade_seed_end(input: &[f64], first_period: usize, second_period: usize) -> Option<usize> {
    if first_period == 0 || second_period == 0 {
        return None;
    }
    let first = input.iter().position(|value| !value.is_nan())?;
    let end = first.checked_add(first_period)?.checked_add(second_period - 1)?;
    (end <= input.len()).then_some(end)
}

#[cfg(test)]
fn decay_seen(inputs: &[f64], stages: &[Vec<f64>; 4]) -> bool {
    inputs.iter().chain(stages.iter().flatten()).copied().any(near_decay)
}

#[cold]
#[inline(never)]
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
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
