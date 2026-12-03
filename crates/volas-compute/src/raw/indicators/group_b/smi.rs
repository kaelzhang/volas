//! Stochastic momentum's two double-EMA cascades and optional signal EMA.
use crate::range;
use crate::raw::indicators::MaStage;

fn initial(d: usize, signal: Option<usize>, rows: usize) -> Option<Vec<f64>> {
    let mut state = Vec::new();
    for p in std::iter::repeat_n(d, 4).chain(signal) { state.extend(MaStage::ema(p).initial(rows, 0)?); }
    state.push(0.0); // both price cascades share a scale; the signal is unitless
    Some(state)
}

/// Capture by feeding the identical HH/LL-derived inputs from row `k-1`. Each EMA
/// seeds at its first non-NaN input, including the second cascade and signal stages.
/// Returns `None` until the supplied rows can hold the recursive seeds.
pub fn stoch_momentum_final_state(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize, signal: Option<usize>) -> Option<Vec<f64>> {
    let n = close.len();
    if high.len() != n || low.len() != n || !MaStage::ema(d).can_capture(n)
        || signal.is_some_and(|p| !MaStage::ema(p).can_capture(n))
    {
        return None;
    }
    crate::guard::state_after(initial(d, signal, n)?, n, |row, prev, next| {
        step(high, low, close, k, d, signal, row, prev, next)
    })
}

#[allow(clippy::too_many_arguments)]
fn step(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if k == 0 || d == 0 || signal == Some(0) {
        return None;
    }
    let prices = if row + 1 < k {
        [f64::NAN; 3]
    } else {
        let window = row + 1 - k..=row;
        let (h, l) = (&high[window.clone()], &low[window]);
        let hh = extremum(h, f64::NEG_INFINITY, f64::max);
        let ll = extremum(l, f64::INFINITY, f64::min);
        [close[row], hh, ll]
    };
    step_prices(prices, d, signal, row, state, next)
}

fn extremum(rows: &[f64], start: f64, reduce: fn(f64, f64) -> f64) -> f64 {
    if crate::missing::holds_missing(rows) { f64::NAN }
    else { rows.iter().copied().fold(start, reduce) }
}

#[inline(always)]
fn differences([close, high, low]: [f64; 3]) -> [f64; 2] {
    [close - range::midpoint(high, low), high - low]
}

fn midpoint_deltas<const BOUNDED: bool>(close: &[f64], high: &[f64], low: &[f64]) -> Vec<f64> {
    close.iter().zip(high).zip(low)
        .map(|((&c, &h), &l)| c - range::midpoint_with::<BOUNDED>(h, l))
        .collect()
}

fn price_and_signal_words(price_stage: usize, signal: Option<usize>) -> usize {
    price_stage.saturating_mul(4).saturating_add(signal.map_or(0, |p| MaStage::ema(p).state_len()))
}

fn step_prices(prices: [f64; 3], d: usize, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let ema = MaStage::ema(d);
    let len = ema.state_len();
    let end = price_and_signal_words(len, signal);
    if state.len().checked_sub(1) != Some(end) || next.len() != state.len() || !matches!(state[end], -1.0 | 0.0 | 1.0) { return None; }
    let values = differences(prices);
    if state[end] < 0.0 {
        return continue_raised(prices, ema, d, signal, row, state, next);
    }
    if state[end] > 0.0 || values.iter().any(|x| x.is_infinite()) && prices.iter().all(|x| x.is_finite()) {
        if d == 1 && values.iter().all(|x| x.is_finite()) {
            return step_unscaled_identity(prices, signal, row, state, next, len);
        }
        return step_lowered(prices, ema, signal, row, state, next);
    }
    if small_difference(values[1]) && can_raise(prices) {
        if let Some(raised) = raise_price_state(state, len, d) {
            return continue_raised(prices, ema, d, signal, row, &raised, next);
        }
    }
    next[end] = 0.0;
    step_cascades(values, ema, signal, row, &state[..end], &mut next[..end])
}

#[cold]
#[inline(never)]
fn step_unscaled_identity(prices: [f64; 3], signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64], len: usize) -> Option<f64> {
    let mut original = state.to_vec();
    original[..4 * len].fill(0.0);
    let end = original.len() - 1;
    original[end] = 0.0;
    step_prices(prices, 1, signal, row, &original, next)
}

#[inline(always)]
fn small_difference(width: f64) -> bool {
    width != 0.0 && width.abs() < 2.0 * f64::MIN_POSITIVE
}

fn can_raise(prices: [f64; 3]) -> bool {
    prices.iter().all(|x| x.abs() <= range::lower(f64::MAX / 4.0) || x.is_nan())
}

#[cold]
#[inline(never)]
fn raise_price_state(state: &[f64], len: usize, d: usize) -> Option<Vec<f64>> {
    let mut raised = state.to_vec();
    let stages = &mut raised[..4 * len];
    if d == 1 {
        // These stages are identities. The prior price words cannot contribute
        // to the next value, so they cannot stop us raising its small prices.
        stages.fill(0.0);
    } else {
        change_units(stages, len, range::raise);
        if stages.iter().any(|x| x.is_infinite()) {
            return None;
        }
    }
    raised[state.len() - 1] = -1.0;
    Some(raised)
}

#[cold]
#[inline(never)]
fn continue_raised(prices: [f64; 3], ema: MaStage, d: usize, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let len = ema.state_len();
    let end = state.len() - 1;
    if !can_raise(prices) {
        let mut original = state.to_vec();
        change_units(&mut original[..4 * len], len, range::lower);
        original[end] = 0.0;
        return step_prices(prices, d, signal, row, &original, next);
    }
    next[end] = -1.0;
    step_cascades(differences(prices.map(range::raise)), ema, signal, row, &state[..end], &mut next[..end])
}

#[cold]
#[inline(never)]
fn step_lowered(prices: [f64; 3], ema: MaStage, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let len = ema.state_len();
    let end = state.len() - 1;
    let mut lowered;
    let state = if state[end] == 0.0 {
        lowered = state[..end].to_vec();
        change_units(&mut lowered[..4 * len], len, range::lower);
        &lowered
    } else {
        &state[..end]
    };
    let output = step_cascades(differences(prices.map(range::lower)), ema, signal, row, state, &mut next[..end])?;
    let price_words = &mut next[..4 * len];
    let back = price_words.chunks_exact(len).all(|stage| {
        stage[1..].iter().all(|x| range::raise(*x).abs() < f64::MAX / 4.0)
    });
    if back {
        change_units(price_words, len, range::raise);
    }
    next[end] = if back { 0.0 } else { 1.0 };
    Some(output)
}

/// Each of the four price EMA stages starts with its complete input count.
/// The remaining words are its current value and its seed input tail.
fn change_units(stages: &mut [f64], len: usize, map: fn(f64) -> f64) {
    for stage in stages.chunks_exact_mut(len) {
        for value in &mut stage[1..] {
            *value = map(*value);
        }
    }
}

fn step_cascades(mut values: [f64; 2], ema: MaStage, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let len = ema.state_len();
    for (i, value) in values.iter_mut().enumerate() {
        for j in 0..2 {
            let start = (2 * i + j) * len;
            *value = ema.step(row, |_| *value, &state[start..start + len], &mut next[start..start + len])?;
        }
    }
    let smi = ratio(values[0], values[1]);
    if let Some(p) = signal { MaStage::ema(p).step(row, |_| smi, &state[4 * len..], &mut next[4 * len..]) }
    else { Some(smi) }
}

#[inline]
fn ratio(numerator: f64, width: f64) -> f64 {
    if small_difference(width) { range::ratio_product(numerator, width, 200.0) }
    else { range::ratio_product(numerator, width * 0.5, 100.0) }
}

/// Append only the new rows, carrying all EMA stages (including partially seeded ones).
#[allow(clippy::too_many_arguments)]
pub fn stoch_momentum_resume(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize, signal: Option<usize>, from: usize, state: &[f64], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    let stage = MaStage::ema(d);
    let len = stage.state_len();
    let end = price_and_signal_words(len, signal);
    if k == 0 || d == 0 || signal == Some(0) || from > close.len()
        || high.len() != close.len() || low.len() != close.len()
        || state.len().checked_sub(1) != Some(end) || !matches!(state[end], -1.0 | 0.0 | 1.0)
    {
        return None;
    }
    if from == close.len() {
        for chunk in state[..4 * len].chunks_exact(len) {
            stage.admit_ema_count(chunk[0])?;
        }
        if let Some(p) = signal {
            MaStage::ema(p).admit_ema_count(state[4 * len])?;
        }
        return Some(state.to_vec());
    }
    let mut prev = state.to_vec();
    let mut next = prev.clone();
    let at = out.len();
    for row in from..close.len() {
        let Some(value) = step(high, low, close, k, d, signal, row, &prev, &mut next) else {
            out.truncate(at);
            return None;
        };
        out.push(value);
        std::mem::swap(&mut prev, &mut next);
    }
    Some(prev)
}

/// Batch SMI composition; each smoothing kernel publishes its own terminal state.
#[allow(clippy::too_many_arguments)]
pub fn stoch_momentum_pass<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize, signal: Option<usize>, states: &mut S) -> Vec<f64> {
    stoch_momentum_pass_with(high, low, close, k, d, signal, false, states)
}

/// Batch SMI with a bound on all prices when the caller has already proved one.
#[allow(clippy::too_many_arguments)]
pub fn stoch_momentum_pass_with<S: crate::pass::StateSink>(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize, signal: Option<usize>, bounded: bool, states: &mut S) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let n = close.len();
    if k == 0 || d == 0 || signal == Some(0) {
        return vec![f64::NAN; n]; // a zero window or smoothing has no value
    }
    let hh = crate::raw::indicators::hhv_with(high, k, bounded);
    let ll = crate::raw::indicators::llv(low, k);
    let (highs, lows) = (&hh[..n], &ll[..n]);
    let rdiff = if bounded { midpoint_deltas::<true>(close, highs, lows) }
        else { midpoint_deltas::<false>(close, highs, lows) };
    let diff: Vec<_> = highs.iter().zip(lows).map(|(h, l)| h - l).collect();
    if (!bounded && (rdiff.iter().any(|x| x.is_infinite()) || diff.iter().any(|x| x.is_infinite())))
        || diff.iter().any(|&width| small_difference(width))
    {
        if d > n || signal.is_some_and(|p| p > n) {
            return vec![f64::NAN; n];
        }
        return wide_series(&hh, &ll, close, d, signal, states);
    }
    (|| {
        let ema = MaStage::ema(d);
        let (mut a, mut b, mut c, mut e) = (states.child(), states.child(), states.child(), states.child());
        let a_values = ema.pass(&rdiff, 0, &mut a)?;
        let mut values = ema.pass(&a_values, 0, &mut b)?;
        let c_values = ema.pass(&diff, 0, &mut c)?;
        let denominator = ema.pass(&c_values, 0, &mut e)?;
        for (numerator, width) in values.iter_mut().zip(denominator) {
            *numerator = ratio(*numerator, width);
        }
        if let Some(p) = signal {
            let mut s = states.child();
            values = MaStage::ema(p).pass(&values, 0, &mut s)?;
            states.compose(n, &[&a, &b, &c, &e, &s], |_, out| out.push(0.0));
        } else { states.compose(n, &[&a, &b, &c, &e], |_, out| out.push(0.0)); }
        Some(values)
    })().unwrap_or_else(|| vec![f64::NAN; n])
}

#[cold]
#[inline(never)]
fn wide_series(hh: &[f64], ll: &[f64], close: &[f64], d: usize, signal: Option<usize>, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let Some(mut state) = initial(d, signal, close.len()) else { return vec![f64::NAN; close.len()]; };
    let mut next = state.clone();
    (0..close.len()).map(|row| {
        let prices = [close[row], hh[row], ll[row]];
        let result = step_prices(prices, d, signal, row, &state, &mut next).expect("SMI stage");
        states.record(row, close.len(), |out| out.extend_from_slice(&next));
        std::mem::swap(&mut state, &mut next);
        result
    }).collect()
}
