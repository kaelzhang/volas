//! Stochastic momentum's two double-EMA cascades and optional signal EMA.
use volas_numeric::scale::{ScalePower, Magnitude};
use crate::raw::indicators::{MaStage, SmoothingCodec};
use crate::pass::{KernelCaptureLayout, KernelCursor, KernelPoints, capture_arena_bytes};

use volas_numeric::ieee::near_decay;
fn initial(d: usize, signal: Option<usize>, rows: usize) -> Option<Vec<f64>> {
    let mut state = Vec::new();
    for p in std::iter::repeat_n(d, PRICE_STAGES).chain(signal) { state.extend(MaStage::ema(p).initial(rows, 0)?); }
    state.extend_from_slice(&ScalePower::PLAIN.encode()); // the signal is unitless
    Some(state)
}

const PRICE_STAGES: usize = 4;

/// Complete-input stochastic momentum capture, including the wide recovery path.
pub fn stoch_momentum_capture_layout(rows: usize, k: usize, d: usize, marks: usize) -> KernelCaptureLayout {
    let output = (rows as u128).saturating_mul(size_of::<f64>() as u128);
    let Some(kernel_words) = stoch_momentum_state_len(d, None).filter(|_| k > 0) else {
        return KernelCaptureLayout { kernel_words: 0, retained_bytes: output, peak_bytes: output };
    };
    let mark_copy = (marks as u128).saturating_mul(size_of::<usize>() as u128);
    let word = size_of::<f64>() as u128;
    let stage_words = MaStage::ema(d).state_len();
    let stage_terminals = (stage_words as u128).saturating_mul(word).saturating_mul(2);
    let kernel_bytes = (kernel_words as u128).saturating_mul(word);
    let (arena, compose_growth) = KernelPoints::reserved_capture_bytes(marks, kernel_words);
    let initial_width = kernel_words.min(KernelPoints::INITIAL_WORDS_PER_MARK);
    let initial_sink = mark_copy.saturating_add(capture_arena_bytes(marks, initial_width).0);
    let (child_arena, child_growth) = KernelPoints::reserved_capture_bytes(marks, stage_words);
    let child_final = child_arena.saturating_add(mark_copy).saturating_add(stage_terminals);

    let extrema = output.saturating_mul(2);
    // Each of the four EMA calls has an input and the other price lane live
    // alongside both extrema. The compact EMA owns its short output and scatter.
    let live_inputs = extrema.saturating_add(output.saturating_mul(2));
    let first = k.saturating_sub(1);
    let second = first.saturating_add(d.saturating_sub(1));
    let mut peak = live_inputs;
    let mut children = initial_sink.saturating_mul(PRICE_STAGES as u128);
    let leading_rows: [usize; PRICE_STAGES] = [first, second, first, second];
    for leading in leading_rows {
        children = children.saturating_sub(initial_sink);
        let stage = mark_copy.saturating_add(child_growth).max(
            child_final.saturating_add(MaStage::ema_snapshot_peak(rows, leading, marks)),
        );
        peak = peak.max(live_inputs.saturating_add(initial_sink).saturating_add(children).saturating_add(stage));
        children = children.saturating_add(child_final);
    }

    let endpoints = kernel_bytes.saturating_mul(2);
    let retained_bytes = output.saturating_add(arena).saturating_add(endpoints);
    let cursors = size_of::<[KernelCursor<'_>; PRICE_STAGES]>() as u128;
    let compose = children.saturating_add(cursors)
        .saturating_add(mark_copy).saturating_add(output)
        .saturating_add(compose_growth.max(arena.saturating_add(endpoints)));

    // A decay detected at any child can restart the line with its snapshots
    // still live. Only the borrowed prices and the extrema feed the wide loop.
    // The initial carry can have spare capacity, and a step can rebase and lower a copy.
    let (_, wide_growth) = capture_arena_bytes(marks, kernel_words);
    let carry = kernel_bytes.saturating_mul(3);
    let step_scratch = kernel_bytes.saturating_mul(2);
    let wide_states = wide_growth.max(arena.saturating_add(endpoints).saturating_add(step_scratch));
    let wide = extrema.saturating_add(children).saturating_add(mark_copy).saturating_add(output)
        .saturating_add(carry).saturating_add(wide_states);
    KernelCaptureLayout { kernel_words, retained_bytes, peak_bytes: peak.max(compose).max(wide) }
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
    [volas_numeric::algebra::doubled_minus_midpoint(close, high, low), high - low]
}

fn midpoint_deltas<const BOUNDED: bool>(close: &[f64], high: &[f64], low: &[f64]) -> Vec<f64> {
    close.iter().zip(high).zip(low)
        .map(|((&c, &h), &l)| volas_numeric::algebra::doubled_minus_midpoint_with::<BOUNDED>(c, h, l))
        .collect()
}

fn price_and_signal_words(price_stage: usize, signal: Option<usize>) -> usize {
    price_stage.saturating_mul(PRICE_STAGES).saturating_add(signal.map_or(0, |p| MaStage::ema(p).state_len()))
}

fn step_prices(prices: [f64; 3], d: usize, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    debug_assert!(stoch_momentum_state_admits(d, signal, state) && next.len() == state.len());
    let ema = MaStage::ema(d);
    let len = ema.state_len();
    let end = state.len() - ScalePower::WORDS;
    let values = differences(prices);
    let input = Magnitude::peak(&values);
    let small_input = values.iter().copied().any(near_decay);
    let scale = ScalePower::decode(&state[end..])?;
    if scale == ScalePower::LOWERED {
        if d == 1 && values.iter().all(|x| x.is_finite()) {
            let desired = ScalePower::PLAIN.for_channels(Magnitude::ZERO, false, &values);
            return step_at_scale(prices, values, ema, signal, row, state, next, ScalePower::PLAIN, desired, true);
        }
        return step_lowered(prices, ema, signal, row, state, next);
    }
    let desired = if input.is_ordinary() && !small_input {
        ScalePower::PLAIN
    } else {
        let (stage_peak, small_stage) = if d == 1 { (Magnitude::ZERO, false) } else {
            state[..4 * len].chunks_exact(len).try_fold((Magnitude::ZERO, false), |(m, small), stage| {
                // After the seed, the input tail no longer affects the update.
                let seeded;
                let active = if stage[0] == d as f64 {
                    seeded = [ema.ema_activity(stage)?.value()];
                    &seeded
                } else {
                    &stage[1 + SmoothingCodec::WORDS..]
                };
                Some((m.max(Magnitude::peak(active)), small || active.iter().copied().any(near_decay)))
            })?
        };
        scale.for_channels(stage_peak, small_stage, &values)
    };
    if desired != ScalePower::PLAIN || scale != ScalePower::PLAIN {
        return step_at_scale(prices, values, ema, signal, row, state, next, scale, desired, d == 1);
    }
    if values.iter().any(|x| x.is_infinite()) && prices.iter().all(|x| x.is_finite()) {
        return step_lowered(prices, ema, signal, row, state, next);
    }
    let value = step_cascades(values, ema, signal, row, &state[..end], &mut next[..end])?;
    next[end..].copy_from_slice(&ScalePower::PLAIN.encode());
    Some(value)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_at_scale(
    prices: [f64; 3], values: [f64; 2], ema: MaStage, signal: Option<usize>, row: usize,
    state: &[f64], next: &mut [f64], scale: ScalePower, desired: ScalePower, identity: bool,
) -> Option<f64> {
    let len = ema.state_len();
    let end = state.len() - ScalePower::WORDS;
    let mut changed;
    let prev = if scale != desired || state[end..] == ScalePower::LOWERED.encode() {
        changed = state.to_vec();
        if identity {
            changed[..4 * len].fill(0.0);
        } else {
            change_units(&mut changed[..4 * len], ema, scale, desired)?;
        }
        changed[end..].copy_from_slice(&desired.encode());
        &changed
    } else {
        state
    };
    if desired == ScalePower::PLAIN && values.iter().any(|x| x.is_infinite()) && prices.iter().all(|x| x.is_finite()) {
        return step_lowered(prices, ema, signal, row, prev, next);
    }
    // Scaling the prices first preserves the half of an odd subnormal width.
    // A large flat price can outgrow the carried scale even though its delta is zero.
    let prices_at_scale = prices.map(|x| desired.input(x));
    let terms = if prices_at_scale.iter().zip(prices).any(|(x, p)| x.is_infinite() && p.is_finite()) {
        values.map(|x| desired.input(x))
    } else {
        differences(prices_at_scale)
    };
    let value = step_cascades(terms, ema, signal, row, &prev[..end], &mut next[..end])?;
    next[end..].copy_from_slice(&desired.encode());
    Some(value)
}

#[cold]
#[inline(never)]
fn step_lowered(prices: [f64; 3], ema: MaStage, signal: Option<usize>, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let len = ema.state_len();
    let end = state.len() - ScalePower::WORDS;
    let mut lowered;
    let state = if state[end..] == ScalePower::PLAIN.encode() {
        lowered = state[..end].to_vec();
        change_units(&mut lowered[..4 * len], ema, ScalePower::PLAIN, ScalePower::LOWERED)?;
        &lowered
    } else {
        &state[..end]
    };
    let output = step_cascades(differences(prices.map(volas_numeric::scale::lower)), ema, signal, row, state, &mut next[..end])?;
    let price_words = &mut next[..4 * len];
    let limit = volas_numeric::scale::lower(f64::MAX / 4.0);
    let back = price_words.chunks_exact(len).all(|stage| ema.recursive_within_magnitude(stage, limit));
    if back {
        change_units(price_words, ema, ScalePower::LOWERED, ScalePower::PLAIN)?;
    }
    let scale = if back { ScalePower::PLAIN } else { ScalePower::LOWERED };
    next[end..].copy_from_slice(&scale.encode());
    Some(output)
}

/// Only the EMA activity remains live after the seed.
fn change_units(stages: &mut [f64], ema: MaStage, from: ScalePower, to: ScalePower) -> Option<()> {
    for stage in stages.chunks_exact_mut(ema.state_len()) {
        if ema.ema_activity(stage).is_some() {
            stage[1 + SmoothingCodec::WORDS..].fill(0.0);
        }
        ema.rebase_ema(stage, from, to)?;
    }
    Some(())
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
    volas_numeric::algebra::ratio_product(numerator, width, 100.0)
}

/// Append only the new rows, carrying all EMA stages (including partially seeded ones).
#[allow(clippy::too_many_arguments)]
pub fn stoch_momentum_resume(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize, signal: Option<usize>, from: usize, state: &[f64], out: &mut Vec<f64>) -> Option<Vec<f64>> {
    if k == 0 || from > close.len() || high.len() != close.len() || low.len() != close.len()
        || !stoch_momentum_state_admits(d, signal, state)
    {
        return None;
    }
    if from == close.len() {
        return Some(state.to_vec());
    }
    crate::guard::append_state_rows!(
        state.to_vec(), out, row in from..close.len(),
        |prev, next| step(high, low, close, k, d, signal, row, &prev, &mut next),
        Some(prev)
    )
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
        || diff.iter().chain(&rdiff).copied().any(near_decay)
    {
        drop((rdiff, diff));
        if d > n || signal.is_some_and(|p| p > n) {
            return vec![f64::NAN; n];
        }
        return wide_series(&hh, &ll, close, d, signal, states);
    }
    let (mut a, mut b, mut c, mut e) = (states.child(), states.child(), states.child(), states.child());
    let mut s = signal.map(|_| states.child());
    let out = (|| {
        let ema = MaStage::ema(d);
        let needs_wide = |values: &[f64]| values.iter().copied().any(near_decay);
        let a_values = ema.pass(&rdiff, 0, &mut a)?;
        drop(rdiff);
        if needs_wide(&a_values) {
            drop((a_values, diff));
            return Some(wide_series(&hh, &ll, close, d, signal, states));
        }
        let mut values = ema.pass(&a_values, 0, &mut b)?;
        drop(a_values);
        if needs_wide(&values) {
            drop((values, diff));
            return Some(wide_series(&hh, &ll, close, d, signal, states));
        }
        let c_values = ema.pass(&diff, 0, &mut c)?;
        drop(diff);
        if needs_wide(&c_values) {
            drop((values, c_values));
            return Some(wide_series(&hh, &ll, close, d, signal, states));
        }
        let denominator = ema.pass(&c_values, 0, &mut e)?;
        drop(c_values);
        if needs_wide(&denominator) {
            drop((values, denominator));
            return Some(wide_series(&hh, &ll, close, d, signal, states));
        }
        drop((hh, ll));
        for (numerator, width) in values.iter_mut().zip(denominator) {
            *numerator = ratio(*numerator, width);
        }
        if let (Some(p), Some(sig)) = (signal, s.as_mut()) {
            values = MaStage::ema(p).pass(&values, 0, sig)?;
            states.compose(n, &[&a, &b, &c, &e, sig], ScalePower::WORDS, |_, out| out.extend_from_slice(&ScalePower::PLAIN.encode()));
        } else { states.compose(n, &[&a, &b, &c, &e], ScalePower::WORDS, |_, out| out.extend_from_slice(&ScalePower::PLAIN.encode())); }
        Some(values)
    })();
    out.unwrap_or_else(|| {
        let mut failed = vec![&a, &b, &c, &e];
        if let Some(sig) = s.as_ref() { failed.push(sig); }
        states.adopt_errors(&failed);
        vec![f64::NAN; n]
    })
}

#[cold]
#[inline(never)]
fn wide_series(hh: &[f64], ll: &[f64], close: &[f64], d: usize, signal: Option<usize>, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let Some(mut state) = initial(d, signal, close.len()) else { return vec![f64::NAN; close.len()]; };
    let mut next = state.clone();
    (0..close.len()).map(|row| {
        let prices = [close[row], hh[row], ll[row]];
        let result = step_prices(prices, d, signal, row, &state, &mut next).expect("SMI stage");
        states.record_sized(row, close.len(), next.len(), |out| out.extend_from_slice(&next));
        std::mem::swap(&mut state, &mut next);
        result
    }).collect()
}

fn stoch_momentum_scale_admits(words: &[f64]) -> bool {
    ScalePower::decode(words).is_some_and(|s| s == ScalePower::LOWERED || s.is_decay())
}

/// Exact word length of a stochastic-momentum checkpoint state.
#[doc(hidden)]
pub fn stoch_momentum_state_len(d: usize, signal: Option<usize>) -> Option<usize> {
    (d > 0 && signal != Some(0))
        .then(|| price_and_signal_words(MaStage::ema(d).state_len(), signal).checked_add(ScalePower::WORDS))?
}

/// Validate the layout, stage words and common price scale of a stochastic-momentum checkpoint.
#[doc(hidden)]
pub fn stoch_momentum_state_admits(d: usize, signal: Option<usize>, state: &[f64]) -> bool {
    let Some(expected) = stoch_momentum_state_len(d, signal) else { return false; };
    let stage = MaStage::ema(d);
    let len = stage.state_len();
    let end = expected - ScalePower::WORDS;
    state.len() == expected
        && stoch_momentum_scale_admits(&state[end..])
        && state[..4 * len].chunks_exact(len).all(|chunk| stage.admits_state(chunk))
        && signal.is_none_or(|p| MaStage::ema(p).admits_state(&state[4 * len..end]))
}

#[cfg(test)]
mod tests {
    use super::*;

    // At this magnitude the input itself stays on the ordinary path. A
    // smoothing average can still move a nonzero value below the decay floor.
    const FLOOR: f64 = f64::from_bits((1023 - 900) << 52);

    #[test]
    fn smi_recovers_when_only_the_second_midpoint_ema_enters_decay() {
        let high = [8.0 * FLOOR; 3];
        let low = [-8.0 * FLOOR; 3];
        let close = [0.5 * FLOOR, 0.5 * FLOOR, -1.5 * FLOOR];
        // Midpoint differences [1, 1, -3] give first-EMA values [1, -5/3]
        // and second-EMA seed -1/3, in units of FLOOR. The range is 16 FLOOR.
        let values = stoch_momentum_pass(&high, &low, &close, 1, 2, None, &mut ());
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert!((values[2] - (-100.0 / 48.0)).abs() < 1e-14);
    }

    #[test]
    fn smi_recovers_when_the_first_width_ema_averages_a_flat_bar() {
        // A width of FLOOR averaged with a flat bar seeds below the floor.
        let high = [0.5 * FLOOR, 0.0, 0.5 * FLOOR];
        let low = high.map(|value| -value);
        let values = stoch_momentum_pass(&high, &low, &[0.0; 3], 1, 2, None, &mut ());
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert_eq!(values[2], 0.0);
    }

    #[test]
    fn smi_recovers_when_only_the_second_width_ema_enters_decay() {
        // Widths [0, 0, 2] FLOOR give [0, 4/3] outside decay in the first
        // EMA. The second seeds at 2/3 FLOOR.
        let high = [0.0, 0.0, FLOOR];
        let low = high.map(|value| -value);
        let values = stoch_momentum_pass(&high, &low, &[0.0; 3], 1, 2, None, &mut ());
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert_eq!(values[2], 0.0);
    }

    #[test]
    fn identity_exit_from_lowered_state_lifts_subnormal_bar() {
        let sub = f64::from_bits(1);
        let high = [1e308, sub, sub];
        let low = [-1e308, 0.0, 0.0];
        let pos = stoch_momentum_pass(&high, &low, &[0.0, sub, sub], 1, 1, None, &mut ());
        assert_eq!(pos, [0.0, 100.0, 100.0]);
        let neg = stoch_momentum_pass(&high, &low, &[0.0, 0.0, sub], 1, 1, None, &mut ());
        assert_eq!(neg, [0.0, -100.0, 100.0]);
    }
}
