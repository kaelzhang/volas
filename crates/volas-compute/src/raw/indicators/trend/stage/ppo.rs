//! The two recursive price averages used only by the percentage oscillator.
//! Standalone and period-bank MAs still publish values in their own price units.

use super::super::generic::percent_oscillator_rows;
use super::super::kama::{kama_seed_scaled, kama_step_one_scaled, KAMA_STATE};
use super::super::{oscillator_order, percent_oscillator};
use super::{MaKind, MaStage, RecursiveKind, StepRows};
use crate::pass::StateSink;
use crate::raw::indicators::hilbert::{
    mama_decay_scale, mama_seed_scaled, mama_step_one_scaled, MAMA_LOOKBACK, MAMA_STATE_LEN,
};
use volas_numeric::ieee::near_decay;
use volas_numeric::scale::{ScalePower, ScaledState};

/// The PPO of two recursive MA stages whose decays can leave the price range.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct RecursivePpo {
    fast: MaStage,
    slow: MaStage,
}

impl RecursivePpo {
    /// Finite MA types keep the ordinary oscillator composition.
    pub fn new(fast: usize, slow: usize, matype: usize) -> Option<Self> {
        if !matches!(matype, 1 | 3 | 4 | 6 | 7 | 8) || fast.min(slow) == 0 || fast.max(slow) == 1 {
            return None;
        }
        let ((fp, fm), (sp, sm)) = oscillator_order((fast, matype), (slow, matype));
        let fast = if fp == 1 {
            MaStage::ema(1)
        } else {
            MaStage::new(fp, fm)?
        };
        Some(Self {
            fast,
            slow: MaStage::new(sp, sm)?,
        })
    }

    pub(crate) fn lookback(self) -> usize {
        self.fast.lookback().max(self.slow.lookback())
    }

    /// Evaluate and publish the same two stages used by continuation.
    pub(crate) fn pass(
        self,
        data: &[f64],
        origin: usize,
        bounded: bool,
        states: &mut impl StateSink,
    ) -> Vec<f64> {
        if origin.checked_add(data.len()).is_none() {
            return states.output(data.len(), f64::NAN).unwrap_or_default();
        }
        let (mut f, mut s) = (states.child(), states.child());
        let out = (|| {
            let mut fast = self.fast.pass(data, origin, &mut f)?;
            let slow = s.with_resident(fast.capacity() as u128 * 8, |s| {
                self.slow.pass(data, origin, s)
            })?;
            if self.needs_wide(data, &fast, &slow) {
                drop((fast, slow));
                return Some(self.wide_pass(data, origin, states));
            }
            percent_oscillator_rows(&mut fast, &slow, bounded);
            drop(slow);
            let scales = self.scale_words();
            states.compose(data.len(), &[&f, &s], scales, |_, out| {
                out.extend(std::iter::repeat_n(0.0, scales))
            });
            Some(fast)
        })();
        out.unwrap_or_else(|| {
            states.adopt_errors(&[&f, &s]);
            Vec::new()
        })
    }

    #[doc(hidden)]
    pub fn stages(self) -> ([MaStage; 2], usize) {
        ([self.fast, self.slow], self.scale_words())
    }

    #[doc(hidden)]
    pub fn needs_wide(self, data: &[f64], fast: &[f64], slow: &[f64]) -> bool {
        data.iter().copied().any(near_decay)
            || fast
                .iter()
                .chain(slow)
                .copied()
                .any(|x| near_decay(x) || x.is_infinite())
    }

    #[cold]
    #[inline(never)]
    fn wide_pass(self, data: &[f64], origin: usize, states: &mut impl StateSink) -> Vec<f64> {
        let Some(mut out) = states.output(data.len(), f64::NAN) else {
            return Vec::new();
        };
        let Some(mut state) = self.initial(data.len(), origin) else {
            return out;
        };
        let mut next = state.clone();
        for (row, &x) in data.iter().enumerate() {
            out[row] = self
                .step(x, origin + row, &state, &mut next)
                .unwrap_or(f64::NAN);
            states.record_sized(row, data.len(), next.len(), |out| {
                out.extend_from_slice(&next)
            });
            std::mem::swap(&mut state, &mut next);
        }
        out
    }

    /// Capture over all rows already admitted for this stage.
    pub fn state(self, data: &[f64], origin: usize) -> Option<Vec<f64>> {
        origin.checked_add(data.len())?;
        crate::guard::state_after(
            self.initial(data.len(), origin)?,
            data.len(),
            |row, state, next| self.step(data[row], origin + row, state, next),
        )
    }

    fn initial(self, rows: usize, origin: usize) -> Option<Vec<f64>> {
        let mut state = self.fast.initial(rows, origin)?;
        state.extend(self.slow.initial(rows, origin)?);
        state.resize(self.state_len(), 0.0);
        Some(state)
    }

    /// Exact word length of a persisted recursive PPO state.
    pub fn state_len(self) -> usize {
        self.fast
            .state_len()
            .saturating_add(self.slow.state_len())
            .saturating_add(self.scale_words())
    }

    fn scale_words(self) -> usize {
        ScalePower::WORDS
            * (usize::from(!has_own_scale(self.fast)) + usize::from(!has_own_scale(self.slow)))
    }

    /// Admit both stage layouts and the scale words of a persisted PPO state.
    pub fn admits(self, state: &[f64]) -> bool {
        self.parts(state).is_some_and(|(fast, slow, [f, s])| {
            admits_stage(self.fast, fast, f) && admits_stage(self.slow, slow, s)
        })
    }

    fn parts(self, state: &[f64]) -> Option<(&[f64], &[f64], [ScalePower; 2])> {
        let lf = self.fast.state_len();
        let ls = self.slow.state_len();
        let (fast, rest) = state.split_at_checked(lf)?;
        let (slow, scales) = rest.split_at_checked(ls)?;
        if scales.len() != self.scale_words() {
            return None;
        }
        let mut scales = scales.chunks_exact(ScalePower::WORDS);
        let mut scale = |stage, state: &[f64]| {
            if has_own_scale(stage) {
                mama_decay_scale(&state[1..1 + MAMA_STATE_LEN])
            } else {
                ScalePower::decode(scales.next()?)
            }
        };
        Some((
            fast,
            slow,
            [scale(self.fast, fast)?, scale(self.slow, slow)?],
        ))
    }

    /// Continue one row, including both the price stages and their output ratio.
    pub fn step(self, input: f64, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
        if row == usize::MAX {
            return None;
        }
        let (fast, slow, [f, s]) = self.parts(state)?;
        if next.len() != state.len() {
            return None;
        }
        let (n_fast, rest) = next.split_at_mut(fast.len());
        let (n_slow, next_scales) = rest.split_at_mut(slow.len());
        let mut run_slow = |fast_val: f64, f_scale: ScalePower| {
            let (slow_val, _, s_scale, _) = advance(self.slow, row, input, slow, s, n_slow, None)?;
            Some((fast_val, slow_val, f_scale, s_scale))
        };
        let (fast_val, slow_val, f, s) =
            advance(self.fast, row, input, fast, f, n_fast, Some(&mut run_slow))?;
        let value = if fast_val.is_infinite() || slow_val.is_infinite() {
            read_overshoot(
                self.fast, n_fast, fast_val, f, self.slow, n_slow, slow_val, s,
            )?
        } else {
            read(fast_val, slow_val, f, s)
        };
        let mut next_scales = next_scales.chunks_exact_mut(ScalePower::WORDS);
        for (stage, scale) in [(self.fast, f), (self.slow, s)] {
            if !has_own_scale(stage) {
                next_scales.next()?.copy_from_slice(&scale.encode());
            }
        }
        Some(value)
    }
}

type After<'a> =
    Option<&'a mut dyn FnMut(f64, ScalePower) -> Option<(f64, f64, ScalePower, ScalePower)>>;

#[inline(always)]
fn finish(
    value: f64,
    scale: ScalePower,
    after: After<'_>,
) -> Option<(f64, f64, ScalePower, ScalePower)> {
    match after {
        Some(f) => f(value, scale),
        None => Some((value, 0.0, scale, scale)),
    }
}

fn has_own_scale(stage: MaStage) -> bool {
    matches!(stage.kind, MaKind::Recursive(RecursiveKind::Mama))
}

fn admits_stage(stage: MaStage, state: &[f64], scale: ScalePower) -> bool {
    if !stage.admits_chained(state) {
        return false;
    }
    let MaKind::Recursive(kind) = stage.kind else {
        return false;
    };
    let seen = kind.seen(stage.period, state[0]);
    if stage.period == 1 || seen != Some(kind.seed_len(stage.period)) {
        return scale == ScalePower::PLAIN;
    }
    // MAMA carries its scale inside the stage codec, validated by admits_chained.
    kind == RecursiveKind::Mama
        || scale.is_decay()
        || (kind != RecursiveKind::Kama && scale == ScalePower::LOWERED)
}

#[inline(never)]
fn advance(
    stage: MaStage,
    row: usize,
    input: f64,
    state: &[f64],
    scale: ScalePower,
    next: &mut [f64],
    after: After<'_>,
) -> Option<(f64, f64, ScalePower, ScalePower)> {
    let MaKind::Recursive(kind) = stage.kind else {
        return None;
    };
    if !admits_stage(stage, state, scale) {
        return None;
    }
    if stage.period == 1 {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            |value| finish(value, scale, after),
        );
    }
    if kind == RecursiveKind::Kama {
        return advance_kama(stage, row, input, state, scale, next, after);
    }
    if kind == RecursiveKind::Mama {
        return advance_mama(stage, row, input, state, scale, next, after);
    }
    let seed = kind.seed_len(stage.period);
    let count = kind.seen(stage.period, state[0])?;
    if crate::missing::is_nan(input) || count + 1 < seed {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            |value| finish(value, scale, after),
        );
    }
    let (own, prior) = state.split_at(1 + kind.kernel_len());
    if count < seed {
        let warmup = &prior[2..];
        if !near_decay(input) && !warmup.iter().copied().any(near_decay) {
            return stage.step_then(
                row,
                |_| input,
                state,
                next,
                |value| finish(value, scale, after),
            );
        }
        let mut staged = [0.0; 7];
        let staged = &mut staged[..own.len()];
        let (value, desired) = stage.seed_wide_ppo(kind, warmup, input, &mut staged[1..])?;
        staged[0] = seed as f64;
        let result = finish(value, desired, after)?;
        write_stage(next, staged, prior, input);
        return Some(result);
    }
    let mut words = [0.0; 6];
    if kind == RecursiveKind::Ema {
        words[0] = stage.ema_activity(state)?.value();
    } else {
        words[..kind.kernel_len()].copy_from_slice(&own[1..]);
    }
    let mut carry = ScaledState::scaled(words, scale);
    carry.adopt_scale(carry.decay_step_scale(&[input]), &[input]);
    let desired = carry.scale();
    if desired == ScalePower::PLAIN && scale == desired {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            |value| finish(value, scale, after),
        );
    }
    let mut converted = [0.0; 7];
    let converted = &mut converted[..own.len()];
    converted.copy_from_slice(own);
    if kind == RecursiveKind::Ema {
        stage.rebase_ema(converted, scale, desired)?;
    } else {
        converted[1..].copy_from_slice(&carry.words()[..kind.kernel_len()]);
    }
    let mut staged = [0.0; 7];
    let staged = &mut staged[..own.len()];
    let value = kind.advance(
        stage.period,
        count,
        converted,
        StepRows::Append(&prior[1..], desired.input(input)),
        staged,
    )?;
    let result = finish(value, desired, after)?;
    write_stage(next, staged, prior, input);
    Some(result)
}

fn write_stage(next: &mut [f64], own: &[f64], prior: &[f64], input: f64) {
    let (head, tail) = next.split_at_mut(own.len());
    head.copy_from_slice(own);
    tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
    tail[prior.len() - 1] = input;
}

#[inline(never)]
fn advance_kama(
    stage: MaStage,
    row: usize,
    input: f64,
    state: &[f64],
    scale: ScalePower,
    next: &mut [f64],
    after: After<'_>,
) -> Option<(f64, f64, ScalePower, ScalePower)> {
    let seed = RecursiveKind::Kama.seed_len(stage.period);
    let count = RecursiveKind::Kama.seen(stage.period, state[0])?;
    if crate::missing::is_nan(input) {
        let result = finish(f64::NAN, scale, after)?;
        next.copy_from_slice(state);
        return Some(result);
    }
    if count + 1 < seed || (scale == ScalePower::PLAIN && ScalePower::ordinary_input(input)) {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            |value| finish(value, scale, after),
        );
    }
    let head_len = 1 + KAMA_STATE;
    let (own, prior) = state.split_at(head_len);
    let mut staged = [0.0; 1 + KAMA_STATE];
    let (value, next_scale) = if count < seed {
        kama_seed_scaled(&prior[2..], input, (&mut staged[1..]).try_into().unwrap())?
    } else {
        kama_step_one_scaled(&prior[1..], input, &own[1..], scale, &mut staged[1..])?
    };
    staged[0] = seed as f64;
    let result = finish(value, next_scale, after)?;
    let (head, tail) = next.split_at_mut(head_len);
    head.copy_from_slice(&staged);
    tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
    tail[prior.len() - 1] = input;
    Some(result)
}

#[inline(never)]
fn advance_mama(
    stage: MaStage,
    row: usize,
    input: f64,
    state: &[f64],
    scale: ScalePower,
    next: &mut [f64],
    after: After<'_>,
) -> Option<(f64, f64, ScalePower, ScalePower)> {
    let seed = MAMA_LOOKBACK + 1;
    let count = RecursiveKind::Mama.seen(stage.period, state[0])?;
    if crate::missing::is_nan(input) {
        let result = finish(f64::NAN, scale, after)?;
        next.copy_from_slice(state);
        return Some(result);
    }
    if count + 1 < seed {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            |value| finish(value, scale, after),
        );
    }
    let head_len = 1 + MAMA_STATE_LEN;
    let (own, prior) = state.split_at(head_len);
    let mut staged = [0.0; 1 + MAMA_STATE_LEN];
    let (value, next_scale) = if count < seed {
        let mut prices = [0.0; MAMA_LOOKBACK + 1];
        prices[..MAMA_LOOKBACK].copy_from_slice(&prior[2..]);
        prices[MAMA_LOOKBACK] = input;
        let kernel: &mut [f64; MAMA_STATE_LEN] = (&mut staged[1..]).try_into().unwrap();
        mama_seed_scaled(&prices, 0.5, 0.05, kernel)
    } else {
        let mut prices = [0.0; MAMA_LOOKBACK + 2];
        prices[..seed].copy_from_slice(&prior[1..]);
        prices[seed] = input;
        mama_step_one_scaled(&prices, 0.5, 0.05, seed, &own[1..], &mut staged[1..])?
    };
    staged[0] = seed as f64;
    let result = finish(value, next_scale, after)?;
    let (head, tail) = next.split_at_mut(head_len);
    head.copy_from_slice(&staged);
    tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
    tail[prior.len() - 1] = input;
    Some(result)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn read_overshoot(
    fast_stage: MaStage,
    n_fast: &[f64],
    fast: f64,
    f: ScalePower,
    slow_stage: MaStage,
    n_slow: &[f64],
    slow: f64,
    s: ScalePower,
) -> Option<f64> {
    if fast.is_nan() || slow.is_nan() {
        return Some(f64::NAN);
    }
    let wf = fast_stage.read_wide(n_fast, fast)? * f.to_wide(1.0);
    let ws = slow_stage.read_wide(n_slow, slow)? * s.to_wide(1.0);
    if ws.is_zero() {
        return Some(0.0);
    }
    Some(((wf.combine(ws, |a, b| a - b) / ws) * volas_numeric::wide::Wide::of(100.0)).value())
}

#[inline]
fn read(fast: f64, slow: f64, f: ScalePower, s: ScalePower) -> f64 {
    if f == s || !fast.is_finite() || !slow.is_finite() || slow == 0.0 {
        return percent_oscillator::<false>(fast, slow);
    }
    let high = if f.exponent() > s.exponent() { f } else { s };
    let numerator = high.convert(fast, f);
    let base = high.convert(slow, s);
    if numerator.is_finite() && base.is_finite() {
        percent_oscillator::<false>(numerator, base)
    } else {
        ((f.to_wide(fast) / s.to_wide(slow)).value() - 1.0) * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppo_refuses_a_scale_on_its_identity_stage() {
        let ppo = RecursivePpo::new(1, 2, 1).unwrap();
        let mut state = ppo.initial(2, 0).unwrap();
        assert!(ppo.admits(&state));
        let fast_scale = state.len() - 2 * ScalePower::WORDS;
        state[fast_scale..fast_scale + ScalePower::WORDS]
            .copy_from_slice(&ScalePower::from_exponent(512).encode());
        let mut next = vec![42.0; state.len()];
        assert!(!ppo.admits(&state));
        assert!(ppo.step(0.0, 0, &state, &mut next).is_none());
        assert_eq!(next, vec![42.0; state.len()]);
    }

    #[test]
    fn ppo_projects_a_denominator_below_the_numerator_units() {
        let scale = ScalePower::from_exponent(2048);
        assert_eq!(read(1.0, 1.0, ScalePower::PLAIN, scale), f64::INFINITY);
    }

    #[test]
    fn ppo_preserves_subnormal_denominator_rounding_to_min_positive() {
        let scale = ScalePower::from_exponent(512);
        let fast = f64::MIN_POSITIVE - f64::from_bits(1);
        let slow = 2.0_f64.powi(-510) - 2.0_f64.powi(-563);
        let got = read(fast, slow, ScalePower::PLAIN, scale);
        let expected = ((2.0_f64.powi(-510) - 2.0_f64.powi(-562)) - slow) / slow * 100.0;
        assert_eq!(got.to_bits(), expected.to_bits());
    }

    #[test]
    fn ppo_pass_allocates_nothing_on_stage_oom() {
        use volas_core::{MaterializationPlan, MemoryBudget, VolasError};

        let ppo = RecursivePpo::new(4, 6, 1).unwrap();
        let data: Vec<f64> = (0..1024).map(|i| 100.0 + i as f64).collect();
        let mut budget = MemoryBudget::with_cap(Some(12_000));
        let mut plan = MaterializationPlan::new("ppo oom test", data.len());
        let scratch = plan.push_workspace(0, 12_000);
        let mut scope = budget.scope();
        let (admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, scratch).unwrap();
        let mut states = crate::pass::States::try_with_workspace(vec![], 0, Some(workspace)).unwrap();
        let out = ppo.pass(&data, 0, false, &mut states);
        assert_eq!(out.capacity(), 0, "OOM error path must not allocate a fallback Vec");
        assert!(matches!(states.take_error(), Err(VolasError::Memory(_))));
        admitted.finish();
    }
}
