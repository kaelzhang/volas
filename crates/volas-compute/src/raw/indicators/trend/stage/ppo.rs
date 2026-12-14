//! The two recursive price averages used only by the percentage oscillator.
//! Standalone and period-bank MAs still publish values in their own price units.

use super::super::generic::percent_oscillator_rows;
use super::super::kama::{kama_seed_scaled, kama_step_one_scaled, KAMA_STATE};
use super::super::{oscillator_order, percent_oscillator};
use super::{MaKind, MaStage, RecursiveKind};
use crate::raw::indicators::hilbert::{
    mama_decay_scale, mama_seed_scaled, mama_step_one_scaled, MAMA_LOOKBACK, MAMA_STATE_LEN,
};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result as VolasResult;
use volas_numeric::{SpillBudget, SpillExhausted};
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
        if fast.min(slow) == 0 || fast.max(slow) == 1 {
            return None;
        }
        let ((fp, _), (sp, sm)) = oscillator_order((fast, matype), (slow, matype));
        let slow = MaStage::new(sp, sm)?;
        if !matches!(slow.kind(), MaKind::Recursive(_)) {
            return None;
        }
        let fast = if fp == 1 {
            MaStage::ema(1)
        } else {
            MaStage::from_kind(fp, slow.kind())?
        };
        Some(Self { fast, slow })
    }

    pub(crate) fn lookback(self) -> usize {
        self.fast.lookback().max(self.slow.lookback())
    }

    /// Evaluate the two recursive stages admitted under `workspace`.
    pub(crate) fn pass(
        self,
        data: &[f64],
        origin: usize,
        bounded: bool,
        workspace: &AdmittedWorkspace,
    ) -> VolasResult<Vec<f64>> {
        let Some(mut fast) = self.fast.pass(data, workspace)? else {
            return crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0);
        };
        let Some(slow) = self
            .slow
            .pass(data, &workspace.with_resident(fast.capacity() as u128 * 8))?
        else {
            return crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0);
        };
        if self.needs_wide(data, &fast, &slow) {
            drop((fast, slow));
            return self.wide_pass(data, origin, workspace);
        }
        percent_oscillator_rows(&mut fast, &slow, bounded);
        Ok(fast)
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
    fn wide_pass(
        self,
        data: &[f64],
        origin: usize,
        workspace: &AdmittedWorkspace,
    ) -> VolasResult<Vec<f64>> {
        let mut out = crate::pass::alloc_filled(workspace, data.len(), f64::NAN, 0)?;
        let out_bytes = out.capacity() as u128 * size_of::<f64>() as u128;
        let Some((mut state, mut next)) = self.buffers(data.len(), origin, workspace, out_bytes)? else {
            return Ok(out);
        };
        let live = out_bytes + (state.capacity() as u128 + next.capacity() as u128) * size_of::<f64>() as u128;
        let spill = crate::admission::admit_wide_spill(data.len(), workspace, live)?;
        for (offset, &input) in data.iter().enumerate() {
            let value = self.step(input, origin + offset, &state, &mut next, &spill)
                .map_err(|_| crate::admission::spill_error(workspace, "PPO stage recovery"))?;
            if let Some(value) = value {
                out[offset] = value;
                std::mem::swap(&mut state, &mut next);
            }
        }
        Ok(out)
    }

    /// Capture over all rows under the caller's workspace.
    pub fn state(self, data: &[f64], origin: usize, workspace: &AdmittedWorkspace) -> VolasResult<Option<Vec<f64>>> {
        let Some((mut state, mut next)) = self.buffers(data.len(), origin, workspace, 0)? else {
            return Ok(None);
        };
        let live = (state.capacity() as u128 + next.capacity() as u128) * size_of::<f64>() as u128;
        let spill = crate::admission::admit_wide_spill(data.len(), workspace, live)?;
        for (offset, &input) in data.iter().enumerate() {
            if self.step(input, origin + offset, &state, &mut next, &spill)
                .map_err(|_| crate::admission::spill_error(workspace, "PPO stage recovery"))?
                .is_none()
            {
                return Ok(None);
            }
            std::mem::swap(&mut state, &mut next);
        }
        Ok(Some(state))
    }

    fn buffers(
        self, rows: usize, origin: usize, workspace: &AdmittedWorkspace, resident: u128,
    ) -> VolasResult<Option<(Vec<f64>, Vec<f64>)>> {
        if origin.checked_add(rows).is_none() || !self.fast.can_capture(rows) || !self.slow.can_capture(rows) {
            return Ok(None);
        }
        // Recursive MA state and the plain scale both have an all-zero initial encoding.
        let width = self.state_len();
        workspace.check(rows, resident + 2 * width as u128 * size_of::<f64>() as u128)?;
        let state = crate::pass::alloc_filled(workspace, width, 0.0, resident)?;
        let resident = resident + state.capacity() as u128 * size_of::<f64>() as u128;
        let next = crate::pass::alloc_filled(workspace, width, 0.0, resident)?;
        Ok(Some((state, next)))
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
    pub fn step(
        self, input: f64, row: usize, state: &[f64], next: &mut [f64], spill: &SpillBudget,
    ) -> Result<Option<f64>, SpillExhausted> {
        if row == usize::MAX || next.len() != state.len() {
            return Ok(None);
        }
        let Some((fast, slow, [f, s])) = self.parts(state) else { return Ok(None); };
        let (n_fast, rest) = next.split_at_mut(fast.len());
        let (n_slow, next_scales) = rest.split_at_mut(slow.len());
        let mut run_slow = |fast_val: f64, f_scale: ScalePower| {
            Ok(advance(self.slow, (row, input), slow, s, n_slow, spill, None)?
                .map(|(slow_val, _, s_scale, _)| (fast_val, slow_val, f_scale, s_scale)))
        };
        let Some((fast_val, slow_val, f, s)) =
            advance(self.fast, (row, input), fast, f, n_fast, spill, Some(&mut run_slow))?
        else {
            return Ok(None);
        };
        let value = if fast_val.is_infinite() || slow_val.is_infinite() {
            let Some(value) = read_overshoot(
                self.fast, n_fast, fast_val, f, self.slow, n_slow, slow_val, s,
            ) else { return Ok(None); };
            value
        } else {
            read(fast_val, slow_val, f, s)
        };
        let mut scales = next_scales.chunks_exact_mut(ScalePower::WORDS);
        for (stage, scale) in [(self.fast, f), (self.slow, s)] {
            if !has_own_scale(stage) {
                // parts has already validated the number of scale words.
                scales.next().unwrap().copy_from_slice(&scale.encode());
            }
        }
        Ok(Some(value))
    }
}

type Advanced = Result<Option<(f64, f64, ScalePower, ScalePower)>, SpillExhausted>;
type After<'a> = Option<&'a mut dyn FnMut(f64, ScalePower) -> Advanced>;

#[inline(always)]
fn finish(value: f64, scale: ScalePower, after: After<'_>) -> Advanced {
    match after {
        Some(f) => f(value, scale),
        None => Ok(Some((value, 0.0, scale, scale))),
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
    (row, input): (usize, f64),
    state: &[f64],
    scale: ScalePower,
    next: &mut [f64],
    spill: &SpillBudget,
    after: After<'_>,
) -> Advanced {
    let MaKind::Recursive(kind) = stage.kind else {
        return Ok(None);
    };
    if !admits_stage(stage, state, scale) {
        return Ok(None);
    }
    if stage.period == 1 {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            spill,
            |value| finish(value, scale, after),
        );
    }
    if kind == RecursiveKind::Kama {
        return advance_kama(stage, (row, input), state, scale, next, spill, after);
    }
    if kind == RecursiveKind::Mama {
        return advance_mama(stage, (row, input), state, scale, next, spill, after);
    }
    let seed = kind.seed_len(stage.period);
    let Some(count) = kind.seen(stage.period, state[0]) else { return Ok(None); };
    if crate::missing::is_nan(input) || count + 1 < seed {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            spill,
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
                spill,
                |value| finish(value, scale, after),
            );
        }
        let mut staged = [0.0; 7];
        let staged = &mut staged[..own.len()];
        let Some((value, desired)) = stage.seed_wide_ppo(kind, warmup, input, &mut staged[1..]) else { return Ok(None); };
        staged[0] = seed as f64;
        let Some(result) = finish(value, desired, after)? else { return Ok(None); };
        write_stage(next, staged, prior, input);
        return Ok(Some(result));
    }
    let mut words = [0.0; 6];
    if kind == RecursiveKind::Ema {
        let Some(ema) = stage.ema_activity(state) else { return Ok(None); };
        words[0] = ema.value();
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
            spill,
            |value| finish(value, scale, after),
        );
    }
    let mut converted = [0.0; 7];
    let converted = &mut converted[..own.len()];
    converted.copy_from_slice(own);
    if kind == RecursiveKind::Ema {
        if stage.rebase_ema(converted, scale, desired).is_none() { return Ok(None); }
    } else {
        converted[1..].copy_from_slice(&carry.words()[..kind.kernel_len()]);
    }
    let mut staged = [0.0; 7];
    let staged = &mut staged[..own.len()];
    let Some(value) = kind.advance(stage.period, count, converted, &[desired.input(input)], staged, spill)?
    else { return Ok(None); };
    let Some(result) = finish(value, desired, after)? else { return Ok(None); };
    write_stage(next, staged, prior, input);
    Ok(Some(result))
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
    (row, input): (usize, f64),
    state: &[f64],
    scale: ScalePower,
    next: &mut [f64],
    spill: &SpillBudget,
    after: After<'_>,
) -> Advanced {
    let seed = RecursiveKind::Kama.seed_len(stage.period);
    let Some(count) = RecursiveKind::Kama.seen(stage.period, state[0]) else { return Ok(None); };
    if crate::missing::is_nan(input) {
        let Some(result) = finish(f64::NAN, scale, after)? else { return Ok(None); };
        next.copy_from_slice(state);
        return Ok(Some(result));
    }
    if count + 1 < seed || (scale == ScalePower::PLAIN && ScalePower::ordinary_input(input)) {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            spill,
            |value| finish(value, scale, after),
        );
    }
    let head_len = 1 + KAMA_STATE;
    let (own, prior) = state.split_at(head_len);
    let mut staged = [0.0; 1 + KAMA_STATE];
    let recovered = if count < seed {
        kama_seed_scaled(&prior[2..], input, (&mut staged[1..]).try_into().unwrap(), spill)?
    } else {
        kama_step_one_scaled(&prior[1..], input, &own[1..], scale, &mut staged[1..], spill)?
    };
    let Some((value, next_scale)) = recovered else { return Ok(None); };
    staged[0] = seed as f64;
    let Some(result) = finish(value, next_scale, after)? else { return Ok(None); };
    let (head, tail) = next.split_at_mut(head_len);
    head.copy_from_slice(&staged);
    tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
    tail[prior.len() - 1] = input;
    Ok(Some(result))
}

#[inline(never)]
fn advance_mama(
    stage: MaStage,
    (row, input): (usize, f64),
    state: &[f64],
    scale: ScalePower,
    next: &mut [f64],
    spill: &SpillBudget,
    after: After<'_>,
) -> Advanced {
    let seed = MAMA_LOOKBACK + 1;
    let Some(count) = RecursiveKind::Mama.seen(stage.period, state[0]) else { return Ok(None); };
    if crate::missing::is_nan(input) {
        let Some(result) = finish(f64::NAN, scale, after)? else { return Ok(None); };
        next.copy_from_slice(state);
        return Ok(Some(result));
    }
    if count + 1 < seed {
        return stage.step_then(
            row,
            |_| input,
            state,
            next,
            spill,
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
        let Some(recovered) = mama_step_one_scaled(&prices, 0.5, 0.05, seed, &own[1..], &mut staged[1..])
        else { return Ok(None); };
        recovered
    };
    staged[0] = seed as f64;
    let Some(result) = finish(value, next_scale, after)? else { return Ok(None); };
    let (head, tail) = next.split_at_mut(head_len);
    head.copy_from_slice(&staged);
    tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
    tail[prior.len() - 1] = input;
    Ok(Some(result))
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
        let workspace = crate::raw::codec_test_support::workspace();
        let (mut state, _) = ppo.buffers(2, 0, &workspace, 0).unwrap().unwrap();
        assert!(ppo.admits(&state));
        let fast_scale = state.len() - 2 * ScalePower::WORDS;
        state[fast_scale..fast_scale + ScalePower::WORDS]
            .copy_from_slice(&ScalePower::from_exponent(512).encode());
        let mut next = vec![42.0; state.len()];
        assert!(!ppo.admits(&state));
        assert!(ppo.step(0.0, 0, &state, &mut next, &SpillBudget::new(0)).unwrap().is_none());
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
        let out = ppo.pass(&data, 0, false, &workspace);
        assert!(matches!(out, Err(VolasError::Memory(_))));
        admitted.finish();
    }
}
