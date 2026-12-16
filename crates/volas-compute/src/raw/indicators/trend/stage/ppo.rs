//! The two recursive price averages used only by the percentage oscillator.
//! Standalone and period-bank MAs still publish values in their own price units.

use super::super::generic::percent_oscillator_rows;
use super::super::kama::{kama_seed_scaled, kama_step_one_scaled, kama_step_plain};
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
        crate::admission::validate_period(fast).ok()?;
        crate::admission::validate_period(slow).ok()?;
        if fast.max(slow) == 1 {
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
        if self.slow.kind().is_kama() && data.iter().copied().any(near_decay) {
            return self.wide_pass(data, origin, workspace);
        }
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
        if origin.checked_add(data.len()).is_none()
            || !self.fast.can_capture(data.len())
            || !self.slow.can_capture(data.len())
        {
            return Ok(out);
        }
        let mut fast = PpoLeg::new(self.fast, workspace, out_bytes)?;
        let mut slow = PpoLeg::new(self.slow, workspace, out_bytes + fast.allocated_bytes())?;
        let live = out_bytes + fast.allocated_bytes() + slow.allocated_bytes();
        let spill = crate::admission::admit_wide_spill(data.len(), workspace, live)?;
        let spill_error = |_| crate::admission::spill_error(workspace, "PPO stage recovery");
        for (&price, output) in data.iter().zip(&mut out) {
            let Some(a) = fast.preview(price, &spill).map_err(spill_error)? else { continue; };
            let Some(b) = slow.preview(price, &spill).map_err(spill_error)? else { continue; };
            let Some(value) = project(self.fast, a.result(), self.slow, b.result(), price) else { continue; };
            fast.commit(a, price);
            slow.commit(b, price);
            *output = value;
        }
        Ok(out)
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
        let Some(a) = preview_words(self.fast, input, fast, f, n_fast, spill)? else { return Ok(None); };
        let Some(b) = preview_words(self.slow, input, slow, s, n_slow, spill)? else { return Ok(None); };
        let Some(value) = project(self.fast, a.result(), self.slow, b.result(), input) else { return Ok(None); };
        a.write(self.fast, fast, n_fast, input);
        b.write(self.slow, slow, n_slow, input);
        let mut scales = next_scales.chunks_exact_mut(ScalePower::WORDS);
        for (stage, scale) in [(self.fast, a.scale), (self.slow, b.scale)] {
            if !has_own_scale(stage) {
                scales.next().unwrap().copy_from_slice(&scale.encode());
            }
        }
        Ok(Some(value))
    }
}

const HEAD_WORDS: usize = 1 + MAMA_STATE_LEN;

struct LegUpdate {
    words: [f64; HEAD_WORDS],
    head_len: usize,
    value: f64,
    scale: ScalePower,
}

impl LegUpdate {
    fn result(&self) -> (f64, ScalePower, &[f64]) {
        (self.value, self.scale, &self.words[..self.head_len])
    }

    fn write(&self, stage: MaStage, previous: &[f64], next: &mut [f64], input: f64) {
        if crate::missing::is_nan(input) {
            next.copy_from_slice(previous);
        } else {
            let (own, tail) = next.split_at_mut(self.head_len);
            own.copy_from_slice(&self.words[..self.head_len]);
            let previous = &previous[self.head_len..];
            tail[..previous.len() - 1].copy_from_slice(&previous[1..]);
            tail[previous.len() - 1] = input;
            debug_assert_eq!(next.len(), stage.state_len());
        }
    }
}

/// A mirrored price ring gives the ordinary seed and the adaptive transition
/// contiguous views with only two writes per observation.
struct PpoLeg {
    stage: MaStage,
    kind: RecursiveKind,
    prices: Vec<f64>,
    head: usize,
    own: [f64; HEAD_WORDS],
    scale: ScalePower,
    finite_tail: bool,
}

impl PpoLeg {
    fn new(stage: MaStage, workspace: &AdmittedWorkspace, resident: u128) -> VolasResult<Self> {
        let MaKind::Recursive(kind) = stage.kind else { unreachable!("recursive PPO stage"); };
        let prices = if stage.period == 1 {
            Vec::new()
        } else {
            let span = kind.seed_len(stage.period).checked_add(2)
                .and_then(|span| span.checked_mul(2))
                .ok_or_else(|| volas_core::materialization::capacity_overflow("PPO price tail"))?;
            crate::pass::alloc_filled(workspace, span, 0.0, resident)?
        };
        Ok(Self {
            stage, kind, prices, head: 0, own: [0.0; HEAD_WORDS],
            scale: ScalePower::PLAIN, finite_tail: true,
        })
    }

    fn allocated_bytes(&self) -> u128 {
        self.prices.capacity() as u128 * size_of::<f64>() as u128
    }

    fn preview(&mut self, input: f64, spill: &SpillBudget) -> Result<Option<LegUpdate>, SpillExhausted> {
        let own = &self.own[..1 + self.kind.kernel_len()];
        let Some(count) = self.kind.admit_own(self.stage.period, own) else { return Ok(None); };
        if !self.finite_tail || !admits_scale(self.stage, self.kind, count, self.scale) {
            return Ok(None);
        }
        let span = self.prices.len() / 2;
        if span == 0 || crate::missing::is_nan(input) {
            return advance_leg(self.stage, self.kind, count, own, &[], input, self.scale, spill,
                |next| self.kind.advance(self.stage.period, count, own, &[input], next, spill));
        }

        // The scratch slot belongs to neither the currently admitted price
        // tail nor the cursor. A declined preview can leave its bits there.
        let newest = (self.head + span - 1) % span;
        self.prices[newest] = input;
        self.prices[newest + span] = input;
        #[cfg(volas_test_work)]
        volas_numeric::exact::work::count_work(2);
        let previous = &self.prices[self.head..self.head + span - 1];
        let tail = &self.prices[self.head + 1..self.head + span];
        advance_leg(self.stage, self.kind, count, own, previous, input, self.scale, spill,
            |next| self.kind.advance(self.stage.period, count, own, tail, next, spill))
    }

    fn commit(&mut self, update: LegUpdate, input: f64) {
        if !crate::missing::is_nan(input) {
            if !self.prices.is_empty() {
                self.head = (self.head + 1) % (self.prices.len() / 2);
            }
            self.finite_tail = input.is_finite();
            self.own = update.words;
            self.scale = update.scale;
        }
    }
}

fn has_own_scale(stage: MaStage) -> bool {
    matches!(stage.kind, MaKind::Recursive(RecursiveKind::Mama))
}

fn admits_scale(stage: MaStage, kind: RecursiveKind, count: usize, scale: ScalePower) -> bool {
    if stage.period == 1 || count != kind.seed_len(stage.period) {
        return scale == ScalePower::PLAIN;
    }
    kind == RecursiveKind::Mama || scale.is_decay()
        || (kind != RecursiveKind::Kama && scale == ScalePower::LOWERED)
}

fn admits_stage(stage: MaStage, state: &[f64], scale: ScalePower) -> bool {
    let MaKind::Recursive(kind) = stage.kind else { return false; };
    stage.admits_chained(state) && kind.seen(stage.period, state[0])
        .is_some_and(|count| admits_scale(stage, kind, count, scale))
}

fn preview_words(
    stage: MaStage, input: f64, previous: &[f64], scale: ScalePower, scratch: &mut [f64],
    spill: &SpillBudget,
) -> Result<Option<LegUpdate>, SpillExhausted> {
    let MaKind::Recursive(kind) = stage.kind else { return Ok(None); };
    if !admits_stage(stage, previous, scale) { return Ok(None); }
    let head_len = 1 + kind.kernel_len();
    let (own, prior) = previous.split_at(head_len);
    let count = own[0] as usize;
    let seed = kind.seed_len(stage.period);
    advance_leg(stage, kind, count, own, prior, input, scale, spill, |next| {
        if count + 1 < seed || kind.is_ema_identity(stage.period) || count >= seed
        {
            return kind.advance(stage.period, count, own, &[input], next, spill);
        }
        let mut small = [0.0; 64];
        let tail = if prior.len() <= small.len() {
            &mut small[..prior.len()]
        } else {
            &mut scratch[head_len..]
        };
        tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
        tail[prior.len() - 1] = input;
        kind.advance(stage.period, count, own, tail, next, spill)
    })
}

/// Advance arithmetic independently of the storage used for the price history.
#[allow(clippy::too_many_arguments)]
fn advance_leg(
    stage: MaStage, kind: RecursiveKind, count: usize, own: &[f64], prior: &[f64],
    input: f64, scale: ScalePower, spill: &SpillBudget,
    plain: impl FnOnce(&mut [f64]) -> Result<Option<f64>, SpillExhausted>,
) -> Result<Option<LegUpdate>, SpillExhausted> {
    let mut words = [0.0; HEAD_WORDS];
    let next = &mut words[..own.len()];
    let seed = kind.seed_len(stage.period);
    let result = if crate::missing::is_nan(input) {
        next.copy_from_slice(own);
        Some((f64::NAN, scale))
    } else if count + 1 < seed || stage.period == 1 {
        plain(next)?.map(|value| (value, scale))
    } else if kind == RecursiveKind::Mama {
        advance_mama(count, input, own, prior, next)
    } else if kind == RecursiveKind::Kama {
        if scale == ScalePower::PLAIN && ScalePower::ordinary_input(input) {
            let (prices, state) = if count < seed {
                (&prior[2..], None)
            } else {
                (&prior[1..], Some(&own[1..]))
            };
            next[0] = seed as f64;
            kama_step_plain(prices, input, state, &mut next[1..], spill)?.map(|value| (value, scale))
        } else {
            let recovered = if count < seed {
                kama_seed_scaled(&prior[2..], input, (&mut next[1..]).try_into().unwrap(), spill)?
            } else {
                kama_step_one_scaled(&prior[1..], input, &own[1..], scale, &mut next[1..], spill)?
            };
            next[0] = seed as f64;
            recovered
        }
    } else if count < seed {
        let warmup = &prior[2..];
        if near_decay(input) || warmup.iter().copied().any(near_decay) {
            next[0] = seed as f64;
            stage.seed_wide_ppo(kind, warmup, input, &mut next[1..], spill)?
        } else {
            plain(next)?.map(|value| (value, scale))
        }
    } else {
        let mut carried = [0.0; 6];
        if kind == RecursiveKind::Ema {
            let Some(ema) = stage.ema_activity(own) else { return Ok(None); };
            carried[0] = ema.value();
        } else {
            carried[..kind.kernel_len()].copy_from_slice(&own[1..]);
        }
        let mut carry = ScaledState::scaled(carried, scale);
        carry.adopt_scale(carry.decay_step_scale(&[input]), &[input]);
        let desired = carry.scale();
        if desired == ScalePower::PLAIN && scale == desired {
            plain(next)?.map(|value| (value, scale))
        } else {
            let mut converted = [0.0; 7];
            let converted = &mut converted[..own.len()];
            converted.copy_from_slice(own);
            if kind == RecursiveKind::Ema {
                if stage.rebase_ema(converted, scale, desired).is_none() { return Ok(None); }
            } else {
                converted[1..].copy_from_slice(&carry.words()[..kind.kernel_len()]);
            }
            kind.advance(stage.period, count, converted, &[desired.input(input)], next, spill)?
                .map(|value| (value, desired))
        }
    };
    Ok(result.map(|(value, scale)| LegUpdate { words, head_len: own.len(), value, scale }))
}

fn advance_mama(
    count: usize, input: f64, own: &[f64], prior: &[f64], next: &mut [f64],
) -> Option<(f64, ScalePower)> {
    let seed = MAMA_LOOKBACK + 1;
    let mut prices = [0.0; MAMA_LOOKBACK + 2];
    let result = if count < seed {
        let prices: &mut [f64; MAMA_LOOKBACK + 1] = (&mut prices[..seed]).try_into().unwrap();
        prices[..MAMA_LOOKBACK].copy_from_slice(&prior[2..]);
        prices[MAMA_LOOKBACK] = input;
        mama_seed_scaled(prices, 0.5, 0.05, (&mut next[1..]).try_into().unwrap())
    } else {
        prices[..seed].copy_from_slice(&prior[1..]);
        prices[seed] = input;
        mama_step_one_scaled(&prices, 0.5, 0.05, seed, &own[1..], &mut next[1..])?
    };
    next[0] = seed as f64;
    Some(result)
}

fn project(
    fast_stage: MaStage, (fast, f, fast_words): (f64, ScalePower, &[f64]),
    slow_stage: MaStage, (slow, s, slow_words): (f64, ScalePower, &[f64]), input: f64,
) -> Option<f64> {
    if !(fast.is_infinite() || slow.is_infinite()) {
        return Some(read(fast, slow, f, s));
    }
    if fast.is_nan() || slow.is_nan() {
        return Some(f64::NAN);
    }
    if !input.is_finite() {
        return None;
    }
    let admit = |stage: MaStage, words: &[f64]| {
        let MaKind::Recursive(kind) = stage.kind else { return false; };
        kind.admit_own(stage.period, words).is_some()
    };
    if !admit(fast_stage, fast_words) || !admit(slow_stage, slow_words) {
        return None;
    }
    let wf = fast_stage.read_wide_admitted(fast_words, fast) * f.to_wide(1.0);
    let ws = slow_stage.read_wide_admitted(slow_words, slow) * s.to_wide(1.0);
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
        let mut state = vec![0.0; ppo.state_len()];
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

    #[cfg(volas_test_work)]
    #[test]
    fn wide_ema_ppo_uses_constant_tail_work_after_seeding() {
        use crate::raw::codec_test_support::workspace;
        use crate::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
        use volas_core::Column;
        use volas_numeric::exact::work::measure_work;

        const ROWS: usize = 768;
        let storage = workspace();
        let prices: Vec<_> = (0..ROWS).map(|row| (100.0 + row as f64) * 2.0_f64.powi(-920)).collect();
        let input = Column::f64(prices.clone());
        for period in [32, 256] {
            let ppo = RecursivePpo::new(2, period, 1).unwrap();
            let codec = IndicatorCodec::new(IndicatorKernel::RecursivePpo(ppo), Default::default()).unwrap();
            let (output, visits) = measure_work(4 * ROWS, || ppo.pass(&prices, 0, false, &storage).unwrap());
            assert_eq!(visits, 4 * ROWS);
            assert!(output[period - 2].is_nan());
            let expected = |row: usize| {
                let fast = 100.0 + row as f64 - 0.5;
                let slow = 100.0 + row as f64 - (period - 1) as f64 / 2.0;
                (fast - slow) / slow * 100.0
            };
            for row in [period - 1, ROWS - 1] {
                assert!((output[row] - expected(row)).abs() < 1e-12);
            }
            let mut state = codec.capture(&[&input], 0, 0..period, &storage).unwrap();
            let mut words = vec![0.0; state.word_len()];
            codec.write_words(&state, &mut words).unwrap();
            state = codec.restore(&words, &storage).unwrap();
            let outcome = codec.advance_row(
                &mut state, period, &[Some(prices[period])], codec.clock(), &storage,
            ).unwrap();
            let StepOutcome::Value(Some(actual)) = outcome else { panic!("{outcome:?}"); };
            assert!((actual - expected(period)).abs() < 1e-12);
        }
    }
}
