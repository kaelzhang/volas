//! The two recursive price averages used only by the percentage oscillator.
//! Standalone and period-bank MAs still publish values in their own price units.

use crate::pass::StateSink;
use crate::range::decay::{DecayScale, Magnitude, near_decay};
use super::{MaKind, MaStage};
use super::super::{oscillator_order, percent_oscillator, percent_oscillator_in_place};

/// The PPO of two EMA-family stages whose decays can leave the price range.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct RecursivePpo {
    fast: MaStage,
    slow: MaStage,
}

impl RecursivePpo {
    /// Other MA types keep the ordinary oscillator composition.
    pub fn new(fast: usize, slow: usize, matype: usize) -> Option<Self> {
        if !matches!(matype, 1 | 3 | 4 | 8) || fast.min(slow) == 0 || fast.max(slow) == 1 {
            return None;
        }
        let ((fp, fm), (sp, sm)) = oscillator_order((fast, matype), (slow, matype));
        let fast = if fp == 1 { MaStage::ema(1) } else { MaStage::new(fp, fm)? };
        Some(Self { fast, slow: MaStage::new(sp, sm)? })
    }

    /// Evaluate and publish the same two stages used by continuation.
    pub fn pass(self, data: &[f64], origin: usize, bounded: bool, states: &mut impl StateSink) -> Vec<f64> {
        let (mut f, mut s) = (states.child(), states.child());
        let Some(mut fast) = self.fast.pass(data, origin, &mut f) else { return vec![f64::NAN; data.len()]; };
        let Some(slow) = self.slow.pass(data, origin, &mut s) else { return vec![f64::NAN; data.len()]; };
        if data.iter().chain(&fast).chain(&slow).copied().any(near_decay) {
            return self.wide_pass(data, origin, states);
        }
        states.compose(data.len(), &[&f, &s], |_, out| out.extend([0.0, 0.0]));
        percent_oscillator_in_place(&mut fast, &slow, bounded);
        fast
    }

    #[cold]
    #[inline(never)]
    fn wide_pass(self, data: &[f64], origin: usize, states: &mut impl StateSink) -> Vec<f64> {
        let Some(mut state) = self.initial(data.len(), origin) else { return vec![f64::NAN; data.len()]; };
        let mut next = state.clone();
        data.iter().enumerate().map(|(row, &x)| {
            let value = self.step(x, row + origin, &state, &mut next).expect("PPO stages");
            states.record(row, data.len(), |out| out.extend_from_slice(&next));
            std::mem::swap(&mut state, &mut next);
            value
        }).collect()
    }

    /// Capture over all rows already admitted for this stage.
    pub fn state(self, data: &[f64], origin: usize) -> Option<Vec<f64>> {
        crate::guard::state_after(self.initial(data.len(), origin)?, data.len(), |row, state, next| {
            self.step(data[row], row.checked_add(origin)?, state, next)
        })
    }

    fn initial(self, rows: usize, origin: usize) -> Option<Vec<f64>> {
        let mut state = self.fast.initial(rows, origin)?;
        state.extend(self.slow.initial(rows, origin)?);
        state.extend([0.0, 0.0]);
        Some(state)
    }

    /// Admit both stage layouts and the scale words of a persisted PPO state.
    pub fn admits(self, state: &[f64]) -> bool {
        self.parts(state).is_some_and(|(fast, slow, [f, _])| {
            self.fast.admits_chained(fast) && self.slow.admits_chained(slow)
                && (self.fast.period != 1 || f == DecayScale::PLAIN)
        })
    }

    fn parts(self, state: &[f64]) -> Option<(&[f64], &[f64], [DecayScale; 2])> {
        let lf = self.fast.state_len();
        let ls = self.slow.state_len();
        let (fast, rest) = state.split_at_checked(lf)?;
        let (slow, scales) = rest.split_at_checked(ls)?;
        let &[f, s] = scales else { return None; };
        Some((fast, slow, [DecayScale::decode(f)?, DecayScale::decode(s)?]))
    }

    /// Continue one row, including both the price stages and their output ratio.
    pub fn step(self, input: f64, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
        let (fast, slow, [f, s]) = self.parts(state)?;
        if next.len() != state.len() { return None; }
        let (n_fast, rest) = next.split_at_mut(fast.len());
        let (n_slow, next_scales) = rest.split_at_mut(slow.len());
        let (fast, f) = advance(self.fast, row, input, fast, f, n_fast)?;
        let (slow, s) = advance(self.slow, row, input, slow, s, n_slow)?;
        next_scales.copy_from_slice(&[f.word(), s.word()]);
        Some(read(fast, slow, f, s))
    }
}

fn advance(
    stage: MaStage, row: usize, input: f64, state: &[f64], scale: DecayScale, next: &mut [f64],
) -> Option<(f64, DecayScale)> {
    let MaKind::Recursive(kind) = stage.kind else { return None; };
    if stage.period == 1 {
        if scale != DecayScale::PLAIN { return None; }
        return Some((stage.step(row, |_| input, state, next)?, scale));
    }
    if scale == DecayScale::PLAIN && DecayScale::ordinary_input(input) {
        return Some((stage.step(row, |_| input, state, next)?, scale));
    }
    let count = kind.seen(stage.period, state[0])?;
    if crate::missing::is_missing(input) {
        next.copy_from_slice(state);
        return Some((f64::NAN, scale));
    }
    let relevant = if count == kind.seed_len(stage.period) { &state[1..1 + kind.kernel_len()] } else { &state[1..] };
    let desired = scale.for_step(Magnitude::peak(relevant), Magnitude::of(input));
    if desired == scale {
        return Some((stage.step(row, |_| scale.input(input), state, next)?, scale));
    }
    advance_scaled(stage, row, input, state, scale, desired, next)
}

#[cold]
#[inline(never)]
fn advance_scaled(
    stage: MaStage, row: usize, input: f64, state: &[f64], scale: DecayScale, desired: DecayScale, next: &mut [f64],
) -> Option<(f64, DecayScale)> {
    let mut converted = state.to_vec();
    for value in &mut converted[1..] {
        *value = desired.convert(*value, scale);
    }
    Some((stage.step(row, |_| desired.input(input), &converted, next)?, desired))
}

#[inline]
fn read(fast: f64, slow: f64, f: DecayScale, s: DecayScale) -> f64 {
    if f == s || !fast.is_finite() || !slow.is_finite() || slow == 0.0 {
        return percent_oscillator::<false>(fast, slow);
    }
    let high = if f.word() > s.word() { f } else { s };
    let numerator = high.convert(fast, f);
    let base = high.convert(slow, s);
    if numerator.is_finite() && base.is_finite() {
        percent_oscillator::<false>(numerator, base)
    } else {
        (f.wide(fast).div(s.wide(slow)).value() - 1.0) * 100.0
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
        let fast_scale = state.len() - 2;
        state[fast_scale] = 512.0;
        let mut next = vec![42.0; state.len()];
        assert!(!ppo.admits(&state));
        assert!(ppo.step(0.0, 0, &state, &mut next).is_none());
        assert_eq!(next, vec![42.0; state.len()]);
    }

    #[test]
    fn ppo_projects_a_denominator_below_the_numerator_units() {
        let scale = DecayScale::decode(2048.0).unwrap();
        assert_eq!(read(1.0, 1.0, DecayScale::PLAIN, scale), f64::INFINITY);
    }

    #[test]
    fn ppo_preserves_subnormal_denominator_rounding_to_min_positive() {
        let scale = DecayScale::decode(512.0).unwrap();
        let fast = f64::MIN_POSITIVE - f64::from_bits(1);
        let slow = 2.0_f64.powi(-510) - 2.0_f64.powi(-563);
        let got = read(fast, slow, DecayScale::PLAIN, scale);
        let expected = ((2.0_f64.powi(-510) - 2.0_f64.powi(-562)) - slow) / slow * 100.0;
        assert_eq!(got.to_bits(), expected.to_bits());
    }
}
