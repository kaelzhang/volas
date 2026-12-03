//! Binary units for recursive values that are only observed through a ratio.
//!
//! A group changes units before an EMA or Wilder step can round a decaying
//! value to a subnormal. Independently decaying groups keep independent units,
//! and their consumer combines them before rounding to float64.

use super::{Scaled, LOWER};
use volas_core::float::{shift, Wide};

const EDGE: f64 = f64::from_bits((1023 - 900) << 52);
const BLOCK: i32 = 512;
const HEADROOM: f64 = f64::from_bits((1023 + 900) << 52);
const GROUP_LIMIT: f64 = f64::from_bits((1023 + 900 - BLOCK as u64) << 52);

#[inline(always)]
pub(crate) fn near_decay(value: f64) -> bool {
    let magnitude = value.abs().to_bits();
    magnitude.wrapping_sub(1) < EDGE.to_bits() - 1
}

#[inline]
pub(crate) fn peak(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |peak, value| peak.max(value.abs()))
}

/// A positive exponent means the stored word is larger than the physical
/// value by that power of two. Zero is ordinary price units.
///
/// Scales legitimately exceed the single-`f64` exponent range (~2099 bits) on
/// long flat/zero runs because self-ratios (TRIX, TSI, SMI, Mass Index) and
/// paired-scale ratios (KCW, PPO) cancel their common decay to stay finite.
/// Admission and growth therefore share the `i32` block ceiling (`0..=i32::MAX`
/// multiples of `BLOCK`); `volas_core::float::shift` owns the O(1) saturation
/// bound when projecting back to `f64`, and `Wide` carries an `i64` exponent.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DecayScale(i32);

impl DecayScale {
    pub(crate) const PLAIN: Self = Self(0);

    /// A nonnegative EMA with non-unit weight is at least one quarter of
    /// its previous value at each step. This reserves two bits per row,
    /// before the next check, for a plain loop over a whole span.
    pub(crate) const SPAN: usize = 64;

    #[inline]
    pub(crate) fn within_span(value: f64) -> bool {
        value.is_finite()
            && value >= f64::from_bits((1023 - 900 + 2 * Self::SPAN as u64) << 52)
    }


    #[inline]
    pub(crate) fn decode(word: f64) -> Option<Self> {
        let power = word as i32;
        (word == f64::from(power) && power >= 0 && power % BLOCK == 0).then_some(Self(power))
    }

    pub(crate) fn word(self) -> f64 {
        f64::from(self.0)
    }

    /// Called before the step with the peak of the live recurrence in its
    /// current units and the next homogeneous input in price units.
    #[inline(always)]
    pub(crate) fn ordinary_input(input: f64) -> bool {
        input.abs() >= EDGE
    }

    #[inline]
    pub(crate) fn for_step(self, carried: f64, input: f64) -> Self {
        self.for_group(carried, false, input)
    }

    /// A signed stage may cancel a slow mode and decay faster than its peers.
    /// Lift it with its group whenever the larger stages have enough headroom.
    #[inline]
    pub(crate) fn for_group(self, carried: f64, small_stage: bool, input: f64) -> Self {
        if Self::ordinary_input(input) {
            return Self::PLAIN;
        }
        let input_at_scale = self.input(input).abs();
        if input_at_scale >= HEADROOM {
            return Self(BLOCK);
        }
        let admitted = carried.max(input_at_scale);
        if (near_decay(admitted) || small_stage && admitted < GROUP_LIMIT) && self.0 <= i32::MAX - BLOCK {
            Self(self.0 + BLOCK)
        } else {
            self
        }
    }

    #[inline]
    pub(crate) fn input(self, value: f64) -> f64 {
        self.convert(value, Self::PLAIN)
    }

    #[inline]
    pub(crate) fn convert(self, value: f64, from: Self) -> f64 {
        if self == from || value == 0.0 || !value.is_finite() {
            value
        } else {
            shift(value, self.0 - from.0)
        }
    }

    pub(crate) fn wide(self, value: f64) -> Wide {
        Wide::new(value, -self.0)
    }
}

/// A homogeneous cascade with the existing upper-range recovery and a joint
/// lower-range scale. Its final word encodes either ordinary units, the
/// upper-range marker, or the positive power used by `DecayScale`.
pub(crate) struct RatioState<const N: usize> {
    stages: Scaled<N>,
    scale: DecayScale,
}

impl<const N: usize> RatioState<N> {
    pub(crate) const WORDS: usize = N + 1;

    pub(crate) fn plain(words: [f64; N]) -> Self {
        Self::scaled(words, DecayScale::PLAIN)
    }

    pub(crate) fn scaled(words: [f64; N], scale: DecayScale) -> Self {
        Self { stages: Scaled::plain(words), scale }
    }

    pub(crate) fn lowered(words: [f64; N]) -> Self {
        Self { stages: Scaled::lowered(words), scale: DecayScale::PLAIN }
    }

    pub(crate) fn from_state(state: &[f64]) -> Option<Self> {
        let words = *state.first_chunk::<N>()?;
        let scale = *state.get(N)?;
        if scale == 1.0 {
            Some(Self::lowered(words))
        } else {
            Some(Self::scaled(words, DecayScale::decode(scale)?))
        }
    }

    pub(crate) fn words(&self) -> [f64; N] {
        self.stages.words
    }

    pub(crate) fn write_state(&self, rest: &[f64], next: &mut [f64]) {
        self.stages.write_state(rest, next);
        if self.scale != DecayScale::PLAIN {
            next[N] = self.scale.word();
        }
    }

    pub(crate) fn state_with(&self, rest: &[f64]) -> Vec<f64> {
        let mut state = vec![0.0; Self::WORDS + rest.len()];
        self.write_state(rest, &mut state);
        state
    }

    #[inline]
    pub(crate) fn advance(
        &mut self,
        input: f64,
        lowered_input: impl Fn() -> f64,
        step: impl Fn([f64; N], f64) -> [f64; N],
    ) {
        if !self.stages.lowered {
            let next = if DecayScale::ordinary_input(input) {
                DecayScale::PLAIN
            } else {
                let stages = &self.stages.words;
                self.scale.for_group(peak(stages), stages.iter().copied().any(near_decay), input)
            };
            if next != self.scale {
                self.stages.words = self.stages.words.map(|word| next.convert(word, self.scale));
                self.scale = next;
            }
        }
        if self.scale == DecayScale::PLAIN {
            self.stages.advance(|words, units| step(words, if units == LOWER { lowered_input() } else { input }));
        } else {
            self.stages.words = step(self.stages.words, self.scale.input(input));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DecayScale;

    #[test]
    fn convert_saturates_f64_max_to_signed_zero_past_2098_bits() {
        let scale = DecayScale::decode(2560.0).unwrap();
        assert_eq!(DecayScale::PLAIN.convert(f64::MAX, scale).to_bits(), 0.0_f64.to_bits());
        assert_eq!(DecayScale::PLAIN.convert(-f64::MAX, scale).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn wide_at_max_decay_scale_keeps_relative_ratios_exact() {
        let max = DecayScale::decode(2_147_483_136.0).unwrap();
        assert_eq!(
            max.wide(2.0_f64.powi(-800)).div(max.wide(2.0_f64.powi(-600))).value(),
            2.0_f64.powi(-200),
        );
        assert!(max.for_group(2.0_f64.powi(-950), false, 0.0) == max);
    }
}
