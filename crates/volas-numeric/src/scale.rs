//! Causal binary scales for recursive state and homogeneous calculations.

use crate::ieee::{DECAY_EDGE, near_decay, shift_wide_exp};
use crate::state_words::{HALF_WORDS, decode_u64, encode_u64};
use crate::wide::Wide;

mod decay;
use decay::decay_units;
pub use decay::wide_ema_seed;

const BLOCK: i32 = 512;
const HEADROOM: f64 = f64::from_bits((1023 + 900) << 52);
const GROUP_LIMIT: f64 = f64::from_bits((1023 + 900 - BLOCK as u64) << 52);

/// A non-negative float magnitude (`|x|`), constructed only from absolute
/// values so scale selection cannot confuse a negative state with a smaller
/// non-negative magnitude.
#[derive(Clone, Copy)]
pub struct Magnitude(f64);

impl Magnitude {
    pub const ZERO: Self = Self(0.0);

    #[inline(always)]
    pub fn of(value: f64) -> Self {
        Self(value.abs())
    }

    #[inline]
    pub fn peak(values: &[f64]) -> Self {
        Self(values.iter().fold(0.0_f64, |peak, value| peak.max(value.abs())))
    }

    #[inline(always)]
    pub fn value(self) -> f64 { self.0 }

    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    #[inline(always)]
    pub fn is_ordinary(self) -> bool {
        self.0 >= DECAY_EDGE
    }
}

/// A positive exponent means the stored word is larger than the physical
/// value by that power of two. Zero keeps the input units.
///
/// Scales legitimately exceed the single-`f64` exponent range (~2099 bits) on
/// long runs of zero inputs. Ratios of values with a common decay remain
/// representable because the common scaling cancels.
/// The exponent ceiling reserves headroom above 512 bits of growth per
/// exactly representable row position, including the seed and arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScalePower(i64);

impl ScalePower {
    pub const PLAIN: Self = Self(0);
    pub const BLOCK: i32 = BLOCK;
    const FINE_BLOCK: i64 = 16;
    const FINE_MIN: i64 = 2 * BLOCK as i64;
    pub const LOWER_BITS: i32 = -64;
    pub const LOWERED: Self = Self(Self::LOWER_BITS as i64);
    pub const RAISED: Self = Self(64);
    pub const WORDS: usize = HALF_WORDS;
    pub const MAX_EXPONENT: i64 = (1_i64 << 62) + 4096;

    /// Construct the binary units for an exponent within the arithmetic bound.
    #[inline(always)]
    pub const fn from_exponent(power: i64) -> Self {
        assert!(power.unsigned_abs() <= Self::MAX_EXPONENT as u64);
        Self(power)
    }

    #[inline(always)]
    pub fn is_plain(self) -> bool {
        self == Self::PLAIN
    }

    #[inline(always)]
    pub fn is_upper_range(self) -> bool {
        self.is_plain() || self == Self::LOWERED
    }

    #[inline(always)]
    pub fn is_decay(self) -> bool {
        self.0 >= 0 && self.0 % i64::from(BLOCK) == 0
    }

    /// Whether this is a whole or finer decay block. The dedicated price lift
    /// remains a separate encoding in callers that carry it.
    #[inline(always)]
    pub fn is_fine_decay(self) -> bool {
        self.is_decay() || (self.0 >= Self::FINE_MIN && self.0 % Self::FINE_BLOCK == 0)
    }

    #[inline(always)]
    pub const fn exponent(self) -> i64 {
        self.0
    }

    /// A nonnegative EMA with non-unit weight is at least one quarter of
    /// its previous value at each step. This reserves two bits per row,
    /// before the next check, for a plain loop over a whole span.
    pub const SPAN: usize = 64;

    #[inline]
    pub fn within_span(value: f64) -> bool {
        value.is_finite()
            && value >= f64::from_bits((1023 - 900 + 2 * Self::SPAN as u64) << 52)
    }


    /// Decode the low and high 32-bit halves of a signed exponent.
    #[inline]
    pub fn decode(words: &[f64]) -> Option<Self> {
        let power = decode_u64(<[f64; HALF_WORDS]>::try_from(words).ok()?)? as i64;
        (power.unsigned_abs() <= Self::MAX_EXPONENT as u64).then_some(Self(power))
    }

    pub fn encode(self) -> [f64; Self::WORDS] {
        encode_u64(self.0 as u64)
    }

    /// Called before the step with the peak of the live recurrence in its
    /// current units and the next homogeneous input in its original units.
    #[inline(always)]
    pub fn ordinary_input(input: f64) -> bool {
        Magnitude::of(input).is_ordinary()
    }

    #[inline]
    pub fn for_step(self, carried: Magnitude, input: Magnitude) -> Self {
        if self == Self::LOWERED {
            if carried.value().max(self.input(input.value())) < BACK { Self::PLAIN } else { self }
        } else {
            self.for_group(carried, false, input)
        }
    }

    /// A signed stage may cancel a slow mode and decay faster than its peers.
    /// Lift it with its group whenever the larger stages have enough headroom.
    #[inline]
    pub fn for_group(self, carried: Magnitude, small_stage: bool, input: Magnitude) -> Self {
        if input.is_ordinary() {
            return Self::PLAIN;
        }
        let input_at_scale = self.input(input.0);
        if input_at_scale >= HEADROOM {
            return Self(i64::from(BLOCK));
        }
        let admitted = carried.0.max(input_at_scale);
        if (near_decay(admitted) || small_stage && admitted < GROUP_LIMIT) && self.0 <= Self::MAX_EXPONENT - i64::from(BLOCK) {
            Self(self.0 + i64::from(BLOCK))
        } else {
            self
        }
    }

    /// Scale decision for a multi-channel group sharing one binary unit: even
    /// when the peak channel is ordinary, a smaller nonzero channel below the
    /// decay edge lifts the group whenever the peak has headroom.
    #[inline]
    pub fn for_channels(self, carried: Magnitude, small_stage: bool, values: &[f64]) -> Self {
        let input = Magnitude::peak(values);
        let small_raw = values.iter().copied().any(near_decay);
        if input.is_ordinary() && !small_raw {
            return Self::PLAIN;
        }
        let input_at_scale = self.input(input.0);
        if input_at_scale >= HEADROOM {
            return if input.0 < GROUP_LIMIT { Self(i64::from(BLOCK)) } else { Self::PLAIN };
        }
        let small_input = values.iter().any(|&v| near_decay(self.input(v)));
        let admitted = carried.0.max(input_at_scale);
        if (near_decay(admitted) || (small_stage || small_input) && admitted < GROUP_LIMIT)
            && self.0 <= Self::MAX_EXPONENT - i64::from(BLOCK)
        {
            Self(self.0 + i64::from(BLOCK))
        } else {
            self
        }
    }

    #[inline]
    pub fn input(self, value: f64) -> f64 {
        self.convert(value, Self::PLAIN)
    }

    #[inline]
    pub fn convert(self, value: f64, from: Self) -> f64 {
        if self == from || value == 0.0 || !value.is_finite() {
            value
        } else {
            #[cfg(any(test, feature = "test-work"))]
            work::count(1);
            let delta = self.0.saturating_sub(from.0);
            match delta {
                -64 => lower(value),
                64 => raise(value),
                _ => shift_wide_exp(value, delta),
            }
        }
    }

    #[inline(always)]
    pub fn unscale(self, stored: f64) -> f64 {
        Self::PLAIN.convert(stored, self)
    }

    pub fn to_wide(self, value: f64) -> Wide {
        Wide::new(value, -self.0)
    }

    pub fn ratio(num: f64, num_scale: Self, den: f64, den_scale: Self) -> Wide {
        num_scale.to_wide(num) / den_scale.to_wide(den)
    }
}

pub fn rescale_slice(words: &mut [f64], from: ScalePower, to: ScalePower) {
    if from != to {
        for word in words {
            *word = to.convert(*word, from);
        }
    }
}

/// `2⁻⁶⁴` and `2⁶⁴`, the powers used by [`lower`], [`raise`], [`ScaledState`] and [`rescaled`].
pub const LOWER: f64 = f64::from_bits((1023 - 64) << 52);
const RAISE: f64 = f64::from_bits((1023 + 64) << 52);

/// The lowered magnitude below which [`ScaledState`] values are carried plainly again.
const BACK: f64 = f64::from_bits((1023 + 958) << 52);

/// `x` lowered by `2⁶⁴` — exactly, unless it is below `2⁻⁹⁵⁸` — for a value formed
/// from rows whose plain sums left the range; [`raise`] scales a result back.
#[inline(always)]
pub fn lower(x: f64) -> f64 {
    x * LOWER
}

/// `x` raised by `2⁶⁴`, the inverse of [`lower`].
#[inline(always)]
pub fn raise(x: f64) -> f64 {
    x * RAISE
}

/// Homogeneous values carried through a recurrence whose operands are finite
/// but whose intermediate results may pass
/// `1.8e308` and come back. They are carried plainly while every one is a number; from a
/// step whose plain values left the range they are carried lowered by `2⁶⁴` together
/// ([`lower`]), and raised again once every lowered value is below `2⁹⁵⁸` (its plain
/// value below `2¹⁰²²`). Each step rounds as unbounded arithmetic would (a lowered
/// operand below `2⁻⁹⁵⁸` aside, negligible beside values that passed the range), so a
/// plain value is the plain recursion's, bit for bit, wherever that held — at every
/// magnitude down to the subnormals — and a value is infinite only where it is itself
/// past the range. The carried state is the `N` words and the scale ([`ScaledState::state`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledState<const N: usize> {
    words: [f64; N],
    scale: ScalePower,
}

impl<const N: usize> ScaledState<N> {
    /// The number of state words: the `N` values and the scale.
    pub const WORDS: usize = N + ScalePower::WORDS;

    /// Values carried plainly.
    #[inline(always)]
    pub fn plain(values: [f64; N]) -> Self {
        ScaledState { words: values, scale: ScalePower::PLAIN }
    }

    /// Values carried lowered by `2⁶⁴`: `lowered` is already formed in that scale.
    pub fn scaled(words: [f64; N], scale: ScalePower) -> Self {
        Self { words, scale }
    }

    #[inline(always)]
    pub fn words(&self) -> [f64; N] {
        self.words
    }

    #[inline(always)]
    pub fn scale(&self) -> ScalePower {
        self.scale
    }

    pub fn rescale_to(&mut self, desired: ScalePower) {
        rescale_slice(&mut self.words, self.scale, desired);
        self.scale = desired;
    }

    /// Change units only when every carried float can make the round trip exactly.
    pub fn try_rescale_to(&mut self, desired: ScalePower) -> bool {
        self.try_rescale_with_undo(desired).is_some()
    }

    /// Rescale all channels exactly and return the former state for exchange.
    /// An unrepresentable channel leaves every carried word and the scale intact.
    pub fn try_rescale_with_undo(&mut self, desired: ScalePower) -> Option<Self> {
        let words = self.words.map(|word| desired.convert(word, self.scale));
        if words.iter().zip(self.words).any(|(&scaled, original)| {
            self.scale.convert(scaled, desired).to_bits() != original.to_bits()
        }) {
            return None;
        }
        Some(std::mem::replace(self, Self::scaled(words, desired)))
    }

    /// Reset to plain positive zero and return the state at the previous endpoint.
    pub fn reset_with_undo(&mut self) -> Self {
        std::mem::replace(self, Self::plain([0.0; N]))
    }

    /// Exchange the carried bits and units with a saved endpoint.
    pub fn swap(&mut self, saved: &mut Self) {
        std::mem::swap(self, saved);
    }

    /// Read every activity in physical units without a binary64 projection.
    pub fn wide_values(&self) -> [Wide; N] {
        self.words.map(|word| self.scale.to_wide(word))
    }

    /// Choose common units from the seeded activities, after their warm-up
    /// sums and weights have been evaluated in an extended exponent range.
    pub fn from_wide_decay(words: [Wide; N]) -> Self {
        let scale = decay_units(ScalePower::PLAIN, words, false);
        Self::scaled(words.map(|w| w.at(-scale.exponent())), scale)
    }

    /// The binary exponent of `x` as stored in these units; `None` for a zero or a
    /// non-finite `x`.
    fn stored_exponent(&self, x: f64) -> Option<i64> {
        Wide::of(x).exponent().map(|e| e.saturating_add(self.scale.exponent()))
    }

    /// Adopt `desired` units: forced when an input cannot be carried at the
    /// current units, otherwise only when every carried word makes the round trip.
    pub fn adopt_scale(&mut self, desired: ScalePower, input: &[f64]) {
        if desired == self.scale {
            return;
        }
        if input.iter().any(|&x| self.input_exceeds_scale(x)) {
            self.rescale_to(desired);
        } else {
            self.try_rescale_to(desired);
        }
    }

    /// Write exactly one state frame without allocating or modifying a wrong-size output.
    pub fn encode_into(&self, out: &mut [f64]) -> bool {
        if out.len() != Self::WORDS {
            return false;
        }
        self.write_state(out);
        true
    }

    /// Restore exactly one state frame, including raw IEEE words and their bits.
    pub fn decode(words: &[f64]) -> Option<Self> {
        if words.len() != Self::WORDS {
            return None;
        }
        Self::from_state_in::<false>(words)
    }

    pub fn to_vec(&self) -> Vec<f64> {
        self.state_with(&[])
    }

    pub fn from_nonneg_state(state: &[f64]) -> Option<Self> {
        Self::from_nonneg_state_in::<true>(state)
    }

    /// Advance a decaying cascade, preserving headroom at either end of the exponent range.
    #[inline]
    pub fn advance_decay(
        &mut self,
        input: f64,
        lowered_input: impl Fn() -> f64,
        step: impl Fn([f64; N], f64) -> [f64; N],
    ) {
        if self.scale != ScalePower::LOWERED {
            let mag = Magnitude::of(input);
            let desired = if mag.is_ordinary() {
                ScalePower::PLAIN
            } else {
                self.scale.for_group(Magnitude::peak(&self.words), self.words.iter().copied().any(near_decay), mag)
            };
            if desired != self.scale {
                self.rescale_to(desired);
            }
        }
        if self.scale.is_plain() || self.scale == ScalePower::LOWERED {
            self.advance(|words, units| step(words, if units == LOWER { lowered_input() } else { input }));
        } else {
            self.words = step(self.words, self.scale.input(input));
        }
    }

    /// Whether the carried words are currently lowered by `2⁶⁴`.
    #[inline(always)]
    pub fn is_lowered(&self) -> bool {
        self.scale == ScalePower::LOWERED
    }

    /// One step: the next values `next(prev, scale)` from the values as carried and the
    /// scale (`1` or `2⁻⁶⁴`) the step forms its new operands at. A plain step whose
    /// values are not all numbers, from values that are, is taken again lowered.
    #[inline(always)]
    pub fn advance(&mut self, next: impl Fn([f64; N], f64) -> [f64; N]) {
        if self.scale == ScalePower::LOWERED {
            return self.advance_lowered(&next);
        }
        let values = next(self.words, 1.0);
        if values.iter().all(|v| v.is_finite()) {
            self.words = values;
        } else {
            self.leave(values, &next);
        }
    }

    /// A plain step whose values `values` are not all numbers.
    #[cold]
    #[inline(never)]
    fn leave(&mut self, values: [f64; N], next: &impl Fn([f64; N], f64) -> [f64; N]) {
        if self.words.iter().all(|w| w.is_finite()) {
            self.words = next(self.words.map(lower), LOWER);
            self.scale = ScalePower::LOWERED;
        } else {
            self.words = values;
        }
    }

    #[cold]
    #[inline(never)]
    fn advance_lowered(&mut self, next: &impl Fn([f64; N], f64) -> [f64; N]) {
        self.words = next(self.words, LOWER);
        if self.words.iter().all(|w| w.abs() < BACK) {
            self.words = self.words.map(raise);
            self.scale = ScalePower::PLAIN;
        }
    }

    /// The values (infinite where one is past the range).
    #[inline(always)]
    pub fn values(&self) -> [f64; N] {
        if self.scale.is_plain() { self.words } else { self.words.map(|x| self.scale.unscale(x)) }
    }

    /// A function `f` of degree 1 of the values (a difference of two), read at their
    /// scale: the lowered values' `f` raised, so only a result itself past the range is
    /// infinite.
    #[inline(always)]
    pub fn read(&self, f: impl Fn([f64; N]) -> f64) -> f64 {
        self.scale.unscale(f(self.words))
    }

    /// Read a scale-free expression directly from the carried values. The second
    /// argument tells a reader whether a threshold must use the lowered scale.
    #[inline(always)]
    pub fn read_scale_free<T>(&self, read: impl FnOnce([f64; N], bool) -> T) -> T {
        read(self.words, self.scale == ScalePower::LOWERED)
    }

    /// Read a scale-invariant function directly from the carried values.
    #[inline(always)]
    pub fn read_unitless(&self, f: impl Fn([f64; N]) -> f64) -> f64 {
        f(self.words)
    }

    /// A new term may force a shared scale change even after its old carry
    /// has decayed below the range that the new input can share.
    pub fn input_exceeds_scale(&self, input: f64) -> bool {
        !self.scale.is_upper_range()
            && (input.is_infinite() || self.stored_exponent(input).is_some_and(|e| e > 1023))
    }

    /// Append the state words: the values as carried, then their binary scale.
    pub fn state(&self, out: &mut Vec<f64>) {
        out.extend_from_slice(&self.words);
        out.extend_from_slice(&self.scale.encode());
    }

    /// The state words followed by `rest` — a kernel's carried state.
    pub fn state_with(&self, rest: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(Self::WORDS + rest.len());
        self.state(&mut out);
        out.extend_from_slice(rest);
        out
    }

    /// Write the state words followed by `rest` into `next` (exactly that long).
    pub fn write_state(&self, next: &mut [f64]) {
        let (words, scale) = next.split_at_mut(N);
        words.copy_from_slice(&self.words);
        scale.copy_from_slice(&self.scale.encode());
    }

    /// Encode this scaled group followed by another part of the caller's state.
    pub fn write_state_with(&self, rest: &[f64], next: &mut [f64]) {
        let (words, suffix) = next.split_at_mut(Self::WORDS);
        self.write_state(words);
        suffix.copy_from_slice(rest);
    }

    /// The values a state written by [`ScaledState::state`] carries, from its first
    /// [`ScaledState::WORDS`] words, followed by the encoded binary scale.
    /// `COMPLETE = true` requires finite words; `COMPLETE = false` admits raw IEEE words.
    pub fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let words = *state.first_chunk::<N>()?;
        if COMPLETE && words.iter().any(|w| !w.is_finite()) {
            return None;
        }
        Some(Self::scaled(words, ScalePower::decode(state.get(N..Self::WORDS)?)?))
    }

    /// Complete-domain [`from_state_in`](Self::from_state_in): every carried word is finite.
    pub fn from_state(state: &[f64]) -> Option<Self> {
        Self::from_state_in::<true>(state)
    }

    /// [`from_state_in`](Self::from_state_in) for non-negative carried quantities (Wilder DM/TR,
    /// RSI gains/losses). Raw mode (`COMPLETE = false`) admits `+inf` and `NaN` while rejecting
    /// negative values including `-inf`.
    pub fn from_nonneg_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let scaled = Self::from_state_in::<COMPLETE>(state)?;
        scaled.words.iter().all(|&w| w >= 0.0 || (!COMPLETE && w.is_nan())).then_some(scaled)
    }

    /// [`from_state_in`](Self::from_state_in) allowing raw/unbounded IEEE words while still
    /// validating the encoded binary scale.
    pub fn from_upper_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        Self::from_state_in::<COMPLETE>(state).filter(|s| s.scale.is_upper_range())
    }

    /// Admit a nonnegative group that only carries upper-range scaling.
    pub fn from_nonneg_upper_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        Self::from_nonneg_state_in::<COMPLETE>(state).filter(|s| s.scale.is_upper_range())
    }

    /// Admit a group whose nonzero positive power advances in decay blocks.
    pub fn from_decay_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        Self::from_state_in::<COMPLETE>(state).filter(|s| s.scale == ScalePower::LOWERED || s.scale.is_decay())
    }
}


/// A running total of finite terms
/// whose total may pass `1.8e308` and come back ([`ScaledState`]).
pub type Total = ScaledState<1>;

impl ScaledState<1> {
    /// The total of one term.
    #[inline(always)]
    pub fn of(term: f64) -> Self {
        ScaledState::plain([term])
    }

    /// Add a term.
    #[inline(always)]
    pub fn add(&mut self, term: f64) {
        self.advance(|[total], scale| [total + term * scale]);
    }

    /// The total plus a term.
    #[inline(always)]
    pub fn plus(mut self, term: f64) -> Self {
        self.add(term);
        self
    }

    /// The total.
    #[inline(always)]
    pub fn value(&self) -> f64 {
        self.values()[0]
    }
}

/// A running total's batch pass over rows `0..n`: `out[0]` is `first`, `out[i]`
/// that plus the terms of rows `1..=i`, and the [`Total`] as of the last row. The pass
/// sums the `plain` terms as they are; an overflow on the way leaves an infinity or a
/// NaN in the sum for good, so only where the last total is not a number is it run again
/// on a [`Total`], each row adding its term by `tested` — the same values and state
/// wherever the plain sum held.
#[inline(always)]
pub fn totals(n: usize, first: f64, bounded: bool, plain: impl Fn(usize) -> f64, tested: impl Fn(&mut Total, usize)) -> (Vec<f64>, Total) {
    if n == 0 {
        return (Vec::new(), Total::of(first));
    }
    let mut out = Vec::with_capacity(n);
    let mut acc = first;
    out.push(acc);
    out.extend((1..n).map(|i| {
        acc += plain(i);
        acc
    }));
    if bounded || acc.is_finite() {
        return (out, Total::of(acc));
    }
    totals_tested(out, first, tested)
}

#[cold]
#[inline(never)]
fn totals_tested(mut out: Vec<f64>, first: f64, tested: impl Fn(&mut Total, usize)) -> (Vec<f64>, Total) {
    let mut acc = Total::of(first);
    for (i, o) in out.iter_mut().enumerate().skip(1) {
        tested(&mut acc, i);
        *o = acc.value();
    }
    (out, acc)
}

/// The value of a homogeneous composition `f` (of `degree` in its `reads`) whose plain
/// arithmetic was not finite: where every read is finite the arithmetic left the range
/// although the result need not — it is computed from the reads scaled into range
/// ([`rescaled`]); a non-finite read keeps its IEEE value `f(reads)` (the missing rule
/// of the caller decides what it means). Out of line: called only where the plain
/// value is not finite.
#[cold]
#[inline(never)]
pub fn widened<const K: usize>(reads: [f64; K], degree: i32, f: impl Fn([f64; K]) -> f64) -> f64 {
    if reads.iter().all(|x| x.is_finite()) { rescaled(reads, degree, f) } else { f(reads) }
}

/// The value of a homogeneous composition `f` of finite `reads` whose arithmetic left
/// the range although its result need not: `f` of the reads scaled by `2⁻⁶⁴` (an exact
/// scaling, every finite read stays finite and far from overflow), scaled back by its
/// `degree`. A read below `2⁻⁹⁵⁸` loses bits there, but it is negligible beside a read
/// large enough to overflow. Only a result that itself exceeds the range is infinite.
pub fn rescaled<const K: usize>(reads: [f64; K], degree: i32, f: impl Fn([f64; K]) -> f64) -> f64 {
    let back = if degree < 0 { LOWER } else { RAISE };
    (0..degree.unsigned_abs()).fold(f(reads.map(|x| x * LOWER)), |v, _| v * back)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_scale_exactly_across_range_boundary() {
        let mut total = Total::of(f64::MAX);
        total.add(f64::MAX);
        assert_eq!(total.value(), f64::INFINITY);
        let mut state = Vec::new();
        total.state(&mut state);
        assert_eq!(&state[1..], &ScalePower::LOWERED.encode());
        let total = Total::from_state(&state).unwrap().plus(-f64::MAX);
        assert_eq!(total.value(), f64::MAX);
        // back below the range's top it is carried plainly again, its tiny terms exact
        let total = total.plus(-f64::MAX).plus(5e-324);
        assert_eq!((total.value(), total.values()), (5e-324, [5e-324]));
        let mut state = Vec::new();
        total.state(&mut state);
        assert_eq!(state, [5e-324, 0.0, 0.0]);
        assert_eq!(Total::of(-0.0).value().to_bits(), (-0.0f64).to_bits());
        // a missing term stays missing at either scale
        assert!(Total::of(1.0).plus(f64::NAN).value().is_nan());
    }

    #[test]
    fn a_composition_past_the_range_is_formed_scaled_into_it() {
        let mean = |[a, b]: [f64; 2]| (a + b) / 2.0;
        assert_eq!(widened([f64::MAX, f64::MAX], 1, mean), f64::MAX);
        assert!(widened([f64::INFINITY, 1.0], 1, mean).is_infinite());
        assert!(widened([f64::NAN, 1.0], 1, mean).is_nan());
        assert_eq!(widened([f64::MAX, f64::MAX], 0, |[a, b]| (a + b) / (a + b)), 1.0);
        // a degree below zero scales back down
        assert_eq!(rescaled([2.0, 6.0], -1, |[a, b]| 1.0 / (a + b)), 0.125);
        assert_eq!(raise(lower(3.0)), 3.0);
    }
}

#[cfg(test)]
mod power_tests {
    use super::{Magnitude, ScalePower};

    #[test]
    fn long_decay_lifts_past_the_former_exponent_limit() {
        let last = ScalePower::from_exponent(2_147_483_136);
        let next = last.for_group(Magnitude::of(2.0_f64.powi(-950)), false, Magnitude::ZERO);
        assert_ne!(next, last);
        assert_eq!(next.convert(2.0_f64.powi(-950), last), 2.0_f64.powi(-438));
    }

    #[test]
    fn convert_saturates_f64_max_to_signed_zero_past_2098_bits() {
        let scale = ScalePower::from_exponent(2560);
        assert_eq!(ScalePower::PLAIN.convert(f64::MAX, scale).to_bits(), 0.0_f64.to_bits());
        assert_eq!(ScalePower::PLAIN.convert(-f64::MAX, scale).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn wide_at_max_decay_scale_keeps_relative_ratios_exact() {
        let max = ScalePower::from_exponent(ScalePower::MAX_EXPONENT);
        assert_eq!(
            (max.to_wide(2.0_f64.powi(-800)) / max.to_wide(2.0_f64.powi(-600))).value(),
            2.0_f64.powi(-200),
        );
        assert!(max.for_group(Magnitude::of(2.0_f64.powi(-950)), false, Magnitude::ZERO) == max);
    }

    #[test]
    fn negative_carried_magnitude_prevents_spurious_scale_lift() {
        let scale = ScalePower::PLAIN.for_step(Magnitude::of(-2.0_f64.powi(600)), Magnitude::of(2.0_f64.powi(-1000)));
        assert!(scale == ScalePower::PLAIN);
    }

    #[test]
    fn channel_scale_lifts_tiny_residual_when_peak_has_headroom_and_drops_when_not() {
        let q = f64::from_bits(1);
        let lifted = ScalePower::PLAIN.for_channels(Magnitude::ZERO, false, &[-q, 2.0_f64.powi(-800)]);
        assert!(lifted == ScalePower::from_exponent(512));
        let high = ScalePower::from_exponent(2048);
        assert!(high.for_channels(Magnitude::ZERO, false, &[-q, 2.0_f64.powi(-800)]) == lifted);
        assert!(lifted.for_channels(Magnitude::ZERO, false, &[-q, 2.0_f64.powi(500)]) == ScalePower::PLAIN);
        assert!(lifted.for_channels(Magnitude::ZERO, false, &[1.0, 2.0]) == ScalePower::PLAIN);
    }

}

#[doc(hidden)]
#[cfg(any(test, feature = "test-work"))]
pub mod work {
    thread_local! {
        static WORK: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn count(ops: usize) {
        WORK.with(|work| {
            if let Some((used, limit)) = work.get() {
                let used = used + ops;
                assert!(used <= limit, "{used} decay conversions exceed limit {limit}");
                work.set(Some((used, limit)));
            }
        });
    }

    pub fn run_counted<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
        WORK.set(Some((0, limit)));
        let out = f();
        let (used, _) = WORK.replace(None).unwrap();
        (out, used)
    }

}

#[cfg(test)]
mod state_tests {
    use super::*;

    #[test]
    fn binary_codec_rejects_nonintegral_and_out_of_range_words() {
        for word in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.5, 4294967296.0, -1.0] {
            assert_eq!(ScalePower::decode(&[word, 0.0]), None);
            assert_eq!(ScalePower::decode(&[0.0, word]), None);
        }
        for exp in [i64::MIN, -ScalePower::MAX_EXPONENT - 1, ScalePower::MAX_EXPONENT + 1, i64::MAX] {
            assert_eq!(ScalePower::decode(&encode_u64(exp as u64)), None);
        }
        for exp in [-ScalePower::MAX_EXPONENT, i64::from(i32::MIN), -64, 0, 512,
            i64::from(i32::MAX), ScalePower::MAX_EXPONENT] {
            let scale = ScalePower::from_exponent(exp);
            assert_eq!(ScalePower::decode(&scale.encode()), Some(scale));
        }
    }

    #[test]
    fn state_round_trip_preserves_exponent_and_subnormal_sign() {
        let state = ScaledState::scaled([1.0, -0.0], ScalePower::RAISED);
        let mut words = [0.0; ScaledState::<2>::WORDS + 1];
        state.write_state_with(&[9.0], &mut words);
        assert_eq!(words[ScaledState::<2>::WORDS], 9.0);
        let saved = ScaledState::<2>::from_nonneg_state(&words[..ScaledState::<2>::WORDS]).unwrap();
        assert_eq!(state, saved);
        assert_eq!(saved.words()[1].to_bits(), (-0.0_f64).to_bits());
        assert!(ScaledState::<2>::from_upper_state_in::<true>(&words[..ScaledState::<2>::WORDS]).is_none());
        assert!(ScaledState::<2>::from_nonneg_upper_state_in::<true>(&words[..ScaledState::<2>::WORDS]).is_none());
        assert!(ScaledState::<2>::from_decay_state_in::<true>(&words[..ScaledState::<2>::WORDS]).is_none());
        assert_eq!(saved.read(|[a, b]| a + b), 2.0_f64.powi(-64));
        assert_eq!(saved.read_unitless(|[a, _]| a), 1.0);
        assert_eq!(saved.read_scale_free(|words, lowered| (words, lowered)), ([1.0, -0.0], false));
        assert_eq!(saved.to_vec(), words[..ScaledState::<2>::WORDS]);
    }

    #[test]
    fn a_snapshot_preserves_deep_decay_and_raw_ieee_bits() {
        let scale = ScalePower::from_exponent((1_i64 << 62) - 512);
        let nan = f64::from_bits(0xfff8_0000_0000_0042);
        let initial = ScaledState::scaled([f64::from_bits(1), -0.0, nan], scale);
        let mut saved = [0.0; ScaledState::<3>::WORDS];
        assert!(!initial.encode_into(&mut saved[1..]));
        assert_eq!(saved, [0.0; ScaledState::<3>::WORDS]);
        assert!(initial.encode_into(&mut saved));
        assert!(ScaledState::<3>::decode(&saved[1..]).is_none());
        let mut restored = ScaledState::<3>::decode(&saved).unwrap();
        assert_eq!(restored.words().map(f64::to_bits), initial.words().map(f64::to_bits));
        assert_eq!(restored.wide_values()[0].parts(), (1.0, -scale.exponent() - 1074));
        assert_eq!(restored.values()[0].to_bits(), 0);
        assert!(!restored.try_rescale_to(ScalePower::PLAIN));
        assert_eq!(restored.scale(), scale);
        assert_eq!(restored.words().map(f64::to_bits), initial.words().map(f64::to_bits));
        assert!(restored.try_rescale_to(ScalePower::from_exponent(scale.exponent() + 512)));
        assert_eq!(restored.wide_values()[0].parts(), initial.wide_values()[0].parts());
    }

    #[test]
    fn lifting_and_resetting_can_be_exchanged_without_projecting_carried_bits() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0017);
        let initial = ScaledState::plain([f64::from_bits(1), -0.0, nan]);
        let bits = |state: ScaledState<3>| {
            let mut words = [0.0; ScaledState::<3>::WORDS];
            assert!(state.encode_into(&mut words));
            words.map(f64::to_bits)
        };
        let mut state = initial;
        let lifted = ScalePower::from_exponent(512);
        let mut prior = state.try_rescale_with_undo(lifted).unwrap();
        assert_eq!(state.words().map(f64::to_bits), [2.0_f64.powi(-562).to_bits(), (-0.0_f64).to_bits(), nan.to_bits()]);
        let after_lift = bits(state);
        state.swap(&mut prior);
        assert_eq!(bits(state), bits(initial));
        state.swap(&mut prior);
        assert_eq!(bits(state), after_lift);
        let mut reset = state.reset_with_undo();
        assert_eq!(bits(state), [0; ScaledState::<3>::WORDS]);
        state.swap(&mut reset);
        assert_eq!(bits(state), after_lift);
        state.swap(&mut reset);
        assert_eq!(bits(state), [0; ScaledState::<3>::WORDS]);
    }

    #[test]
    fn a_lifting_overflow_leaves_the_other_channels_untouched() {
        let mut state = ScaledState::plain([f64::from_bits(1), f64::MAX]);
        assert!(state.try_rescale_with_undo(ScalePower::from_exponent(512)).is_none());
        assert!(state.scale().is_plain());
        assert_eq!(state.words().map(f64::to_bits), [1, f64::MAX.to_bits()]);
    }

    #[test]
    fn complete_state_rejects_ieee_words_that_raw_state_can_carry() {
        let words = [f64::NAN, f64::INFINITY, 0.0, 0.0];
        assert!(ScaledState::<2>::from_state(&words).is_none());
        assert!(ScaledState::<2>::from_nonneg_state_in::<false>(&words).is_some());
        assert!(ScaledState::<2>::from_nonneg_state_in::<false>(&[0.0, -1.0, 0.0, 0.0]).is_none());
        assert!(ScaledState::<2>::from_state_in::<false>(&words[..2]).is_none());
        assert!(ScaledState::<2>::from_state_in::<false>(&words[..1]).is_none());
        assert!(ScaledState::<1>::from_state(&[1.0, f64::NAN, 0.0]).is_none());
    }

    #[test]
    fn wide_ratio_cancels_an_exponent_outside_float64() {
        let scale = ScalePower::from_exponent(2048);
        assert_eq!(ScalePower::ratio(1.0, scale, 2.0, scale).value(), 0.5);
        let other = ScalePower::from_exponent(1024);
        assert_eq!(ScalePower::ratio(2.0, scale, 1.0, other).value(), f64::MIN_POSITIVE * 0.5);
    }

    #[test]
    fn decay_scale_is_causal_across_a_change_of_units() {
        let tiny = f64::from_bits(2);
        let mut state = ScaledState::plain([tiny]);
        let step = |[prior]: [f64; 1], input| [(prior + input) * 0.5];
        state.advance_decay(0.0, || unreachable!(), step);
        assert_eq!(state.scale().encode(), [512.0, 0.0]);
        assert_eq!(state.value().to_bits(), 1);
        let mut copy = ScaledState::<1>::from_decay_state_in::<true>(&state.to_vec()).unwrap();
        copy.advance_decay(2.0, || unreachable!(), step);
        assert!(copy.scale().is_plain());
        assert_eq!(copy.value(), 1.0);
        assert_eq!(state.value().to_bits(), 1);
        assert!(ScalePower::LOWERED.for_step(Magnitude::of(1.0), Magnitude::ZERO).is_plain());
        assert_eq!(ScalePower::LOWERED.for_step(Magnitude::of(BACK), Magnitude::ZERO), ScalePower::LOWERED);
        assert!(ScalePower::within_span(1.0));
        assert!(!ScalePower::within_span(tiny));
        assert!(ScalePower::ordinary_input(1.0));
        assert!(!ScalePower::ordinary_input(-tiny));
        let (shifted, count) = work::run_counted(1, || ScalePower::RAISED.input(1.0));
        assert_eq!(shifted, 2.0_f64.powi(64));
        assert_eq!(count, 1);
    }

    #[test]
    fn totals_bypass_or_replay_an_overflowing_sum() {
        assert!(totals(0, 3.0, true, |_| unreachable!(), |_, _| unreachable!()).0.is_empty());
        assert_eq!(totals(2, 3.0, true, |_| 2.0, |_, _| unreachable!()).0, [3.0, 5.0]);
        let input = [f64::MAX, f64::MAX, -f64::MAX];
        let (values, total) = totals(input.len(), input[0], false, |i| input[i], |acc, i| acc.add(input[i]));
        assert_eq!(values, [f64::MAX, f64::INFINITY, f64::MAX]);
        assert_eq!(total.value(), f64::MAX);
    }
}

#[cfg(test)]
mod conversion_tests {
    use super::*;

    #[test]
    fn a_new_tiny_input_can_outgrow_the_current_scalar_scale() {
        let scale = ScalePower::from_exponent(2048);
        let price = 2.0_f64.powi(-1000);
        assert_eq!(scale.input(price), f64::INFINITY);
        let reset = scale.for_step(Magnitude::ZERO, Magnitude::of(price));
        assert_eq!(reset.encode(), [512.0, 0.0]);
        assert_eq!(reset.input(price), 2.0_f64.powi(-488));
    }

    #[test]
    fn decay_rebases_when_an_input_would_overflow_its_current_units() {
        let scale = ScalePower::from_exponent(2048);
        let input = Magnitude::of(f64::from_bits(1));
        assert_eq!(scale.for_step(Magnitude::ZERO, input).exponent(), 512);
        assert_eq!(scale.for_step(Magnitude::ZERO, Magnitude::of(1.0)), ScalePower::PLAIN);
    }

    #[test]
    fn zero_input_keeps_channel_units_when_the_carried_peak_has_no_headroom() {
        let scale = ScalePower::RAISED;
        let peak = Magnitude::of(-HEADROOM).max(Magnitude::of(1.0));
        assert_eq!(peak.value(), HEADROOM);
        assert_eq!(scale.for_channels(peak, true, &[0.0]), scale);
        let mut state = [-0.0_f64, 1.0];
        rescale_slice(&mut state, scale, scale);
        assert_eq!(state.map(f64::to_bits), [-0.0_f64, 1.0].map(f64::to_bits));
    }

    #[test]
    fn decay_group_crosses_the_upper_range_and_recovers() {
        let mut sum = ScaledState::plain([f64::MAX]);
        let step = |[total]: [f64; 1], value| [total + value];
        sum.advance_decay(f64::MAX, || lower(f64::MAX), step);
        assert!(sum.is_lowered());
        assert_eq!(sum.value(), f64::INFINITY);
        sum.advance_decay(-f64::MAX, || lower(-f64::MAX), step);
        assert_eq!(sum.value(), f64::MAX);
        sum.advance_decay(-f64::MAX, || lower(-f64::MAX), step);
        assert!(!sum.is_lowered());
        assert_eq!(sum.value(), 0.0);
    }

    #[test]
    fn a_raw_nan_total_stays_in_price_units() {
        let mut total = Total::of(f64::NAN);
        total.add(1.0);
        assert!(total.scale().is_plain());
        assert!(total.value().is_nan());
    }
}
