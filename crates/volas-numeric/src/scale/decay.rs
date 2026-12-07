//! The decay lift: the common binary units of signed recursive activities, chosen
//! from their live words, and the seed of SMA-seeded EMAs evaluated without a projection.

use super::{BLOCK, LOWER, ScalePower, ScaledState, lower};
use crate::ieee::near_decay;
use crate::wide::{Wide, WideSum};

/// A stored word below this needs the current block of a lift: one block lower
/// it would be near decay.
const LIFT_FLOOR: f64 = f64::from_bits((1023 - 900 + BLOCK as u64) << 52);

/// The widest exponent spread one common scale can hold: a word further below the
/// largest one is zero at every scale that keeps the largest finite.
const SHARED_SPREAD: i64 = 1000 + 1074;

// Prefer the established whole blocks. Lanes with different decay rates
// can also use the remaining headroom when it cannot fit a whole block.
pub(super) fn decay_units(
    current: ScalePower, words: impl IntoIterator<Item = Wide, IntoIter: Clone>, fit_between_blocks: bool,
) -> ScalePower {
    let words = words.into_iter();
    let mut high = i64::MIN;
    for word in words.clone() {
        if let Some(exp) = word.exponent() {
            high = high.max(exp);
        } else if !word.is_finite() {
            return ScalePower::PLAIN;
        }
    }
    if high == i64::MIN {
        return current;
    }
    let low = words
        .filter_map(Wide::exponent)
        .filter(|&exp| exp >= high.saturating_sub(SHARED_SPREAD))
        .min()
        .unwrap_or(high);
    let block = i64::from(BLOCK);
    let upper = 1000_i64.saturating_sub(high);
    if upper < 0 {
        return if high > 1023 || current == ScalePower::LOWERED {
            ScalePower::LOWERED
        } else {
            ScalePower::PLAIN
        };
    }
    let lower = (-900_i64).saturating_sub(low);
    // Hold the current lift while a live word still needs one; drop it once none does.
    let target = if lower > 0 { current.exponent().max(lower) } else { 0 };
    let blocks = (target.saturating_add(block - 1) / block)
        .min(upper / block)
        .min(ScalePower::MAX_EXPONENT / block);
    let coarse = blocks * block;
    if fit_between_blocks && coarse < lower && upper >= ScalePower::FINE_MIN {
        // Use the headroom that is available even when it is less than a
        // whole block. Leave room for the next decay step up to that ceiling.
        let block = ScalePower::FINE_BLOCK;
        let lift = upper.min(ScalePower::MAX_EXPONENT) / block * block;
        return ScalePower::from_exponent(lift);
    }
    ScalePower::from_exponent(coarse)
}

impl<const N: usize> ScaledState<N> {
    /// Select a common scale for a signed cascade or a Wilder sum. A live
    /// channel participates even when the current input is ordinary.
    pub fn decay_step_scale(&self, input: &[f64]) -> ScalePower {
        self.signed_decay_scale(input, false)
    }

    fn signed_decay_scale(&self, input: &[f64], fit_between_blocks: bool) -> ScalePower {
        let fits = |word: f64| word.is_finite() && !near_decay(word);
        // A lift is kept only while a live word still needs its last block.
        let lift_needed = !self.scale.is_decay() || self.scale.is_plain()
            || self.words.iter().any(|&word| word != 0.0 && word.abs() < LIFT_FLOOR);
        if lift_needed && self.words.iter().copied().all(fits) && input.iter().all(|&x| {
            if self.scale.is_plain() {
                return fits(x);
            }
            // The stored input read from its exponent: the conversion is an exact
            // power-of-two shift, so the check needs no conversion of its own.
            x == 0.0 || self.stored_exponent(x).is_some_and(|e| (-900..900).contains(&e))
        }) {
            return self.scale;
        }
        decay_units(self.scale, self.wide_values().into_iter().chain(input.iter().copied().map(Wide::of)),
            fit_between_blocks)
    }

    /// Step a signed cascade, preserving its carry and accepting the caller's
    /// direct reconstruction of a raw input that overflowed before scaling.
    pub fn advance_signed_decay(
        &mut self,
        input: f64,
        lowered_input: impl Fn() -> f64,
        step: impl Fn([f64; N], f64) -> [f64; N],
    ) {
        let scale = self.decay_step_scale(&[input]);
        self.advance_signed_in(scale, input, lowered_input, step);
    }

    /// Advance a weighted cascade whose live lanes can decay at different rates.
    /// Its codec admits intermediate units when a whole block would overflow.
    pub fn advance_signed_decay_between_blocks(
        &mut self, input: f64, step: impl Fn([f64; N], f64) -> [f64; N],
    ) {
        let scale = self.signed_decay_scale(&[input], true);
        self.advance_signed_in(scale, input, || lower(input), step);
    }

    fn advance_signed_in(
        &mut self, scale: ScalePower, input: f64, lowered_input: impl Fn() -> f64,
        step: impl Fn([f64; N], f64) -> [f64; N],
    ) {
        self.adopt_scale(scale, &[input]);
        if self.scale.is_upper_range() {
            self.advance(|words, units| step(words, if units == LOWER { lowered_input() } else { input }));
        } else {
            self.words = step(self.words, self.scale.input(input));
        }
    }
}

/// Warm up SMA-seeded EMAs without projecting small signed residuals. Keep
/// the ordered EMA operations in wide units and the seed sum's expansion
/// through cancellation.
#[cold]
pub fn wide_ema_seed<const N: usize>(
    values: impl IntoIterator<Item = Wide>,
    periods: [usize; N],
    weighted: bool,
) -> Option<(usize, [Wide; N])> {
    if N == 0 || periods.contains(&0) {
        return None;
    }
    let factors = periods.map(|p| 2.0 / (p as f64 + 1.0));
    let mut count = [0; N];
    let mut stages = [Wide::of(0.0); N];
    let mut sums: [WideSum; N] = std::array::from_fn(|_| WideSum::default());
    for (row, mut x) in values.into_iter().enumerate() {
        for i in 0..N {
            if count[i] == periods[i] {
                let k = factors[i];
                stages[i] = if k == 1.0 {
                    x + Wide::of(0.0)
                } else if weighted {
                    x * k + stages[i] * (1.0 - k)
                } else {
                    (x - stages[i]) * k + stages[i]
                };
            } else if !x.is_nan() {
                count[i] += 1;
                if x.is_finite() {
                    sums[i].add(x);
                }
                stages[i] = stages[i] + x;
                if count[i] == periods[i] {
                    stages[i] = if stages[i].is_zero() {
                        sums[i].mean(periods[i])
                    } else {
                        stages[i] / periods[i] as f64
                    };
                }
            }
            x = if count[i] == periods[i] { stages[i] } else { Wide::NAN };
        }
        if count[N - 1] == periods[N - 1] {
            return Some((row, stages));
        }
    }
    None
}
