//! Heap-free exact sums of finite-width slice elements.

use crate::ieee::{finite_parts, shift_wide_exp};

const UNIT_EXP: i32 = -1074;
// Every finite binary64 is an integer multiple of 2^-1074, with magnitude
// strictly below 2^1024. The scaled magnitude is therefore below 2^2098.
// Any prefix of a slice has at most usize::MAX terms, so 2098 + usize::BITS
// bits bound its magnitude, with one extra bit for the two's-complement sign.
const WORDS: usize = (2099 + usize::BITS as usize).div_ceil(64);

/// Exact running sum of up to `usize::MAX` binary64 values (including widened
/// binary32 values). The fixed-size state never allocates. Non-finite terms
/// are accumulated separately under IEEE addition, as in [`super::ExactExpansion`].
#[doc(hidden)]
#[derive(Clone)]
pub struct SliceSum {
    words: [u64; WORDS],
    special: f64,
    /// Empty, or whether every term so far was negative zero.
    negative_zero: Option<bool>,
}

impl Default for SliceSum {
    fn default() -> Self {
        Self { words: [0; WORDS], special: 0.0, negative_zero: None }
    }
}

impl SliceSum {
    /// Add one slice element without rounding.
    pub fn add(&mut self, value: f64) {
        if self.negative_zero != Some(false) {
            self.negative_zero = Some(value.to_bits() == (-0.0_f64).to_bits());
        }
        if !value.is_finite() {
            self.special += value;
            return;
        }
        let (significand, exponent) = finite_parts(value);
        let shift = (exponent - UNIT_EXP) as usize;
        let mut carry = i128::from(significand) << (shift % 64);
        if value.is_sign_negative() {
            carry = -carry;
        }
        for word in &mut self.words[shift / 64..] {
            let sum = i128::from(*word) + carry;
            *word = sum as u64;
            carry = sum >> 64;
            if carry == 0 {
                break;
            }
        }
    }

    /// Read the sum rounded to binary64.
    pub fn total(&self) -> f64 {
        self.rounded(53, 0)
    }

    /// Read the sum rounded directly to binary32.
    pub fn total_f32(&self) -> f32 {
        const F32_SUBNORMAL_SHIFT: usize = (-149 - UNIT_EXP) as usize;
        self.rounded(24, F32_SUBNORMAL_SHIFT) as f32
    }

    fn rounded(&self, precision: usize, min_shift: usize) -> f64 {
        if self.special != 0.0 {
            return self.special;
        }
        let Some(first) = self.words.iter().position(|&word| word != 0) else {
            return if self.negative_zero == Some(true) { -0.0 } else { 0.0 };
        };
        let negative = self.words[WORDS - 1] >> 63 != 0;
        let magnitude = |i: usize| {
            let word = self.words[i];
            if !negative || i < first {
                word
            } else if i == first {
                word.wrapping_neg()
            } else {
                !word
            }
        };
        let top = (first..WORDS).rfind(|&i| magnitude(i) != 0).expect("nonzero sum");
        let bits = top * 64 + (64 - magnitude(top).leading_zeros() as usize);
        let shift = bits.saturating_sub(precision).max(min_shift);
        let word = shift / 64;
        let offset = shift % 64;
        let mut retained = magnitude(word) >> offset;
        if offset != 0 && word < top {
            retained |= magnitude(word + 1) << (64 - offset);
        }
        if shift != 0 {
            let guard_word = (shift - 1) / 64;
            let guard = 1_u64 << ((shift - 1) % 64);
            let discarded = magnitude(guard_word);
            let sticky = discarded & (guard - 1) != 0 || first < guard_word;
            if discarded & guard != 0 && (sticky || retained & 1 != 0) {
                retained += 1;
            }
        }
        // The rounded integer significand is at most 2^53, and the selected
        // shift already accounts for the target format's subnormal spacing.
        let signed = if negative { -(retained as f64) } else { retained as f64 };
        shift_wide_exp(signed, shift as i64 + i64::from(UNIT_EXP))
    }
}
