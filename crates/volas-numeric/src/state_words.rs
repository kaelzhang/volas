//! Canonical integer fields in float64 state frames.

pub(crate) const HALF_WORDS: usize = 2;

pub(crate) const MAX_EXACT_COUNT: u64 = 1u64 << f64::MANTISSA_DIGITS;

/// Split an unsigned value into its low and high 32-bit limbs.
#[doc(hidden)]
pub fn split_u64(value: u64) -> [u32; HALF_WORDS] {
    [value as u32, (value >> 32) as u32]
}

/// A two-word, little-endian representation of an unsigned integer.
#[doc(hidden)]
pub fn encode_u64(value: u64) -> [f64; HALF_WORDS] {
    split_u64(value).map(f64::from)
}

/// Encode a signed integer in two's-complement form.
#[doc(hidden)]
pub fn encode_i64(value: i64) -> [f64; HALF_WORDS] {
    encode_u64(value as u64)
}

/// Decode the canonical two-word representation of a signed integer.
#[doc(hidden)]
pub fn decode_i64(words: [f64; HALF_WORDS]) -> Option<i64> {
    Some(decode_u64(words)? as i64)
}

/// Check whether an unused state word holds the canonical positive zero.
#[doc(hidden)]
pub fn is_zero(word: f64) -> bool {
    word.to_bits() == 0
}

/// Decode a canonical unsigned integer in `0..=2^53` from an `f64` state word.
/// Rejects `-0.0`, NaN, infinities, negative values, fractional values, and values above `2^53`.
#[inline]
pub fn decode_unsigned(word: f64) -> Option<usize> {
    let value = decode_unsigned_bounded(word, MAX_EXACT_COUNT)?;
    usize::try_from(value).ok()
}

#[inline]
pub(crate) fn decode_unsigned_bounded(word: f64, max: u64) -> Option<u64> {
    let value = word as u64;
    (value <= max && (value as f64).to_bits() == word.to_bits()).then_some(value)
}

/// Decode two canonical unsigned 32-bit limbs in little-endian order.
#[doc(hidden)]
pub fn decode_u64([lo, hi]: [f64; HALF_WORDS]) -> Option<u64> {
    let max = u64::from(u32::MAX);
    Some(decode_unsigned_bounded(lo, max)? | (decode_unsigned_bounded(hi, max)? << 32))
}
