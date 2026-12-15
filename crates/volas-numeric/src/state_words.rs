//! Canonical integer fields in float64 state frames.

pub(crate) const HALF_WORDS: usize = 2;

pub(crate) const MAX_EXACT_COUNT: u64 = 1u64 << f64::MANTISSA_DIGITS;

pub(crate) fn encode_u64(value: u64) -> [f64; HALF_WORDS] {
    [f64::from(value as u32), f64::from((value >> 32) as u32)]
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

pub(crate) fn decode_u64([lo, hi]: [f64; HALF_WORDS]) -> Option<u64> {
    let max = u64::from(u32::MAX);
    Some(decode_unsigned_bounded(lo, max)? | (decode_unsigned_bounded(hi, max)? << 32))
}
