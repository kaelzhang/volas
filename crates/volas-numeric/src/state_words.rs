//! Canonical integer fields in float64 state frames.

pub(crate) const HALF_WORDS: usize = 2;

pub(crate) fn encode_u64(value: u64) -> [f64; HALF_WORDS] {
    [f64::from(value as u32), f64::from((value >> 32) as u32)]
}

pub(crate) fn decode_unsigned(word: f64, max: u64) -> Option<u64> {
    let value = word as u64;
    (value <= max && (value as f64).to_bits() == word.to_bits()).then_some(value)
}

pub(crate) fn decode_u64([lo, hi]: [f64; HALF_WORDS]) -> Option<u64> {
    let max = u64::from(u32::MAX);
    Some(decode_unsigned(lo, max)? | (decode_unsigned(hi, max)? << 32))
}
