//! Apply finite moving-average coefficients to Numeric's fixed integers.

use volas_numeric::{exact::Csum, wide::Wide};
use volas_numeric::quotient::fixed::{round_ratio_f64, round_ratio_wide};
pub(super) use volas_numeric::quotient::fixed::{FixedInt as Int, FixedUint as Uint};

// At most three WMA denominators (degree six), 2^4 from differencing,
// and at most three additional powers of a lag during cold initialization.
const COEFFICIENT_BITS: usize = 9 * usize::BITS as usize + 16;
const COEFFICIENT_WORDS: usize = COEFFICIENT_BITS.div_ceil(64);
// Binary64 spans 2098 bits in units of the smallest subnormal. Allow a
// usize-sized source window, all four price terms, and temporary carries.
pub(super) const SUM_BITS: usize = 2098 + COEFFICIENT_BITS + usize::BITS as usize + 8;
pub(super) const SUM_WORDS: usize = (SUM_BITS + 64).div_ceil(64);
const PRODUCT_WORDS: usize = (COEFFICIENT_BITS + f64::MANTISSA_DIGITS as usize).div_ceil(64);

pub(super) type Coeff = Int<COEFFICIENT_WORDS>;
pub(super) type Divisor = Uint<COEFFICIENT_WORDS>;
pub(super) type Dyadic = Int<SUM_WORDS>;

pub(super) fn add_product(sum: &mut Dyadic, x: f64, coefficient: &Coeff, shift: usize) {
    if x == 0.0 || *coefficient == Coeff::ZERO { return; }
    let (mantissa, exponent) = volas_numeric::ieee::finite_parts(x);
    let mut integer: Uint<PRODUCT_WORDS> = coefficient.magnitude.shifted(0);
    integer.mul_word(mantissa);
    let term = Dyadic::new(integer.shifted((exponent + 1074) as usize + shift),
        x.is_sign_negative() ^ coefficient.negative);
    sum.add(&term);
}

pub(super) fn from_sum(sum: Csum) -> Dyadic {
    let (hi, lo) = sum.words();
    let mut wide = Dyadic::ZERO;
    add_product(&mut wide, hi, &Coeff::ONE, 0);
    add_product(&mut wide, lo, &Coeff::ONE, 0);
    wide
}

pub(super) fn project(sum: &Dyadic, divisor: &Divisor, remainder_bits: usize) -> f64 {
    round_ratio_f64(sum, &divisor.shifted(0), -1074 - remainder_bits as i64)
}

pub(super) fn project_wide(sum: &Dyadic, divisor: &Divisor, remainder_bits: usize) -> Wide {
    round_ratio_wide(sum, &divisor.shifted(0), -1074 - remainder_bits as i64)
}

pub(super) fn try_csum(value: &Dyadic) -> Option<Csum> {
    // Split into the leading 53 bits and an exact remainder. Each
    // fragment must fit the binary64 exponent and significand lattice.
    fn leading(magnitude: &mut Uint<SUM_WORDS>) -> Option<(f64, usize)> {
        let shift = magnitude.bits().saturating_sub(53);
        if shift > 2045 { return None; }
        let (word, offset) = (shift / 64, shift % 64);
        let high = (magnitude.0[word] >> offset)
            | if offset == 0 { 0 } else { magnitude.0[word + 1] << (64 - offset) };
        magnitude.0[word] &= (1_u64 << offset) - 1;
        magnitude.0[word + 1..].fill(0);
        Some((f64::from_bits(((shift as u64) << 52) + high), shift))
    }
    let mut remaining = value.magnitude;
    let (mut high, shift) = leading(&mut remaining)?;
    let mut remainder = remaining;
    let (mut low, _) = leading(&mut remainder)?;
    if remainder != Uint::ZERO {
        // A value just below an exact power of two may need a negative
        // low word even though its positive remainder does not fit.
        high = high.next_up();
        if !high.is_finite() { return None; }
        let mut complement: Uint<SUM_WORDS> = Uint::<SUM_WORDS>::ONE.shifted(shift);
        complement.sub(&remaining);
        low = -leading(&mut complement)?.0;
        if complement != Uint::ZERO { return None; }
    }
    let sign = if value.negative { -1.0 } else { 1.0 };
    let sum = Csum::from_parts(sign * high, sign * low, true).canonical();
    sum.is_exact().then_some(sum)
}
