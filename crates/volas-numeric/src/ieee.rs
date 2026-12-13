//! Binary exponents, power-of-two scaling, error-free transformations (EFT),
//! and shared IEEE-754 magnitude band guards.

use std::cmp::Ordering;

/// Inclusive upper magnitude limit (`2^400`) of the admitted input band.
pub const BAND_LIMIT: f64 = f64::from_bits((1023 + 400) << 52);

/// Inclusive lower nonzero magnitude floor (`2^-400`) of the admitted input band.
pub const BAND_FLOOR: f64 = f64::from_bits((1023 - 400) << 52);

/// Lower bound (`2^-380`) of the unscaled recursive/window ordinary band.
pub(crate) const ORDINARY_LOW: f64 = f64::from_bits((1023 - 380) << 52);

/// Upper bound (`2^480`) of the unscaled recursive/window ordinary band.
pub(crate) const ORDINARY_HIGH: f64 = f64::from_bits((1023 + 480) << 52);

/// Lower magnitude guard (`2^-960`) for arithmetic that needs
/// headroom before the subnormal range.
pub const MOMENT_LOWEST: f64 = f64::from_bits((1023 - 960) << 52);

/// Lower bound (`2^-240`) of the scale-free second-to-fourth moment band.
pub(crate) const MOMENT_LOW: f64 = f64::from_bits((1023 - 240) << 52);

/// Upper bound (`2^240`) of the scale-free second-to-fourth moment band.
pub(crate) const MOMENT_HIGH: f64 = f64::from_bits((1023 + 240) << 52);

/// Threshold (`2^-900`) below which recursive decay approaches subnormal underflow.
pub(crate) const DECAY_EDGE: f64 = f64::from_bits((1023 - 900) << 52);

/// `a + b` as its rounded value and its exact rounding error (Knuth's TwoSum).
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    (s, (a - (s - bv)) + (b - bv))
}

/// `a - b` as its rounded value and its exact rounding error (Knuth's TwoDiff).
#[inline(always)]
pub fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let bv = s - a;
    (s, (a - (s - bv)) - (b + bv))
}

/// FMA-based error-free product `a * b == p + e` when no overflow or underflow occurs.
/// Callers on hot paths must execute inside [`crate::fma_dispatch!`].
#[inline(always)]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Add a term to two sum words and report whether they still hold the exact sum.
#[inline(always)]
pub fn compensated_add(high: f64, low: f64, term: f64) -> (f64, f64, bool) {
    let (sum, error) = two_sum(high, term);
    let correction = low + error;
    (sum, correction, (correction - low == error) & (correction - error == low))
}

/// Compensated mean for callers whose magnitude bounds keep the quotient and
/// correction in range, or prove that a zero remainder is exact.
#[doc(hidden)]
#[inline(always)]
pub fn mean_of_ordinary_words((hi, lo): (f64, f64), divisor: f64) -> f64 {
    let (q, _, correction) = quotient_correction(hi, lo, divisor);
    q + correction
}

#[inline(always)]
fn quotient_correction(hi: f64, lo: f64, divisor: f64) -> (f64, f64, f64) {
    let inv = 1.0 / divisor;
    let q = hi * inv;
    let r = (-q).mul_add(divisor, hi) + lo;
    (q, r, r * inv)
}

/// The quotient of a sum's canonical words `(hi, lo)` by `divisor`: the
/// quotient of `hi`, corrected by the exact remainder (FMA) and the low word.
#[inline(always)]
pub fn mean_of_words((hi, lo): (f64, f64), divisor: f64) -> f64 {
    let (q, r, correction) = quotient_correction(hi, lo, divisor);
    // A remainder that cancels the low word exactly leaves `q` exact unless the
    // high word is below the exact-remainder range (`2⁻⁹⁶⁸`, here scaled by `2⁻⁵⁴`
    // to the normal floor). One comparison on the ordinary path; the rest of the
    // decision is out of line.
    const REMAINDER_FLOOR: f64 = f64::from_bits((1023 - 54) << 52);
    let edge = if r == 0.0 { hi.abs() * REMAINDER_FLOOR } else { correction.abs() };
    if edge.min(q.abs()) <= f64::MIN_POSITIVE || !(q + correction).is_finite() {
        mean_of_words_settle(hi, lo, divisor, q, r, correction)
    } else {
        q + correction
    }
}

/// A quotient or correction at the bottom of the normal range: read exactly where
/// the rounded pair can have lost bits.
#[cold]
#[inline(never)]
fn mean_of_words_settle(hi: f64, lo: f64, divisor: f64, q: f64, r: f64, correction: f64) -> f64 {
    if (hi != 0.0 || lo != 0.0) && divisor.is_finite() && divisor > 0.0
        && hi.is_finite() && lo.is_finite()
        // A remainder that cancels the low word exactly (`r == 0`) leaves `q`
        // exact unless the quotient or the high word is below the exact-remainder range.
        && (r != 0.0 || q.abs() <= f64::MIN_POSITIVE
            || hi.abs() < f64::from_bits((1023 - 968) << 52))
    {
        mean_of_words_exact(hi, lo, divisor)
    } else if !hi.is_finite() {
        hi / divisor
    } else if (q + correction).is_finite() {
        q + correction
    } else {
        (hi + lo) / divisor
    }
}

fn decompose_finite(x: f64) -> Option<(bool, u64, i32)> {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased == 0 {
        (frac != 0).then_some((neg, frac, -1074))
    } else {
        Some((neg, (1u64 << 52) | frac, biased - 1075))
    }
}

#[cold]
#[inline(never)]
fn mean_of_words_exact(mut hi: f64, mut lo: f64, divisor: f64) -> f64 {
    if hi.abs() < lo.abs() {
        std::mem::swap(&mut hi, &mut lo);
    }
    let Some((sa, ma, ea)) = decompose_finite(hi) else {
        return 0.0;
    };
    let (neg, num, exp): (bool, u128, i32) = match decompose_finite(lo) {
        None => (sa, u128::from(ma), ea),
        Some((sb, mb, eb)) => {
            let gap = ea - eb;
            if gap <= 74 {
                let a_scaled = u128::from(ma) << (gap as u32);
                let b_val = u128::from(mb);
                if sa == sb {
                    (sa, a_scaled + b_val, eb)
                } else {
                    match a_scaled.cmp(&b_val) {
                        Ordering::Equal => return 0.0,
                        Ordering::Greater => (sa, a_scaled - b_val, eb),
                        Ordering::Less => (sb, b_val - a_scaled, eb),
                    }
                }
            } else {
                return crate::wide::divide_partials(
                    &[crate::wide::Wide::of(lo), crate::wide::Wide::of(hi)],
                    &[crate::wide::Wide::of(divisor)],
                    None,
                )
                .expect("unbudgeted two-word quotient");
            }
        }
    };
    let (_, dm, d_exp) = decompose_finite(divisor).unwrap();
    let d_mant = u128::from(dm);
    let num_bits = 128 - num.leading_zeros() as i32;
    let den_bits = 128 - d_mant.leading_zeros() as i32;
    let diff = num_bits - den_bits;
    let ord = if diff >= 0 {
        num.cmp(&(d_mant << (diff as u32)))
    } else {
        (num << ((-diff) as u32)).cmp(&d_mant)
    };
    let mut k = (exp - d_exp) + diff - i32::from(ord == Ordering::Less);
    let sign = u64::from(neg) << 63;
    if k > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    if k < -1075 {
        return f64::from_bits(sign);
    }
    let u = (k - 52).max(-1074);
    let s = (exp - d_exp) - u;
    let (mut q, rem_ord) = if s >= 0 {
        let n = num << (s as u32);
        let q = n / d_mant;
        let r = n % d_mant;
        (q as u64, (r << 1).cmp(&d_mant))
    } else {
        let rshift = (-s) as u32;
        if den_bits + rshift as i32 <= 128 {
            let d = d_mant << rshift;
            let q = num / d;
            let r = num % d;
            (q as u64, r.cmp(&(d >> 1)))
        } else if den_bits + rshift as i32 == 129 {
            let half = d_mant << (rshift - 1);
            (0u64, num.cmp(&half))
        } else {
            (0u64, Ordering::Less)
        }
    };
    match rem_ord {
        Ordering::Greater => q += 1,
        Ordering::Equal => q += q & 1,
        Ordering::Less => {}
    }
    if k < -1022 {
        return f64::from_bits(sign | q);
    }
    if q == (1u64 << 53) {
        q >>= 1;
        k += 1;
    }
    if k > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    f64::from_bits(sign | (((k + 1023) as u64) << 52) | (q & ((1u64 << 52) - 1)))
}

/// Whether the exact product reaches below the float64 lattice.
#[inline(always)]
pub(crate) fn product_error_lost(product: f64, a: f64, b: f64) -> bool {
    const FLOOR: f64 = f64::from_bits((1023 - 968) << 52);
    if product.abs() > FLOOR {
        return false;
    }
    match (lsb_msb_exponent(a), lsb_msb_exponent(b)) {
        (Some((a, _)), Some((b, _))) => a + b < -1074,
        _ => false,
    }
}

/// `x·2^exp`, exact for every IEEE-754 `f64` and `exp` in O(1) work (including
/// subnormal rounding and saturation to signed zero / signed infinity).
#[inline]
pub fn shift(x: f64, exp: i32) -> f64 {
    if (-1022..=1023).contains(&exp) {
        x * pow2(exp)
    } else {
        shift_wide(x, exp)
    }
}

#[cold]
#[inline(never)]
fn shift_wide(x: f64, exp: i32) -> f64 {
    // Beyond [-2099, 2098], every finite nonzero f64 already rounds to
    // signed zero (f64::MAX * 2^-2099 < 2^-1075) or signed infinity
    // (2^-1074 * 2^2098 = 2^1024), while ±0, ±inf and NaN are unchanged.
    // Three steps of ~exp/3 keep the first two products normal whenever the
    // result can be nonzero, avoiding double rounding in the subnormal range.
    let exp = exp.clamp(-2099, 2098);
    let third = exp / 3;
    let step = pow2(third);
    ((x * step) * step) * pow2(exp - 2 * third)
}

#[inline(always)]
fn pow2(e: i32) -> f64 {
    #[cfg(test)]
    tests::count_step();
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// `x·2^exp` for an `i64` exponent, saturating finite nonzeros past `[-2099, 2098]`
/// to signed zero or signed infinity.
#[inline(always)]
pub fn shift_wide_exp(x: f64, exp: i64) -> f64 {
    if (-1022..=1023).contains(&exp) {
        x * pow2(exp as i32)
    } else {
        shift_wide(x, exp.clamp(-2099, 2098) as i32)
    }
}

/// True unbiased binary exponent `floor(log2 |x|) ∈ [-1074, 1023]` for any finite
/// nonzero `x` (exact for subnormals as well as normals); `None` for zero or non-finite.
#[inline(always)]
pub fn unbiased_exponent(x: f64) -> Option<i32> {
    if x == 0.0 || !x.is_finite() {
        return None;
    }
    let (biased, frac) = binary64_fields(x);
    if biased == 0 {
        Some(-1074 + (63 - frac.leading_zeros() as i32))
    } else {
        Some(biased - 1023)
    }
}

/// Integer significand and exponent `(m, e)` with `abs(x) = m · 2^e`.
/// The caller must supply a finite value. Zero has significand zero.
#[inline(always)]
pub fn finite_parts(x: f64) -> (u64, i32) {
    let (exponent, fraction) = binary64_fields(x);
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), exponent - 1075)
    }
}

/// `(lsb_exp, msb_exp)` of a finite nonzero `f64` (each in `-1074..=1023`),
/// or `None` for zero and non-finite values.
#[inline(always)]
pub fn lsb_msb_exponent(x: f64) -> Option<(i32, i32)> {
    if x == 0.0 || !x.is_finite() {
        return None;
    }
    let (exponent, fraction) = binary64_fields(x);
    if exponent == 0 {
        let lsb = -1074 + fraction.trailing_zeros() as i32;
        let msb = -1074 + (63 - fraction.leading_zeros() as i32);
        Some((lsb, msb))
    } else {
        let significand = (1u64 << 52) | fraction;
        let lsb = exponent - 1075 + significand.trailing_zeros() as i32;
        Some((lsb, exponent - 1023))
    }
}

#[inline(always)]
fn binary64_fields(x: f64) -> (i32, u64) {
    let bits = x.to_bits();
    (((bits >> 52) & 0x7ff) as i32, bits & ((1u64 << 52) - 1))
}

/// Greatest power of two not exceeding `|magnitude|`, clamped below at
/// `f64::MIN_POSITIVE`; non-finite magnitudes pass through as `inf` / `NaN`,
/// and zero returns `f64::MIN_POSITIVE`.
#[inline(always)]
pub fn binade(magnitude: f64) -> f64 {
    let abs = magnitude.abs();
    if !abs.is_finite() {
        return abs;
    }
    let power = f64::from_bits(abs.to_bits() & 0x7ff0_0000_0000_0000);
    if power > 0.0 {
        power
    } else {
        f64::MIN_POSITIVE
    }
}

/// Lossless power-of-two scaling unit chosen from a peak magnitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryScale(i32);

impl BinaryScale {
    /// Choose the binary unit from a single peak magnitude (`0` for zero or non-finite).
    pub fn from_peak(peak: f64) -> Self {
        let abs = peak.abs();
        Self(unbiased_exponent(abs).map_or(0, |e| e.max(-1022)))
    }

    /// Choose the binary unit from the largest finite observation in `values`.
    pub fn of(values: impl Iterator<Item = f64>) -> Self {
        let max = values.filter(|x| x.is_finite()).fold(0.0_f64, |max, x| max.max(x.abs()));
        Self::from_peak(max)
    }

    /// Express `x` in this binary unit (`x * 2^-exp`).
    #[inline(always)]
    pub fn down(self, x: f64) -> f64 {
        shift(x, -self.0)
    }

    /// Restore `x` from this binary unit (`x * 2^exp`).
    #[inline(always)]
    pub fn up(self, x: f64) -> f64 {
        shift(x, self.0)
    }

    /// Binary exponent of this scale unit.
    #[inline(always)]
    pub fn exp(self) -> i32 {
        self.0
    }

    /// Combined scale of a product of two independently scaled variables.
    pub fn product(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

/// Whether `x` is zero or has magnitude in `[ORDINARY_LOW, ORDINARY_HIGH]`.
/// Non-finite values return `false`.
#[inline(always)]
pub fn is_ordinary(x: f64) -> bool {
    const LOW: u64 = ORDINARY_LOW.to_bits();
    const HIGH: u64 = ORDINARY_HIGH.to_bits();
    let mag = x.abs().to_bits();
    (mag == 0) | (mag.wrapping_sub(LOW) <= HIGH - LOW)
}

/// Whether every value in `xs` satisfies [`is_ordinary`].
#[inline]
pub fn slice_is_ordinary(xs: &[f64]) -> bool {
    xs.chunks(64)
        .all(|block| block.iter().fold(true, |all, &x| all & is_ordinary(x)))
}

/// Single integer-range check for `MOMENT_LOW <= m2 <= MOMENT_HIGH`.
/// Returns `false` for zero, negative values, infinities, and `NaN`.
#[inline(always)]
pub(crate) fn is_moment_safe(m2: f64) -> bool {
    const LOW: u64 = MOMENT_LOW.to_bits();
    const HIGH: u64 = MOMENT_HIGH.to_bits();
    m2.to_bits().wrapping_sub(LOW) <= HIGH - LOW
}

/// Whether finite nonzero `|x|` has fallen below the recursive decay floor (`2^-900`).
#[inline(always)]
pub fn near_decay(x: f64) -> bool {
    below_floor(x, DECAY_EDGE)
}

/// Test a nonzero magnitude against a finite positive floor.
#[inline(always)]
pub fn below_floor(x: f64, floor: f64) -> bool {
    x.abs().to_bits().wrapping_sub(1) < floor.to_bits() - 1
}

/// Whether a rounded numerator or denominator may have lost its nonzero tail
/// to subnormal or zero rounding. Inputs at the smallest normal are admitted.
#[inline(always)]
pub fn ratio_operands_need_tail_recovery(num: f64, den: f64) -> bool {
    (num.abs() < f64::MIN_POSITIVE) | (den.abs() < f64::MIN_POSITIVE)
}

/// Whether every value of `data` is zero or of a magnitude in `[2^low, 2^high]`. Within
/// `[2⁻³⁸⁰, 2⁴⁸⁰]` ([`ordinary`]) no square, product or sum of a window leaves the range
/// its precision holds in, and a moment below the trusted range is a constant window's:
/// the clean-data pass's readings are the careful pass's, bit for bit. A missing value
/// is not ordinary. Asked once per pass, and only by a pass one of whose windows was
/// shifted by a value below [`level`].
#[cold]
#[inline(never)]
pub fn within(data: &[f64], low: i32, high: i32) -> bool {
    let (low, high) = (power(low), power(high));
    data.chunks(64).all(|rows| rows.iter().fold(true, |all, &x| all & within_value(x, low, high)))
}

const fn power(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

#[inline(always)]
fn within_value(x: f64, low: f64, high: f64) -> bool {
    (x == 0.0) | (low..=high).contains(&x.abs())
}

/// Whether a centred second moment read from running sums is in the trusted range
/// `[2⁻⁹⁶⁰, +inf)` (see the module docs): one comparison; false for a zero, a
/// negative, an infinite and a NaN moment alike.
#[inline(always)]
pub fn trusted(moment: f64) -> bool {
    let lowest = MOMENT_LOWEST.to_bits();
    moment.to_bits().wrapping_sub(lowest) < f64::INFINITY.to_bits() - lowest
}

/// Whether a window anchored at `k` is at an ordinary level, `|k| >= 2⁻³⁸⁰`: two
/// distinct values there differ by at least `2⁻⁴³³`, whose square is far inside the
/// trusted range — so a moment below it is the moment of a constant window.
#[inline]
pub fn level(k: f64) -> bool {
    k.abs() >= ORDINARY_LOW
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_parts_include_the_hidden_bit_only_for_normal_values() {
        assert_eq!(finite_parts(f64::from_bits(3)), (3, -1074));
        assert_eq!(finite_parts(-1.5), (3_u64 << 51, -52));
    }

    thread_local! {
        static SHIFT_STEPS: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn count_step() {
        SHIFT_STEPS.with(|steps| {
            if let Some((used, limit)) = steps.get() {
                let used = used + 1;
                assert!(used <= limit, "{used} shift steps exceed limit {limit}");
                steps.set(Some((used, limit)));
            }
        });
    }

    #[test]
    fn shift_work_is_constant_for_every_exponent() {
        for (e, expected_steps) in [
            (0, 1),
            (-1022, 1),
            (1023, 1),
            (-1023, 2),
            (1024, 2),
            (-2099, 2),
            (2098, 2),
            (-2_147_483_136, 2),
            (2_147_483_136, 2),
            (i32::MIN, 2),
            (i32::MAX, 2),
        ] {
            SHIFT_STEPS.set(Some((0, expected_steps)));
            let _ = shift(1.5, e);
            let (used, _) = SHIFT_STEPS.replace(None).unwrap();
            assert_eq!(used, expected_steps, "e={e}");
        }
    }

    #[test]
    fn shift_matches_extremes_and_saturates_bit_identically() {
        let min_sub = f64::from_bits(1);
        let max_sub = f64::from_bits((1u64 << 52) - 1);
        let values = [
            min_sub, -min_sub, max_sub, -max_sub,
            f64::MIN_POSITIVE, -f64::MIN_POSITIVE,
            1.0, -1.0, 1.5, -1.5,
            f64::MAX, -f64::MAX,
            0.0, -0.0,
            f64::INFINITY, f64::NEG_INFINITY,
            f64::NAN,
        ];
        for x in values {
            let id = shift(x, 0);
            if x.is_nan() {
                assert!(id.is_nan());
            } else {
                assert_eq!(id.to_bits(), x.to_bits());
            }
        }

        // Exact saturation boundaries for finite nonzero f64:
        // -2098 still leaves f64::MAX nonzero (2^-1074); -2099 underflows every finite f64 to ±0.0.
        assert_eq!(shift(f64::MAX, -2098).to_bits(), min_sub.to_bits());
        assert_eq!(shift(-f64::MAX, -2098).to_bits(), (-min_sub).to_bits());
        assert_eq!(shift(f64::MAX, -2099).to_bits(), 0.0_f64.to_bits());
        assert_eq!(shift(-f64::MAX, -2099).to_bits(), (-0.0_f64).to_bits());
        // +2097 still leaves 2^-1074 finite (2^1023); +2098 overflows every finite nonzero f64 to ±inf.
        assert_eq!(shift(min_sub, 2097).to_bits(), 2.0_f64.powi(1023).to_bits());
        assert_eq!(shift(-min_sub, 2097).to_bits(), (-2.0_f64.powi(1023)).to_bits());
        assert_eq!(shift(min_sub, 2098).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(shift(-min_sub, 2098).to_bits(), f64::NEG_INFINITY.to_bits());

        for x in values {
            let neg_ref = shift(x, -2099);
            for e in [-2101, -2100, -2099, -10_000, i32::MIN + 1, i32::MIN] {
                let got = shift(x, e);
                if x.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), neg_ref.to_bits(), "x={x:?} e={e}");
                }
            }
            let pos_ref = shift(x, 2098);
            for e in [2098, 2099, 2100, 10_000, i32::MAX - 1, i32::MAX] {
                let got = shift(x, e);
                if x.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), pos_ref.to_bits(), "x={x:?} e={e}");
                }
            }
        }

        // Single-rounding exactness at the subnormal boundary (no double rounding across -1000 / -1022).
        let expected_sub = (1u64 << 49) + 1;
        let x = (1.0 + 11.0 * 2.0_f64.powi(-52)) * 2.0_f64.powi(-24);
        assert_eq!(shift(x, -1001).to_bits(), expected_sub);
        let y = (1.0 + 11.0 * 2.0_f64.powi(-52)) * 2.0_f64.powi(999);
        assert_eq!(shift(y, -2024).to_bits(), expected_sub);
    }

    #[test]
    fn unbiased_and_lsb_msb_exponents_cover_subnormals_normals_and_specials() {
        let min_sub = f64::from_bits(1);
        let max_sub = f64::from_bits((1u64 << 52) - 1);
        assert_eq!(unbiased_exponent(min_sub), Some(-1074));
        assert_eq!(unbiased_exponent(-2.0 * min_sub), Some(-1073));
        assert_eq!(unbiased_exponent(max_sub), Some(-1023));
        assert_eq!(unbiased_exponent(f64::MIN_POSITIVE), Some(-1022));
        assert_eq!(unbiased_exponent(1.0), Some(0));
        assert_eq!(unbiased_exponent(-3.0), Some(1));
        assert_eq!(unbiased_exponent(f64::MAX), Some(1023));
        for special in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(unbiased_exponent(special), None);
            assert_eq!(lsb_msb_exponent(special), None);
        }

        assert_eq!(lsb_msb_exponent(min_sub), Some((-1074, -1074)));
        assert_eq!(lsb_msb_exponent(max_sub), Some((-1074, -1023)));
        assert_eq!(lsb_msb_exponent(1.0), Some((0, 0)));
        assert_eq!(lsb_msb_exponent(1.5), Some((-1, 0)));
        assert_eq!(lsb_msb_exponent(f64::MAX), Some((971, 1023)));
    }

    #[test]
    fn binade_binary_scale_eft_and_band_guards_match_contracts() {
        assert_eq!(binade(0.0), f64::MIN_POSITIVE);
        assert_eq!(binade(-0.0), f64::MIN_POSITIVE);
        assert_eq!(binade(f64::from_bits(1)), f64::MIN_POSITIVE);
        assert_eq!(binade(-3.5), 2.0);
        assert_eq!(binade(f64::MAX), 2.0_f64.powi(1023));
        assert_eq!(binade(f64::NEG_INFINITY), f64::INFINITY);
        assert!(binade(f64::NAN).is_nan());

        let s = BinaryScale::of([0.0, -3.0, f64::NAN, 1.5].into_iter());
        assert_eq!(s.exp(), 1);
        assert_eq!(s.down(3.0), 1.5);
        assert_eq!(s.up(1.5), 3.0);
        assert_eq!(s.product(BinaryScale::from_peak(4.0)).exp(), 3);
        assert_eq!(s.restore(1.5, 2), 6.0);
        assert_eq!(BinaryScale::from_peak(0.0).exp(), 0);
        assert_eq!(BinaryScale::from_peak(f64::from_bits(1)).exp(), -1022);

        let (d, de) = two_diff(1.0, 2.0_f64.powi(-54));
        assert_eq!((d, de), (1.0, -2.0_f64.powi(-54)));
        let (p, pe) = two_prod(1.0 + 2.0_f64.powi(-52), 1.0 + 2.0_f64.powi(-52));
        assert_eq!(p, 1.0 + 2.0_f64.powi(-51));
        assert_eq!(pe, 2.0_f64.powi(-104));
        assert_eq!(compensated_add(1.0, 0.0, 2.0_f64.powi(-53)), (1.0, 2.0_f64.powi(-53), true));
        assert_eq!(mean_of_words((3.0, 0.0), 3.0), 1.0);
        assert_eq!(shift_wide_exp(1.0, 1000), 2.0_f64.powi(1000));
        assert_eq!(shift_wide_exp(1.0, 5000), f64::INFINITY);

        assert!(is_ordinary(0.0) && is_ordinary(-0.0));
        assert!(is_ordinary(ORDINARY_LOW) && is_ordinary(ORDINARY_HIGH));
        assert!(!is_ordinary(ORDINARY_LOW * 0.5) && !is_ordinary(ORDINARY_HIGH * 2.0));
        assert!(!is_ordinary(f64::NAN) && !is_ordinary(f64::INFINITY));
        assert!(slice_is_ordinary(&[0.0, 1.0, -ORDINARY_HIGH]));
        assert!(!slice_is_ordinary(&[1.0, ORDINARY_LOW * 0.5]));

        assert!(is_moment_safe(MOMENT_LOW) && is_moment_safe(MOMENT_HIGH));
        assert!(!is_moment_safe(0.0) && !is_moment_safe(-1.0) && !is_moment_safe(f64::NAN));
        assert!(!is_moment_safe(f64::INFINITY) && !is_moment_safe(MOMENT_LOW * 0.5));

        assert!(near_decay(DECAY_EDGE * 0.5) && near_decay(-f64::from_bits(1)));
        assert!(!near_decay(0.0) && !near_decay(DECAY_EDGE) && !near_decay(f64::NAN));
    }
}
