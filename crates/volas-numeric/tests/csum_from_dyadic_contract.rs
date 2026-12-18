//! Public contract tests for `try_csum_from_dyadic`.

use volas_numeric::exact::Csum;
use volas_numeric::ieee::finite_parts;
use volas_numeric::quotient::fixed::{FixedInt, FixedUint};
use volas_numeric::try_csum_from_dyadic;

const W: usize = 36;

fn dyadic_from_f64<const N: usize>(x: f64) -> FixedInt<N> {
    if x == 0.0 {
        return FixedInt::ZERO;
    }
    let (mantissa, exponent) = finite_parts(x);
    let magnitude = FixedUint::<1>::from_word(mantissa).shifted::<N>((exponent + 1074) as usize);
    FixedInt::new(magnitude, x.is_sign_negative())
}

fn dyadic_sum<const N: usize>(terms: &[f64]) -> FixedInt<N> {
    let mut acc = FixedInt::ZERO;
    for &x in terms {
        acc.add(&dyadic_from_f64::<N>(x));
    }
    acc
}

#[test]
fn zero_and_signed_zero_yield_canonical_positive_zero() {
    let pos = try_csum_from_dyadic(&FixedInt::<W>::ZERO).expect("zero is exact");
    assert!(pos.is_exact());
    assert_eq!(pos.words(), (0.0, 0.0));
    assert!(pos.value().is_sign_positive());
    assert_eq!(pos, Csum::default());

    let neg_zero = FixedInt::<W> {
        magnitude: FixedUint::ZERO,
        negative: true,
    };
    let neg = volas_numeric::exact::try_csum_from_dyadic(&neg_zero).expect("signed zero is exact");
    assert!(neg.is_exact());
    assert_eq!(neg.words(), (0.0, 0.0));
    assert!(neg.value().is_sign_positive());
}

#[test]
fn exact_small_integers_and_subnormals_round_trip() {
    for &x in &[1.0, 2.0, 42.0, 9_007_199_254_740_991.0, f64::from_bits(1)] {
        let sum = try_csum_from_dyadic(&dyadic_from_f64::<W>(x)).expect("exact single word");
        assert!(sum.is_exact());
        assert_eq!(sum.value(), x);
        assert_eq!(sum.words(), (x, 0.0));
    }

    // Exercise a single-limb FixedInt with > 53 bits (boundary where word + 1 == N).
    let single_limb = FixedInt::<1>::new(FixedUint([1_u64 << 60]), false);
    let sum = try_csum_from_dyadic(&single_limb).expect("2^-1014 fits in one f64");
    assert!(sum.is_exact());
    assert_eq!(sum.words(), (2.0_f64.powi(-1014), 0.0));
}

#[test]
fn value_needing_nonzero_low_word_preserves_both_words() {
    let min_sub = f64::from_bits(1);
    let sum = try_csum_from_dyadic(&dyadic_sum::<W>(&[1.0, min_sub]))
        .expect("1 + 2^-1074 fits in two words");
    assert!(sum.is_exact());
    assert_eq!(sum.words(), (1.0, min_sub));

    let tiny = 2.0_f64.powi(-60);
    let sum = try_csum_from_dyadic(&dyadic_sum::<W>(&[1.0, tiny]))
        .expect("1 + 2^-60 fits in two words");
    assert!(sum.is_exact());
    assert_eq!(sum.words(), (1.0, tiny));
}

#[test]
fn value_just_below_power_of_two_uses_complement_path() {
    let min_sub = f64::from_bits(1);
    let sum = try_csum_from_dyadic(&dyadic_sum::<W>(&[1.0, -min_sub]))
        .expect("1 - 2^-1074 fits via negative low word");
    assert!(sum.is_exact());
    assert_eq!(sum.words(), (1.0, -min_sub));

    let eps = 2.0_f64.powi(-200);
    let sum = try_csum_from_dyadic(&dyadic_sum::<W>(&[16.0, -eps]))
        .expect("16 - 2^-200 fits via complement path");
    assert!(sum.is_exact());
    assert_eq!(sum.words(), (16.0, -eps));
}

#[test]
fn negative_values_preserve_sign_for_direct_and_complement_paths() {
    let small = try_csum_from_dyadic(&dyadic_from_f64::<W>(-42.0)).expect("exact -42");
    assert!(small.is_exact());
    assert_eq!(small.words(), (-42.0, 0.0));

    let tiny = 2.0_f64.powi(-60);
    let two_word = try_csum_from_dyadic(&dyadic_sum::<W>(&[-1.0, -tiny]))
        .expect("-1 - 2^-60 fits in two words");
    assert!(two_word.is_exact());
    assert_eq!(two_word.words(), (-1.0, -tiny));

    let min_sub = f64::from_bits(1);
    let complement = try_csum_from_dyadic(&dyadic_sum::<W>(&[-1.0, min_sub]))
        .expect("-(1 - 2^-1074) fits via complement path");
    assert!(complement.is_exact());
    assert_eq!(complement.words(), (-1.0, min_sub));
}

#[test]
fn values_too_wide_or_overflowing_return_none() {
    // Three nonoverlapping 53-bit fragments cannot fit in two binary64 words.
    let three_words = dyadic_sum::<W>(&[1.0, 2.0_f64.powi(-60), 2.0_f64.powi(-120)]);
    assert_eq!(try_csum_from_dyadic(&three_words), None);

    // 2^1024 (shift = 2046 > 2045) exceeds the finite binary64 exponent range.
    let too_large = FixedInt::<W>::new(FixedUint::<1>::ONE.shifted::<W>(2098), false);
    assert_eq!(try_csum_from_dyadic(&too_large), None);

    // Complement step would round f64::MAX up to infinity.
    let max_overflow = dyadic_sum::<W>(&[f64::MAX, 2.0_f64.powi(900), 2.0_f64.powi(800)]);
    assert_eq!(try_csum_from_dyadic(&max_overflow), None);
}
