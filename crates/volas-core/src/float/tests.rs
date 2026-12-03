use super::{Exact, Wide, exact_centered_cross, expansion_power, quotient_at_midpoint, quotient_estimate, shift};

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
fn divides_an_exact_expansion_at_float64_rounding_boundaries() {
    let unit = f64::from_bits(1);
    let quotient = |rows: &[f64], divisor| {
        let mut sum = Exact::default();
        for &row in rows {
            sum.add(row);
        }
        sum.divided_by(Wide::of(divisor)).to_bits()
    };
    assert_eq!(quotient(&[1.0, 2.0f64.powi(-53)], 1.0), 1.0f64.to_bits());
    assert_eq!(quotient(&[1.0, 2.0f64.powi(-53), unit], 1.0), 1.0f64.next_up().to_bits());
    assert_eq!(quotient(&[-unit], 2.0), (-0.0f64).to_bits());
    assert_eq!(quotient(&[3.0 * unit], 2.0), (2.0 * unit).to_bits());
    assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(969)], 1.0), f64::MAX.to_bits());
    assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(970)], 1.0), f64::INFINITY.to_bits());
    assert_eq!(quotient(&[1.0, -1.0], 1.0), 0.0f64.to_bits());

    // Restoring the exponent rounds the estimate up at 1.5 subnormal
    // units. The exact negative tail puts the quotient below that midpoint.
    let mut sum = Exact::default();
    sum.add_product(3.0 * unit, 0.5);
    sum.add_product(-2.0f64.powi(-600), 2.0f64.powi(-600));
    assert_eq!(sum.divided_by(Wide::of(1.0)).to_bits(), unit.to_bits());
}

#[test]
fn weighted_quotient_preserves_nonfinite_arithmetic() {
    let mut sum = Exact::default();
    sum.add_product(f64::INFINITY, -2.0);
    assert_eq!(sum.clone().divided_by(Wide::of(1.0)), f64::NEG_INFINITY);
    assert!(sum.divided_by(Wide::of(0.0)).is_nan());
}

#[test]
fn exact_divisors_preserve_their_low_word_and_reject_invalid_values() {
    let make = |rows: &[f64]| {
        let mut sum = Exact::default();
        for &row in rows {
            sum.add(row);
        }
        sum
    };
    let n = make(&[1.0]);
    let u = f64::EPSILON * 0.5;
    assert_eq!(n.clone().divided_by_exact(make(&[1.0, u])), Some(1.0_f64.next_down()));
    for rows in [&[0.0][..], &[-1.0], &[f64::INFINITY]] {
        assert_eq!(n.clone().divided_by_exact(make(rows)), None);
    }
}

#[test]
fn divides_overlapping_words_left_by_opposite_product_overflows() {
    for sign in [1.0, -1.0] {
        let big = sign * 2.0f64.powi(1023);
        let small = sign * 2.0f64.powi(969);
        let mut sum = Exact::default();
        sum.add_product(1.0, small);
        sum.add_product(2.0, -1.5 * big);
        sum.add_product(3.0, big + 8.0 * small);
        let terms = sum.wide_terms();
        let divisor = &[Wide::of(6.0)];
        let estimate = quotient_estimate(terms, expansion_power(terms), divisor);
        let mut residual = Vec::new();
        let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
        assert_eq!(quotient_at_midpoint(terms, divisor, rounded, &mut residual), rounded);
        assert_eq!(sum.divided_by(Wide::of(6.0)), (25.0 * small) / 6.0);
    }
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
    // 2^-1025 + 2^-1074 has bit pattern (1 << 49) + 1 (562949953421313);
    // double-rounding at -1000 then -1 rounds up to (1 << 49) + 2 (562949953421314).
    let expected_sub = (1u64 << 49) + 1;
    let x = (1.0 + 11.0 * 2.0_f64.powi(-52)) * 2.0_f64.powi(-24);
    assert_eq!(shift(x, -1001).to_bits(), expected_sub);
    let y = (1.0 + 11.0 * 2.0_f64.powi(-52)) * 2.0_f64.powi(999);
    assert_eq!(shift(y, -2024).to_bits(), expected_sub);
}

#[test]
fn wide_preserves_ratio_at_max_decay_scale() {
    let max_scale = 2_147_483_136;
    let ratio = Wide::new(2.0_f64.powi(-800), -max_scale)
        .div(Wide::new(2.0_f64.powi(-600), -max_scale))
        .value();
    assert_eq!(ratio, 2.0_f64.powi(-200));
    assert_eq!(Wide::new(1.0, -max_scale).value().to_bits(), 0.0_f64.to_bits());
    assert_eq!(Wide::new(-1.0, -max_scale).value().to_bits(), (-0.0_f64).to_bits());
    let words = Wide::new(1.5, 2048).words();
    assert_eq!(words, [1.5, 2048.0]);
    assert_eq!(Wide::from_words(words).unwrap().div(Wide::new(1.0, 2048)).value(), 1.5);
    assert!(Wide::from_words([1.5, 99999.0]).is_none());
    assert!(Wide::from_words([1.5, 0.5]).is_none());
    assert!(Wide::from_words([3.0, 2048.0]).is_none());
}

#[test]
fn wide_parts_always_returns_normalized_significand_and_exponent() {
    // Representable normal values keep their true exponent in parts(),
    // whereas words() stays the state encoding with power 0.
    let normal = Wide::of(1.5 * 2.0_f64.powi(600));
    assert_eq!(normal.parts(), (1.5, 600));
    assert_eq!(normal.words(), [1.5 * 2.0_f64.powi(600), 0.0]);
    assert_eq!(normal.at(600), 1.5);

    let neg_sub = Wide::of(-f64::from_bits(1));
    assert_eq!(neg_sub.parts(), (-1.0, -1074));
    assert_eq!(neg_sub.at(-1074), -1.0);

    let zero = Wide::of(0.0);
    assert_eq!(zero.parts(), (0.0, 0));
    assert_eq!(Wide::of(f64::INFINITY).parts(), (f64::INFINITY, 0));
    assert!(Wide::of(f64::NAN).parts().0.is_nan());

    let max_scale = 2_147_483_136;
    let deep = Wide::new(2.0_f64.powi(-800), -max_scale);
    assert_eq!(deep.parts(), (1.0, -i64::from(max_scale) - 800));
    assert_eq!(deep.at(-i64::from(max_scale) - 800), 1.0);

    let cross = exact_centered_cross([(1.0, 2.0), (3.0, 6.0)].into_iter(), 2.0);
    assert_eq!(cross.divided_by(Wide::of(2.0)), 4.0);
}
