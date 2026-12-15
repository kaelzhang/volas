use super::*;

#[test]
fn a_compensated_sum_forgets_a_spike() {
    let mut s = Csum::default();
    s.add(0.1);
    s.add(1e300);
    s.sub(1e300);
    assert_eq!(s.value(), 0.1);
    assert!(s.is_exact());
    let st = s.state();
    assert_eq!(st, [0.1, 0.0]);
    assert_eq!(Csum::from_state(&st), Some(s.canonical()));
    assert_eq!(Csum::from_state(&[1.0]), None);
    // Exact finite words whose sum overflows f64::MAX canonicalize as overflowing/inexact.
    let mut over = Csum::default();
    over.add(f64::MAX);
    over.add(2.0_f64.powi(969));
    over.add(2.0_f64.powi(969));
    assert!(over.is_exact());
    let ost = over.state();
    assert_eq!(ost[0], f64::INFINITY);
    assert!(ost[1].is_nan());
    assert!(!over.canonical().is_exact());
    s.add(f64::INFINITY);
    assert!(s.value().is_nan());
    assert!(!s.is_exact());
}

#[test]
fn a_flat_window_has_its_value_as_mean() {
    let sum_budget = SpillBudget::new(1 << 20);
    for c in [0.1, 100.1, 1234.5678, 1e-7 / 3.0, 7.0 / 3.0] {
        for n in 1..60 {
            let s = Csum::try_of(std::iter::repeat_n(c, n), &sum_budget).unwrap();
            assert_eq!(s.mean(n as f64), c, "{c} x{n}");
        }
    }
    // the mean does not depend on how the words split the sum
    let a = Csum { sum: 3.0, comp: 0.5, exact: true };
    let b = Csum { sum: 3.5, comp: 0.0, exact: true };
    assert_eq!(a.mean(7.0), b.mean(7.0));
    let mut p = Csum::default();
    p.add_prod(3.0, 0.1);
    p.sub_sum(&Csum::try_of([0.1, 0.1, 0.1], &sum_budget).unwrap());
    assert_eq!(p.value(), 0.0);
    p.add_sum(&Csum::try_of([1.0], &sum_budget).unwrap());
    p.sub_prod(2.0, 0.5);
    assert_eq!(p.value(), 0.0);
    assert!(p.is_exact());
}

#[test]
fn anchors_fall_on_multiples_of_the_period() {
    for (from, period) in [(0, 3), (5, 3), (6, 3), (7, 1), (11, 4)] {
        let mut a = Anchors::from(from, period);
        for pos in from..from + 20 {
            assert_eq!(a.step(), anchors_at(pos, period), "{from} {period} {pos}");
        }
    }
    assert!(!anchors_at(5, 0));
}

/// Two outliers of different magnitudes overflow the compensation word: the check
/// sees it, and the window re-summed is exact again.
#[test]
fn a_rounded_compensation_is_detected() {
    let sum_budget = SpillBudget::new(1 << 20);
    let mut s = Csum::default();
    for x in [1.1, 1e35, 1e20, 1.3, 2.7] {
        s.add(x);
    }
    for x in [1.1, 1e35, 1e20] {
        s.sub(x);
    }
    assert!(!s.is_exact());
    assert_ne!(s.value(), 4.0);
    let w = Csum::try_of([1.3, 2.7, 3.1, 4.9], &sum_budget).unwrap();
    assert!(w.is_exact());
    assert_eq!(w.value(), 12.0);
    // an inexact sum is carried with a NaN low word and read back inexact
    let st = s.state();
    assert!(st[1].is_nan());
    assert!(!Csum::from_state(&st).unwrap().is_exact());
    // the inexactness of a sum spreads to one it is added to
    let mut t = Csum::default();
    t.add_sum(&s);
    assert!(!t.is_exact());
    let mut t = Csum::default();
    t.sub_sum(&s);
    assert!(!t.is_exact());
}

/// An independent exact reference: terms `m·2^e` with `e ∈ [-60, 10]` summed as `i128`
/// multiples of `2⁻⁶⁰`, then rounded once (`as f64` rounds to nearest, ties to even).
fn reference(terms: &[f64]) -> f64 {
    let q = 2f64.powi(60);
    let total: i128 = terms
        .iter()
        .map(|&x| {
            let scaled = x * q;
            assert_eq!(scaled.fract(), 0.0, "{x} is not a multiple of 2^-60");
            scaled as i128
        })
        .sum();
    total as f64 / q
}

/// A deterministic multi-magnitude series: mantissas of 53 bits, exponents spread over
/// multiples of `2⁻⁶⁰` below `2⁶³`, both signs.
fn terms(seed: u64, n: usize) -> Vec<f64> {
    let mut x = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let m = (x >> 11) as f64; // < 2^53
            let e = ((x >> 3) % 71) as i32 - 60; // m·2^e: multiples of 2^-60 below 2^63
            let sign = if x & 1 == 0 { 1.0 } else { -1.0 };
            sign * m * 2f64.powi(e)
        })
        .collect()
}

#[test]
fn float32_total_keeps_the_tie_breaker_after_widening() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut sum = ExactExpansion::with_budget(&exact_budget);
    for value in [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.0, 2f64.powi(-24), 2f64.powi(-100)] {
        sum.try_add(value).unwrap();
    }
    assert_eq!(sum.try_total().unwrap(), 1.0 + 2f64.powi(-24));
    assert_eq!(sum.try_total_f32().unwrap(), 1.0_f32.next_up());
}

#[test]
fn float32_wide_midpoints_keep_residuals_below_binary64() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let tiny = f64::from_bits(1);
    for (lower_bits, midpoint) in [
        (0x3f00_0000, 0.5 + 2f64.powi(-25)),
        (0x3d80_0001, 2f64.powi(-4) + 3.0 * 2f64.powi(-28)),
        (0x0080_0000, 2f64.powi(-126) + 2f64.powi(-150)),
        (0, 2f64.powi(-150)),
    ] {
        for sign in [1.0, -1.0] {
            for residual in [-1.0, 0.0, 1.0] {
                let nearest = match residual {
                    -1.0 => lower_bits,
                    1.0 => lower_bits + 1,
                    _ => lower_bits + (lower_bits & 1),
                };
                let expected = f32::from_bits(nearest).copysign(sign as f32);

                let mut added = ExactExpansion::with_budget(&exact_budget);
                for x in [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, midpoint * sign, tiny * residual * sign] {
                    added.try_add(x).unwrap();
                }
                assert_eq!(added.try_total_f32().unwrap().to_bits(), expected.to_bits(), "add {midpoint} {sign} {residual}");

                let mut product = ExactExpansion::with_budget(&exact_budget);
                product.try_add_product(midpoint, sign).unwrap();
                product.try_add_product(tiny, tiny * residual * sign).unwrap();
                assert_eq!(product.try_total_f32().unwrap().to_bits(), expected.to_bits(), "product {midpoint} {sign} {residual}");

                let mut wide = ExactExpansion::with_budget(&exact_budget);
                wide.try_add_wide_product(Wide::of(midpoint), Wide::of(sign)).unwrap();
                wide.try_add_wide_product(Wide::new(residual * sign, -4096), Wide::of(1.0)).unwrap();
                assert_eq!(wide.try_total_f32().unwrap().to_bits(), expected.to_bits(), "wide product {midpoint} {sign} {residual}");
            }
        }
    }
}

#[test]
fn float32_total_rounds_narrow_and_special_sums() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut sum = ExactExpansion::with_budget(&exact_budget);
    sum.try_add(1.0 + 2f64.powi(-24)).unwrap();
    sum.try_add(f64::from_bits(1)).unwrap();
    assert_eq!(sum.try_total_f32().unwrap(), 1.0f32.next_up());
    sum.try_add(f64::INFINITY).unwrap();
    assert_eq!(sum.try_total_f32().unwrap(), f32::INFINITY);
    sum.try_add(f64::NEG_INFINITY).unwrap();
    assert!(sum.try_total_f32().unwrap().is_nan());
}

#[test]
fn slice_sums_round_both_precisions_at_their_boundaries() {
    let tiny = f64::from_bits(1);
    for sign in [1.0, -1.0] {
        for residual in [-1.0, 0.0, 1.0] {
            let mut sum = SliceSum::default();
            for value in [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1.0, 2f64.powi(-53), tiny * residual] {
                sum.add(value * sign);
            }
            let expected = if residual > 0.0 { 1.0f64.next_up() } else { 1.0 };
            assert_eq!(sum.total(), expected * sign);

            let overflow_midpoint = 2f64.powi(128) - 2f64.powi(103);
            for (lower, midpoint) in [(0.0_f32, 2f64.powi(-150)), (f32::MAX, overflow_midpoint)] {
                let mut sum = SliceSum::default();
                sum.add(midpoint * sign);
                sum.add(tiny * residual * sign);
                let expected = if residual >= 0.0 && (residual > 0.0 || lower == f32::MAX) {
                    lower.next_up()
                } else {
                    lower
                };
                assert_eq!(sum.total_f32().to_bits(), expected.copysign(sign as f32).to_bits());
            }
        }
        let mut sum = SliceSum::default();
        for value in [f64::MAX, 2f64.powi(970), -tiny] {
            sum.add(sign * value);
        }
        assert_eq!(sum.total(), sign * f64::MAX);
        sum.add(sign * tiny);
        assert_eq!(sum.total(), sign * f64::INFINITY);
    }
}

#[test]
fn slice_sums_preserve_exact_zero_signs() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut slice = SliceSum::default();
    let mut exact = ExactExpansion::with_budget(&exact_budget);
    for x in [-0.0, -0.0, 0.0, 1.0, -1.0, -0.0] {
        slice.add(x);
        exact.try_add(x).unwrap();
        assert_eq!(slice.total().to_bits(), exact.try_total().unwrap().to_bits());
        assert_eq!(slice.total_f32().to_bits(), exact.try_total_f32().unwrap().to_bits());
    }
}

#[test]
fn slice_sums_accumulate_infinities_separately() {
    let mut slice = SliceSum::default();
    slice.add(f64::INFINITY);
    slice.add(-f64::MAX);
    assert_eq!(slice.total(), f64::INFINITY);
    slice.add(f64::NEG_INFINITY);
    assert!(slice.total_f32().is_nan());
}

#[test]
fn exact_sums_are_correctly_rounded() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let sum_budget = SpillBudget::new(1 << 20);
    for seed in 0..400 {
        let t = terms(seed, 1 + (seed as usize % 37));
        let want = reference(&t);
        let mut e = ExactExpansion::with_budget(&exact_budget);
        for &x in &t {
            e.try_add(x).unwrap();
        }
        assert_eq!(Csum::from_exact(&e).value().to_bits(), want.to_bits(), "seed {seed}");
        let c = Csum::try_of(t.iter().copied(), &sum_budget).unwrap();
        assert_eq!(c.value().to_bits(), want.to_bits(), "seed {seed}");
        assert_eq!(Csum::from_exact(&e).value().to_bits(), want.to_bits(), "seed {seed}");
    }
}

/// A sliding sum over a multi-magnitude series, re-summed whenever it goes inexact,
/// reads every window's correctly rounded sum.
#[test]
fn a_sliding_sum_re_summed_when_inexact_is_exact() {
    let sum_budget = SpillBudget::new(1 << 20);
    let mut resums = 0;
    for seed in 0..60 {
        let t = terms(seed + 1000, 300);
        for w in [1, 2, 3, 7, 20] {
            let mut s = Csum::default();
            for i in 0..t.len() {
                s.add(t[i]);
                if i >= w {
                    s.sub(t[i - w]);
                }
                if !s.is_exact() && i + 1 >= w {
                    resums += 1;
                    s = Csum::try_of(t[i + 1 - w..=i].iter().copied(), &sum_budget).unwrap();
                }
                if i + 1 >= w {
                    let want = reference(&t[i + 1 - w..=i]);
                    assert_eq!(s.value().to_bits(), want.to_bits(), "seed {seed} w {w} row {i}");
                }
            }
        }
    }
    assert!(resums > 1000, "{resums}");
}

#[test]
fn row_summation_recovers_only_the_inexact_channels() {
    let sum_budget = SpillBudget::new(1 << 20);
    let rows = [[1e35, 1.0], [1e20, 2.0], [1.3, 3.0], [-1e35, 4.0], [-1e20, 5.0]];
    let [a, b] = Csum::try_of_rows(rows, &sum_budget).unwrap();
    assert_eq!(a.value(), 1.3);
    assert!(a.is_exact());
    assert_eq!(b.value(), 15.0);
}

#[test]
fn an_exact_sum_needing_three_words_is_read_correctly_but_marked_inexact() {
    let sum_budget = SpillBudget::new(1 << 20);
    // 2^120 + 2^60 + 1: three words; the canonical pair keeps the correctly rounded
    // value and the rounded remainder.
    let t = [2f64.powi(120), 2f64.powi(60), 1.0];
    let c = Csum::try_of(t, &sum_budget).unwrap();
    assert!(!c.is_exact());
    assert_eq!(c.value(), 2f64.powi(120));
    assert_eq!(c.comp, 2f64.powi(60) + 1.0);
    // the mean of a canonical pair is a function of the sum: equal to one built from
    // the same sum in another order
    let d = Csum::try_of([1.0, 2f64.powi(60), 2f64.powi(120)], &sum_budget).unwrap();
    assert_eq!(c.mean(3.0).to_bits(), d.mean(3.0).to_bits());
}

#[test]
fn the_remainder_is_nudged_off_a_tie_that_would_round_away() {
    let sum_budget = SpillBudget::new(1 << 20);
    // hi = 1 + 2^-52 (odd), remainder just below half an ulp: rounded to nearest it
    // would be exactly half an ulp, a tie that rounds hi + lo up to an even neighbour.
    let ulp = 2f64.powi(-52);
    let t = [1.0 + ulp, ulp / 2.0, -ulp * 2f64.powi(-60)];
    let c = Csum::try_of(t, &sum_budget).unwrap();
    assert_eq!(c.value(), 1.0 + ulp);
    assert!(c.comp < ulp / 2.0);
    assert!(!c.is_exact());
}

#[test]
fn half_even_ties_follow_fsum() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let sum_budget = SpillBudget::new(1 << 20);
    // a tie between 1 and 1 + 2^-52 broken upwards by a lower word
    let ulp = 2f64.powi(-52);
    let t = [1.0, ulp / 2.0, ulp * 2f64.powi(-60)];
    assert_eq!(Csum::try_of(t, &sum_budget).unwrap().value(), 1.0 + ulp);
    // the same tie unbroken goes to the even neighbour, and broken downwards stays
    assert_eq!(Csum::try_of([1.0, ulp / 2.0], &sum_budget).unwrap().value(), 1.0);
    assert_eq!(Csum::try_of([1.0 + ulp, ulp / 2.0, -ulp * 2f64.powi(-60)], &sum_budget).unwrap().value(), 1.0 + ulp);
    let mut e = ExactExpansion::with_budget(&exact_budget);
    for x in [-1.0, -ulp / 2.0, -ulp * 2f64.powi(-60)] {
        e.try_add(x).unwrap();
    }
    assert_eq!(Csum::from_exact(&e).value(), -1.0 - ulp);
}

#[test]
fn non_finite_terms_sum_like_fsum() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let sum_budget = SpillBudget::new(1 << 20);
    let sum = |t: &[f64]| Csum::try_of(t.iter().copied(), &sum_budget).unwrap().value();
    assert_eq!(sum(&[1.0, f64::INFINITY, 2.0]), f64::INFINITY);
    assert_eq!(sum(&[1.0, f64::NEG_INFINITY]), f64::NEG_INFINITY);
    assert!(sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    assert!(sum(&[1.0, f64::NAN]).is_nan());
    let mut e = ExactExpansion::with_budget(&exact_budget);
    e.try_add(f64::INFINITY).unwrap();
    assert_eq!(Csum::from_exact(&e).value(), f64::INFINITY);
    assert!(!Csum::from_exact(&e).is_exact());
    assert_eq!(Csum::from_exact(&ExactExpansion::with_budget(&exact_budget)).value(), 0.0);
    assert_eq!(Csum::from_exact(&ExactExpansion::with_budget(&exact_budget)), Csum::default());
}

#[test]
fn an_overflowing_window_is_summed_at_a_scale() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let sum_budget = SpillBudget::new(1 << 20);
    let big = f64::MAX;
    // the true sums are finite though every pairwise total overflows
    assert_eq!(Csum::try_of([big, big, -big], &sum_budget).unwrap().value(), big);
    assert_eq!(Csum::try_of([big, big, -big, -big, 3.0], &sum_budget).unwrap().value(), 3.0);
    assert_eq!(Csum::try_of([1e308, 1e308, -1e308, 0.5], &sum_budget).unwrap().value(), 1e308);
    // a sum past the threshold is infinite
    let c = Csum::try_of([big, big], &sum_budget).unwrap();
    assert_eq!(c.value(), f64::INFINITY);
    assert!(!c.is_exact());
    assert_eq!(Csum::try_of([-big, -big], &sum_budget).unwrap().value(), f64::NEG_INFINITY);
    // a huge term entering an expansion already scaled: exact iff the sum fits in two words
    let mut e = ExactExpansion::with_budget(&exact_budget);
    for x in [big, big, -big, 1.0, -big / 2.0] {
        e.try_add(x).unwrap();
    }
    let c = Csum::from_exact(&e);
    assert!(c.is_exact());
    assert_eq!(c.value(), big / 2.0);
    assert_eq!(c.words(), (big / 2.0, 1.0));
    let mut e3 = ExactExpansion::with_budget(&exact_budget);
    for x in [big, big, -big, 2.0_f64.powi(500), 1.0, -big / 2.0] {
        e3.try_add(x).unwrap();
    }
    let c3 = Csum::from_exact(&e3);
    assert!(!c3.is_exact());
    assert_eq!(c3.value(), big / 2.0);
    // words already held are scaled with it when an add overflows
    let mut e = ExactExpansion::with_budget(&exact_budget);
    for x in [1.0, big, big, -big] {
        e.try_add(x).unwrap();
    }
    assert_eq!(Csum::from_exact(&e).value(), big);
    // A subnormal word survives the overflow and reappears after cancellation.
    let mut e = ExactExpansion::with_budget(&exact_budget);
    for x in [5e-324, big, big, -big, -big] {
        e.try_add(x).unwrap();
    }
    assert_eq!(Csum::from_exact(&e).value(), f64::from_bits(1));
    // a scaled expansion whose sum is past the threshold
    let mut e = ExactExpansion::with_budget(&exact_budget);
    for x in [big, big, 1.0] {
        e.try_add(x).unwrap();
    }
    assert_eq!(Csum::from_exact(&e).value(), f64::INFINITY);
}

#[test]
fn a_stream_mean_re_sums_an_inexact_window() {
    let mut m = StreamMean::<2>::new();
    let mut got = Vec::new();
    for x in [1e35, 1e20, 1.5, 2.5, 3.5] {
        m.try_push(x, &crate::SpillBudget::new(1 << 20)).unwrap();
        got.push(m.mean());
    }
    assert_eq!(got[3], Some(2.0));
    assert_eq!(got[4], Some(3.0));
    assert!(m.finite());
}

#[test]
fn a_default_stream_mean_starts_with_an_empty_window() {
    let mut mean = StreamMean::<2>::default();
    assert_eq!(mean.mean(), None);
    let budget = crate::SpillBudget::new(1 << 20);
    mean.try_push(1.0, &budget).unwrap();
    assert_eq!(mean.mean(), None);
    mean.try_push(3.0, &budget).unwrap();
    assert_eq!(mean.mean(), Some(2.0));
}

/// A huge term that never overflows an add does not scale the sum: the tiny terms
/// beside it keep every bit (`fsum`'s own result).
#[test]
fn a_huge_term_without_an_overflow_is_summed_unscaled() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let sum_budget = SpillBudget::new(1 << 20);
    let t = [1.0, -2.25, 1.7e308, 3.5, -1.7e308, 1e-300, -2.25];
    let mut e = ExactExpansion::with_budget(&exact_budget);
    for x in t {
        e.try_add(x).unwrap();
    }
    assert_eq!(Csum::from_exact(&e).value(), 1e-300);
    assert!(Csum::from_exact(&e).is_exact());
    assert_eq!(Csum::try_of(t, &sum_budget).unwrap().value(), 1e-300);
}

#[test]
fn overflow_and_cancellation_agree_between_accumulators() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let sum_budget = SpillBudget::new(1 << 20);
    // The first two terms overflow, then cancel so the smallest subnormal survives.
    let smallest = f64::from_bits(1);
    let terms = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, smallest];
    let mut exact = ExactExpansion::with_budget(&exact_budget);
    for term in terms {
        exact.try_add(term).unwrap();
    }
    assert_eq!(exact.try_csum_words().unwrap().0.to_bits(), smallest.to_bits());
    assert_eq!(Csum::try_of(terms, &sum_budget).unwrap().value().to_bits(), smallest.to_bits());
}

#[test]
fn anchor_schedule_does_not_restart_at_a_slice_boundary() {
    // A suffix starting at absolute row 5 should first anchor at row 6.
    let mut full = Anchors::from(0, 3);
    let expected: Vec<_> = (0..10).map(|_| full.step()).skip(5).collect();
    let mut suffix = Anchors::from(5, 3);
    assert_eq!(expected, [false, true, false, false, true]);
    assert_eq!((0..5).map(|_| suffix.step()).collect::<Vec<_>>(), expected);
}

#[test]
fn scaled_compensation_detects_underflow_in_the_low_word() {
    let sum_budget = SpillBudget::new(1 << 20);
    let mut sum = Csum::try_of([1.0, f64::from_bits(1)], &sum_budget).unwrap();
    let down = sum.scaled(-1);
    assert_eq!(down.value(), 0.5);
    assert!(!down.is_exact());
    assert_eq!(sum.scaled(1).words(), (2.0, f64::from_bits(2)));
    assert!(sum.scaled(1).is_exact());
    assert!(sum.is_finite());
    sum.add(f64::INFINITY);
    assert!(!sum.is_finite());
}

#[test]
fn adding_an_expansion_reports_a_third_word_that_will_not_fit() {
    let exact_budget = crate::SpillBudget::new(1 << 20);
    let mut exact = ExactExpansion::with_budget(&exact_budget);
    exact.try_add(1.0).unwrap();
    exact.try_add(2.0f64.powi(-60)).unwrap();
    let mut sum = Csum::default();
    sum.add_sum(&Csum::from_exact(&exact));
    assert_eq!(sum.words(), (1.0, 2.0f64.powi(-60)));
    assert!(sum.is_exact());
    exact.try_add(2.0f64.powi(-120)).unwrap();
    let mut sum = Csum::default();
    sum.add_sum(&Csum::from_exact(&exact));
    assert!(!sum.is_exact());
}

#[test]
fn paired_state_preserves_product_residue_and_inexact_lane() {
    let offset = 2.0f64.powi(-27);
    let mut pair = CsumPair::default();
    pair.add_prod([1.0 + offset, 2.0], [1.0 - offset, 3.0]);
    let state = pair.state();
    assert_eq!(state, [[1.0, -2.0f64.powi(-54)], [6.0, 0.0]]);
    let mut pair = CsumPair::from_state(state);
    pair.sub([1.0, 6.0]);
    assert_eq!(pair.mean(1.0), [-2.0f64.powi(-54), 0.0]);
    assert!(!CsumPair::from_state([[1.0, f64::NAN], [6.0, 0.0]]).is_exact());
}

#[test]
fn generic_accumulators_read_the_same_residue() {
    fn residue<A: Accumulator>() -> f64 {
        let mut sum = A::default();
        sum.add(1.0);
        sum.add(2.0f64.powi(-54));
        sum.add(-1.0);
        sum.total()
    }
    assert_eq!(residue::<Csum>(), 2.0f64.powi(-54));
    let budget = crate::SpillBudget::new(1 << 20);
    let mut sum = ExactExpansion::with_budget(&budget);
    for value in [1.0, 2.0f64.powi(-54), -1.0] {
        sum.try_add(value).unwrap();
    }
    assert_eq!(sum.try_total().unwrap(), 2.0f64.powi(-54));
}
