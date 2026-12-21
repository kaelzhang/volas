use super::*;

#[test]
fn limb_operations_preserve_arithmetic_identities() {
    let budget = SpillBudget::new(8192);
    for (a, b) in [
        (&[u64::MAX, u64::MAX, 1][..], &[u64::MAX - 2, 5][..]),
        (&[0, 0, 1], &[u64::MAX]),
        (&[42], &[3]),
    ] {
        let sum = add(&budget, a, b).unwrap();
        assert_eq!(&*sub(&budget, &sum, b).unwrap(), a);
        assert_eq!(&*sub(&budget, &sum, a).unwrap(), b);

        let diff = sub(&budget, a, b).unwrap();
        assert_eq!(&*add(&budget, &diff, b).unwrap(), a);

        let prod = mul(&budget, a, b).unwrap();
        let (q_ab, r_ab) = div_rem(&budget, &prod, b).unwrap();
        assert_eq!(&*q_ab, a);
        assert!(r_ab.is_empty());

        let (quotient, remainder) = div_rem(&budget, a, b).unwrap();
        assert_eq!(cmp(&remainder, b), Ordering::Less);
        let reconstructed = add(&budget, &mul(&budget, &quotient, b).unwrap(), &remainder).unwrap();
        assert_eq!(&*reconstructed, a);

        for shift in [0, 1, 63, 64, 65, 137] {
            let mut scaled = shl(&budget, a, shift).unwrap();
            let removed = strip_twos(&mut scaled);
            assert!(removed >= shift);
            let restored = shl(&budget, &scaled, removed - shift).unwrap();
            assert_eq!(&*restored, a);
        }
    }
}

#[test]
fn quotient_projection_handles_halfway_subnormal_and_overflow() {
    let budget = SpillBudget::new(4096);
    for (num, den, exponent, negative, expected) in [
        (1, 1, -1075, false, 0.0),
        (1, 1, -1075, true, -0.0),
        (3, 1, -1075, false, f64::from_bits(2)),
        ((1u64 << 53) + 1, 1, -53, false, 1.0),
        ((1u64 << 53) + 3, 1, -53, false, f64::from_bits(1.0_f64.to_bits() + 2)),
        ((1u64 << 54) - 1, 1, 970, false, f64::INFINITY),
    ] {
        let actual = round_limbs(&[num], &[den], exponent, negative, &budget).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn interpolate_linear_gap_rounds_exact_rational_once() {
    let q = f64::from_bits(1);
    let mut empty = [];
    let spill = SpillBudget::new(1 << 20);
    interpolate_linear_gap(1.0, 2.0, &mut empty, &spill).unwrap();

    let mut same = [0.0; 2];
    interpolate_linear_gap(-0.0, -0.0, &mut same, &spill).unwrap();
    assert!(same.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));

    let mut fwd = [0.0; 7];
    interpolate_linear_gap(0.0, 4.0 * q, &mut fwd, &spill).unwrap();
    assert_eq!(fwd, [0.0, q, 2.0 * q, 2.0 * q, 2.0 * q, 3.0 * q, 4.0 * q]);

    let mut rev = [0.0; 7];
    interpolate_linear_gap(4.0 * q, 0.0, &mut rev, &spill).unwrap();
    assert_eq!(rev, [4.0 * q, 3.0 * q, 2.0 * q, 2.0 * q, 2.0 * q, q, 0.0]);

    let lo = -((1u64 << 52) as f64);
    let hi = ((1u64 << 52) + 1) as f64;
    let mut mid = [0.0; 1];
    interpolate_linear_gap(lo, hi, &mut mid, &spill).unwrap();
    assert_eq!(mid[0], 0.5);
    interpolate_linear_gap(hi, lo, &mut mid, &spill).unwrap();
    assert_eq!(mid[0], 0.5);

    let mut wide = [0.0; 3];
    interpolate_linear_gap(-1e308, 1e308, &mut wide, &spill).unwrap();
    assert_eq!(wide, [-5e307, 0.0, 5e307]);

    let mut inf_gap = [0.0; 1];
    interpolate_linear_gap(f64::INFINITY, 1.0, &mut inf_gap, &spill).unwrap();
    assert_eq!(inf_gap[0], f64::INFINITY);
    interpolate_linear_gap(f64::INFINITY, f64::NEG_INFINITY, &mut inf_gap, &spill).unwrap();
    assert!(inf_gap[0].is_nan());
}

#[test]
fn dyadic_zero_stays_canonical_across_mul_negate_and_totals() {
    let budget = SpillBudget::new(8192);
    let neg_one = Dyadic::wide(&budget, Wide::of(-1.0)).unwrap();
    let zero = Dyadic::zero(&budget).unwrap();
    let prod = neg_one.mul(&zero, &budget).unwrap();
    assert!(prod.magnitude.is_empty());
    assert!(
        !prod.negative,
        "negative times zero must have canonical positive sign"
    );
    assert_eq!(prod.exponent, 0);

    let moved = LimbTotals::default()
        .updated(&budget, (None, false), (None, false), 0, true)
        .unwrap();
    let val = moved.as_ref().divided_by(true, &[Wide::of(1.0)], &budget).unwrap();
    assert_eq!(
        val.to_bits(),
        0.0_f64.to_bits(),
        "moving zero totals must not produce -0.0"
    );

    // Preserve IEEE 0.0 / (-1.0) == -0.0 in round_limbs.
    let neg_zero = LimbTotals::default()
        .divided_by(false, &[Wide::of(-1.0)], &budget)
        .unwrap();
    assert_eq!(neg_zero.to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn rolling_limb_rationals_refusal_preserves_state_on_add_and_remove() {
    let ample = SpillBudget::new(1 << 20);
    let make_ratio = |n: f64, d: f64| {
        LimbRatio::ratio(
            Dyadic::wide(&ample, Wide::of(n)).unwrap(),
            Dyadic::wide(&ample, Wide::of(d)).unwrap(),
        )
    };
    let r1 = make_ratio(2.0_f64.powi(600), 3.0);
    let r2 = make_ratio(2.0_f64.powi(-600), 7.0);

    // Resident bytes stay charged in the owner budget until drop.
    let resident_budget = SpillBudget::new(1 << 20);
    {
        let mut tracked = RollingLimbRationals::<1>::with_budget(&resident_budget);
        tracked.try_add(&r1, [1]).unwrap();
        assert!(
            resident_budget.report().live_bytes > 0,
            "resident limbs must stay charged"
        );
        tracked.try_remove(&r1, [1]).unwrap();
    }
    assert_eq!(
        resident_budget.report().live_bytes,
        0,
        "drop must release all resident bytes"
    );

    // Measure peak bytes for adding a second distinct factor, then sweep smaller budgets.
    let mut base = RollingLimbRationals::<1>::with_budget(&ample);
    base.try_add(&r1, [1]).unwrap();
    let before = base
        .try_value(0, &ample)
        .unwrap()
        .try_round(&ample)
        .unwrap();

    let probe = SpillBudget::new(1 << 20);
    let mut measure = RollingLimbRationals::<1>::with_budget(&probe);
    measure.try_add(&r1, [1]).unwrap();
    let add_live = probe.report().live_bytes;
    measure.try_add(&r2, [1]).unwrap();
    let add_peak = probe.report().peak_bytes - add_live;

    for limit in (0..add_peak).step_by(8) {
        let (tight, account) = crate::partials::spill_account::allowance(1 << 20);
        let mut r = RollingLimbRationals::<1>::with_budget(&tight);
        r.try_add(&r1, [1]).unwrap();
        let resident = tight.report().live_bytes;
        account.set_cap(resident + limit);
        if r.try_add(&r2, [1]).is_err() {
            assert_eq!(tight.report().live_bytes, resident);
            let after_val = r.try_value(0, &ample).unwrap();
            assert_eq!(
                after_val.denominator(),
                &[3],
                "failed try_add at budget {limit} mutated denominator before accumulate succeeded"
            );
            let after = after_val.try_round(&ample).unwrap();
            assert_eq!(
                after.to_bits(),
                before.to_bits(),
                "failed try_add at budget {limit} corrupted RollingLimbRationals"
            );
        }
    }

    // Same for try_remove: failure while dividing out a factor must not corrupt state.
    let probe_rm = SpillBudget::new(1 << 20);
    let mut measure_rm = RollingLimbRationals::<1>::with_budget(&probe_rm);
    measure_rm.try_add(&r1, [1]).unwrap();
    measure_rm.try_add(&r2, [1]).unwrap();
    let before_rm = measure_rm
        .try_value(0, &ample)
        .unwrap()
        .try_round(&ample)
        .unwrap();
    let rm_live = probe_rm.report().live_bytes;
    measure_rm.try_remove(&r1, [1]).unwrap();
    let rm_peak = probe_rm.report().peak_bytes - rm_live;

    for limit in (0..rm_peak).step_by(8) {
        let (tight, account) = crate::partials::spill_account::allowance(1 << 20);
        let mut r = RollingLimbRationals::<1>::with_budget(&tight);
        r.try_add(&r1, [1]).unwrap();
        r.try_add(&r2, [1]).unwrap();
        let resident = tight.report().live_bytes;
        account.set_cap(resident + limit);
        if r.try_remove(&r1, [1]).is_err() {
            assert_eq!(tight.report().live_bytes, resident);
            let after = r.try_value(0, &ample).unwrap().try_round(&ample).unwrap();
            assert_eq!(
                after.to_bits(),
                before_rm.to_bits(),
                "failed try_remove at budget {limit} corrupted RollingLimbRationals"
            );
        }
    }
}

#[test]
fn rational_rounding_matches_ieee_boundaries_and_multi_limb_edges() {
    use crate::FixedWide;
    use crate::quotient::{centered_quotient_ratio, Quotient};

    let budget = SpillBudget::new(1 << 20);
    let u = f64::from_bits(1);

    let mut z = SpillVec::try_with_capacity(0, &budget).unwrap();
    assert_eq!(strip_twos(&mut z), 0);
    assert!(sum_limb_ratios(&[], &budget).unwrap().is_zero());
    assert!(Dyadic::sum(&budget, FixedWide::<0>::default())
        .unwrap()
        .magnitude
        .is_empty());
    assert!(Dyadic::wide(&budget, Wide::of(0.0))
        .unwrap()
        .magnitude
        .is_empty());
    let cancel_ws = FixedWide::<2>::from_terms([Wide::new(1.0, 100), Wide::new(-1.0, 100)]);
    assert!(Dyadic::sum(&budget, &cancel_ws)
        .unwrap()
        .magnitude
        .is_empty());

    assert_eq!(
        round_limbs(&[], &[3], 0, false, &budget).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        round_limbs(&[1], &[1], 1024, false, &budget).unwrap(),
        f64::INFINITY
    );
    assert_eq!(
        round_limbs(&[1], &[1], 1024, true, &budget).unwrap(),
        f64::NEG_INFINITY
    );
    assert_eq!(
        round_limbs(&[1], &[1], -1076, false, &budget)
            .unwrap()
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        round_limbs(&[1], &[1], -1076, true, &budget)
            .unwrap()
            .to_bits(),
        (-0.0_f64).to_bits()
    );

    assert_eq!(
        round_limbs(&[1], &[1], -1075, false, &budget)
            .unwrap()
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        round_limbs(&[3], &[2], -1075, false, &budget)
            .unwrap()
            .to_bits(),
        u.to_bits()
    );
    assert_eq!(
        round_limbs(&[3], &[1], -1075, false, &budget)
            .unwrap()
            .to_bits(),
        (2.0 * u).to_bits()
    );
    let max_sub_half = (1u64 << 53) - 1;
    assert_eq!(
        round_limbs(&[max_sub_half], &[1], -1075, false, &budget)
            .unwrap()
            .to_bits(),
        f64::MIN_POSITIVE.to_bits()
    );

    assert_eq!(
        round_limbs(&[(1u64 << 53) + 1], &[1], -53, false, &budget).unwrap(),
        1.0
    );
    assert_eq!(
        round_limbs(&[(1u64 << 53) + 3], &[1], -53, false, &budget).unwrap(),
        1.0_f64.next_up().next_up()
    );
    assert_eq!(
        round_limbs(&[(1u64 << 54) - 1], &[1], -53, false, &budget).unwrap(),
        2.0
    );
    assert_eq!(
        round_limbs(&[(1u64 << 54) - 1], &[1], 970, false, &budget).unwrap(),
        f64::INFINITY
    );
    assert_eq!(
        round_limbs(&[(1u64 << 54) - 1], &[1], 970, true, &budget).unwrap(),
        f64::NEG_INFINITY
    );

    // Multi-limb edges: (1 << 117) / ((1 << 65) + 1) * 2^-52 == 1.0
    let den = add(&budget, &shl(&budget, &[1], 65).unwrap(), &[1]).unwrap();
    let num = shl(&budget, &[1], 117).unwrap();
    assert_eq!(round_limbs(&num, &den, -52, false, &budget).unwrap(), 1.0);
    // (1 << 128) / ((1 << 128) + 1) == 1.0
    let den_word = add(&budget, &shl(&budget, &[1], 128).unwrap(), &[1]).unwrap();
    let num_word = shl(&budget, &[1], 128).unwrap();
    assert_eq!(
        round_limbs(&num_word, &den_word, 0, false, &budget).unwrap(),
        1.0
    );
    assert_eq!(
        round_limbs(&[1], &[3], 0, false, &budget).unwrap(),
        1.0 / 3.0
    );

    let make_ratio = |neg: bool, n: u64, d: u64, exp: i64| {
        let mut dy = Dyadic::from_u64(&budget, n).unwrap();
        if !dy.magnitude.is_empty() {
            dy.negative = neg;
            dy.exponent += exp;
        }
        LimbRatio {
            numerator: dy,
            denominator: copy(&budget, &[d]).unwrap(),
        }
    };
    let odd_terms = [
        make_ratio(false, 1, 3, 0),
        make_ratio(false, 1, 5, 0),
        make_ratio(false, 1, 7, 0),
    ];
    let odd_sum = sum_limb_ratios(&odd_terms, &budget).unwrap();
    assert_eq!(odd_sum.try_round(&budget).unwrap(), 71.0 / 105.0);

    let q_ratio =
        |n: f64, d: f64, exp: i64| Quotient::ratio_offset(Wide::new(n, exp), Wide::of(d), 0.0);
    let all_zero_x = [Quotient::of(0.0), Quotient::of(0.0)];
    let nonzero_y = [q_ratio(1.0, 3.0, 0), q_ratio(1.0, 5.0, 0)];
    assert_eq!(
        centered_quotient_ratio(all_zero_x.into_iter().zip(nonzero_y), &budget).unwrap(),
        0.0
    );

    let odd_x = [
        q_ratio(1.0, 3.0, 0),
        q_ratio(1.0, 5.0, 0),
        q_ratio(1.0, 7.0, 0),
    ];
    let odd_y = [
        q_ratio(2.0, 3.0, 0),
        q_ratio(2.0, 5.0, 0),
        q_ratio(2.0, 7.0, 0),
    ];
    assert_eq!(
        centered_quotient_ratio(odd_x.into_iter().zip(odd_y), &budget).unwrap(),
        2.0
    );

    let cancel_left_x = [
        q_ratio(1.0, 3.0, 0),
        q_ratio(-1.0, 3.0, 0),
        q_ratio(1.0, 5.0, 10),
    ];
    let cancel_left_y = [
        q_ratio(2.0, 3.0, 0),
        q_ratio(-2.0, 3.0, 0),
        q_ratio(2.0, 5.0, 10),
    ];
    assert_eq!(
        centered_quotient_ratio(cancel_left_x.into_iter().zip(cancel_left_y), &budget)
            .unwrap(),
        2.0
    );

    let cancel_right_x = [
        q_ratio(1.0, 5.0, 0),
        q_ratio(1.0, 3.0, 10),
        q_ratio(-1.0, 3.0, 10),
    ];
    let cancel_right_y = [
        q_ratio(3.0, 5.0, 0),
        q_ratio(3.0, 3.0, 10),
        q_ratio(-3.0, 3.0, 10),
    ];
    assert_eq!(
        centered_quotient_ratio(
            cancel_right_x.into_iter().zip(cancel_right_y),
            &budget
        )
        .unwrap(),
        3.0
    );
}

#[test]
fn hostile_distinct_denominators_stay_within_tree_cost_bound() {
    use crate::quotient::{centered_quotient_ratio, Quotient};

    let make_limb_terms = |budget: &'static SpillBudget,
                           w: usize,
                           base: u64,
                           alt_exp: i64|
     -> Vec<LimbRatio<'static>> {
        (0..w)
            .map(|i| {
                let den = (1u64 << 52) + base + 2 * (i as u64) + 1;
                let num = (1u64 << 52) + 2 * (i as u64) + 3;
                let mut dy = Dyadic::from_u64(budget, num).unwrap();
                dy.negative = i % 2 == 1;
                dy.exponent += if i % 2 == 0 { 0 } else { alt_exp };
                LimbRatio {
                    numerator: dy,
                    denominator: copy(budget, &[den]).unwrap(),
                }
            })
            .collect()
    };

    let measure_sum = |w: usize, base: u64, alt_exp: i64| -> u128 {
        let budget = Box::leak(Box::new(SpillBudget::new(1 << 24)));
        let terms = make_limb_terms(budget, w, base, alt_exp);
        let sum = sum_limb_ratios(&terms, budget).unwrap();
        let _ = sum.try_round(budget).unwrap();
        let peak = budget.report().peak_bytes;
        drop(sum);
        drop(terms);
        assert_eq!(budget.report().live_bytes, 0);
        peak
    };

    let p32 = measure_sum(32, 0, 0);
    let p64 = measure_sum(64, 0, 0);
    let p128 = measure_sum(128, 0, 0);
    assert!(
        p64 * 10 <= p32 * 45 && p128 * 10 <= p64 * 45,
        "sum_limb_ratios peak bytes grew super-quadratically: p32={p32}, p64={p64}, p128={p128}"
    );

    let ep64 = measure_sum(64, 0, 4000);
    let ep128 = measure_sum(128, 0, 4000);
    assert!(
        ep128 * 10 <= ep64 * 45,
        "alt-exp peak bytes grew beyond tree bound: ep64={ep64}, ep128={ep128}"
    );

    // Duplicate denominators group without multiplying distinct denominator products.
    let dup_budget = SpillBudget::new(1 << 20);
    let same_den: Vec<LimbRatio<'_>> = (0..64)
        .map(|i| LimbRatio {
            numerator: Dyadic::from_u64(&dup_budget, i as u64 + 1).unwrap(),
            denominator: copy(&dup_budget, &[3]).unwrap(),
        })
        .collect();
    let dup_sum = sum_limb_ratios(&same_den, &dup_budget).unwrap();
    assert_eq!(dup_sum.denominator(), &[3]);
    drop(dup_sum);
    drop(same_den);
    assert_eq!(dup_budget.report().live_bytes, 0);

    // Centered ratio over hostile distinct denominators stays within bounded tree cost.
    let make_quotients = |w: usize, base: u64| -> Vec<Quotient> {
        (0..w)
            .map(|i| {
                let den = ((1u64 << 52) + base + 2 * (i as u64) + 1) as f64;
                let sign = if i % 2 == 1 { -1.0 } else { 1.0 };
                let num = sign * (((1u64 << 52) + 2 * (i as u64) + 3) as f64);
                Quotient::ratio_offset(Wide::of(num), Wide::of(den), 0.0)
            })
            .collect()
    };
    let b32 = SpillBudget::new(1 << 24);
    let _ = centered_quotient_ratio(
        make_quotients(32, 0)
            .into_iter()
            .zip(make_quotients(32, 1000)),
        &b32,
    )
    .unwrap();
    let cp32 = b32.report().peak_bytes;
    assert_eq!(b32.report().live_bytes, 0);

    let b64 = SpillBudget::new(1 << 24);
    let _ = centered_quotient_ratio(
        make_quotients(64, 0)
            .into_iter()
            .zip(make_quotients(64, 1000)),
        &b64,
    )
    .unwrap();
    let cp64 = b64.report().peak_bytes;
    assert_eq!(b64.report().live_bytes, 0);
    assert!(
        cp64 * 10 <= cp32 * 45,
        "centered_quotient_ratio peak bytes grew super-quadratically: cp32={cp32}, cp64={cp64}"
    );
}
