//! Window variance history-independence, subnormal single-rounding,
//! missing/infinite state handling, exact wide means, and budgeted settlement.

use volas_numeric::exact::Csum;
use volas_numeric::wide::{Wide, WideSum, try_wide_mean_in};
use volas_numeric::window::{
    SlidingSumState, SlidingWideSums, UnanchoredVariance, try_repair_wide_means,
    variance_from_moment,
};
use volas_numeric::{SpillBudget, SpillExhausted};

fn read_variance_stat(moment: Wide, count: usize, ddof: usize, degree: u8) -> f64 {
    match degree {
        2 => variance_from_moment(moment, count, ddof, 2, &|v, _| v),
        1 => variance_from_moment(moment, count, ddof, 1, &|v, _| v.sqrt()),
        _ => unreachable!(),
    }
}

#[test]
fn unanchored_variance_full_series_matches_standalone_window_bit_for_bit() {
    // Mixed-scale prefix promotes the segment to Wide; the trailing 5-row window
    // on its own stays in Scaled. Both modes must yield bit-identical moments,
    // variances, and standard deviations for ddof = 0 and ddof = 1.
    let series = [
        0.05,
        1e-5,
        2e-16,
        0.0067209999999999995,
        -0.009224999999999999,
        -0.004961999999999999,
        -0.009548,
        -0.003646,
    ];
    let window = 5;
    let budget = SpillBudget::new(u128::MAX);
    let mut full = UnanchoredVariance::with_budget(Some(&budget));

    for i in (window - 1)..series.len() {
        full.try_advance(i, window, series.len(), &|j| series[j]).unwrap();
        let full_moment = full.try_moment().unwrap();

        let slice = &series[i + 1 - window..=i];
        let mut solo = UnanchoredVariance::with_budget(Some(&budget));
        solo.try_advance(window - 1, window, slice.len(), &|j| slice[j]).unwrap();
        let solo_moment = solo.try_moment().unwrap();

        assert_eq!(
            full_moment.parts().0.to_bits(),
            solo_moment.parts().0.to_bits(),
            "row {i}: significand mismatch"
        );
        assert_eq!(full_moment.parts().1, solo_moment.parts().1, "row {i}: exponent mismatch");

        for ddof in [0usize, 1usize] {
            for degree in [2u8, 1u8] {
                let full_stat = read_variance_stat(full_moment, window, ddof, degree);
                let solo_stat = read_variance_stat(solo_moment, window, ddof, degree);
                assert_eq!(
                    full_stat.to_bits(),
                    solo_stat.to_bits(),
                    "row {i}, ddof={ddof}, degree={degree}"
                );
            }
        }
    }
    drop(full);

    // Deterministic multi-scale sweep across window sizes 2, 3, 5, 7.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let scales = [1.0, 1e-2, 1e-5, 1e-10, 2e-16, 1e12, 1e-12];
    for window in [2usize, 3, 5, 7] {
        let mut data = Vec::with_capacity(28);
        for k in 0..28 {
            let bits = next_u64();
            let frac = ((bits & 0xffff_ffff) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
            let scale = scales[(k + (bits as usize)) % scales.len()];
            data.push(frac * scale);
        }
        let mut full = UnanchoredVariance::with_budget(Some(&budget));
        for i in (window - 1)..data.len() {
            full.try_advance(i, window, data.len(), &|j| data[j]).unwrap();
            let full_moment = full.try_moment().unwrap();

            let slice = &data[i + 1 - window..=i];
            let mut solo = UnanchoredVariance::with_budget(Some(&budget));
            solo.try_advance(window - 1, window, slice.len(), &|j| slice[j]).unwrap();
            let solo_moment = solo.try_moment().unwrap();

            assert_eq!(
                (full_moment.parts().0.to_bits(), full_moment.parts().1),
                (solo_moment.parts().0.to_bits(), solo_moment.parts().1),
                "window={window} row={i}"
            );
            for ddof in [0usize, 1usize] {
                let fv = read_variance_stat(full_moment, window, ddof, 2);
                let sv = read_variance_stat(solo_moment, window, ddof, 2);
                assert_eq!(fv.to_bits(), sv.to_bits(), "window={window} row={i} ddof={ddof}");
            }
        }
    }
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn try_repair_wide_means_single_rounds_subnormal_quotients() {
    // Compact path: (1.75 * 2^-1072 - 2^-1127) / 2 = (3.5 - 2^-54) * 2^-1074.
    // Strictly below midpoint 3.5 * 2^-1074 -> single rounding yields 3 * 2^-1074 (0x3),
    // whereas intermediate 53-bit Wide rounding would double-round to 4 * 2^-1074 (0x4).
    let compact_terms = [Wide::new(1.75, -1072), Wide::new(-1.0, -1127)];
    let budget = SpillBudget::new(u128::MAX);
    let mut out = [f64::NAN; 2];
    try_repair_wide_means(&mut out, 2, &budget, |i| compact_terms[i]).unwrap();
    assert_eq!(out[1].to_bits(), 3);
    assert_eq!(budget.live_bytes(), 0);

    // Sparse path: extreme negative exponent (-1500) forces SparseSum activation;
    // (1.75 * 2^-1072 - 2^-1500) / 2 is still strictly below 3.5 * 2^-1074 -> 0x3.
    let sparse_terms = [Wide::new(1.75, -1072), Wide::new(-1.0, -1500)];
    let mut out_sparse = [f64::NAN; 2];
    try_repair_wide_means(&mut out_sparse, 2, &budget, |i| sparse_terms[i]).unwrap();
    assert_eq!(out_sparse[1].to_bits(), 3);
    assert_eq!(budget.live_bytes(), 0);

    // Exact midpoint 3.5 * 2^-1074 rounds to even 4 * 2^-1074 (0x4).
    let tie_terms = [Wide::new(1.75, -1072), Wide::of(0.0)];
    let mut out_tie = [f64::NAN; 2];
    try_repair_wide_means(&mut out_tie, 2, &budget, |i| tie_terms[i]).unwrap();
    assert_eq!(out_tie[1].to_bits(), 4);
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn shifted_csum_and_residual_words_single_round_subnormals() {
    let budget = SpillBudget::new(u128::MAX);

    // 1. Exercises try_shifted_csum_words via SlidingSumState::try_scaled_center_at:
    // ±2^1000 forces SumMode::Wide and cancels exactly, leaving 1.75 * 2^-500 - 2^-555.
    // Scaling by 2^-573 yields (3.5 - 2^-54) * 2^-1074 -> single-rounded 3 * 2^-1074 (0x3).
    let csum_rows = [
        2.0_f64.powi(1000),
        -2.0_f64.powi(1000),
        1.75 * 2.0_f64.powi(-500),
        -2.0_f64.powi(-555),
    ];
    let mut state = SlidingSumState::with_budget(Some(&budget));
    state.try_step(3, 4, csum_rows.len(), &|i| csum_rows[i]).unwrap();
    let center = state.try_scaled_center_at(573, 1.0).unwrap();
    assert_eq!(center.high().to_bits(), 3);

    // 2. Exercises try_shifted_residual_words (residual > 1022 bits below top word):
    // 2^500 + 1.75 * 2^-573 - 2^-628 has span 1128 > 1022.
    // At unit = 500, hi = 1.0 and residual = (3.5 - 2^-54) * 2^-1074 -> lo = 3 * 2^-1074 (0x3).
    let residual_rows = [
        2.0_f64.powi(500),
        1.75 * 2.0_f64.powi(-573),
        -2.0_f64.powi(-628),
    ];
    let mut rem_state = SlidingSumState::with_budget(Some(&budget));
    rem_state.try_step(2, 3, residual_rows.len(), &|i| residual_rows[i]).unwrap();
    let rem_center = rem_state.try_scaled_center_at(500, 1.0).unwrap();
    assert_eq!(rem_center.high(), 1.0);
    assert_eq!(rem_center.low().to_bits(), 3);
    drop(state);
    drop(rem_state);
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn sliding_wide_sums_try_csum_states_reports_nan_when_channel_has_missing_rows() {
    let mut sums = SlidingWideSums::<2>::with_budget(2, None);
    let rows: [[Option<WideSum>; 2]; 3] = [
        [Some(WideSum::of(42.0)), Some(WideSum::of(10.0))],
        [None, Some(WideSum::of(20.0))],
        [Some(WideSum::of(8.0)), Some(WideSum::of(30.0))],
    ];

    // Window [0..=1]: channel 0 has missing[0] == 1; channel 1 is complete (10 + 20 = 30).
    sums.try_step(1, |i| rows[i].clone()).unwrap();
    assert!(sums.sum(0).is_none());
    assert!(sums.sum(1).is_some());
    let states = sums.try_csum_states().unwrap();
    assert!(states[0].value().is_nan());
    assert!(!states[0].is_exact());
    assert_eq!(states[1].value(), 30.0);
    assert!(states[1].is_exact());

    // Window [1..=2]: channel 0 still has missing[0] == 1.
    sums.try_step(2, |i| rows[i].clone()).unwrap();
    let states2 = sums.try_csum_states().unwrap();
    assert!(states2[0].value().is_nan());
    assert!(!states2[0].is_exact());
    assert_eq!(states2[1].value(), 50.0);
    assert!(states2[1].is_exact());
}

#[test]
fn sliding_sum_state_try_scaled_center_at_propagates_infinities() {
    let rows_pos = [1.0, f64::INFINITY];
    let mut pos = SlidingSumState::with_budget(None);
    pos.try_step(1, 2, rows_pos.len(), &|i| rows_pos[i]).unwrap();
    let c_pos = pos.try_scaled_center_at(0, 2.0).unwrap();
    assert_eq!(c_pos.high(), f64::INFINITY);
    assert_eq!(c_pos.low(), 0.0);
    assert_eq!(c_pos.deviation(0.5), f64::NEG_INFINITY);

    let rows_neg = [1.0, f64::NEG_INFINITY];
    let mut neg = SlidingSumState::with_budget(None);
    neg.try_step(1, 2, rows_neg.len(), &|i| rows_neg[i]).unwrap();
    let c_neg = neg.try_scaled_center_at(0, 2.0).unwrap();
    assert_eq!(c_neg.high(), f64::NEG_INFINITY);
    assert_eq!(c_neg.low(), 0.0);
    assert_eq!(c_neg.deviation(0.5), f64::INFINITY);

    let rows_both = [f64::INFINITY, f64::NEG_INFINITY];
    let mut both = SlidingSumState::with_budget(None);
    both.try_step(1, 2, rows_both.len(), &|i| rows_both[i]).unwrap();
    let c_both = both.try_scaled_center_at(0, 2.0).unwrap();
    assert!(c_both.high().is_nan());
    assert!(c_both.deviation(0.5).is_nan());
}

#[test]
fn try_wide_mean_in_matches_independent_exact_values() {
    let budget = SpillBudget::new(u128::MAX);

    // Opposite overflowing terms cancel exactly, leaving (3 + 5) * 2^-500 / 4 = 2^-499.
    let cancel_terms = [
        Wide::new(1.0, 2000),
        Wide::new(3.0, -500),
        Wide::new(-1.0, 2000),
        Wide::new(5.0, -500),
    ];
    let mean = try_wide_mean_in(cancel_terms, 4, &budget).unwrap();
    assert_eq!(mean.parts(), (1.0, -499));

    // Geometric dyadic sum of 18 non-overlapping terms: exact hand-computed value.
    let terms: Vec<Wide> = (0..18).map(|i| Wide::new(1.0, i * 55)).collect();
    let got = try_wide_mean_in(terms, 18, &budget).unwrap();
    assert_eq!(got.parts(), ((16.0_f64 / 9.0).next_up(), 930));

    // Infinity + finite terms yields IEEE infinity.
    let inf_terms = [Wide::of(f64::INFINITY), Wide::new(1.0, 2000)];
    assert_eq!(try_wide_mean_in(inf_terms, 2, &budget).unwrap().value(), f64::INFINITY);
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn csum_try_settle_enforces_spill_budget_and_matches_exact_sum() {
    // 18 non-overlapping finite terms force ExactExpansion to spill past 16 inline words.
    let terms: Vec<f64> = (0..18).map(|i| 2.0_f64.powi(-500 + i * 55)).collect();
    let mut fast = Csum::default();
    for &x in &terms {
        fast.add(x);
    }
    assert!(!fast.is_exact());

    let tight = SpillBudget::new(0);
    let err = Csum::try_settle([fast], Some(&tight), |acc| {
        for &x in &terms {
            acc[0].try_add(x)?;
        }
        Ok(())
    });
    assert_eq!(err, Err(SpillExhausted));
    assert_eq!(tight.live_bytes(), 0);

    let ample = SpillBudget::new(u128::MAX);
    let [settled] = Csum::try_settle([fast], Some(&ample), |acc| {
        for &x in &terms {
            acc[0].try_add(x)?;
        }
        Ok(())
    })
    .unwrap();
    // Top term is 2^435; next term is 2^380 = 2^-55 * 2^435 < 0.5 ULP(2^435), so
    // rounded value is 2^435 and low word is 2^380.
    assert_eq!(settled.value(), 2.0_f64.powi(435));
    assert_eq!(settled.words().1, 2.0_f64.powi(380));
    assert!(ample.peak_bytes() > 0);
    assert_eq!(ample.live_bytes(), 0);
}
