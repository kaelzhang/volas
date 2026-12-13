//! Spill-budget enforcement, subnormal single-rounding, input validation,
//! limb-based rational arithmetic, and FMA-dispatched window tests.

use std::mem::size_of;

use volas_numeric::decimal::scaled_text_to_f64;
use volas_numeric::isa;
use volas_numeric::quotient::{
    Quotient, QuotientSum, centered_quotient_ratio, interpolate_linear_gap,
};
use volas_numeric::state_words::decode_unsigned;
use volas_numeric::wide::{Wide, WideExpansion, WideSum, try_wide_mean_in};
use volas_numeric::window::{
    PeakWindow, SlidingBetaState, SlidingCorrel, SlidingLinearState, SlidingShiftedSums,
    SlidingVariance, SlidingWideSums, SlidingWmaState, UnanchoredVariance, WideWindowError,
    try_repair_wide_means, try_window_shifted_mean_std_in, try_window_shifted_var_stat_in,
};
use volas_numeric::{SpillBudget, SpillExhausted};

#[test]
fn try_wide_mean_in_charges_ordered_mean_under_tight_budget() {
    let terms: Vec<Wide> = (0..18).map(|i| Wide::new(1.0, i * 55)).collect();
    // Exact sum = 2^935 * (1 + 2^-55 + 2^-110 + ... + 2^-935).
    // Dividing by 18 = 9 * 2 gives 2^930 * (16/9) * (1 + 2^-55 + ...):
    // 16/9 has 52-bit remainder 4/9 ULP, and 2^-55 * (16/9) adds 2/9 ULP -> 6/9 > 1/2 ULP,
    // so the exact rounded Wide mean is ((16.0 / 9.0).next_up(), 930).
    let hand_computed = Wide::new((16.0_f64 / 9.0).next_up(), 930);

    let ample = SpillBudget::new(u128::MAX);
    let expected = try_wide_mean_in(terms.iter().copied(), terms.len(), &ample).unwrap();
    assert_eq!(expected.parts(), hand_computed.parts());
    let peak = ample.peak_bytes();
    assert_eq!(ample.live_bytes(), 0);
    // 18 non-overlapping terms spill Partials<Wide> (32 * 16 B) AND ordered_mean's Partials<f64> (32 * 8 B).
    let wide_only = (32 * size_of::<Wide>()) as u128;
    assert!(peak > wide_only, "expected peak ({peak}) > wide-only spill ({wide_only})");

    let tight_wide_only = SpillBudget::new(wide_only);
    assert_eq!(
        try_wide_mean_in(terms.iter().copied(), terms.len(), &tight_wide_only),
        Err(SpillExhausted),
    );
    assert_eq!(tight_wide_only.live_bytes(), 0);

    let one_byte_short = SpillBudget::new(peak - 1);
    assert_eq!(
        try_wide_mean_in(terms.iter().copied(), terms.len(), &one_byte_short),
        Err(SpillExhausted),
    );
    assert_eq!(one_byte_short.live_bytes(), 0);

    let exact_fit = SpillBudget::new(peak);
    let actual = try_wide_mean_in(terms.iter().copied(), terms.len(), &exact_fit).unwrap();
    assert_eq!(actual.parts(), hand_computed.parts());
    assert_eq!(exact_fit.live_bytes(), 0);
}

#[test]
fn quotient_sum_divided_by_accounts_for_term_storage() {
    let ample = SpillBudget::new(u128::MAX);
    let mut sum = QuotientSum::default();
    for i in 1..=32 {
        sum.try_add_wide_in(Wide::of(i as f64), &ample).unwrap();
    }

    let measure = SpillBudget::new(u128::MAX);
    let expected = sum.clone().divided_by(Wide::of(-3.0), Some(&measure)).unwrap();
    assert_eq!(expected, -528.0 / 3.0);
    let peak = measure.peak_bytes();
    assert!(peak > 0);
    assert_eq!(measure.live_bytes(), 0);

    let short = SpillBudget::new(peak - 1);
    assert_eq!(sum.clone().divided_by(Wide::of(-3.0), Some(&short)), Err(SpillExhausted));
    assert_eq!(short.live_bytes(), 0);

    // Zero divisor exercises try_exact_sign under the same term_storage hold.
    let tiny = SpillBudget::new(1);
    assert_eq!(sum.clone().divided_by(Wide::of(0.0), Some(&tiny)), Err(SpillExhausted));
    assert_eq!(tiny.live_bytes(), 0);

    let exact_fit = SpillBudget::new(peak);
    let actual = sum.divided_by(Wide::of(-3.0), Some(&exact_fit)).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(exact_fit.live_bytes(), 0);
}

#[test]
fn window_variance_single_window_respects_spill_budget() {
    // Wide-span 18-term window (> 300-bit span) spills WideExpansion under tight budget.
    let wide_rows: Vec<f64> = (0..18).map(|i| 2.0_f64.powi(-500 + i * 55)).collect();
    let ample = SpillBudget::new(u128::MAX);
    let expected_var = try_window_shifted_var_stat_in(
        wide_rows.iter().copied(),
        wide_rows[0],
        wide_rows.len(),
        None,
        &ample,
    )
    .unwrap();
    let var_peak = ample.peak_bytes();
    assert!(var_peak > 0);
    assert_eq!(ample.live_bytes(), 0);

    let tight_var = SpillBudget::new(var_peak - 1);
    assert_eq!(
        try_window_shifted_var_stat_in(
            wide_rows.iter().copied(),
            wide_rows[0],
            wide_rows.len(),
            None,
            &tight_var,
        ),
        Err(SpillExhausted),
    );
    assert_eq!(tight_var.live_bytes(), 0);

    let ample_ms = SpillBudget::new(u128::MAX);
    let expected_ms = try_window_shifted_mean_std_in(
        wide_rows.iter().copied(),
        wide_rows[0],
        wide_rows.len(),
        1,
        &ample_ms,
    )
    .unwrap();
    let ms_peak = ample_ms.peak_bytes();
    assert!(ms_peak > 0);
    assert_eq!(ample_ms.live_bytes(), 0);

    let tight_ms = SpillBudget::new(ms_peak - 1);
    assert_eq!(
        try_window_shifted_mean_std_in(
            wide_rows.iter().copied(),
            wide_rows[0],
            wide_rows.len(),
            1,
            &tight_ms,
        ),
        Err(SpillExhausted),
    );
    assert_eq!(tight_ms.live_bytes(), 0);

    let exact_var = SpillBudget::new(var_peak);
    assert_eq!(
        try_window_shifted_var_stat_in(
            wide_rows.iter().copied(),
            wide_rows[0],
            wide_rows.len(),
            None,
            &exact_var,
        )
        .unwrap()
        .to_bits(),
        expected_var.to_bits(),
    );
    let exact_ms = SpillBudget::new(ms_peak);
    let actual_ms = try_window_shifted_mean_std_in(
        wide_rows.iter().copied(),
        wide_rows[0],
        wide_rows.len(),
        1,
        &exact_ms,
    )
    .unwrap();
    assert_eq!(actual_ms.0.to_bits(), expected_ms.0.to_bits());
    assert_eq!(actual_ms.1.to_bits(), expected_ms.1.to_bits());

    // Narrow-span window exercises budgeted scaled_shifted_window (Csum::try_of_rows).
    let narrow_rows = [1.0, 2.0, 4.0, 8.0];
    let narrow_budget = SpillBudget::new(1024);
    let var = try_window_shifted_var_stat_in(
        narrow_rows.iter().copied(),
        narrow_rows[0],
        narrow_rows.len(),
        None,
        &narrow_budget,
    )
    .unwrap();
    let (mean, std) = try_window_shifted_mean_std_in(
        narrow_rows.iter().copied(),
        narrow_rows[0],
        narrow_rows.len(),
        0,
        &narrow_budget,
    )
    .unwrap();
    assert_eq!(mean, 3.75);
    assert_eq!(var, 7.1875);
    assert_eq!(std, 7.1875_f64.sqrt());
    assert_eq!(narrow_budget.live_bytes(), 0);
}

#[test]
fn wide_expansion_try_rounded_value_avoids_subnormal_double_rounding() {
    // (2 + 0.5 + 2^-126) * 2^-1074 is strictly above the midpoint 2.5 * 2^-1074,
    // so single rounding must yield 3 * 2^-1074 (not 2 * 2^-1074 from double rounding).
    let mut above_even = WideSum::default();
    above_even.try_add_bounded(Wide::new(1.0, -1073)).unwrap();
    above_even.try_add_bounded(Wide::new(1.0, -1075)).unwrap();
    above_even.try_add_bounded(Wide::new(1.0, -1200)).unwrap();
    assert_eq!(above_even.try_rounded_value().unwrap().to_bits(), 3);
    assert_eq!(
        above_even.try_rounded_value().unwrap().to_bits(),
        above_even.rounded_value().to_bits(),
    );

    // (3 + 0.5 - 2^-126) * 2^-1074 is strictly below 3.5 * 2^-1074, so it must
    // round down to 3 * 2^-1074 (not up to even 4 * 2^-1074).
    let mut below_odd = WideSum::default();
    below_odd.try_add_bounded(Wide::new(1.5, -1073)).unwrap();
    below_odd.try_add_bounded(Wide::new(1.0, -1075)).unwrap();
    below_odd.try_add_bounded(Wide::new(-1.0, -1200)).unwrap();
    assert_eq!(below_odd.try_rounded_value().unwrap().to_bits(), 3);
    assert_eq!(
        below_odd.try_rounded_value().unwrap().to_bits(),
        below_odd.rounded_value().to_bits(),
    );

    // Exact subnormal midpoints still round to nearest even.
    let mut tie_even = WideExpansion::with_budget(None);
    tie_even.try_add_bounded(Wide::new(1.0, -1073)).unwrap();
    tie_even.try_add_bounded(Wide::new(1.0, -1075)).unwrap();
    assert_eq!(tie_even.try_rounded_value().unwrap().to_bits(), 2);

    let mut tie_odd = WideExpansion::with_budget(None);
    tie_odd.try_add_bounded(Wide::new(1.5, -1073)).unwrap();
    tie_odd.try_add_bounded(Wide::new(1.0, -1075)).unwrap();
    assert_eq!(tie_odd.try_rounded_value().unwrap().to_bits(), 4);

    // Negative subnormal midpoint just below -2.5 * 2^-1074 rounds to -3 * 2^-1074.
    let mut neg_above = WideExpansion::with_budget(None);
    neg_above.try_add_bounded(Wide::new(-1.0, -1073)).unwrap();
    neg_above.try_add_bounded(Wide::new(-1.0, -1075)).unwrap();
    neg_above.try_add_bounded(Wide::new(-1.0, -1200)).unwrap();
    assert_eq!(
        neg_above.try_rounded_value().unwrap().to_bits(),
        (-f64::from_bits(3)).to_bits(),
    );
}

#[test]
fn sliding_wide_sums_tracks_infinities_separately_from_nan() {
    let rows = [
        [f64::INFINITY, 1.0],
        [2.0, f64::NEG_INFINITY],
        [f64::NEG_INFINITY, 3.0],
        [f64::INFINITY, f64::INFINITY],
        [5.0, f64::NAN],
        [7.0, 11.0],
        [13.0, 17.0],
    ];
    let mut sums = SlidingWideSums::<2>::with_budget(2, None);

    // Window [0..=1]: [+inf + 2.0 = +inf, 1.0 + (-inf) = -inf]
    sums.try_step_values(1, |i| rows[i]).unwrap();
    assert_eq!(sums.try_values().unwrap(), [f64::INFINITY, f64::NEG_INFINITY]);
    assert!(sums.sum(0).is_none());
    assert!(sums.sum(1).is_none());

    // Window [1..=2]: [2.0 + (-inf) = -inf, -inf + 3.0 = -inf]
    sums.try_step_values(2, |i| rows[i]).unwrap();
    assert_eq!(sums.try_values().unwrap(), [f64::NEG_INFINITY, f64::NEG_INFINITY]);

    // Window [2..=3]: [-inf + (+inf) = NaN, 3.0 + (+inf) = +inf]
    sums.try_step_values(3, |i| rows[i]).unwrap();
    let v3 = sums.try_values().unwrap();
    assert!(v3[0].is_nan());
    assert_eq!(v3[1], f64::INFINITY);

    // Window [3..=4]: [+inf + 5.0 = +inf, +inf + NaN = NaN]
    sums.try_step_values(4, |i| rows[i]).unwrap();
    let v4 = sums.try_values().unwrap();
    assert_eq!(v4[0], f64::INFINITY);
    assert!(v4[1].is_nan());

    // Window [4..=5]: [5.0 + 7.0 = 12.0, NaN + 11.0 = NaN]
    sums.try_step_values(5, |i| rows[i]).unwrap();
    let v5 = sums.try_values().unwrap();
    assert_eq!(v5[0], 12.0);
    assert!(v5[1].is_nan());
    assert!(sums.sum(0).is_some());
    assert!(sums.sum(1).is_none());

    // Window [5..=6]: [7.0 + 13.0 = 20.0, 11.0 + 17.0 = 28.0]
    sums.try_step_values(6, |i| rows[i]).unwrap();
    assert_eq!(sums.try_values().unwrap(), [20.0, 28.0]);
    assert!(sums.sum(0).is_some());
    assert!(sums.sum(1).is_some());

    // Single-channel finite checkpoint must reject an active infinity and accept once evicted.
    let mut single = SlidingWideSums::<1>::with_budget(2, None);
    let seq = [f64::INFINITY, 2.0, 4.0];
    single.try_step_values(1, |i| [seq[i]]).unwrap();
    let mut words = [0.0; SlidingWideSums::<1>::FINITE_CHECKPOINT_WORDS];
    assert_eq!(single.write_finite_checkpoint(&mut words), Err(WideWindowError::Invalid));
    single.try_step_values(2, |i| [seq[i]]).unwrap();
    assert_eq!(single.try_values().unwrap(), [6.0]);
    assert!(single.write_finite_checkpoint(&mut words).is_ok());
}

#[test]
fn try_repair_wide_means_rejects_tight_budget_and_repairs_when_admitted() {
    let zero_budget = SpillBudget::new(0);
    let mut short = [f64::NAN, f64::NAN];
    try_repair_wide_means(&mut short, 3, &zero_budget, |_| panic!("period > len reads no input"))
        .unwrap();
    assert_eq!(zero_budget.live_bytes(), 0);

    let mut out = [f64::NAN, f64::NAN, f64::NAN];
    let terms = [Wide::of(f64::MAX), Wide::of(f64::MAX), Wide::of(f64::MAX)];
    let refused = try_repair_wide_means(&mut out, 3, &zero_budget, |i| terms[i]);
    assert_eq!(refused, Err(SpillExhausted));
    assert_eq!(zero_budget.live_bytes(), 0);
    assert!(out[2].is_nan());

    let ample = SpillBudget::new(u128::MAX);
    try_repair_wide_means(&mut out, 3, &ample, |i| terms[i]).unwrap();
    assert_eq!(out[2], f64::MAX);
    assert_eq!(ample.live_bytes(), 0);
}

#[test]
fn scaled_text_to_f64_rejects_invalid_text_without_panicking() {
    assert_eq!(scaled_text_to_f64("abc", 0), None);
    assert_eq!(scaled_text_to_f64("", 0), None);
    assert_eq!(scaled_text_to_f64("NaN", 0), None);
    assert_eq!(scaled_text_to_f64("inf", 0), None);
    assert_eq!(scaled_text_to_f64("1.5", 0), None);
    assert_eq!(scaled_text_to_f64("1e5", 0), None);
    assert_eq!(scaled_text_to_f64(" 12 ", 0), None);
    assert_eq!(scaled_text_to_f64("125", 2), Some(1.25));
    assert_eq!(scaled_text_to_f64("-125", 2), Some(-1.25));
    assert_eq!(scaled_text_to_f64("+0", 0), Some(0.0));
}

#[test]
fn decode_unsigned_and_checkpoint_reject_negative_zero() {
    assert_eq!(decode_unsigned(-0.0), None);
    assert_eq!(decode_unsigned(0.0), Some(0));
    assert_eq!(decode_unsigned(42.0), Some(42));
    assert_eq!(decode_unsigned(f64::NAN), None);
    assert_eq!(decode_unsigned(f64::INFINITY), None);
    assert_eq!(decode_unsigned(f64::NEG_INFINITY), None);
    assert_eq!(decode_unsigned(-1.0), None);
    assert_eq!(decode_unsigned(1.5), None);
    assert_eq!(decode_unsigned(((1u64 << 53) + 2) as f64), None);

    let mut words = [0.0; SlidingWideSums::<1>::FINITE_CHECKPOINT_WORDS];
    words[0] = -0.0;
    assert!(
        SlidingWideSums::<'static, 1>::try_from_finite_checkpoint(2, 2, &words, None)
            .unwrap()
            .is_none()
    );
    words[0] = 0.0;
    assert!(
        SlidingWideSums::<'static, 1>::try_from_finite_checkpoint(2, 2, &words, None)
            .unwrap()
            .is_some()
    );
}

#[test]
fn quotient_and_interpolation_limbs_respect_budget_and_boundaries() {
    let q = f64::from_bits(1);
    let tight = SpillBudget::new(0);
    let mut out = [0.0; 7];
    assert_eq!(interpolate_linear_gap(0.0, 4.0 * q, &mut out, Some(&tight)), Err(SpillExhausted));

    let ample = SpillBudget::new(u128::MAX);
    interpolate_linear_gap(0.0, 4.0 * q, &mut out, Some(&ample)).unwrap();
    assert_eq!(out, [0.0, q, 2.0 * q, 2.0 * q, 2.0 * q, 3.0 * q, 4.0 * q]);
    assert_eq!(ample.live_bytes(), 0);

    let big = 2.0_f64.powi(600);
    let tiny = 2.0_f64.powi(-600);
    let build_cancel = || {
        let mut s = QuotientSum::default();
        for k in [3.0, 6.0, -2.0] {
            s.try_add_weighted_ratio_in(Wide::of(big), Wide::of(k * tiny), Wide::of(1.0), &ample).unwrap();
        }
        s
    };
    assert_eq!(build_cancel().divided_by(Wide::of(1.0), Some(&tight)), Err(SpillExhausted));
    assert_eq!(
        build_cancel().divided_by(Wide::of(1.0), Some(&ample)).unwrap().to_bits(),
        0.0_f64.to_bits()
    );

    let flat = [
        (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0), Quotient::of(1.0)),
        (Quotient::ratio_offset(Wide::of(2.0 * big), Wide::of(6.0 * tiny), -1.0), Quotient::of(2.0)),
    ];
    assert_eq!(
        centered_quotient_ratio(flat.into_iter(), Some(&ample)).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(ample.live_bytes(), 0);
}

#[test]
fn sliding_wma_linear_and_beta_respect_spill_budget() {
    let tight = SpillBudget::new(0);
    let extreme = [2.0_f64.powi(600), 2.0_f64.powi(-600), 2.0_f64.powi(600)];

    let mut wma = SlidingWmaState::with_budget(Some(&tight));
    assert_eq!(wma.try_step(2, 3, &extreme), Err(SpillExhausted));
    assert_eq!(tight.live_bytes(), 0);

    let mut lin = SlidingLinearState::with_budget(Some(&tight));
    assert_eq!(lin.try_step(2, 3, &extreme), Err(SpillExhausted));
    assert_eq!(tight.live_bytes(), 0);

    let mut beta = SlidingBetaState::with_budget(Some(&tight));
    let plain = |_| (f64::INFINITY, 1.0, true);
    let wide = |i| (
        Quotient::ratio_offset(Wide::of(1.0), Wide::of(3.0), 0.0),
        Quotient::of((i % 2) as f64),
    );
    assert_eq!(beta.try_step(2, 3, 3, &plain, &wide), Err(SpillExhausted));
    assert_eq!(tight.live_bytes(), 0);
}

#[test]
fn unanchored_variance_and_isa_fma_work_cross_platform() {
    let _has_fma: bool = isa::fma();
    let scale = 2.0_f64.powi(600);
    let data = [scale, 2.0 * scale, 3.0 * scale];
    let budget = SpillBudget::new(u128::MAX);
    let mut var = UnanchoredVariance::with_budget(Some(&budget));
    var.try_advance(2, 3, data.len(), &|i| data[i]).unwrap();
    let (mean, moment) = var.try_mean_and_moment().unwrap();
    assert_eq!(mean.value(), 2.0 * scale);
    assert_eq!(var.try_population_std_wide().unwrap().value(), (2.0_f64 / 3.0).sqrt() * scale);
    assert!(moment.parts().0 > 0.0);
}

#[test]
fn anchored_variance_correl_shifted_and_peak_respect_spill_budget() {
    let tight = SpillBudget::new(0);
    let ample = SpillBudget::new(u128::MAX);
    let wide_rows: Vec<f64> = (0..24).map(|i| 2.0_f64.powi(-900 + i * 70)).collect();

    // 1. SlidingVariance::anchored
    let mut var_tight = SlidingVariance::anchored(0, Some(&tight));
    assert_eq!(var_tight.try_step(23, 24, &|i| wide_rows[i]), Err(SpillExhausted));
    assert_eq!(tight.live_bytes(), 0);

    let mut var_ample = SlidingVariance::anchored(0, Some(&ample));
    var_ample.try_step(23, 24, &|i| wide_rows[i]).unwrap();
    assert!(ample.live_bytes() > 0);
    assert!(var_ample.try_read_var_stat(Some(1.0)).unwrap().is_finite());
    drop(var_ample);
    assert_eq!(ample.live_bytes(), 0);

    // 2. SlidingCorrel
    let mut correl_tight = SlidingCorrel::with_budget(Some(&tight));
    assert_eq!(
        correl_tight.try_step(23, 24, &wide_rows, &wide_rows, (wide_rows[0], wide_rows[0])),
        Err(SpillExhausted)
    );
    assert_eq!(tight.live_bytes(), 0);

    let mut correl_ample = SlidingCorrel::with_budget(Some(&ample));
    let r = correl_ample
        .try_step(23, 24, &wide_rows, &wide_rows, (wide_rows[0], wide_rows[0]))
        .unwrap();
    assert!(ample.live_bytes() > 0);
    assert!((r - 1.0).abs() <= 1e-12);
    drop(correl_ample);
    assert_eq!(ample.live_bytes(), 0);

    // 3. SlidingShiftedSums
    let mut shifted_tight = SlidingShiftedSums::<1>::with_budget(Some(&tight));
    assert_eq!(
        shifted_tight.try_step(true, true, 0..=23, None, None, |i| Some([wide_rows[i]])),
        Err(SpillExhausted)
    );
    assert_eq!(tight.live_bytes(), 0);

    let mut shifted_ample = SlidingShiftedSums::<1>::with_budget(Some(&ample));
    let sums = shifted_ample
        .try_step(true, true, 0..=23, None, None, |i| Some([wide_rows[i]]))
        .unwrap();
    assert!(sums.is_some());
    assert!(ample.live_bytes() > 0);
    drop(shifted_ample);
    assert_eq!(ample.live_bytes(), 0);

    // 4. PeakWindow
    let mut peak_tight = PeakWindow::with_budget(Some(&tight));
    assert_eq!(peak_tight.try_rebuild(0, 7, |i| i as f64), Err(SpillExhausted));
    assert_eq!(tight.live_bytes(), 0);

    let mut peak_ample = PeakWindow::with_budget(Some(&ample));
    peak_ample.try_rebuild(0, 7, |i| i as f64).unwrap();
    assert_eq!(peak_ample.peak(), 7.0);
    assert!(ample.live_bytes() > 0);
    drop(peak_ample);
    assert_eq!(ample.live_bytes(), 0);
}
