//! Regression tests for volas-numeric budget enforcement, input validation,
//! limb-based rational arithmetic, and FMA-dispatched variance reads.

use volas_numeric::algebra::try_value_minus_mean;
use volas_numeric::decimal::scaled_text_to_f64;
use volas_numeric::isa;
use volas_numeric::quotient::{
    Quotient, QuotientSum, centered_quotient_ratio, interpolate_linear_gap,
};
use volas_numeric::state_words::decode_unsigned;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::window::{
    PeakWindow, SlidingBetaState, SlidingCorrel, SlidingLinearState, SlidingShiftedSums,
    SlidingVariance, SlidingWideSums, SlidingWmaState, UnanchoredVariance, try_repair_wide_means,
};
use volas_numeric::{SpillBudget, SpillExhausted};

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
fn try_value_minus_mean_forwards_sum_budget() {
    let budget = SpillBudget::new(u128::MAX);
    let mut sum = WideExpansion::with_budget(Some(&budget));
    for i in 0..24 {
        sum.try_add(Wide::new(1.0, -900 + i * 70)).unwrap();
    }
    let live_after_sum = budget.live_bytes();
    assert!(live_after_sum > 0, "expected spilled expansion");

    // Leave zero remaining headroom for try_value_minus_mean's temporary expansion.
    budget.set_limit(live_after_sum).unwrap();
    assert_eq!(try_value_minus_mean(1.0, &sum, 24), Err(SpillExhausted));
    assert_eq!(budget.live_bytes(), live_after_sum);

    // Restore headroom and verify bit-exact agreement with an unbudgeted expansion.
    budget.set_limit(u128::MAX).unwrap();
    let mut unbudgeted = WideExpansion::with_budget(None);
    for i in 0..24 {
        unbudgeted.try_add(Wide::new(1.0, -900 + i * 70)).unwrap();
    }
    let expected = try_value_minus_mean(1.0, &unbudgeted, 24).unwrap();
    let got = try_value_minus_mean(1.0, &sum, 24).unwrap();
    assert_eq!(got.to_bits(), expected.to_bits());
    drop(sum);
    assert_eq!(budget.live_bytes(), 0);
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
