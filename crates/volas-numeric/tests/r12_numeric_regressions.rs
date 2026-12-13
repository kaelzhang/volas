use std::mem::size_of;

use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{try_wide_mean_in, Wide, WideExpansion, WideSum};
use volas_numeric::window::{
    try_window_shifted_mean_std_in, try_window_shifted_var_stat_in, SlidingWideSums,
    WideWindowError,
};
use volas_numeric::{SpillBudget, SpillExhausted};

#[test]
fn r12_01_try_wide_mean_in_charges_ordered_mean_under_tight_budget() {
    let terms: Vec<Wide> = (0..18).map(|i| Wide::new(1.0, i * 55)).collect();

    let ample = SpillBudget::new(u128::MAX);
    let expected = try_wide_mean_in(terms.iter().copied(), terms.len(), &ample).unwrap();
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
    assert_eq!(actual.parts(), expected.parts());
    assert_eq!(exact_fit.live_bytes(), 0);
}

#[test]
fn r12_01_quotient_sum_divided_by_accounts_for_term_storage() {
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
fn r12_01_window_variance_single_window_respects_spill_budget() {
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
fn r12_02_wide_expansion_try_rounded_value_avoids_subnormal_double_rounding() {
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
fn r12_08_sliding_wide_sums_tracks_infinities_separately_from_nan() {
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
