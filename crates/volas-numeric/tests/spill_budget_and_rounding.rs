//! Spill-budget enforcement, subnormal single-rounding, input validation,
//! limb-based rational arithmetic, and FMA-dispatched window tests.

use std::mem::size_of;

use volas_numeric::decimal::scaled_text_to_f64;
use volas_numeric::isa;
use volas_numeric::moments::{Dispersion, FixedNumerator};
use volas_numeric::quotient::{
    Quotient, QuotientSum, centered_quotient_ratio, interpolate_linear_gap,
};
use volas_numeric::state_words::decode_unsigned;
use volas_numeric::wide::{FixedWide, Wide, WideExpansion, try_wide_mean_in};
use volas_numeric::window::{
    PairStatistic, PeakWindow, SlidingBetaState, SlidingLinearState, SlidingPairState,
    SlidingShiftedSums, SlidingWideSums, SlidingWmaState, UnanchoredVariance,
    try_repair_wide_means,
};
use volas_numeric::{SpillAccountHandle, SpillBudget, SpillExhausted};

mod support;
use support::{allowance, SharedSpillAccount};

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
    let peak = ample.report().peak_bytes;
    assert_eq!(ample.report().live_bytes, 0);
    // 18 non-overlapping terms spill Partials<Wide> (32 * 16 B) AND ordered_mean's Partials<f64> (32 * 8 B).
    let wide_only = WideExpansion::spill_bytes(terms.len()) as u128;
    assert!(peak > wide_only, "expected peak ({peak}) > wide-only spill ({wide_only})");

    let tight_wide_only = SpillBudget::new(wide_only);
    assert_eq!(
        try_wide_mean_in(terms.iter().copied(), terms.len(), &tight_wide_only),
        Err(SpillExhausted),
    );
    assert_eq!(tight_wide_only.report().live_bytes, 0);

    let one_byte_short = SpillBudget::new(peak - 1);
    assert_eq!(
        try_wide_mean_in(terms.iter().copied(), terms.len(), &one_byte_short),
        Err(SpillExhausted),
    );
    assert_eq!(one_byte_short.report().live_bytes, 0);

    let exact_fit = SpillBudget::new(peak);
    let actual = try_wide_mean_in(terms.iter().copied(), terms.len(), &exact_fit).unwrap();
    assert_eq!(actual.parts(), hand_computed.parts());
    assert_eq!(exact_fit.report().live_bytes, 0);
}

#[test]
fn quotient_sum_divided_by_accounts_for_term_storage() {
    let ample = SpillBudget::new(u128::MAX);
    let mut sum = QuotientSum::default();
    for i in 1..=32 {
        sum.try_add_wide_in(Wide::of(i as f64), &ample).unwrap();
    }

    let measure = SpillBudget::new(u128::MAX);
    let expected = sum.divided_by(Wide::of(-3.0), &measure).unwrap();
    assert_eq!(expected, -528.0 / 3.0);
    let peak = measure.report().peak_bytes;
    assert!(peak > 0);
    assert_eq!(measure.report().live_bytes, 0);

    let short = SpillBudget::new(peak - 1);
    assert_eq!(sum.divided_by(Wide::of(-3.0), &short), Err(SpillExhausted));
    assert_eq!(short.report().live_bytes, 0);

    // Zero divisor exercises try_exact_sign under the same term_storage hold.
    let tiny = SpillBudget::new(1);
    assert_eq!(sum.divided_by(Wide::of(0.0), &tiny), Err(SpillExhausted));
    assert_eq!(tiny.report().live_bytes, 0);

    let exact_fit = SpillBudget::new(peak);
    let actual = sum.divided_by(Wide::of(-3.0), &exact_fit).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(exact_fit.report().live_bytes, 0);
}

#[test]
fn window_variance_single_window_respects_spill_budget() {
    let wide_rows: Vec<f64> = (0..18).map(|i| 2.0_f64.powi(-500 + i * 55)).collect();
    let read = |rows: &[f64], budget: &SpillBudget, ddof| -> Result<(f64, f64), SpillExhausted> {
        let n = rows.len();
        let mut state = UnanchoredVariance::with_budget(budget);
        state.try_advance(n - 1, n, n, &|i| rows[i])?;
        let certified = state.try_certified()?.unwrap();
        let kind = if ddof == 0 { Dispersion::Variance } else { Dispersion::StandardDeviation };
        Ok((certified.mean_wide().value(), certified.project(ddof, kind).unwrap()))
    };

    let n = wide_rows.len();
    let oracle = SpillBudget::new(1 << 20);
    let mut reference = WideExpansion::with_budget(&oracle);
    for (i, &row) in wide_rows.iter().enumerate() {
        let x = Wide::of(row);
        for _ in 1..n {
            reference.try_add_float_product_bounded(x, x).unwrap();
        }
        for &other in &wide_rows[i + 1..] {
            reference.try_add_float_product_bounded((-x).scale_pow2(1), Wide::of(other)).unwrap();
        }
    }
    let mean = (16.0_f64 / 9.0).next_up() * 2.0_f64.powi(430);
    let variance = reference.try_divided_by(Wide::of((n * n) as f64)).unwrap();
    // Nearest binary64 root of the exact squared result with divisor 18·17.
    let std = f64::from_bits(0x5afe_2b7d_ddfe_fa66);
    for ddof in [0, 1] {
        let expected_stat = if ddof == 0 { variance } else { std };
        let expected = (mean.to_bits(), expected_stat.to_bits());
        let ample = SpillBudget::new(u128::MAX);
        let actual = read(&wide_rows, &ample, ddof).unwrap();
        assert_eq!((actual.0.to_bits(), actual.1.to_bits()), expected);
        let peak = ample.report().peak_bytes;
        assert!(peak > 0);
        assert_eq!(ample.report().live_bytes, 0);

        let tight = SpillBudget::new(peak - 1);
        assert_eq!(read(&wide_rows, &tight, ddof), Err(SpillExhausted));
        assert_eq!(tight.report().live_bytes, 0);

        let exact = SpillBudget::new(peak);
        let actual = read(&wide_rows, &exact, ddof).unwrap();
        assert_eq!((actual.0.to_bits(), actual.1.to_bits()), expected);
        assert_eq!(exact.report().live_bytes, 0);
    }

    let narrow_rows = [1.0, 2.0, 4.0, 8.0];
    let narrow_budget = SpillBudget::new(1024);
    assert_eq!(read(&narrow_rows, &narrow_budget, 0).unwrap(), (3.75, 7.1875));
    let mut narrow = UnanchoredVariance::with_budget(&narrow_budget);
    narrow.try_advance(3, 4, 4, &|i| narrow_rows[i]).unwrap();
    assert_eq!(narrow.try_certified().unwrap().unwrap().project(0, Dispersion::StandardDeviation),
        Some(7.1875_f64.sqrt()));
    assert_eq!(narrow_budget.report().live_bytes, 0);
}

#[test]
fn wide_expansion_try_rounded_value_avoids_subnormal_double_rounding() {
    // (2 + 0.5 + 2^-126) * 2^-1074 is strictly above the midpoint 2.5 * 2^-1074,
    // so single rounding must yield 3 * 2^-1074 (not 2 * 2^-1074 from double rounding).
    let above_even = FixedWide::<3>::from_terms([
        Wide::new(1.0, -1073),
        Wide::new(1.0, -1075),
        Wide::new(1.0, -1200),
    ]);
    assert_eq!(above_even.as_expansion().try_rounded_value().unwrap().to_bits(), 3);
    assert_eq!(
        above_even.as_expansion().try_rounded_value().unwrap().to_bits(),
        above_even.rounded_value().to_bits(),
    );

    // (3 + 0.5 - 2^-126) * 2^-1074 is strictly below 3.5 * 2^-1074, so it must
    // round down to 3 * 2^-1074 (not up to even 4 * 2^-1074).
    let below_odd = FixedWide::<3>::from_terms([
        Wide::new(1.5, -1073),
        Wide::new(1.0, -1075),
        Wide::new(-1.0, -1200),
    ]);
    assert_eq!(below_odd.as_expansion().try_rounded_value().unwrap().to_bits(), 3);
    assert_eq!(
        below_odd.as_expansion().try_rounded_value().unwrap().to_bits(),
        below_odd.rounded_value().to_bits(),
    );

    // Exact subnormal midpoints still round to nearest even.
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    let mut tie_even = WideExpansion::with_budget(&budget);
    tie_even.try_add_bounded(Wide::new(1.0, -1073)).unwrap();
    tie_even.try_add_bounded(Wide::new(1.0, -1075)).unwrap();
    assert_eq!(tie_even.try_rounded_value().unwrap().to_bits(), 2);

    let mut tie_odd = WideExpansion::with_budget(&budget);
    tie_odd.try_add_bounded(Wide::new(1.5, -1073)).unwrap();
    tie_odd.try_add_bounded(Wide::new(1.0, -1075)).unwrap();
    assert_eq!(tie_odd.try_rounded_value().unwrap().to_bits(), 4);

    // Negative subnormal midpoint just below -2.5 * 2^-1074 rounds to -3 * 2^-1074.
    let mut neg_above = WideExpansion::with_budget(&budget);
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
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    let mut sums = SlidingWideSums::<2>::with_budget(2, &budget);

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
}

#[test]
fn try_repair_wide_means_rejects_tight_budget_and_repairs_when_admitted() {
    let zero_budget = SpillBudget::new(0);
    let mut short = [f64::NAN, f64::NAN];
    try_repair_wide_means(&mut short, 3, &zero_budget, |_| panic!("period > len reads no input"))
        .unwrap();
    assert_eq!(zero_budget.report().live_bytes, 0);

    let mut out = [f64::NAN, f64::NAN, f64::NAN];
    let terms = [Wide::of(f64::MAX), Wide::of(f64::MAX), Wide::of(f64::MAX)];
    let refused = try_repair_wide_means(&mut out, 3, &zero_budget, |i| terms[i]);
    assert_eq!(refused, Err(SpillExhausted));
    assert_eq!(zero_budget.report().live_bytes, 0);
    assert!(out[2].is_nan());

    let ample = SpillBudget::new(u128::MAX);
    try_repair_wide_means(&mut out, 3, &ample, |i| terms[i]).unwrap();
    assert_eq!(out[2], f64::MAX);
    assert_eq!(ample.report().live_bytes, 0);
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
}

#[test]
fn quotient_and_interpolation_limbs_respect_budget_and_boundaries() {
    let q = f64::from_bits(1);
    let tight = SpillBudget::new(0);
    let mut out = [0.0; 7];
    assert_eq!(interpolate_linear_gap(0.0, 4.0 * q, &mut out, &tight), Err(SpillExhausted));

    let ample = SpillBudget::new(u128::MAX);
    interpolate_linear_gap(0.0, 4.0 * q, &mut out, &ample).unwrap();
    assert_eq!(out, [0.0, q, 2.0 * q, 2.0 * q, 2.0 * q, 3.0 * q, 4.0 * q]);
    assert_eq!(ample.report().live_bytes, 0);

    let big = 2.0_f64.powi(600);
    let tiny = 2.0_f64.powi(-600);
    let build_cancel = || {
        let mut s = QuotientSum::default();
        for k in [3.0, 6.0, -2.0] {
            s.try_add_weighted_ratio_in(Wide::of(big), Wide::of(k * tiny), Wide::of(1.0), &ample).unwrap();
        }
        s
    };
    assert_eq!(build_cancel().divided_by(Wide::of(1.0), &tight), Err(SpillExhausted));
    assert_eq!(
        build_cancel().divided_by(Wide::of(1.0), &ample).unwrap().to_bits(),
        0.0_f64.to_bits()
    );

    let flat = [
        (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0), Quotient::of(1.0)),
        (Quotient::ratio_offset(Wide::of(2.0 * big), Wide::of(6.0 * tiny), -1.0), Quotient::of(2.0)),
    ];
    assert_eq!(
        centered_quotient_ratio(flat.into_iter(), &ample).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(ample.report().live_bytes, 0);
}

#[test]
fn sliding_wma_linear_and_beta_respect_spill_budget() {
    let tight = SpillBudget::new(0);
    let extreme = [2.0_f64.powi(600), 2.0_f64.powi(-600), 2.0_f64.powi(600)];

    let mut wma = SlidingWmaState::with_budget(&tight);
    assert_eq!(wma.try_step(2, 3, &extreme), Err(SpillExhausted));
    assert_eq!(tight.report().live_bytes, 0);

    let mut lin = SlidingLinearState::with_budget(&tight);
    assert_eq!(lin.try_step(2, 3, &extreme), Err(SpillExhausted));
    assert_eq!(tight.report().live_bytes, 0);

    let mut beta = SlidingBetaState::with_budget(&tight);
    let plain = |_| (f64::INFINITY, 1.0, true);
    let wide = |i| (
        Quotient::ratio_offset(Wide::of(1.0), Wide::of(3.0), 0.0),
        Quotient::of((i % 2) as f64),
    );
    assert_eq!(beta.try_step(2, 3, 3, &plain, &wide), Err(SpillExhausted));
    assert_eq!(tight.report().live_bytes, 0);
}

#[test]
fn unanchored_variance_and_isa_fma_work_cross_platform() {
    let _has_fma: bool = isa::fma();
    let scale = 2.0_f64.powi(600);
    let data = [scale, 2.0 * scale, 3.0 * scale];
    let budget = SpillBudget::new(u128::MAX);
    let mut var = UnanchoredVariance::with_budget(&budget);
    var.try_advance(2, 3, data.len(), &|i| data[i]).unwrap();
    let certified = var.try_certified().unwrap().unwrap();
    assert_eq!(certified.mean_wide().value(), 2.0 * scale);
    assert_eq!(certified.project(0, Dispersion::StandardDeviation), Some((2.0_f64 / 3.0).sqrt() * scale));
    assert!(certified.variance_wide(0).unwrap().parts().0 > 0.0);
}

#[test]
fn variance_correlation_shifted_sums_and_peaks_respect_spill_budget() {
    let tight = SpillBudget::new(0);
    let ample = SpillBudget::new(u128::MAX);
    let wide_rows: Vec<f64> = (0..24).map(|i| 2.0_f64.powi(-900 + i * 70)).collect();

    let mut var_tight = UnanchoredVariance::with_budget(&tight);
    assert_eq!(var_tight.try_advance(23, 24, 24, &|i| wide_rows[i]), Err(SpillExhausted));
    assert_eq!(tight.report().live_bytes, 0);

    let mut var_ample = UnanchoredVariance::with_budget(&ample);
    var_ample.try_advance(23, 24, 24, &|i| wide_rows[i]).unwrap();
    assert!(ample.report().live_bytes > 0);
    assert!(var_ample.try_certified().unwrap().unwrap().project(0, Dispersion::StandardDeviation).unwrap().is_finite());
    drop(var_ample);
    assert_eq!(ample.report().live_bytes, 0);

    let mut correl_tight = SlidingPairState::with_budget(&tight);
    assert_eq!(wide_rows.iter().try_for_each(|&x| correl_tight.try_update((x, x), true, true)), Err(SpillExhausted));
    assert_eq!(tight.report().live_bytes, 0);

    let mut correl_ample = SlidingPairState::with_budget(&ample);
    for &x in &wide_rows {
        correl_ample.try_update((x, x), true, true).unwrap();
    }
    let r = correl_ample.try_read(PairStatistic::Correlation).unwrap();
    assert!(ample.report().live_bytes > 0);
    assert!((r - 1.0).abs() <= 1e-12);
    drop(correl_ample);
    assert_eq!(ample.report().live_bytes, 0);

    // 3. SlidingShiftedSums
    let mut shifted_tight = SlidingShiftedSums::<1>::with_budget(&tight);
    assert_eq!(
        shifted_tight.try_step(true, true, 0..=23, None, None, |i| Some([wide_rows[i]])),
        Err(SpillExhausted)
    );
    assert_eq!(tight.report().live_bytes, 0);

    let mut shifted_ample = SlidingShiftedSums::<1>::with_budget(&ample);
    let sums = shifted_ample
        .try_step(true, true, 0..=23, None, None, |i| Some([wide_rows[i]]))
        .unwrap();
    assert!(sums.is_some());
    assert!(ample.report().live_bytes > 0);
    drop(shifted_ample);
    assert_eq!(ample.report().live_bytes, 0);

    // 4. PeakWindow
    let mut peak_tight = PeakWindow::with_budget(&tight);
    assert_eq!(peak_tight.try_rebuild(0, 7, |i| i as f64), Err(SpillExhausted));
    assert_eq!(tight.report().live_bytes, 0);

    let mut peak_ample = PeakWindow::with_budget(&ample);
    peak_ample.try_rebuild(0, 7, |i| i as f64).unwrap();
    assert_eq!(peak_ample.peak(), 7.0);
    assert!(ample.report().live_bytes > 0);
    drop(peak_ample);
    assert_eq!(ample.report().live_bytes, 0);
}


#[test]
fn quotient_terms_charge_both_live_owners_until_release() {
    // The first term's allocation is one stored term record.
    let bytes = QuotientSum::term_bytes() as u128;
    let ledger = SpillBudget::new(bytes);
    let mut first = QuotientSum::default();
    let mut second = QuotientSum::default();
    first.try_add_wide_in(Wide::of(1.0), &ledger).unwrap();
    assert_eq!(ledger.report().live_bytes, bytes);
    assert_eq!(second.try_add_wide_in(Wide::of(2.0), &ledger), Err(SpillExhausted));
    assert_eq!(ledger.report().live_bytes, bytes);
    let read = SpillBudget::new(1 << 20);
    assert_eq!(first.try_total_in(&read).unwrap(), 1.0);
    assert_eq!(ledger.report().live_bytes, 0);
    second.try_add_wide_in(Wide::of(2.0), &ledger).unwrap();
    assert_eq!(ledger.report().live_bytes, bytes);
    assert_eq!(second.try_total_in(&read).unwrap(), 2.0);
    assert_eq!(ledger.report().live_bytes, 0);
}

#[test]
fn covariance_rejects_insufficient_degrees_before_centering() {
    use volas_numeric::window::{PairStatistic, SlidingPairState};
    let budget = SpillBudget::new(0);
    let mut pairs = SlidingPairState::with_budget(&budget);
    pairs.try_update((1.0, 2.0), true, false).unwrap();
    assert_eq!(pairs.try_read(PairStatistic::Covariance(0)).unwrap(), 0.0);
    for ddof in [1, 2, usize::MAX] {
        assert!(pairs.try_read(PairStatistic::Covariance(ddof)).unwrap().is_nan());
    }
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn paired_updates_refund_the_entire_failed_candidate() {
    use volas_numeric::window::{PairStatistic, SlidingPairState};
    for (x_spills_first, cap) in [
        (true, 0),
        (false, 0),
        (true, WideExpansion::spill_bytes(WideExpansion::INLINE_WORDS + 1) as u128),
    ] {
        let (budget, account) = allowance(cap);
        let mut pairs = SlidingPairState::with_budget(&budget);
        let values = |i| {
            let value = 2.0_f64.powi(-1000 + 120 * i);
            if x_spills_first && cap == 0 { (value, 0.0) }
            else if !x_spills_first { (1.0, value) }
            else { (value, value) }
        };
        for i in 0..16 {
            pairs.try_update(values(i), true, false).unwrap();
        }
        for _ in 0..2 {
            assert_eq!(pairs.try_update(values(16), true, false), Err(SpillExhausted));
            assert_eq!(pairs.count(), 16);
            assert_eq!(budget.report().live_bytes, 0);
        }
        if cap == 0 {
            // One side is constant on both fixtures, so the cross-moment is zero.
            account.set_cap(1 << 20);
            assert_eq!(pairs.try_read(PairStatistic::Covariance(1)).unwrap().to_bits(), 0);
            pairs.try_update(values(16), true, false).unwrap();
            assert_eq!(pairs.count(), 17);
            assert_eq!(pairs.try_read(PairStatistic::Covariance(1)).unwrap().to_bits(), 0);
        }
    }
}

#[test]
fn copied_quotient_expansions_share_storage_credit_and_refund_failed_copies() {
    let (ledger, account) = allowance(1 << 20);
    let mut numerator = WideExpansion::with_budget(&ledger);
    for i in 0..18 {
        numerator.try_add_bounded(Wide::new(1.0, i * 60)).unwrap();
    }
    let unit = FixedWide::<1>::of(2.0);
    let source = ledger.report().live_bytes;
    let term = QuotientSum::term_bytes();
    let box_bytes = size_of::<(WideExpansion<'static>, WideExpansion<'static>)>();
    let copy_bytes = 18 * size_of::<Wide>();
    let extra = (term + box_bytes + copy_bytes) as u128;
    let mut quotient = QuotientSum::default();

    account.set_cap(source + extra - 1);
    assert_eq!(
        quotient.try_add_weighted_expansion_ratio_in(&numerator, unit.as_expansion(), Wide::of(1.0), &ledger),
        Err(SpillExhausted)
    );
    assert_eq!(ledger.report().live_bytes, source);
    account.set_cap(source + extra);
    quotient.try_add_weighted_expansion_ratio_in(&numerator, unit.as_expansion(), Wide::of(1.0), &ledger).unwrap();
    assert_eq!(ledger.report().live_bytes, source + extra);
    drop(numerator);
    assert_eq!(ledger.report().live_bytes, extra);
    account.set_cap(1 << 20);
    // The next term is sixty exponents below the highest term, so only
    // 2^1020 contributes to the rounded numerator. Division by two is exact.
    assert_eq!(quotient.try_total_in(&ledger).unwrap().to_bits(), 2.0_f64.powi(1019).to_bits());
    assert_eq!(ledger.report().live_bytes, 0);
}
#[test]
fn exact_recovery_box_admits_and_refunds_its_payload_bytes() {
    use volas_numeric::{exact::RecoveryBox, SpillBudget, SpillExhausted};

    let payload = [17_u64, 23, 42];
    let bytes = std::mem::size_of_val(&payload) as u128;
    let tight = SpillBudget::new(bytes - 1);
    assert!(matches!(RecoveryBox::try_new(payload, &tight), Err(SpillExhausted)));
    assert_eq!(tight.report().live_bytes, 0);
    assert_eq!(tight.report().peak_bytes, 0);

    let exact = SpillBudget::new(bytes);
    let owned = RecoveryBox::try_new(payload, &exact).unwrap();
    assert_eq!(*owned, [17, 23, 42]);
    assert_eq!(exact.report().live_bytes, bytes);
    assert_eq!(exact.report().peak_bytes, bytes);
    assert!(matches!(RecoveryBox::try_new(payload, &exact), Err(SpillExhausted)));
    assert_eq!(exact.report().live_bytes, bytes);
    drop(owned);
    assert_eq!(exact.report().live_bytes, 0);
    assert_eq!(exact.report().peak_bytes, bytes);
}

#[test]
fn cumulative_sum_entries_fund_recovery_after_a_finite_overflow() {
    use volas_numeric::{exact::Csum, SpillBudget, SpillExhausted};

    // The mathematical sum is MAX even though the first two terms overflow.
    let terms = [f64::MAX, f64::MAX, -f64::MAX];
    let rows = terms.map(|value| [value, 1.0]);
    let tight = SpillBudget::new(0);
    assert!(matches!(Csum::try_of(terms, &tight), Err(SpillExhausted)));
    assert!(matches!(Csum::try_of_rows(rows, &tight), Err(SpillExhausted)));
    assert_eq!(tight.report().live_bytes, 0);
    assert_eq!(tight.report().peak_bytes, 0);

    let room = SpillBudget::new(4096);
    let single = Csum::try_of(terms, &room).unwrap();
    let [expanded, ordinary] = Csum::try_of_rows(rows, &room).unwrap();
    assert_eq!(single.value().to_bits(), f64::MAX.to_bits());
    assert_eq!(expanded.value().to_bits(), f64::MAX.to_bits());
    assert_eq!(ordinary.value().to_bits(), 3.0_f64.to_bits());
    assert_eq!(room.report().live_bytes, 0);
}

#[test]
fn fixed_numerator_resume_cancels_extreme_terms_and_rounds_the_retained_sum() {
    use volas_numeric::exact::Csum;

    let tiny = f64::from_bits(1);
    let mut sum = FixedNumerator::new();
    sum.add_product(f64::MAX, 2);
    sum.add_wide_product(Wide::new(1.0, -1075), 1);
    let mut bytes = [0; FixedNumerator::ENCODED_LEN];
    assert!(sum.encode(&mut bytes));
    assert!(FixedNumerator::decode(&bytes[..bytes.len() - 1]).is_none());
    let mut resumed = FixedNumerator::decode(&bytes).unwrap();
    let mut expired = FixedNumerator::new();
    expired.add_product(f64::MAX, 2);
    resumed.sub(expired);
    assert_eq!(resumed.divide(1).to_bits(), 0);
    let mut entering = FixedNumerator::new();
    entering.add_product(tiny, 1);
    resumed.add(entering);
    assert_eq!(resumed.divide(1).to_bits(), 2);
    assert!(entering.matches_sum(Csum::from_parts(tiny, 0.0, true)));
    assert_eq!(entering.csum().value().to_bits(), 1);
    let budget = SpillBudget::new(0);
    assert_eq!(resumed.try_expansion(&budget).unwrap().try_divided_by(Wide::of(1.0)).unwrap().to_bits(), 2);
}

#[test]
fn parent_account_credits_storage_across_numeric_operations() {
    use volas_numeric::exact::RecoveryBox;

    let payload = [1_u64; 4];
    let bytes = size_of::<[u64; 4]>() as u128;
    let (first, account) = allowance(bytes);
    let second = SpillBudget::with_account_handle(
        SpillAccountHandle::try_new(SharedSpillAccount(account)).unwrap(),
    );
    let first_allocation = RecoveryBox::try_new(payload, &first).unwrap();
    assert!(matches!(RecoveryBox::try_new(payload, &second), Err(SpillExhausted)));
    assert_eq!(first.report().live_bytes, bytes);
    assert_eq!(second.report().live_bytes, 0);
    drop(first_allocation);
    let second_allocation = RecoveryBox::try_new(payload, &second).unwrap();
    assert!(matches!(RecoveryBox::try_new(payload, &first), Err(SpillExhausted)));
    drop(second_allocation);
    assert_eq!(first.report().live_bytes, 0);
    assert_eq!(second.report().live_bytes, 0);
}
