use crate::raw::codec_test_support::{capture_words_with, column_values_with, resume_batch_with, resume_one_with};
use crate::raw::indicators::test_support::{budget, col, values};
use crate::raw::indicators::VolatilityCodec;
use crate::{IndicatorCodec, IndicatorKernel};
use volas_core::NanPolicy;
use crate::IndicatorOptions;

fn assert_same_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "row {row}: {a:?} != {b:?}"
        );
    }
}

#[test]
fn tsi_seeds_after_leading_nan_with_wide_momentum() {
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    for close in [
        [f64::NAN, 0.0, 1e308, -1e308, 1e308, -1e308, 1e308],
        [f64::NAN, 0.0, 1e307, 2e307, 1e308, -1e308, 1e308],
    ] {
        let scaled = close.map(|x| x * 0.25);
        let kernel = IndicatorKernel::Tsi { long: 2, short: 2 };
        let full = column_values_with(kernel.clone(), omit, &[&close], 0).unwrap();
        let reference = column_values_with(kernel.clone(), omit, &[&scaled], 0).unwrap();
        assert!(reference[4].is_finite());
        assert_same_bits(&full, &reference);
        assert_same_bits(&values(crate::indicators::tsi(&col(&close), 2, 2, omit, &mut budget()).unwrap()), &full);
        for (long, short) in [(0, 2), (2, 0)] {
            assert!(crate::indicators::tsi(&col(&close), long, short, omit, &mut budget()).is_err());
            assert!(IndicatorCodec::new(IndicatorKernel::Tsi { long, short }, omit).is_err());
        }
        for cut in 1..close.len() {
            let prefix = column_values_with(kernel.clone(), omit, &[&close[..cut]], 0).unwrap();
            assert_same_bits(&prefix, &full[..cut]);
            let state = capture_words_with(kernel.clone(), omit, &[&close[..cut]], 0).unwrap();
            let (one, next) = resume_one_with(kernel.clone(), omit, &[&close], 0, cut, &state).unwrap();
            assert_same_bits(&[one], &full[cut..cut + 1]);
            assert_same_bits(&next, &capture_words_with(kernel.clone(), omit, &[&close[..cut + 1]], 0).unwrap());
            let (tail, final_state) = resume_batch_with(kernel.clone(), omit, &[&close], 0, cut, &state).unwrap();
            assert_same_bits(&tail, &full[cut..]);
            assert_same_bits(&final_state, &capture_words_with(kernel.clone(), omit, &[&close], 0).unwrap());
        }
    }
}

#[test]
fn mass_index_seeds_after_leading_nan_with_wide_ranges() {
    let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    for first_overflow in [2, 20] {
        let mut high = [1e307; 24];
        let mut low = [-1e307; 24];
        high[0] = f64::NAN;
        low[0] = f64::NAN;
        high[first_overflow..].fill(1e308);
        low[first_overflow..].fill(-1e308);
        let kernel = IndicatorKernel::MassIndex { period: 2 };
        let full = column_values_with(kernel.clone(), omit, &[&high, &low], 0).unwrap();
        let reference = column_values_with(kernel.clone(), omit, &[&high.map(|x| x * 0.25), &low.map(|x| x * 0.25)], 0).unwrap();
        assert!(reference[18].is_finite());
        assert_same_bits(&full, &reference);
        assert_same_bits(&values(crate::indicators::mass_index(&col(&high), &col(&low), 2, 0, omit, &mut budget()).unwrap()), &full);
        for cut in 1..high.len() {
            let prefix = column_values_with(kernel.clone(), omit, &[&high[..cut], &low[..cut]], 0).unwrap();
            assert_same_bits(&prefix, &full[..cut]);
            let state = capture_words_with(kernel.clone(), omit, &[&high[..cut], &low[..cut]], 0).unwrap();
            let (one, next) = resume_one_with(kernel.clone(), omit, &[&high, &low], 0, cut, &state).unwrap();
            assert_same_bits(&[one], &full[cut..cut + 1]);
            assert_same_bits(&next, &capture_words_with(kernel.clone(), omit, &[&high[..cut + 1], &low[..cut + 1]], 0).unwrap());
            let (tail, final_state) = resume_batch_with(kernel.clone(), omit, &[&high, &low], 0, cut, &state).unwrap();
            assert_same_bits(&tail, &full[cut..]);
            assert_same_bits(&final_state, &capture_words_with(kernel.clone(), omit, &[&high, &low], 0).unwrap());
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn natr_resume_can_smooth_a_lowered_atr_at_the_largest_period() {
    let high = [0.0, f64::MAX, f64::MAX];
    let low = [0.0, -f64::MAX, -f64::MAX];
    let close = [0.0, f64::MAX, f64::MAX];
    let seeded = VolatilityCodec::natr(1).capture([&high[..2], &low[..2], &close[..2]]).unwrap();
    let mut words = vec![0.0; VolatilityCodec::natr(1).bound_words()];
    VolatilityCodec::natr(1).write_bound(seeded, &mut words).unwrap();
    // Rebind the captured lowered-ATR state to period = usize::MAX to exercise max-period smoothing.
    let largest = VolatilityCodec::natr(usize::MAX);
    let mut bound = words[..words.len() - 4].to_vec();
    bound.extend_from_slice(&[2.0, usize::MAX as f64, 0.0, 0.0]);
    let mut block_state = largest.restore_typed(&bound).unwrap();
    let out = [largest.advance_typed(&mut block_state, [high[2], low[2], close[2]], 1).unwrap()];
    assert_same_bits(&out, &[200.0]);
    let mut single_state = largest.restore_typed(&bound).unwrap();
    let one = largest.advance(&mut single_state, [high[2], low[2], close[2]]).unwrap();
    assert_same_bits(&[one], &out);
    let mut next_block = vec![0.0; largest.bound_words()];
    let mut next_single = vec![0.0; largest.bound_words()];
    largest.write_bound(block_state, &mut next_block).unwrap();
    largest.write_bound(single_state, &mut next_single).unwrap();
    assert_same_bits(&next_single, &next_block);
}
