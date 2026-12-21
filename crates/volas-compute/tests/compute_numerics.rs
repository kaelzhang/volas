//! Public window and indicator numeric recovery tests.
//! Raw indicator numeric/resume tests (`tsi`, `mass_index`, `natr`)
//! moved to inner unit tests in `src/raw/indicators/numerics_tests.rs`.

use volas_compute::{indicators, window};
use volas_core::{Column, MemoryBudget, NanPolicy, ReductionOptions};
use volas_compute::{Clock, IndicatorOptions};

fn assert_same_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "row {row}: {a:?} != {b:?}"
        );
    }
}

fn col_to_f64(col: &Column) -> Vec<f64> {
    (0..col.len())
        .map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN })
        .collect()
}

#[test]
fn window_correlation_recovers_underflowed_cross_products() {
    let x = [3e-154, -3e-154, 1e-171, -1e-171];
    let y = [1e-171, -1e-171, 3e-154, -3e-154];
    let expected = volas_numeric::moments::try_corr(&x, &y, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
    assert_ne!(expected, 0.0);
    for window in [4, usize::MAX] {
        let actual = window::corr(&Column::f64(x.to_vec()), &Column::f64(y.to_vec()), window, 4, ReductionOptions::default(), &mut MemoryBudget::tracked()).unwrap();
        assert!((0..3).all(|row| !actual.is_valid(row)));
        assert!(actual.is_valid(3));
        assert_same_bits(&[actual.get_f64(3)], &[expected]);
    }
}

#[test]
fn brar_ar_recovers_both_sides_of_a_wide_cancellation() {
    let tiny = f64::MIN_POSITIVE;
    let open = Column::f64(vec![-1e308, 1e308, 0.0, 0.0]);
    let high = Column::f64(vec![1e308, -1e308, tiny, tiny]);
    let low = Column::f64(vec![-1e308, 1e308, -tiny, -tiny]);
    let opts = IndicatorOptions::default();
    let mut budget = MemoryBudget::tracked();
    let full = col_to_f64(&indicators::brar_ar(&open, &high, &low, 3, 0, opts, &mut budget).unwrap());
    assert_same_bits(&full[..3], &[f64::NAN, f64::NAN, 100.0]);
    let open_s = open.slice_in_budget(0, 3, &mut budget).unwrap();
    let high_s = high.slice_in_budget(0, 3, &mut budget).unwrap();
    let low_s = low.slice_in_budget(0, 3, &mut budget).unwrap();
    let head = col_to_f64(
        &indicators::brar_ar(
            &open_s,
            &high_s,
            &low_s,
            3,
            0,
            opts,
            &mut budget,
        )
        .unwrap(),
    );
    assert_same_bits(&head, &full[..3]);
}

#[test]
fn brar_br_keeps_a_subnormal_ratio_when_a_difference_overflows() {
    let high = Column::f64(vec![0.0, 1e308, 0.00390625]);
    let low = Column::f64(vec![0.0, -f64::MAX, 0.0]);
    let close = Column::f64(vec![1e308, 0.0, 0.0]);
    let expected = (0.00390625 / (1e308 * 0.5 + f64::MAX * 0.5)) * 50.0;
    assert!(expected.is_subnormal());
    let actual = col_to_f64(
        &indicators::brar_br(&high, &low, &close, 2, 0, IndicatorOptions::default(), &mut MemoryBudget::tracked())
            .unwrap(),
    );
    assert!(
        (actual[2] / expected - 1.0).abs() < 1e-11,
        "{actual:?} vs {expected}"
    );
}

#[test]
fn ewm_sum_recovers_after_overflow_and_decay() {
    let max = f64::MAX;
    let data = [max, max, 0.0, 0.0];
    let actual = window::ewm_sum(&Column::f64(data.to_vec()), 0.5, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::tracked()).unwrap();
    assert_same_bits(actual.as_f64().unwrap(), &[max, f64::INFINITY, max * 0.75, max * 0.375]);
}
