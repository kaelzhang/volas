//! Standalone allocator-instrumented integration test for frame window peak memory.

use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, measure_peak, CountingAllocator,
};
use volas_core::{Column, DType, DataFrame, VolasError};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure<T>(work: impl FnOnce() -> T) -> (T, u128) {
    let (value, peak) = measure_peak(work);
    (value, peak as u128)
}

fn check_values(actual: &Column, expected: &[f64]) {
    assert_eq!(actual.dtype(), DType::F64);
    assert_eq!(actual.len(), expected.len());
    let actual = (0..actual.len()).map(|i| {
        if actual.is_valid(i) { actual.get_f64(i) } else { f64::NAN }
    });
    for (row, (got, &want)) in actual.zip(expected).enumerate() {
        assert!(
            got.is_nan() && want.is_nan() || got.to_bits() == want.to_bits(),
            "row {row}: {got} vs {want}",
        );
    }
}

#[test]
fn frame_layout_peak_respects_admitted_memory_budget() {
    let frame = DataFrame::new(
        vec!["narrow".into(), "wide".into(), "int".into()],
        vec![
            Column::i32(vec![1, 2, 3, 4]),
            Column::f64(vec![1.0, f64::NAN, -3.0, 0.0]),
            Column::i64(vec![1, 2, 3, 4]),
        ],
        None,
    ).unwrap();
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(5)),
        min_periods: volas_compute::ObsCount(1),
        center: true,
        metric: WindowMetric::Mean,
        options: volas_core::ReductionOptions::default(),
    };
    let run = |cap| {
        let mut budget = ar7_capped_budget_with_quantum(cap, 512);
        let result = request.run_frame(&frame, &mut budget);
        if result.is_err() {
            assert_eq!(budget.report().reserved_bytes, 0);
        }
        result
    };
    let mut low = 0;
    let mut high = 1 << 20;
    while low < high {
        let mid = low + (high - low) / 2;
        if run(mid).is_ok() {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    assert!(matches!(run(high - 1), Err(VolasError::Memory(_))));
    let mut budget = ar7_capped_budget_with_quantum(high, 512);
    let (output, measured) = measure(|| request.run_frame(&frame, &mut budget));
    let output = output.unwrap();
    assert!(measured <= u128::from(high) + 512, "measured {measured} > high {high} + 512");
    for (original, column) in frame.columns().iter().zip(output.columns()) {
        let standalone = request.run(original, None, &mut MemoryBudget::tracked()).unwrap();
        assert!((0..frame.height()).all(|i| column.is_valid(i) == standalone.is_valid(i)));
        let expected = (0..frame.height()).map(|i| {
            if standalone.is_valid(i) { standalone.get_f64(i) } else { f64::NAN }
        }).collect::<Vec<_>>();
        check_values(column, &expected);
    }

    let invalid = DataFrame::new(
        vec!["first".into(), "invalid".into()],
        vec![Column::i32(vec![2]), Column::i64(vec![1 << 54])],
        None,
    ).unwrap();
    let mut budget = MemoryBudget::tracked_with_quantum(1);
    let _resident = budget.try_reserve(8, "resident data").unwrap();
    assert!(matches!(request.run_frame(&invalid, &mut budget), Err(VolasError::PrecisionLoss(_))));
    assert_eq!(budget.report().reserved_bytes, 8);
    assert_eq!(invalid.columns()[1].as_i64().unwrap(), &[1 << 54]);
}
