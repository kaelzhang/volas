//! Contract regression tests for Lane 5 (`volas-compute`):
//! - Typed `WindowSpan::Fixed(RowSpan(..))` / `WindowSpan::Expanding` and `ObsCount` semantics.
//! - `WindowMetric::Nunique` (`presence`) refusal under a tiny `MemoryBudget` with zero committed leak.
//! - `MoneyFlowIndex` batch (`IndicatorCodec::column`) vs incremental (`IndicatorCodec::step`) bit-for-bit equality.

use volas_compute::window::{WindowMetric, WindowRequest};
use volas_compute::{
    IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorOptions, ObsCount, RowSpan,
    WindowSpan,
};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};
use volas_core::{Column, PhysicalRow, ReductionOptions, VolasError};

#[test]
fn window_span_fixed_and_expanding_with_obs_count_semantics() {
    let data = Column::f64(vec![10.0, 20.0, 30.0, 40.0, 50.0]);
    let mut budget = MemoryBudget::tracked();

    // Fixed window of 3 rows requiring at least 2 observations.
    let fixed = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(3)),
        min_periods: ObsCount(2),
        center: false,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    let out = fixed.run(&data, None, &mut budget).unwrap();
    assert!(!out.is_valid(0));
    assert_eq!(out.get_f64(1), 15.0);
    assert_eq!(out.get_f64(2), 20.0);
    assert_eq!(out.get_f64(3), 30.0);
    assert_eq!(out.get_f64(4), 40.0);

    // Fixed window rejects min_periods > span.
    let invalid = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(2)),
        min_periods: ObsCount(3),
        center: false,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    assert!(matches!(invalid.run(&data, None, &mut budget), Err(VolasError::Value(_))));

    // Expanding window accumulates from row 0 once ObsCount threshold is met.
    let expanding = WindowRequest::Trailing {
        span: WindowSpan::Expanding,
        min_periods: ObsCount(2),
        center: false,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    let out = expanding.run(&data, None, &mut budget).unwrap();
    assert!(!out.is_valid(0));
    assert_eq!(out.get_f64(1), 15.0);
    assert_eq!(out.get_f64(2), 20.0);
    assert_eq!(out.get_f64(3), 25.0);
    assert_eq!(out.get_f64(4), 30.0);
}

#[test]
fn presence_nunique_refuses_under_tiny_budget_with_zero_committed_bytes() {
    let data = Column::f64((0..256).map(|i| (i % 64) as f64).collect());
    let request = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(32)),
        min_periods: ObsCount(1),
        center: false,
        metric: WindowMetric::Nunique,
        options: ReductionOptions::default(),
    };

    // Tiny budget cannot fund the HashMap + output buffer; must fail cleanly with zero leak.
    let mut tiny = ar7_capped_budget_with_quantum(64, 64);
    let err = request
        .run(&data, None, &mut tiny)
        .expect_err("presence nunique must refuse under a 64-byte cap");
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tiny.report().reserved_bytes, 0);
    assert!(tiny.report().refusal_count >= 1);

    // Sufficient budget succeeds and releases all reserved bytes once the output drops.
    let mut ample = ar7_capped_budget(1 << 20);
    {
        let out = request.run(&data, None, &mut ample).unwrap();
        assert_eq!(out.len(), 256);
        assert_eq!(out.get_f64(31), 32.0);
    }
    assert_ar7_cap_bounded(&ample);
    assert_ar7_reclaimed(&ample, 1);
}

#[test]
fn mfi_batch_and_incremental_step_are_bit_identical() {
    let n = 64usize;
    let high = Column::f64((0..n).map(|i| 105.0 + (i as f64 * 0.37).sin() * 4.0).collect());
    let low = Column::f64((0..n).map(|i| 95.0 + (i as f64 * 0.29).cos() * 3.0).collect());
    let close = Column::f64((0..n).map(|i| 100.0 + (i as f64 * 0.53).sin() * 3.5).collect());
    let volume = Column::f64((0..n).map(|i| 1_000.0 + ((i * 73) % 500) as f64).collect());
    let cols = [&high, &low, &close, &volume];

    let period = 14;
    let origin = PhysicalRow(17);
    let codec = IndicatorCodec::new(
        IndicatorKernel::MoneyFlowIndex { period },
        IndicatorOptions::default(),
    )
    .unwrap();

    let mut budget = MemoryBudget::tracked();
    let batch = codec.column(&cols, origin, &mut budget).unwrap();

    let mut ws = budget.try_reserve(0, "mfi incremental contract").unwrap();
    let mut state = codec.start(origin.0, &mut ws).unwrap();
    let input = IndicatorInput {
        columns: &cols,
        origin,
    };
    for row in 0..n {
        let step = codec
            .step(&mut state, input, PhysicalRow(origin.0 + row), &mut ws)
            .unwrap();
        match (batch.is_valid(row), step) {
            (false, volas_compute::IndicatorStep::Value(volas_core::Scalar::NA(_))) => {}
            (true, volas_compute::IndicatorStep::Value(volas_core::Scalar::F64(val))) => {
                assert_eq!(
                    val.to_bits(),
                    batch.get_f64(row).to_bits(),
                    "MFI batch/step bit mismatch at row {row}"
                );
            }
            (valid, got) => {
                panic!("MFI validity mismatch at row {row}: batch valid={valid}, step={got:?}");
            }
        }
    }
    drop(state);
    drop(ws);
    drop(batch);
    assert_eq!(budget.report().reserved_bytes, 0);
}
