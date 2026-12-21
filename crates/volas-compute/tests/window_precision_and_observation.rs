//! Regression tests for `volas-compute` window operations.

use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
use volas_compute::window::{self, WindowMetric, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::materialization::AllocSink;
use volas_core::{
    Column, MemoryBudget, NanPolicy, Reduction, ReductionOptions, Validity, VolasError,
};

#[test]
fn f32_rolling_sum_dense_and_with_na_are_bit_exact_single_rounded() {
    // 1.0f32 + 2^-24 + 2^-100 sits strictly above the f32 midpoint (1.0 + 2^-24).
    // Single-rounding exact -> f32 rounds up to 1.0f32.next_up(); double-rounding
    // exact -> f64 -> f32 loses 2^-100 in f64 and rounds to even down to 1.0f32.
    let half_ulp = 2.0f32.powi(-24);
    let tiny = 2.0f32.powi(-100);
    let expected = f64::from(1.0f32.next_up());

    let dense = Column::f32(vec![1.0f32, half_ulp, tiny]);
    let with_leading_na = Column::f32_with(
        vec![0.0f32, 1.0f32, half_ulp, tiny],
        Validity::from_valid_iter(4, [false, true, true, true]).unwrap(),
    )
    .unwrap();
    let with_trailing_na = Column::f32_with(
        vec![1.0f32, half_ulp, tiny, 0.0f32],
        Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
    )
    .unwrap();

    let mut budget = MemoryBudget::tracked();
    let options = ReductionOptions::default();
    let dense_out = window::sum(&dense, 3, 3, options, &mut budget).unwrap();
    let leading_na_out = window::sum(&with_leading_na, 3, 3, options, &mut budget).unwrap();
    let trailing_na_out = window::sum(&with_trailing_na, 3, 3, options, &mut budget).unwrap();

    assert!(dense_out.is_valid(2));
    assert!(leading_na_out.is_valid(3));
    assert!(trailing_na_out.is_valid(2));
    assert_eq!(dense_out.get_f64(2).to_bits(), expected.to_bits());
    assert_eq!(leading_na_out.get_f64(3).to_bits(), expected.to_bits());
    assert_eq!(trailing_na_out.get_f64(2).to_bits(), expected.to_bits());
    assert_eq!(
        dense_out.get_f64(2).to_bits(),
        leading_na_out.get_f64(3).to_bits()
    );
    assert_eq!(
        dense_out.get_f64(2).to_bits(),
        trailing_na_out.get_f64(2).to_bits()
    );
}

#[test]
fn observation_clock_i64_sum_min_max_with_trailing_na_preserves_exact_integers() {
    let big = (1i64 << 53) + 1;
    let exact_two_53 = (1i64 << 53) as f64;
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::tracked();

    let run_exact = |req: WindowRequest, col: &Column, label: &str| {
        use volas_core::materialization::{AllocLayout, BufferLayout, ValidityLayout, VecLayout};
        let n = col.len();
        let valid_count = n - col.null_count();
        let compact = Column::i64(vec![0; valid_count]);
        let phase1 = VecLayout::<usize>::new(valid_count).exact_bytes().unwrap()
            + BufferLayout::<i64>::new(valid_count).exact_bytes().unwrap()
            + req.planned_bytes(&compact, None);
        let phase2 = VecLayout::<usize>::new(valid_count).exact_bytes().unwrap()
            + BufferLayout::<f64>::new(valid_count).exact_bytes().unwrap()
            + BufferLayout::<f64>::new(n).exact_bytes().unwrap()
            + ValidityLayout::new(n).exact_bytes().unwrap();
        let cap = u64::try_from(phase1.max(phase2)).unwrap();
        let mut exact = MemoryBudget::with_cap(cap);
        let exact_out = req
            .run_with_options(col, None, 0, obs, &mut exact)
            .unwrap_or_else(|e| panic!("planned cap ({cap}) must admit {label}: {e:?}"));
        let (tight_h, mut tight) = volas_core::test_support::capped_budget(BufferLayout::<f64>::new(n).exact_bytes().unwrap() as u64 - 1);
        assert!(
            matches!(req.run_with_options(col, None, 0, obs, &mut tight), Err(VolasError::Memory(_))),
            "below output floor must refuse {label}"
        );
        assert_eq!(tight_h.committed(), 0);
        exact_out
    };

    let sum_col = Column::i64_with(
        vec![big, -1, 0],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let sum_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Sum,
        options: ReductionOptions::default(),
    };
    let sum_out = run_exact(sum_req, &sum_col, "I64 Sum with NA");
    assert!(!sum_out.is_valid(0));
    assert!(sum_out.is_valid(1));
    assert_eq!(sum_out.get_f64(1), exact_two_53);
    assert!(!sum_out.is_valid(2));

    let min_col = Column::i64_with(
        vec![big, 7, 0],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let min_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Min,
        options: ReductionOptions::default(),
    };
    let min_out = run_exact(min_req, &min_col, "I64 Min with NA");
    assert!(!min_out.is_valid(0));
    assert!(min_out.is_valid(1));
    assert_eq!(min_out.get_f64(1), 7.0);
    assert!(!min_out.is_valid(2));

    let max_col = Column::i64_with(
        vec![-big, 7, 0],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let max_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Max,
        options: ReductionOptions::default(),
    };
    let max_out = run_exact(max_req, &max_col, "I64 Max with NA");
    assert!(!max_out.is_valid(0));
    assert!(max_out.is_valid(1));
    assert_eq!(max_out.get_f64(1), 7.0);
    assert!(!max_out.is_valid(2));

    // When the published window result itself cannot be represented exactly in f64,
    // publication still rejects with PrecisionLoss.
    let unrepresentable = Column::i64_with(
        vec![big, big + 2, 0],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let err = min_req
        .run_with_options(&unrepresentable, None, 0, obs, &mut budget)
        .unwrap_err();
    assert!(
        matches!(err, VolasError::PrecisionLoss(_)),
        "expected PrecisionLoss on unrepresentable published I64 Min, got {err:?}"
    );
}

#[test]
fn peak_bytes_for_extent_with_options_rejects_unsupported_observation_windows() {
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let pos = IndicatorOptions {
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let options = ReductionOptions::default();

    let sample = Column::f64(vec![1.0; 10]);
    let mut budget = MemoryBudget::tracked();
    let (zero_h, mut zero) = volas_core::test_support::capped_budget(0);

    let centered = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: true,
        metric: WindowMetric::Mean,
        options,
    };
    assert!(matches!(
        centered.run_with_options(&sample, None, 0, obs, &mut zero),
        Err(VolasError::Value(_)),
    ));
    assert_eq!(zero_h.committed(), 0);
    assert!(centered
        .run_with_options(&sample, None, 0, pos, &mut budget)
        .is_ok());

    let count = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Count,
        options,
    };
    assert!(matches!(
        count.run_with_options(&sample, None, 0, obs, &mut zero),
        Err(VolasError::Value(_)),
    ));
    assert_eq!(zero_h.committed(), 0);
    assert!(count
        .run_with_options(&sample, None, 0, pos, &mut budget)
        .is_ok());

    let cov = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Cov(1),
        options,
    };
    assert!(matches!(
        cov.run_with_options(&sample, Some(&sample), 0, obs, &mut zero),
        Err(VolasError::Value(_)),
    ));
    assert_eq!(zero_h.committed(), 0);
    assert!(cov
        .run_with_options(&sample, Some(&sample), 0, pos, &mut budget)
        .is_ok());

    let mean = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Mean,
        options,
    };
    assert!(mean
        .run_with_options(&sample, None, 0, obs, &mut budget)
        .is_ok());
}

#[test]
fn validate_quantile_takes_single_q_argument() {
    assert!(window::validate_quantile(0.0).is_ok());
    assert!(window::validate_quantile(0.5).is_ok());
    assert!(window::validate_quantile(1.0).is_ok());
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            window::validate_quantile(bad),
            Err(VolasError::Value("quantile q must be in [0, 1]".into())),
        );
    }
}

#[test]
fn observation_clock_f32_and_i32_sum_gap_matches_gap_free() {
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let sum_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Sum,
        options: ReductionOptions::default(),
    };
    let mut budget = MemoryBudget::tracked();

    // F32 Sum: 16_777_216.0_f32 + 1.0_f32 rounds to 16_777_216.0 in f32 (even),
    // whereas promoting to f64 yields 16_777_217.0. Gap and gap-free must match.
    let f32_dense = Column::f32(vec![16_777_216.0_f32, 1.0_f32]);
    let f32_gap = Column::f32_with(
        vec![16_777_216.0_f32, 0.0_f32, 1.0_f32, 0.0_f32],
        Validity::from_valid_iter(4, [true, false, true, false]).unwrap(),
    )
    .unwrap();
    let dense_out = sum_req.run_with_options(&f32_dense, None, 0, obs, &mut budget).unwrap();
    let gap_out = sum_req.run_with_options(&f32_gap, None, 0, obs, &mut budget).unwrap();
    assert_eq!(dense_out.get_f64(1).to_bits(), (16_777_216.0_f64).to_bits());
    assert_eq!(gap_out.get_f64(2).to_bits(), dense_out.get_f64(1).to_bits());
    assert!(!gap_out.is_valid(1));
    assert!(!gap_out.is_valid(3));

    // I32 Sum: gap-free and with-gap produce identical exact sums.
    let i32_dense = Column::i32(vec![i32::MAX, i32::MAX, -10]);
    let i32_gap = Column::i32_with(
        vec![i32::MAX, 0, i32::MAX, 0, -10],
        Validity::from_valid_iter(5, [true, false, true, false, true]).unwrap(),
    )
    .unwrap();
    let id_out = sum_req.run_with_options(&i32_dense, None, 0, obs, &mut budget).unwrap();
    let ig_out = sum_req.run_with_options(&i32_gap, None, 0, obs, &mut budget).unwrap();
    let expected_first = (i64::from(i32::MAX) + i64::from(i32::MAX)) as f64;
    let expected_second = (i64::from(i32::MAX) - 10) as f64;
    assert_eq!(id_out.get_f64(1).to_bits(), expected_first.to_bits());
    assert_eq!(ig_out.get_f64(2).to_bits(), expected_first.to_bits());
    assert_eq!(id_out.get_f64(2).to_bits(), expected_second.to_bits());
    assert_eq!(ig_out.get_f64(4).to_bits(), expected_second.to_bits());
}

#[test]
fn peak_bytes_for_extent_with_options_matches_peak_bytes_with_options_error_precedence() {
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let first = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::First,
        options: ReductionOptions::default(),
    };
    let text = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let (zero_h, mut zero) = volas_core::test_support::capped_budget(0);
    let err_col = first.run_with_options(&text, None, 0, obs, &mut zero).unwrap_err();
    assert!(matches!(err_col, VolasError::Value(_)), "expected Value, got {err_col:?}");
    assert_eq!(zero_h.committed(), 0);
    // Numeric-requiring unsupported observation metric rejects DType before observation-clock check.
    let count = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Count,
        options: ReductionOptions::default(),
    };
    let err_dtype = count.run_with_options(&text, None, 0, obs, &mut zero).unwrap_err();
    assert!(matches!(err_dtype, VolasError::DType(_)), "expected DType, got {err_dtype:?}");
    assert_eq!(zero_h.committed(), 0);
    // Parameter validation precedes both operand shape and observation-clock checks.
    let bad_param = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(0)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Count,
        options: ReductionOptions::default(),
    };
    let err_param = bad_param.run_with_options(&text, None, 0, obs, &mut zero).unwrap_err();
    assert!(matches!(err_param, VolasError::Value(ref msg) if msg == "rolling window must be >= 1"), "got {err_param:?}");

    // First/Last with NanPolicy::Raise reports real origin + row via single owner.
    let raise_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Last,
        options: ReductionOptions {
            nan_policy: NanPolicy::Raise,
            ..ReductionOptions::default()
        },
    };
    let with_nan = Column::f64(vec![1.0, f64::NAN, 3.0]);
    let mut budget = MemoryBudget::tracked();
    let err = raise_req.run_from(&with_nan, None, 100, &mut budget).unwrap_err();
    match err {
        VolasError::Value(msg) => {
            assert_eq!(msg, "NaN in an indicator input at row 101");
        }
        other => panic!("expected Value error, got {other:?}"),
    }
}

fn with_test_sink<R>(bytes: u128, f: impl FnOnce(&mut AllocSink<'_, '_>) -> R) -> R {
    let mut budget = match u64::try_from(bytes) {
        Ok(cap) => MemoryBudget::with_cap(cap),
        Err(_) => MemoryBudget::tracked(),
    };
    let mut scope = budget.scope();
    let mut sink = scope.sink("window precision and observation contracts");
    f(&mut sink)
}

#[test]
fn i64_minmax_near_2_60_preserves_precision_in_window_request_and_rejects_in_ring_reduction() {
    let big = 1i64 << 60;
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::tracked();

    // Production WindowRequest::Trailing preserves I64 precision when the published
    // minimum/maximum is representable in f64 even while 2^60+1 sits in the window.
    let min_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(3),
        center: false,
        metric: WindowMetric::Min,
        options: ReductionOptions::default(),
    };
    let full = Column::i64_with(
        vec![big, 12, 0, 7, big + 1],
        Validity::from_valid_iter(5, [true, true, false, true, true]).unwrap(),
    )
    .unwrap();
    let batch = min_req.run_with_options(&full, None, 0, obs, &mut budget).unwrap();
    assert!(!batch.is_valid(2));
    assert_eq!(batch.get_f64(3).to_bits(), 7.0_f64.to_bits());
    assert_eq!(batch.get_f64(4).to_bits(), 7.0_f64.to_bits());

    let max_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(3),
        center: false,
        metric: WindowMetric::Max,
        options: ReductionOptions::default(),
    };
    let neg_full = Column::i64_with(
        vec![-big, 12, 0, 19, -big - 1],
        Validity::from_valid_iter(5, [true, true, false, true, true]).unwrap(),
    )
    .unwrap();
    let max_batch = max_req
        .run_with_options(&neg_full, None, 0, obs, &mut budget)
        .unwrap();
    assert!(!max_batch.is_valid(2));
    assert_eq!(max_batch.get_f64(3).to_bits(), 19.0_f64.to_bits());
    assert_eq!(max_batch.get_f64(4).to_bits(), 19.0_f64.to_bits());

    // Production ring WindowReduction (Min/Max) rejects unrepresentable I64 inputs (> 2^53).
    with_test_sink(1 << 20, |ws| {
        for reduction in [Reduction::Min, Reduction::Max] {
            let codec = IndicatorCodec::new(
                IndicatorKernel::WindowReduction {
                    period: 3,
                    reduction,
                },
                obs,
            )
            .unwrap();
            let col = Column::i64(vec![10, (1i64 << 53) + 1, 20]);
            let err = codec
                .prepare_capture(volas_compute::CaptureRequest {
                    input: volas_compute::IndicatorInput {
                        columns: &[&col],
                        origin: volas_core::PhysicalRow(0),
                    },
                    rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(col.len()),
                    marks: &[],
                    initial: None,
                })
                .and_then(|plan| plan.capture(ws))
                .err()
                .expect("expected PrecisionLoss error");
            assert!(
                matches!(err, VolasError::PrecisionLoss(_)),
                "expected PrecisionLoss for {reduction:?} on i64 > 2^53, got {err:?}"
            );
        }
    });
}

#[test]
fn ring_window_reduction_reports_true_origin_on_nan_raise() {
    let raise = IndicatorOptions {
        window_clock: Clock::Observations,
        nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction {
            period: 4,
            reduction: Reduction::Mean,
        },
        raise,
    )
    .unwrap();
    with_test_sink(1 << 20, |ws| {
        // Batch capture with non-zero origin reports true absolute row.
        let prefix = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let cap = codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput {
                    columns: &[&prefix],
                    origin: volas_core::PhysicalRow(20),
                },
                rows: volas_core::PhysicalRow(20)..volas_core::PhysicalRow(20 + prefix.len()),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(ws)
            .unwrap();
        let with_nan = Column::f64(vec![6.0, 7.0, f64::NAN, 9.0]);
        let batch_err = codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput {
                    columns: &[&with_nan],
                    origin: volas_core::PhysicalRow(25),
                },
                rows: volas_core::PhysicalRow(25)..volas_core::PhysicalRow(25 + with_nan.len()),
                marks: &[],
                initial: None,
            })
            .and_then(|plan| plan.capture(ws))
            .err()
            .expect("expected NaN Value error");
        match batch_err {
            VolasError::Value(msg) => assert_eq!(msg, "NaN in an indicator input at row 27"),
            other => panic!("expected Value error at row 27, got {other:?}"),
        }

        // Resumed scalar step reports the true absolute row as well.
        let mut words = vec![0.0; cap.end.word_len()];
        codec.write_words(&cap.end, &mut words).unwrap();
        let mut state = codec.restore(&words, ws).unwrap();
        let step_input = volas_compute::IndicatorInput {
            columns: &[&with_nan],
            origin: volas_core::PhysicalRow(25),
        };
        codec
            .step(&mut state, step_input, volas_core::PhysicalRow(25), ws)
            .unwrap();
        codec
            .step(&mut state, step_input, volas_core::PhysicalRow(26), ws)
            .unwrap();
        let step_err = codec
            .step(&mut state, step_input, volas_core::PhysicalRow(27), ws)
            .unwrap_err();
        match step_err {
            VolasError::Value(msg) => assert_eq!(msg, "NaN in an indicator input at row 27"),
            other => panic!("expected Value error at row 27, got {other:?}"),
        }
    });
}

#[test]
fn period_above_2_53_and_positions_ring_tail_validation() {
    let mut budget = MemoryBudget::tracked();
    let huge_period = (1usize << 53) + 17;
    let data = Column::f64(vec![10.0, 20.0, 30.0]);

    // WindowRequest with period > 2^53 computes exact cumulative sums on short data without truncation.
    for clock in [Clock::Observations, Clock::Positions] {
        let opt = IndicatorOptions {
            window_clock: clock,
            ..IndicatorOptions::default()
        };
        let req = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(huge_period)),
            min_periods: volas_compute::ObsCount(1),
            center: false,
            metric: WindowMetric::Sum,
            options: ReductionOptions::default(),
        };
        let out = req.run_with_options(&data, None, 0, opt, &mut budget).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out.get_f64(0).to_bits(), 10.0_f64.to_bits());
        assert_eq!(out.get_f64(1).to_bits(), 30.0_f64.to_bits());
        assert_eq!(out.get_f64(2).to_bits(), 60.0_f64.to_bits());
    }

    // Ring WindowReduction under Clock::Positions validates retained tail state words
    // and rejects corrupted tail rows or truncated/altered state.
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("window precision and observation contracts");
    let pos = IndicatorOptions {
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction {
            period: 4,
            reduction: Reduction::Sum,
        },
        pos,
    )
    .unwrap();
    let prefix = Column::f64_with(
        vec![1.0, 0.0, 3.0],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    )
    .unwrap();
    let cap = codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput {
                columns: &[&prefix],
                origin: volas_core::PhysicalRow(0),
            },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(prefix.len()),
            marks: &[],
            initial: None,
        })
        .unwrap()
        .capture(&mut ws)
        .unwrap();
    let mut after = vec![0.0; cap.end.word_len()];
    codec.write_words(&cap.end, &mut after).unwrap();
    codec
        .inspect_words(after.len(), |i| after[i])
        .unwrap();
    codec.restore(&after, &mut ws).unwrap();

    // Corrupting the tail (setting an out-of-range row index / NaN sentinel in retained tail)
    // must be rejected by both inspect_words and restore.
    let mut corrupted = after.clone();
    let last = corrupted.len() - 1;
    corrupted[last] = f64::NAN;
    assert!(codec.inspect_words(corrupted.len(), |i| corrupted[i]).is_err());
    assert!(codec.restore(&corrupted, &mut ws).is_err());
}
