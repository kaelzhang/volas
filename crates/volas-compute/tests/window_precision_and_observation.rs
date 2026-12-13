//! Regression tests for `volas-compute` window operations.

use volas_compute::resume::obs_window::{ObsWindowCodec, ObsWindowOp};
use volas_compute::window::{self, WindowMetric, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DType, MemoryBudget, NanPolicy, ReductionOptions, Validity, VolasError};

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

    let mut budget = MemoryBudget::host_default();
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
    let mut budget = MemoryBudget::host_default();

    let sum_col = Column::i64_with(
        vec![big, -1, 0],
        Validity::from_valid_iter(3, [true, true, false]).unwrap(),
    )
    .unwrap();
    let sum_req = WindowRequest::Trailing {
        window: 2,
        min_periods: 2,
        center: false,
        metric: WindowMetric::Sum,
        options: ReductionOptions::default(),
    };
    let sum_peak = sum_req
        .peak_bytes_with_options(&sum_col, None, obs)
        .expect("peak_bytes_with_options must allow I64 Sum with NA");
    assert!(sum_peak > 0);
    let sum_out = sum_req
        .run_with_options(&sum_col, None, 0, obs, &mut budget)
        .expect("run_with_options must allow I64 Sum with NA");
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
        window: 2,
        min_periods: 2,
        center: false,
        metric: WindowMetric::Min,
        options: ReductionOptions::default(),
    };
    let min_peak = min_req
        .peak_bytes_with_options(&min_col, None, obs)
        .expect("peak_bytes_with_options must allow I64 Min with NA");
    assert!(min_peak > 0);
    let min_out = min_req
        .run_with_options(&min_col, None, 0, obs, &mut budget)
        .expect("run_with_options must allow I64 Min with NA");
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
        window: 2,
        min_periods: 2,
        center: false,
        metric: WindowMetric::Max,
        options: ReductionOptions::default(),
    };
    let max_peak = max_req
        .peak_bytes_with_options(&max_col, None, obs)
        .expect("peak_bytes_with_options must allow I64 Max with NA");
    assert!(max_peak > 0);
    let max_out = max_req
        .run_with_options(&max_col, None, 0, obs, &mut budget)
        .expect("run_with_options must allow I64 Max with NA");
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

    let centered = WindowRequest::Trailing {
        window: 3,
        min_periods: 1,
        center: true,
        metric: WindowMetric::Mean,
        options,
    };
    assert!(matches!(
        centered.peak_bytes_for_extent_with_options(10, DType::F64, None, obs),
        Err(VolasError::Value(_)),
    ));
    assert!(centered
        .peak_bytes_for_extent_with_options(10, DType::F64, None, pos)
        .is_ok());

    let count = WindowRequest::Trailing {
        window: 3,
        min_periods: 1,
        center: false,
        metric: WindowMetric::Count,
        options,
    };
    assert!(matches!(
        count.peak_bytes_for_extent_with_options(10, DType::F64, None, obs),
        Err(VolasError::Value(_)),
    ));
    assert!(count
        .peak_bytes_for_extent_with_options(10, DType::F64, None, pos)
        .is_ok());

    let cov = WindowRequest::Trailing {
        window: 3,
        min_periods: 1,
        center: false,
        metric: WindowMetric::Cov(1),
        options,
    };
    assert!(matches!(
        cov.peak_bytes_for_extent_with_options(10, DType::F64, Some(DType::F64), obs),
        Err(VolasError::Value(_)),
    ));
    assert!(cov
        .peak_bytes_for_extent_with_options(10, DType::F64, Some(DType::F64), pos)
        .is_ok());

    let mean = WindowRequest::Trailing {
        window: 3,
        min_periods: 1,
        center: false,
        metric: WindowMetric::Mean,
        options,
    };
    assert!(mean
        .peak_bytes_for_extent_with_options(10, DType::F64, None, obs)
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
        window: 2,
        min_periods: 2,
        center: false,
        metric: WindowMetric::Sum,
        options: ReductionOptions::default(),
    };
    let mut budget = MemoryBudget::host_default();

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
        window: 3,
        min_periods: 1,
        center: false,
        metric: WindowMetric::First,
        options: ReductionOptions::default(),
    };
    let text = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let err_col = first.peak_bytes_with_options(&text, None, obs).unwrap_err();
    let err_ext = first.peak_bytes_for_extent_with_options(3, DType::Utf8, None, obs).unwrap_err();
    assert!(matches!(err_col, VolasError::Value(_)), "expected Value, got {err_col:?}");
    assert!(matches!(err_ext, VolasError::Value(_)), "expected Value, got {err_ext:?}");

    // First/Last with NanPolicy::Raise reports real origin + row via single owner.
    let raise_req = WindowRequest::Trailing {
        window: 2,
        min_periods: 1,
        center: false,
        metric: WindowMetric::Last,
        options: ReductionOptions {
            nan_policy: NanPolicy::Raise,
            ..ReductionOptions::default()
        },
    };
    let with_nan = Column::f64(vec![1.0, f64::NAN, 3.0]);
    let mut budget = MemoryBudget::host_default();
    let err = raise_req.run_from(&with_nan, None, 100, &mut budget).unwrap_err();
    match err {
        VolasError::Value(msg) => {
            assert_eq!(msg, "NaN in an indicator input at row 101");
        }
        other => panic!("expected Value error, got {other:?}"),
    }
}

#[test]
fn obs_window_i64_large_values_minmax_preserves_precision() {
    let big = 1i64 << 60;
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let min_req = WindowRequest::Trailing {
        window: 3,
        min_periods: 3,
        center: false,
        metric: WindowMetric::Min,
        options: ReductionOptions::default(),
    };
    let codec = ObsWindowCodec::new(ObsWindowOp::Window(min_req), obs).unwrap();
    let mut budget = MemoryBudget::host_default();

    let full = Column::i64_with(
        vec![big, 12, 0, 7, big + 1],
        Validity::from_valid_iter(5, [true, true, false, true, true]).unwrap(),
    )
    .unwrap();
    let batch = min_req.run_with_options(&full, None, 0, obs, &mut budget).unwrap();

    let prefix = full.slice(0, 2).unwrap();
    let suffix = full.slice(2, 5).unwrap();
    let cap = codec.capture_column(&prefix, 0, &[], &mut budget).unwrap();
    let state = cap.after.expect("non-empty prefix captures state");
    let (tail, _next) = codec
        .resume_column(&state, &suffix, 2, 0, &mut budget)
        .unwrap()
        .expect("valid state resumes");
    assert_eq!(tail.len(), 3);
    assert!(!tail.is_valid(0));
    assert_eq!(tail.get_f64(1).to_bits(), 7.0_f64.to_bits());
    assert_eq!(tail.get_f64(2).to_bits(), 7.0_f64.to_bits());
    for i in 0..3 {
        assert_eq!(tail.is_valid(i), batch.is_valid(2 + i));
        if tail.is_valid(i) {
            assert_eq!(tail.get_f64(i).to_bits(), batch.get_f64(2 + i).to_bits());
        }
    }

    // Max with -2^60 similarly preserves precision when published max is representable.
    let max_req = WindowRequest::Trailing {
        window: 3,
        min_periods: 3,
        center: false,
        metric: WindowMetric::Max,
        options: ReductionOptions::default(),
    };
    let max_codec = ObsWindowCodec::new(ObsWindowOp::Window(max_req), obs).unwrap();
    let neg_full = Column::i64_with(
        vec![-big, 12, 0, 19, -big - 1],
        Validity::from_valid_iter(5, [true, true, false, true, true]).unwrap(),
    )
    .unwrap();
    let cap_max = max_codec
        .capture_column(&neg_full.slice(0, 2).unwrap(), 0, &[], &mut budget)
        .unwrap();
    let (max_tail, _) = max_codec
        .resume_column(&cap_max.after.unwrap(), &neg_full.slice(2, 5).unwrap(), 2, 0, &mut budget)
        .unwrap()
        .unwrap();
    assert!(!max_tail.is_valid(0));
    assert_eq!(max_tail.get_f64(1).to_bits(), 19.0_f64.to_bits());
    assert_eq!(max_tail.get_f64(2).to_bits(), 19.0_f64.to_bits());
}

#[test]
fn obs_window_resume_reports_real_origin_on_nan_raise() {
    let raise = IndicatorOptions {
        window_clock: Clock::Observations,
        nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
    let req = WindowRequest::Trailing {
        window: 4,
        min_periods: 4,
        center: false,
        metric: WindowMetric::Median,
        options: ReductionOptions::default(),
    };
    let codec = ObsWindowCodec::new(ObsWindowOp::Window(req), raise).unwrap();
    let mut budget = MemoryBudget::host_default();

    let prefix = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let cap = codec.capture_column(&prefix, 20, &[], &mut budget).unwrap();
    let suffix = Column::f64(vec![6.0, 7.0, f64::NAN, 9.0]);
    let err = codec
        .resume_column(&cap.after.unwrap(), &suffix, 25, 20, &mut budget)
        .unwrap_err();
    match err {
        VolasError::Value(msg) => {
            assert_eq!(msg, "NaN in an indicator input at row 27");
        }
        other => panic!("expected Value error at row 27, got {other:?}"),
    }
}

#[test]
fn obs_window_period_above_2_53_roundtrips_and_positions_rejects_high_mask_bits() {
    let mut budget = MemoryBudget::host_default();
    let huge_period = (1u64 << 53) + 17;
    let obs = IndicatorOptions {
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let huge_codec = ObsWindowCodec::new(ObsWindowOp::Generic { period: huge_period }, obs).unwrap();
    let data = Column::f64(vec![10.0, 20.0, 30.0]);
    let state = huge_codec.capture_tail(&data, 3, 0, 3, 0, &mut budget).unwrap();
    assert!(huge_codec.is_valid_state(&state));
    huge_codec.validate_words(0, 3, &state).unwrap();
    let decoded = huge_codec.decode_tail(&state, &mut budget).unwrap().unwrap();
    assert_eq!(decoded.len(), 3);
    assert_eq!(decoded.get_f64(2), 30.0);

    // Positions clock: non-zero unused high bit in the final mask word must be rejected.
    let pos = IndicatorOptions {
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let req = WindowRequest::Trailing {
        window: 4,
        min_periods: 4,
        center: false,
        metric: WindowMetric::Median,
        options: ReductionOptions::default(),
    };
    let pos_codec = ObsWindowCodec::new(ObsWindowOp::Window(req), pos).unwrap();
    let prefix = Column::f64_with(
        vec![1.0, 0.0, 3.0],
        Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    )
    .unwrap();
    let mut pos_state = pos_codec.capture_tail(&prefix, 3, 0, 3, 0, &mut budget).unwrap();
    pos_codec.validate_words(0, 3, &pos_state).unwrap();

    // Corrupt bit 5 (unused since count == 3) in the final mask word.
    let last = pos_state.len() - 1;
    pos_state[last] = f64::from((pos_state[last] as u32) | (1u32 << 5));
    assert!(pos_codec.validate_words(0, 3, &pos_state).is_err());
    let suffix = Column::f64(vec![4.0, 5.0]);
    assert!(pos_codec.resume_column(&pos_state, &suffix, 3, 0, &mut budget).unwrap().is_none());
}
