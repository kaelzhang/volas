//! Regression tests for `volas-compute` window operations.

use volas_compute::window::{self, WindowMetric, WindowRequest};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DType, MemoryBudget, ReductionOptions, Validity, VolasError};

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
