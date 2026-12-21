//! Regression tests for compute-kernels behavior, budget admission, and parameter validation.

use volas_compute::indicators;
use volas_compute::kernels;
use volas_compute::window::{self, WindowMetric, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::ar7_capped_budget_with_quantum;
use volas_core::{Column, NanPolicy, RankMethod, ReductionOptions, Validity, VolasError};
use volas_compute::IndicatorOptions;

#[test]
fn rolling_max_period_10_respects_nan_policy_propagate_and_raise() {
    let mut values = vec![1.0; 20];
    values[5] = f64::NAN;
    let col = Column::f64(values);

    let propagate = IndicatorOptions {
        nan_policy: NanPolicy::Propagate,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::tracked();
    let out = kernels::rolling_max(&col, 10, propagate, &mut budget).expect("rolling_max propagate");
    for row in 9..15 {
        assert!(out.is_valid(row), "row {row} should be valid NaN");
        assert!(out.get_f64(row).is_nan(), "row {row} must propagate NaN across window");
    }
    for row in 15..20 {
        assert!(out.is_valid(row));
        assert_eq!(out.get_f64(row), 1.0, "row {row} should recover after NaN leaves window");
    }

    let raise = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
    let err = kernels::rolling_max(&col, 10, raise, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Value(_)), "expected Value error on Raise, got {err:?}");
}

#[test]
fn sliding_reduction_variance_recovery_respects_tight_budget() {
    // Nullable column forces the SlidingReduction path; alternating extreme magnitudes
    // force UnanchoredVariance recovery to allocate spill storage.
    let n = 64;
    let values: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1e308 } else { -1e308 })
        .collect();
    let valid = Validity::from_valid_iter(n, (0..n).map(|i| i != 0)).unwrap();
    let col = Column::f64_with(values, valid).unwrap();

    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(32)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Var(1),
        options: ReductionOptions::default(),
    };
    let mut tight = ar7_capped_budget_with_quantum(256, 64);
    let err = request.run(&col, None, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
}

#[test]
fn accbands_ttm_squeeze_kst_dpo_respect_tight_budget_without_panic() {
    let n = 64;
    let extreme_hi: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { f64::MAX } else { -f64::MAX }).collect();
    let extreme_lo: Vec<f64> = extreme_hi.iter().map(|&x| 0.5 * x).collect();
    let extreme_cl: Vec<f64> = (0..n).map(|i| if i % 3 == 2 { f64::MAX } else { -f64::MAX }).collect();

    let hi = Column::f64(extreme_hi);
    let lo = Column::f64(extreme_lo);
    let cl = Column::f64(extreme_cl);
    let opts = IndicatorOptions::default();

    let mut tight = ar7_capped_budget_with_quantum(512, 64);
    assert!(matches!(
        indicators::accbands_upper(&hi, &lo, 10, 0, opts, &mut tight),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut tight = ar7_capped_budget_with_quantum(512, 64);
    assert!(matches!(
        indicators::ttm_squeeze_momentum(&hi, &lo, &cl, 10, 0, opts, &mut tight),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut tight = ar7_capped_budget_with_quantum(512, 64);
    assert!(matches!(
        indicators::ttm_squeeze_on(&hi, &lo, &cl, 10, 1.0, 1.0, 0, opts, &mut tight),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut tight = ar7_capped_budget_with_quantum(448, 64);
    assert!(matches!(
        indicators::kst(&cl, 0, opts, &mut tight),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut tight = ar7_capped_budget_with_quantum(256, 64);
    assert!(matches!(
        indicators::dpo(&cl, 10, 0, opts, &mut tight),
        Err(VolasError::Memory(_)),
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
}

#[test]
fn resolve_alpha_validates_all_decay_spellings() {
    assert!((window::resolve_alpha(Some(3.0), None, None, None).unwrap() - 0.25).abs() < 1e-15);
    assert!((window::resolve_alpha(None, Some(3.0), None, None).unwrap() - 0.5).abs() < 1e-15);
    let hl = window::resolve_alpha(None, None, Some(1.0), None).unwrap();
    assert!((hl - 0.5).abs() < 1e-15);
    assert_eq!(window::resolve_alpha(None, None, None, Some(0.25)).unwrap(), 0.25);

    assert!(matches!(
        window::resolve_alpha(None, None, None, None),
        Err(VolasError::Value(_)),
    ));
    assert!(matches!(
        window::resolve_alpha(Some(1.0), Some(2.0), None, None),
        Err(VolasError::Value(_)),
    ));
    assert!(matches!(
        window::resolve_alpha(Some(-1.0), None, None, None),
        Err(VolasError::Value(_)),
    ));
    assert!(matches!(
        window::resolve_alpha(None, Some(0.5), None, None),
        Err(VolasError::Value(_)),
    ));
    assert!(matches!(
        window::resolve_alpha(None, None, Some(0.0), None),
        Err(VolasError::Value(_)),
    ));
    assert_eq!(
        window::resolve_alpha(None, None, None, Some(0.0)),
        Err(VolasError::Value("ewm alpha must satisfy 0 < alpha <= 1".into())),
    );
}

#[test]
fn validate_rank_rejects_first_and_dense_and_quantile_validates_unit_interval() {
    assert!(window::validate_rank(RankMethod::Average).is_ok());
    assert!(window::validate_rank(RankMethod::Min).is_ok());
    assert!(window::validate_rank(RankMethod::Max).is_ok());
    assert_eq!(
        window::validate_rank(RankMethod::First),
        Err(VolasError::Value(
            "rank method must be 'average', 'min' or 'max', got \"first\"".into(),
        )),
    );
    assert_eq!(
        window::validate_rank(RankMethod::Dense),
        Err(VolasError::Value(
            "rank method must be 'average', 'min' or 'max', got \"dense\"".into(),
        )),
    );

    assert!(window::validate_quantile(0.5).is_ok());
    assert_eq!(
        window::validate_quantile(-0.1),
        Err(VolasError::Value("quantile q must be in [0, 1]".into())),
    );
    assert_eq!(
        window::validate_quantile(f64::NAN),
        Err(VolasError::Value("quantile q must be in [0, 1]".into())),
    );

    let col = Column::f64(vec![3.0, 1.0, 2.0, 2.0]);
    let mut budget = MemoryBudget::tracked();
    let err = window::rank(
        &col,
        3,
        1,
        RankMethod::Dense,
        true,
        false,
        ReductionOptions::default(),
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)));
}
