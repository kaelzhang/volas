//! Public window parameter-guard tests.
//! Raw zero-period resume & stage guard tests moved to inner unit tests in
//! `src/raw/indicators/parameter_guards_tests.rs`.

use volas_compute::window::{self as w, WindowMetric, WindowRequest};
use volas_core::{Column, DType, MemoryBudget, NanPolicy, QuantileInterpolation, RankMethod, ReductionOptions, VolasError};
use volas_compute::Clock;

const WINDOW_ERR: &str = "rolling window must be >= 1";
const MIN_PERIODS_ERR: &str = "min_periods must be <= window";
const ALPHA_ERR: &str = "ewm alpha must satisfy 0 < alpha <= 1";
const QUANTILE_ERR: &str = "quantile q must be in [0, 1]";
const SHAPE_ERR: &str = "window inputs must have equal lengths";
const PADDING_ERR: &str = "cannot reserve centered window: capacity overflow";

fn assert_error<T: std::fmt::Debug>(result: Result<T, VolasError>, expected: &str) {
    let error = result.unwrap_err();
    assert!(
        matches!(error, VolasError::Value(ref message) if message == expected),
        "{error}"
    );
}

#[test]
fn ewm_rejects_alpha_outside_its_domain() {
    let mut budget = MemoryBudget::host_default();
    for a in [0., -1., 2., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            assert_error(
                w::ewm_mean(
                    &data,
                    a,
                    false,
                    Clock::Positions,
                    0,
                    NanPolicy::Propagate,
                    &mut budget,
                ),
                ALPHA_ERR,
            );
            assert_error(
                w::ewm_sum(
                    &data,
                    a,
                    Clock::Positions,
                    0,
                    NanPolicy::Propagate,
                    &mut budget,
                ),
                ALPHA_ERR,
            );
            assert_error(
                w::ewm_var(
                    &data,
                    a,
                    true,
                    Clock::Observations,
                    false,
                    0,
                    NanPolicy::Propagate,
                    &mut budget,
                ),
                ALPHA_ERR,
            );
            assert_error(
                w::ewm_cov(
                    &data,
                    &data,
                    a,
                    true,
                    Clock::Observations,
                    false,
                    0,
                    NanPolicy::Propagate,
                    &mut budget,
                ),
                ALPHA_ERR,
            );
            assert_error(
                w::ewm_corr(
                    &data,
                    &data,
                    a,
                    true,
                    Clock::Observations,
                    0,
                    NanPolicy::Propagate,
                    &mut budget,
                ),
                ALPHA_ERR,
            );
        }
    }
    let data = Column::f64(vec![1., 3.]);
    let out = w::ewm_mean(
        &data,
        1.,
        false,
        Clock::Positions,
        0,
        NanPolicy::Propagate,
        &mut budget,
    )
    .unwrap();
    assert_eq!(out.as_f64().unwrap(), [1., 3.]);
}

#[test]
fn quantile_rejects_infinite_q_without_panicking() {
    let mut budget = MemoryBudget::host_default();
    for q in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1., 2.] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            assert_error(
                w::quantile(
                    &data,
                    2,
                    1,
                    q,
                    QuantileInterpolation::Linear,
                    ReductionOptions::default(),
                    &mut budget,
                ),
                QUANTILE_ERR,
            );
        }
    }
}

#[test]
fn quantile_rejects_unknown_interpolation() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    assert_error(
        w::validate_quantile(2.0),
        QUANTILE_ERR,
    );
    for mode in [
        QuantileInterpolation::Linear,
        QuantileInterpolation::Lower,
        QuantileInterpolation::Higher,
        QuantileInterpolation::Nearest,
        QuantileInterpolation::Midpoint,
    ] {
        let data = Column::f64(vec![1., 3.]);
        assert_eq!(
            w::quantile(&data, 2, 1, 0., mode, options, &mut budget)
                .unwrap()
                .as_f64()
                .unwrap(),
            [1., 1.]
        );
    }
}

#[test]
fn every_rolling_entry_rejects_zero_and_impossible_min_periods() {
    let options = ReductionOptions::default();
    let mut budget = MemoryBudget::host_default();
    for (p, min, err) in [(0, 0, WINDOW_ERR), (1, 2, MIN_PERIODS_ERR)] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            for result in [
                w::count(&data, p, min, true, &mut budget),
                w::sum(&data, p, min, options, &mut budget),
                w::mean(&data, p, min, options, &mut budget),
                w::min(&data, p, min, options, &mut budget),
                w::max(&data, p, min, options, &mut budget),
                w::median(&data, p, min, options, &mut budget),
                w::var(&data, p, min, 1, options, &mut budget),
                w::std(&data, p, min, 1, options, &mut budget),
                w::sem(&data, p, min, 1, options, &mut budget),
                w::dev(&data, p, min, options, &mut budget),
                w::mode(&data, p, min, options, &mut budget),
                w::skew(&data, p, min, options, &mut budget),
                w::kurt(&data, p, min, options, &mut budget),
                w::nunique(&data, p, min, options, &mut budget),
                w::quantile(
                    &data,
                    p,
                    min,
                    0.5,
                    QuantileInterpolation::Linear,
                    options,
                    &mut budget,
                ),
                w::rank(
                    &data,
                    p,
                    min,
                    RankMethod::Average,
                    true,
                    false,
                    options,
                    &mut budget,
                ),
                WindowRequest::Trailing {
                    window: p,
                    min_periods: min,
                    center: true,
                    metric: WindowMetric::Rank {
                        method: RankMethod::Average,
                        ascending: true,
                        pct: false,
                    },
                    options,
                }
                .run(&data, None, &mut budget),
                w::cov(&data, &data, p, min, 1, options, &mut budget),
                w::corr(&data, &data, p, min, options, &mut budget),
                WindowRequest::Trailing {
                    window: p,
                    min_periods: min,
                    center: false,
                    metric: WindowMetric::First,
                    options,
                }
                .run(&data, None, &mut budget),
            ] {
                assert_error(result, err);
            }
        }
    }
}

#[test]
fn pairwise_entries_reject_unequal_lengths() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let full = Column::f64(vec![1.]);
    let empty = Column::f64(vec![]);
    for (x, y) in [(&full, &empty), (&empty, &full)] {
        assert_error(w::cov(x, y, 2, 1, 1, options, &mut budget), SHAPE_ERR);
        assert_error(w::corr(x, y, 2, 1, options, &mut budget), SHAPE_ERR);
        assert_error(
            w::ewm_cov(
                x,
                y,
                0.5,
                true,
                Clock::Positions,
                false,
                1,
                NanPolicy::Propagate,
                &mut budget,
            ),
            SHAPE_ERR,
        );
        assert_error(
            w::ewm_corr(
                x,
                y,
                0.5,
                true,
                Clock::Positions,
                1,
                NanPolicy::Propagate,
                &mut budget,
            ),
            SHAPE_ERR,
        );
    }
}

#[test]
fn rank_rejects_unknown_methods_and_overflowing_centered_padding() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let empty = Column::f64(vec![]);
    assert_error(
        w::validate_rank(RankMethod::First),
        "rank method must be 'average', 'min' or 'max', got \"first\"",
    );
    assert_error(
        w::validate_rank(RankMethod::Dense),
        "rank method must be 'average', 'min' or 'max', got \"dense\"",
    );
    for method in [RankMethod::Min, RankMethod::Max] {
        let request = WindowRequest::Trailing {
            window: 3,
            min_periods: 1,
            center: true,
            metric: WindowMetric::Rank {
                method,
                ascending: true,
                pct: false,
            },
            options,
        };
        assert!(matches!(
            request.peak_bytes_for_extent(usize::MAX, DType::F64, None),
            Err(VolasError::Overflow(message)) if message == PADDING_ERR
        ));
    }
    let request = WindowRequest::Trailing {
        window: 2,
        min_periods: 1,
        center: true,
        metric: WindowMetric::Rank {
            method: RankMethod::Average,
            ascending: true,
            pct: false,
        },
        options,
    };
    assert!(request.run(&empty, None, &mut budget).unwrap().is_empty());
}

#[test]
fn errors_are_typed_and_display_the_public_contract() {
    let mut budget = MemoryBudget::host_default();
    let full = Column::f64(vec![1.]);
    let empty = Column::f64(vec![]);
    let padding_request = WindowRequest::Trailing {
        window: 3,
        min_periods: 1,
        center: true,
        metric: WindowMetric::Sum,
        options: ReductionOptions::default(),
    };
    for err in [
        w::validate_window(0, 0).unwrap_err(),
        w::validate_window(1, 2).unwrap_err(),
        w::validate_alpha(0.0).unwrap_err(),
        w::resolve_alpha(None, None, None, None).unwrap_err(),
        w::validate_quantile(2.0).unwrap_err(),
        w::validate_rank(RankMethod::First).unwrap_err(),
        w::cov(&full, &empty, 2, 1, 1, ReductionOptions::default(), &mut budget).unwrap_err(),
    ] {
        assert!(matches!(err, VolasError::Value(_)), "{err:?}");
        let typed: &dyn std::error::Error = &err;
        assert!(!typed.to_string().is_empty());
    }
    let error = padding_request.peak_bytes_for_extent(usize::MAX, DType::F64, None).unwrap_err();
    assert!(matches!(&error, VolasError::Overflow(message) if message == PADDING_ERR));
    assert_eq!((&error as &dyn std::error::Error).to_string(), format!("overflow: {PADDING_ERR}"));
}

#[test]
fn a_large_valid_window_does_not_overflow_its_deque_position() {
    let mut budget = MemoryBudget::host_default();
    let options = ReductionOptions::default();
    let x = Column::f64(vec![4., 3., 2., 1.]);
    let y = Column::f64(vec![1., 2., 3., 4.]);
    assert_eq!(
        w::min(&x, usize::MAX - 1, 1, options, &mut budget)
            .unwrap()
            .as_f64()
            .unwrap(),
        [4., 3., 2., 1.]
    );
    assert_eq!(
        w::max(&y, usize::MAX - 1, 1, options, &mut budget)
            .unwrap()
            .as_f64()
            .unwrap(),
        [1., 2., 3., 4.]
    );
}
