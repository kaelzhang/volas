//! Public window parameter-guard tests.
//! Raw zero-period resume & stage guard tests moved to inner unit tests in
//! `src/raw/indicators/parameter_guards_tests.rs`.

use volas_compute::window::{self as w, WindowMetric, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, NanPolicy, RankMethod, ReductionOptions, VolasError};
use volas_numeric::QuantileMethod;
use volas_compute::Clock;

const WINDOW_ERR: &str = "rolling window must be >= 1";
const MIN_PERIODS_ERR: &str = "min_periods must be <= window";
const ALPHA_ERR: &str = "ewm alpha must satisfy 0 < alpha <= 1";
const QUANTILE_ERR: &str = "quantile q must be in [0, 1]";
const SHAPE_ERR: &str = "window inputs must have equal lengths";

fn assert_error<T: std::fmt::Debug>(result: Result<T, VolasError>, expected: &str) {
    let error = result.unwrap_err();
    assert!(
        matches!(error, VolasError::Value(ref message) if message == expected),
        "{error}"
    );
}

#[test]
fn ewm_rejects_alpha_outside_its_domain() {
    let mut budget = MemoryBudget::tracked();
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
    let mut budget = MemoryBudget::tracked();
    for q in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1., 2.] {
        for data in [Column::f64(vec![]), Column::f64(vec![1., 3.])] {
            assert_error(
                w::quantile(
                    &data,
                    2,
                    1,
                    q,
                    QuantileMethod::Linear,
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
    let mut budget = MemoryBudget::tracked();
    let options = ReductionOptions::default();
    assert_error(
        w::validate_quantile(2.0),
        QUANTILE_ERR,
    );
    for mode in [
        QuantileMethod::Linear,
        QuantileMethod::Lower,
        QuantileMethod::Higher,
        QuantileMethod::Nearest,
        QuantileMethod::Midpoint,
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
    let mut budget = MemoryBudget::tracked();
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
                    QuantileMethod::Linear,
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
                    span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(p)),
                    min_periods: volas_compute::ObsCount(min),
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
                    span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(p)),
                    min_periods: volas_compute::ObsCount(min),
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
    let mut budget = MemoryBudget::tracked();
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
    let mut budget = MemoryBudget::tracked();
    let options = ReductionOptions::default();
    let sample = Column::f64(vec![1.0, 2.0, 3.0]);
    assert_error(
        w::validate_rank(RankMethod::First),
        "rank method must be 'average', 'min' or 'max', got \"first\"",
    );
    assert_error(
        w::validate_rank(RankMethod::Dense),
        "rank method must be 'average', 'min' or 'max', got \"dense\"",
    );
    // Note: `peak_bytes_for_extent(usize::MAX, ...)` was removed in AR2-01/AR2-15;
    // `params::padded_len` overflow is unreachable for any real `Column` because
    // `source.len() <= isize::MAX` and `forward <= source.len()`, so `len + forward <= usize::MAX - 1`.
    for method in [RankMethod::Min, RankMethod::Max] {
        w::validate_rank(method).unwrap();
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
            min_periods: volas_compute::ObsCount(1),
            center: true,
            metric: WindowMetric::Rank {
                method,
                ascending: true,
                pct: false,
            },
            options,
        };
        assert_eq!(request.run(&sample, None, &mut budget).unwrap().len(), 3);
    }
    w::validate_rank(RankMethod::Average).unwrap();
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
        min_periods: volas_compute::ObsCount(1),
        center: true,
        metric: WindowMetric::Rank {
            method: RankMethod::Average,
            ascending: true,
            pct: false,
        },
        options,
    };
    assert_eq!(request.run(&sample, None, &mut budget).unwrap().len(), 3);
}

#[test]
fn errors_are_typed_and_display_the_public_contract() {
    let mut budget = MemoryBudget::tracked();
    let full = Column::f64(vec![1.]);
    let empty = Column::f64(vec![]);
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
    let mut res = budget.try_reserve(0, "na_of overflow test").unwrap();
    let error = Column::na_of_funded(volas_core::DType::F64, usize::MAX, &mut res).unwrap_err();
    let VolasError::Overflow(ref message) = error else {
        panic!("expected VolasError::Overflow, got {error:?}");
    };
    assert!(message.contains("capacity overflow"), "{message}");
    assert_eq!((&error as &dyn std::error::Error).to_string(), format!("overflow: {message}"));
}

#[test]
fn a_large_valid_window_does_not_overflow_its_deque_position() {
    let mut budget = MemoryBudget::tracked();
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
