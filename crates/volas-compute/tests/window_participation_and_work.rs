//! Window participation, exact numeric admission, and caller-budget boundaries.

mod support;

use support::{capped_budget, tracked_budget};
use volas_compute::indicators;

#[global_allocator]
static ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;
use volas_compute::metadata::{KdjLine, Momentum, VolatilityCodec};
use volas_compute::window::{self, WindowMetric, WindowRequest};
use volas_compute::{Clock, IndicatorCodec, IndicatorKernel, IndicatorOptions};
use volas_core::{Column, DType, MemoryBudget, NanPolicy, Reduction, ReductionOptions, Validity, VolasError};

fn assert_precision(error: VolasError, row: usize) {
    assert!(matches!(&error, VolasError::PrecisionLoss(_)), "{error:?}");
    assert!(error.to_string().contains(&format!("row {row}")), "{error:?}");
}

#[test]
fn integer_domain_precedes_lagged_and_joint_participation() {
    const LARGE: i64 = (1 << 53) + 1;
    let lagged = Column::i64(vec![LARGE]);
    let prices = Column::i64(vec![1, LARGE, 3, 4, 5]);
    let gap = Column::f64_with(vec![1.0; 5], Validity::from_valid_iter(5, [true, false, true, true, true]).unwrap()).unwrap();
    let (budget_h, mut budget) = capped_budget(1 << 20);
    for clock in [Clock::Positions, Clock::Observations] {
        let options = IndicatorOptions { window_clock: clock, ..Default::default() };
        for kernel in [
            IndicatorKernel::LaggedMomentum { period: 2, metric: Momentum::Mom },
            IndicatorKernel::HistoricalVolatility { period: 3, annualization: 252.0 },
        ] {
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            assert_precision(codec.column(&[&lagged], volas_core::PhysicalRow(10), &mut budget).unwrap_err(), 10);
        }
        for kernel in [
            IndicatorKernel::VolumeWeightedAverage { period: 2 },
            IndicatorKernel::Correlation { period: 2 },
        ] {
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            assert_precision(codec.column(&[&prices, &gap], volas_core::PhysicalRow(10), &mut budget).unwrap_err(), 11);
        }

        let high_gap = &gap;
        let low = Column::f64(vec![0.0; 5]);
        let atr = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(2)), options).unwrap();
        assert_precision(atr.column(&[high_gap, &low, &prices], volas_core::PhysicalRow(10), &mut budget).unwrap_err(), 11);
        assert_precision(indicators::ttm_squeeze_on(
            high_gap, &low, &prices, 2, 2.0, 1.5, 10, options, &mut budget,
        ).unwrap_err(), 11);
        assert_precision(indicators::ttm_squeeze_on(
            &prices, &low, &gap, 2, 2.0, 1.5, 10, options, &mut budget,
        ).unwrap_err(), 11);

        {
            let mut scope = budget.scope();
            let mut sink = scope.sink("single scalar admission");
            let codec = IndicatorCodec::new(IndicatorKernel::VolumeWeightedAverage { period: 2 }, options).unwrap();
            let mut state = codec.start(10, &mut sink).unwrap();
            let single_large = Column::i64(vec![LARGE]);
            let single_na = Column::f64_with(vec![0.0], Validity::from_valid_iter(1, [false]).unwrap()).unwrap();
            let input = volas_compute::IndicatorInput {
                columns: &[&single_large, &single_na],
                origin: volas_core::PhysicalRow(10),
            };
            assert!(matches!(codec.step(&mut state, input, volas_core::PhysicalRow(10), &mut sink), Err(VolasError::PrecisionLoss(_))));
            assert_eq!(state.cursor().next_row, 10);
            drop(sink);
            scope.commit();
        }
    }
    assert_eq!(budget_h.committed(), 0);
}

fn assert_nan_rows(column: &Column, validity: &[bool], nan_rows: &[usize]) {
    assert_eq!(column.validity_mask(true).unwrap(), validity);
    for &row in nan_rows {
        assert!(column.is_valid(row) && column.get_f64(row).is_nan(), "row {row}");
    }
}

#[test]
fn participating_nan_precedes_mathematical_minimum_after_availability() {
    let data = Column::f64(vec![f64::NAN, 1.0, 2.0]);
    let (_budget_h, mut budget) = capped_budget(1 << 20);
    for metric in [WindowMetric::Var(1), WindowMetric::Std(1), WindowMetric::Sem(1), WindowMetric::Skew, WindowMetric::Kurt] {
        for center in [false, true] {
            let run = |min_periods, options, budget: &mut MemoryBudget| {
                WindowRequest::Trailing {
                    span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
                    min_periods: volas_compute::ObsCount(min_periods),
                    center,
                    metric,
                    options,
                }.run(&data, None, budget)
            };
            let validity: &[bool] = if center { &[true, true, !matches!(metric, WindowMetric::Skew | WindowMetric::Kurt)] } else { &[true, true, true] };
            let nan_rows: &[usize] = if center { &[0, 1] } else { &[0, 1, 2] };
            assert_nan_rows(&run(1, ReductionOptions::default(), &mut budget).unwrap(), validity, nan_rows);
            let min_two = ReductionOptions { min_count: 2, ..Default::default() };
            assert_nan_rows(&run(1, min_two, &mut budget).unwrap(),
                if center { validity } else { &[false, true, true] },
                if center { &[0, 1] } else { &[1, 2] });
            let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
            let omitted = run(1, omit, &mut budget).unwrap();
            assert!(!omitted.is_valid(0));
            let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
            assert!(matches!(run(1, raise, &mut budget), Err(VolasError::Value(_))));
        }
    }

    for kernel in [
        IndicatorKernel::WindowReduction { period: 1, reduction: Reduction::Var { ddof: 1 } },
        IndicatorKernel::WindowReduction { period: 1, reduction: Reduction::Std { ddof: 1 } },
        IndicatorKernel::StandardDeviation { period: 1, multiplier: 4.0 },
    ] {
        let dedicated = matches!(kernel, IndicatorKernel::StandardDeviation { .. });
        for clock in [Clock::Positions, Clock::Observations] {
            let options = IndicatorOptions { window_clock: clock, ..Default::default() };
            let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
            let result = codec.column(&[&data], volas_core::PhysicalRow(0), &mut budget).unwrap();
            assert_nan_rows(&result, &[true, dedicated, dedicated], &[0]);
            if dedicated { assert_eq!(result.get_f64(1).to_bits(), 0); }
            let omit = IndicatorOptions { nan_policy: NanPolicy::Omit, ..options };
            let codec = IndicatorCodec::new(kernel.clone(), omit).unwrap();
            assert_nan_rows(&codec.column(&[&data], volas_core::PhysicalRow(0), &mut budget).unwrap(), &[false, dedicated, dedicated], &[]);
        }
    }
}

#[test]
fn ewm_alpha_one_keeps_nan_distinct_from_unavailable_unbiased_moments() {
    let values = Column::f64_with(vec![0.0, 1.0, f64::NAN, 2.0],
        Validity::from_valid_iter(4, [false, true, true, true]).unwrap()).unwrap();
    let (_budget_h, mut budget) = capped_budget(1 << 20);
    for clock in [Clock::Positions, Clock::Observations] {
        for (minimum, validity) in [(1, [false, false, true, true]), (3, [false, false, false, true])] {
            let variance = window::ewm_var(&values, 1.0, true, clock, false, minimum, NanPolicy::Propagate, &mut budget).unwrap();
            assert_nan_rows(&variance, &validity, if minimum == 1 { &[2, 3] } else { &[3] });
        }
        let omit = window::ewm_var(&values, 1.0, true, clock, false, 1, NanPolicy::Omit, &mut budget).unwrap();
        assert_nan_rows(&omit, &[false; 4], &[]);
        assert!(window::ewm_var(&values, 1.0, true, clock, false, 1, NanPolicy::Raise, &mut budget).is_err());
    }
}

#[test]
fn vortex_admits_the_live_pair_buffers_and_refuses_one_byte_less() {
    let high = Column::f64((0..64).map(|i| f64::from(i + 2)).collect());
    let low = Column::f64((0..64).map(f64::from).collect());
    let close = Column::f64((0..64).map(|i| f64::from(i + 1)).collect());
    let run = |budget: &mut MemoryBudget| indicators::vortex(&high, &low, &close, 8, true, 0, Default::default(), budget);
    let mut lo = 0u64;
    let mut hi = 4096u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if run(&mut MemoryBudget::with_cap(mid)).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(lo <= 2176, "vortex minimum cap grew: {lo}");
    let mut budget = MemoryBudget::with_cap(lo);
    let values = run(&mut budget).unwrap();
    assert_eq!(values.validity_mask(true).unwrap(), [false; 8].into_iter().chain([true; 56]).collect::<Vec<_>>());
    for row in 8..64 {
        assert_eq!(values.get_f64(row).to_bits(), 1.5_f64.to_bits());
    }
    let (short_h, mut short) = capped_budget(lo - 1);
    assert!(matches!(run(&mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.committed(), 0);
}

#[test]
fn rsv_and_kdj_use_the_same_percentage_while_stochastic_keeps_its_rounding() {
    let high = Column::f64(vec![3.0, 32.0]);
    let low = Column::f64(vec![0.0; 2]);
    let close = Column::f64(vec![1.0, f64::from_bits(1)]);
    let (_budget_h, mut budget) = capped_budget(1 << 20);
    let cases = [
        (IndicatorKernel::Rsv { period: 1 }, [33.33333333333333_f64.to_bits(), 3]),
        (IndicatorKernel::Kdj { period_rsv: 1, period_k: 1, period_d: 1, init: 50.0, line: KdjLine::K },
            [33.33333333333333_f64.to_bits(), 3]),
        (IndicatorKernel::Stochastic { period: 1, stages: [None; 2], rsi_period: None },
            [33.333333333333336_f64.to_bits(), 3]),
    ];
    for (kernel, expected) in cases {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let result = codec.column(&[&high, &low, &close], volas_core::PhysicalRow(0), &mut budget).unwrap();
        assert_eq!(result.validity_mask(true).unwrap(), [true, true]);
        for (row, expected) in expected.into_iter().enumerate() {
            assert_eq!(result.get_f64(row).to_bits(), expected);
        }
    }
}

#[test]
fn zero_period_indicators_share_the_window_argument_error() {
    let prices = Column::f64(vec![1.0]);
    let options = IndicatorOptions::default();
    let (budget_h, mut budget) = capped_budget(4096);
    for result in [
        indicators::supertrend(&prices, &prices, &prices, 0, 3.0, false, options, &mut budget),
        indicators::stoch_momentum(&prices, &prices, &prices, 0, 3, options, &mut budget),
        indicators::stoch_momentum(&prices, &prices, &prices, 3, 0, options, &mut budget),
        indicators::adosc(&prices, &prices, &prices, &prices, 0, 3, options, &mut budget),
        indicators::adosc(&prices, &prices, &prices, &prices, 3, 0, options, &mut budget),
    ] {
        assert!(matches!(result, Err(VolasError::Value(message)) if message == "rolling window must be >= 1"));
    }
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn fixed_line_adapters_fit_the_measured_batch_buffers() {
    const ROWS: usize = 128;
    let high = Column::f64((0..ROWS).map(|i| i as f64 + 4.0).collect());
    let low = Column::f64((0..ROWS).map(|i| i as f64).collect());
    let close = Column::f64((0..ROWS).map(|i| i as f64 + 2.0).collect());
    let open = Column::f64((0..ROWS).map(|i| i as f64 + 1.0).collect());
    let volume = Column::f64(vec![2.0; ROWS]);
    let geometric = Column::f64((0..ROWS).map(|i| 2.0_f64.powi(i as i32)).collect());
    let options = IndicatorOptions::default();
    let check = |run: &dyn Fn(&mut MemoryBudget) -> volas_core::Result<Column>, expected: f64| {
        let mut ample = MemoryBudget::with_cap(1 << 20);
        let (result, peak) = volas_core::test_support::measure_peak(|| run(&mut ample));
        let output = result.unwrap();
        assert!(output.is_valid(ROWS - 1));
        assert!((output.get_f64(ROWS - 1) - expected).abs() <= expected.abs() * 4.0 * f64::EPSILON);
        // The allocator counts the simultaneously live buffers, including
        // the result, through the same public call as the budgeted check.
        let mut tight = MemoryBudget::with_cap(peak as u64);
        let output = run(&mut tight).unwrap();
        assert!(output.is_valid(ROWS - 1));
        assert!((output.get_f64(ROWS - 1) - expected).abs() <= expected.abs() * 4.0 * f64::EPSILON);
    };
    check(&|b| indicators::chop(&high, &low, &close, 8, 0, options, b), 100.0 * (32.0_f64 / 11.0).log10() / 8.0_f64.log10());
    check(&|b| indicators::coppock(&geometric, 8, 14, 11, 0, options, b), (16384.0 + 2048.0 - 2.0) * 100.0);
    check(&|b| indicators::imi(&open, &close, 8, 0, options, b), 100.0);
    check(&|b| indicators::kst(&geometric, 0, options, b),
        100.0 * (1023.0 + 2.0 * 32767.0 + 3.0 * 1048575.0 + 4.0 * 1073741823.0));
    check(&|b| indicators::relative_vigor(&open, &high, &low, &close, 8, 0, options, b), 0.25);
    check(&|b| indicators::relative_vigor_signal(&open, &high, &low, &close, 8, 0, options, b), 0.25);
    check(&|b| indicators::wvad(&open, &high, &low, &close, &volume, 8, 0, options, b), 4.0);
}

#[test]
fn high_and_close_gaps_keep_the_squeeze_support_and_atr_observation_clock() {
    let make = |value, missing| {
        Column::f64_with(vec![value; 8],
            Validity::from_valid_iter(8, (0..8).map(|row| row != missing)).unwrap()).unwrap()
    };
    let high = make(4.0, 1);
    let low = Column::f64(vec![0.0; 8]);
    let close = make(2.0, 4);
    let (_budget_h, mut budget) = capped_budget(1 << 20);
    for clock in [Clock::Positions, Clock::Observations] {
        let options = IndicatorOptions { window_clock: clock, recursive_clock: clock, ..Default::default() };
        let squeeze = indicators::ttm_squeeze_on(&high, &low, &close, 2, 2.0, 1.5, 0, options, &mut budget).unwrap();
        // Positions require the last two highs and the current and two
        // preceding closes. Observations first compact the complete bars.
        let squeeze_validity = match clock {
            Clock::Positions => [false, false, false, true, false, false, false, true],
            Clock::Observations => [false, false, false, true, false, true, true, true],
        };
        assert_eq!(squeeze.validity_mask(true).unwrap(), squeeze_validity);
        for (row, present) in squeeze_validity.into_iter().enumerate() {
            // All participating closes are equal and every range is positive.
            if present { assert_eq!(squeeze.get_f64(row).to_bits(), 1.0_f64.to_bits()); }
        }

        let atr = indicators::atr(&high, &low, &close, 2, options, &mut budget).unwrap();
        assert_eq!(atr.validity_mask(true).unwrap(), [false, false, false, true, false, true, true, true]);
        for row in [3, 5, 6, 7] {
            // The two seed ranges and all subsequent ranges are 4, which is
            // a fixed point of the observed and position-clock Wilder steps.
            assert_eq!(atr.get_f64(row).to_bits(), 4.0_f64.to_bits());
        }
    }
}

#[test]
fn first_and_last_propagate_valid_nans_without_widening_float32() {
    let source = Column::f32_with(vec![1.0, f32::NAN, 3.0], Validity::dense()).unwrap();
    let (budget_h, mut budget) = tracked_budget();
    for metric in [WindowMetric::First, WindowMetric::Last] {
        let run = |window, min_periods, options, budget: &mut MemoryBudget| {
            WindowRequest::Trailing {
                span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
                min_periods: volas_compute::ObsCount(min_periods),
                center: false,
                metric,
                options,
            }
                .run(&source, None, budget)
        };
        let check = |result: Column, expected: [Option<f32>; 3]| {
            assert_eq!(result.dtype(), DType::F32);
            for (row, want) in expected.into_iter().enumerate() {
                assert_eq!(result.is_valid(row), want.is_some());
                if let Some(want) = want {
                    let volas_core::Scalar::F32(value) = result.numeric_scalar_at(row).unwrap() else {
                        panic!("expected a Float32 value");
                    };
                    assert_eq!(value.to_bits(), want.to_bits());
                }
            }
        };
        let propagate = ReductionOptions::default();
        check(run(2, 2, propagate, &mut budget).unwrap(), [None, Some(f32::NAN), Some(f32::NAN)]);
        check(run(3, 1, propagate, &mut budget).unwrap(), [Some(1.0), Some(f32::NAN), Some(f32::NAN)]);
        let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..propagate };
        check(run(2, 2, omit, &mut budget).unwrap(), [None, None, None]);
        let last = if matches!(metric, WindowMetric::First) { 1.0 } else { 3.0 };
        check(run(3, 1, omit, &mut budget).unwrap(), [Some(1.0), Some(1.0), Some(last)]);
        let before = budget_h.committed();
        let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..propagate };
        assert!(matches!(run(3, 3, raise, &mut budget),
            Err(VolasError::Value(message)) if message == "NaN in an indicator input at row 1"));
        assert_eq!(budget_h.committed(), before);
    }
}

fn naive_window_validity(
    metric: WindowMetric,
    xs: &[Option<f64>],
    ys: Option<&[Option<f64>]>,
    window: usize,
    min_periods: usize,
    center: bool,
    options: ReductionOptions,
) -> Vec<bool> {
    let n = xs.len();
    let forward = if center { (window - window / 2 - 1).min(n) } else { 0 };
    let eff_min = min_periods.max(options.min_count);
    let mathematical = match metric {
        WindowMetric::Var(d) | WindowMetric::Std(d) | WindowMetric::Sem(d) | WindowMetric::Cov(d) => d + 1,
        WindowMetric::Corr => 2,
        WindowMetric::Skew => 3,
        WindowMetric::Kurt => 4,
        _ => 1,
    };
    (0..n)
        .map(|row| {
            let right = row + forward + 1;
            let left = right.saturating_sub(window);
            let end = right.min(n);
            let covered = end - left;
            match metric {
                WindowMetric::Count => {
                    let count = (left..end).filter(|&i| xs[i].is_some()).count();
                    covered >= min_periods && count >= options.min_count
                }
                WindowMetric::Nunique => {
                    let actual = (left..end).filter(|&i| xs[i].is_some()).count();
                    let selected = (left..end)
                        .filter(|&i| match xs[i] {
                            None => false,
                            Some(v) => !(options.nan_policy == NanPolicy::Omit && v.is_nan()),
                        })
                        .count();
                    let empty = selected == 0 && min_periods == 0 && options.min_count <= 1;
                    (empty || selected >= eff_min) && (options.skipna || actual == covered)
                }
                WindowMetric::First | WindowMetric::Last => {
                    let actual = (left..end).filter(|&i| xs[i].is_some()).count();
                    let selected = (left..end)
                        .filter(|&i| match xs[i] {
                            None => false,
                            Some(v) => !(options.nan_policy == NanPolicy::Omit && v.is_nan()),
                        })
                        .count();
                    let has_nan = (left..end).any(|i| xs[i].is_some_and(f64::is_nan));
                    if (!options.skipna && actual < covered) || selected < eff_min {
                        false
                    } else if options.nan_policy == NanPolicy::Propagate && has_nan {
                        true
                    } else {
                        selected >= 1
                    }
                }
                WindowMetric::Rank { .. } => {
                    let last = end - 1;
                    let last_gap = match xs[last] {
                        None => true,
                        Some(v) => options.nan_policy == NanPolicy::Omit && v.is_nan(),
                    };
                    if last_gap {
                        return false;
                    }
                    let actual = (left..end).filter(|&i| xs[i].is_some()).count();
                    let selected = (left..end)
                        .filter(|&i| match xs[i] {
                            None => false,
                            Some(v) => !(options.nan_policy == NanPolicy::Omit && v.is_nan()),
                        })
                        .count();
                    if !options.skipna && actual < covered {
                        false
                    } else {
                        selected >= eff_min.max(1)
                    }
                }
                _ => {
                    let mut has_gap = false;
                    let mut present = 0usize;
                    let mut has_nan = false;
                    for i in left..end {
                        let is_na = xs[i].is_none() || ys.is_some_and(|y| y[i].is_none());
                        if is_na {
                            has_gap = true;
                            continue;
                        }
                        let is_nan = xs[i].unwrap().is_nan()
                            || ys.is_some_and(|y| y[i].unwrap().is_nan());
                        if options.nan_policy == NanPolicy::Omit && is_nan {
                            continue;
                        }
                        present += 1;
                        if is_nan {
                            has_nan = true;
                        }
                    }
                    if (!options.skipna && has_gap) || present < eff_min {
                        false
                    } else if options.nan_policy == NanPolicy::Propagate && has_nan {
                        true
                    } else {
                        present >= mathematical
                    }
                }
            }
        })
        .collect()
}

fn column_from_opts(xs: &[Option<f64>]) -> Column {
    let values = xs.iter().map(|v| v.unwrap_or(0.0)).collect::<Vec<_>>();
    if xs.iter().all(Option::is_some) {
        Column::f64(values)
    } else {
        let valid = Validity::from_valid_iter(xs.len(), xs.iter().map(Option::is_some)).unwrap();
        Column::f64_with(values, valid).unwrap()
    }
}

#[test]
fn lazy_validity_matches_naive_reference_across_null_producing_conditions() {
    use volas_compute::{ObsCount, RowSpan, WindowSpan};
    use volas_core::RankMethod;
    use volas_numeric::QuantileMethod;

    let propagate = ReductionOptions::default();
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..propagate };
    let no_skipna = ReductionOptions { skipna: false, ..propagate };

    let unpaired_metrics = [
        WindowMetric::Sum,
        WindowMetric::Mean,
        WindowMetric::Min,
        WindowMetric::Max,
        WindowMetric::Var(1),
        WindowMetric::Std(1),
        WindowMetric::Sem(1),
        WindowMetric::Skew,
        WindowMetric::Kurt,
        WindowMetric::Median,
        WindowMetric::Mode,
        WindowMetric::Dev,
        WindowMetric::Quantile { q: 0.5, interpolation: QuantileMethod::Linear },
        WindowMetric::Rank { method: RankMethod::Average, ascending: true, pct: false },
        WindowMetric::First,
        WindowMetric::Last,
        WindowMetric::Count,
        WindowMetric::Nunique,
    ];
    let paired_metrics = [WindowMetric::Cov(1), WindowMetric::Corr];

    // 1. NaN Propagate with short windows (dense f64 -> null_count == 0 -> growth_sink path).
    let short_nan: Vec<Option<f64>> = vec![
        Some(1.0), Some(2.0), Some(f64::NAN), Some(3.0), Some(4.0), Some(5.0), Some(6.0),
    ];
    let short_nan_y: Vec<Option<f64>> = vec![
        Some(2.0), Some(3.0), Some(4.0), Some(5.0), Some(6.0), Some(7.0), Some(8.0),
    ];
    // 2. All-NaN input (both Propagate and Omit).
    let all_nan: Vec<Option<f64>> = vec![Some(f64::NAN); 6];
    // 3. Mixed absent prefix + valid run + interior null + valid tail.
    let mixed_prefix: Vec<Option<f64>> = vec![
        None, None, Some(1.0), Some(2.0), Some(3.0), None, None, Some(4.0), Some(5.0),
    ];
    let mixed_prefix_y: Vec<Option<f64>> = vec![
        Some(10.0), Some(20.0), Some(30.0), Some(40.0), Some(50.0),
        Some(60.0), Some(70.0), Some(80.0), Some(90.0),
    ];
    // 4. Dense f64 with interior NaN run under Omit (triggers growth_sink lazy bitmap).
    let omit_nan_run: Vec<Option<f64>> = vec![
        Some(1.0), Some(2.0), Some(3.0), Some(f64::NAN), Some(f64::NAN), Some(4.0), Some(5.0),
    ];

    type Scenario<'a> = (
        &'static str,
        &'a [Option<f64>],
        Option<&'a [Option<f64>]>,
        usize,
        usize,
        bool,
        ReductionOptions,
    );
    let scenarios: &[Scenario<'_>] = &[
        // NaN Propagate with short windows (window < mathematical for Kurt/Skew/Var/Cov/Corr)
        ("propagate_short_w1", &short_nan, Some(&short_nan_y), 1, 1, false, propagate),
        ("propagate_short_w2", &short_nan, Some(&short_nan_y), 2, 1, false, propagate),
        ("propagate_short_w3_min3", &short_nan, Some(&short_nan_y), 3, 3, false, propagate),
        ("propagate_short_centered", &short_nan, Some(&short_nan_y), 3, 1, true, propagate),
        // min_periods with Omit on dense NaN input (growth_sink path)
        ("omit_nan_min2_trailing", &omit_nan_run, Some(&short_nan_y), 3, 2, false, omit),
        ("omit_nan_min3_centered", &omit_nan_run, Some(&short_nan_y), 3, 3, true, omit),
        // Centered forward windows with trailing nulls
        ("centered_w5_min4", &short_nan, Some(&short_nan_y), 5, 4, true, propagate),
        // All-NaN under Propagate and Omit, trailing and centered
        ("all_nan_propagate_trailing", &all_nan, Some(&all_nan), 3, 2, false, propagate),
        ("all_nan_propagate_centered", &all_nan, Some(&all_nan), 3, 3, true, propagate),
        ("all_nan_omit_trailing", &all_nan, Some(&all_nan), 3, 1, false, omit),
        ("all_nan_omit_centered", &all_nan, Some(&all_nan), 3, 2, true, omit),
        // Mixed absent prefix + interior nulls (back-fill prefix false + middle true + null false)
        ("mixed_prefix_skipna_trailing", &mixed_prefix, Some(&mixed_prefix_y), 3, 2, false, propagate),
        ("mixed_prefix_skipna_centered", &mixed_prefix, Some(&mixed_prefix_y), 3, 2, true, propagate),
        ("mixed_prefix_noskipna", &mixed_prefix, Some(&mixed_prefix_y), 3, 1, false, no_skipna),
    ];

    let (budget_h, mut budget) = tracked_budget();
    for &(name, xs, ys, window, min_periods, center, options) in scenarios {
        let src = column_from_opts(xs);
        let other = ys.map(column_from_opts);
        for &metric in &unpaired_metrics {
            let req = WindowRequest::Trailing {
                span: WindowSpan::Fixed(RowSpan(window)),
                min_periods: ObsCount(min_periods),
                center,
                metric,
                options,
            };
            let out = req.run(&src, None, &mut budget).unwrap();
            let expected = naive_window_validity(metric, xs, None, window, min_periods, center, options);
            let actual = out.validity_mask(true).unwrap();
            assert_eq!(actual, expected, "{name} {metric:?}");
        }
        if let (Some(ys_slice), Some(rhs)) = (ys, other.as_ref()) {
            for &metric in &paired_metrics {
                let req = WindowRequest::Trailing {
                    span: WindowSpan::Fixed(RowSpan(window)),
                    min_periods: ObsCount(min_periods),
                    center,
                    metric,
                    options,
                };
                let out = req.run(&src, Some(rhs), &mut budget).unwrap();
                let expected = naive_window_validity(metric, xs, Some(ys_slice), window, min_periods, center, options);
                let actual = out.validity_mask(true).unwrap();
                assert_eq!(actual, expected, "{name} {metric:?}");
            }
        }
    }
    assert_eq!(budget_h.committed(), 0, "all lazy validity allocations must reclaim on drop");
}

#[test]
fn lazy_validity_growth_sink_enforces_exact_budget_and_reclaims_on_refusal() {
    use volas_compute::{ObsCount, RowSpan, WindowSpan};
    use volas_core::materialization::{
        AllocLayout, BufferLayout, DequeLayout, ValidityLayout, VecLayout, WideSpillLayout,
    };
    use volas_core::missing::JointCellFact;
    use volas_core::Scalar;

    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    enum SlidingObservationLayout {
        Single(Scalar),
        Pair(Scalar, Scalar),
    }

    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    struct SlidingEntryLayout {
        row: usize,
        original: SlidingObservationLayout,
        class: JointCellFact,
        x: f64,
        y: f64,
    }

    // Dense f64 (null_count == 0, forward == 0): plan does not pre-fund ValidityLayout,
    // so the interior null after NaN exits the 3-row Kurt window allocates lazily via
    // FundedPlan::growth_sink().
    let mut values = vec![1.0; 128];
    values[10] = f64::NAN;
    let source = Column::f64(values);
    let req = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(3)),
        min_periods: ObsCount(3),
        center: false,
        metric: WindowMetric::Kurt,
        options: ReductionOptions::default(),
    };
    let output_bytes = BufferLayout::<f64>::new(source.len()).exact_bytes().unwrap();
    let sliding_scratch = WideSpillLayout::new().exact_bytes().unwrap()
        + DequeLayout::<SlidingEntryLayout>::new(3).exact_bytes().unwrap()
        + 2 * VecLayout::<f64>::new(3).exact_bytes().unwrap();
    let expected_base = output_bytes + sliding_scratch;
    assert_eq!(req.planned_bytes(&source, None), expected_base);

    let validity_bytes = ValidityLayout::new(source.len()).exact_bytes().unwrap();
    let total_cap = u64::try_from(expected_base + validity_bytes).unwrap();

    // One byte below base + lazy validity must refuse and leave 0 committed.
    let (short_h, mut short) = capped_budget(total_cap - 1);
    assert!(matches!(req.run(&source, None, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.committed(), 0);

    // Exact cap succeeds and preserves the exact validity mask (only rows 10..=12 valid NaN).
    let (exact_h, mut exact) = capped_budget(total_cap);
    let out = req.run(&source, None, &mut exact).unwrap();
    let expected: Vec<bool> = (0..128).map(|row| (10..=12).contains(&row)).collect();
    assert_eq!(out.validity_mask(true).unwrap(), expected);
    for row in 10..=12 {
        assert!(out.get_f64(row).is_nan());
    }
    drop(out);
    assert_eq!(exact_h.committed(), 0);
}
