//! The baseline and FMA builds of the pandas-style window kernels compute the same bits
//! (the directive kernels are compared over the whole inventory in volas-directive's
//! `fma_paths` test). Each statistic is computed on the build this CPU selects and again
//! inside `volas_numeric::isa::baseline`; where the baseline instruction set has FMA there
//! is one build and the two runs coincide.

use volas_compute::{raw::indicators as ind, window};
use volas_numeric::isa;
use volas_core::{Clock, Column, MemoryBudget, NanPolicy, ReductionOptions, Validity};

/// Series whose exact sums, products and remainders exercise every `mul_add`: a level
/// that dwarfs its spread, ties, huge and tiny magnitudes, missing and infinite rows.
fn series() -> Vec<Vec<f64>> {
    let mut seed = 0x9e37_79b9_u64;
    let mut walk = Vec::new();
    let mut x = 12_345.67;
    for _ in 0..300 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        x += ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.01;
        walk.push(x);
    }
    let mut missing = walk.clone();
    missing[40] = f64::NAN;
    missing[41] = f64::INFINITY;
    vec![
        walk,
        missing,
        (0..200).map(|i| 0.1 * f64::from(i % 7)).collect(),
        (0..200).map(|i| 1e300 * (1.0 + f64::from(i % 5))).collect(),
        (0..200).map(|i| 1e-300 * f64::from(i % 3)).collect(),
        vec![101.37; 50],
    ]
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() }).collect()
}

fn input(values: &[f64]) -> Column {
    Column::f64_with(values.to_vec(), Validity::from_valid_iter(values.len(), values.iter().map(|x| !x.is_nan())).unwrap()).unwrap()
}

fn column_bits(column: &Column) -> Vec<Option<u64>> {
    (0..column.len()).map(|row| column.is_valid(row).then(|| {
        let x = column.get_f64(row);
        if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() }
    })).collect()
}

#[test]
fn window_statistics_compute_the_same_bits_on_the_baseline_and_the_fma_build() {
    type Stat = fn(&Column, usize, ReductionOptions, &mut MemoryBudget) -> Column;
    let stats: [(&str, Stat); 7] = [
        ("mean", |d, w, options, budget| window::mean(d, w, 1, options, budget).unwrap()),
        ("var", |d, w, options, budget| window::var(d, w, 1, 1, options, budget).unwrap()),
        ("std", |d, w, options, budget| window::std(d, w, 1, 0, options, budget).unwrap()),
        ("sem", |d, w, options, budget| window::sem(d, w, 1, 1, options, budget).unwrap()),
        ("skew", |d, w, options, budget| window::skew(d, w, 1, options, budget).unwrap()),
        ("kurt", |d, w, options, budget| window::kurt(d, w, 1, options, budget).unwrap()),
        ("dev", |d, w, options, budget| window::dev(d, w, 1, options, budget).unwrap()),
    ];
    let mut compared = 0;
    for data in series() {
        let data = input(&data);
        for window in [1, 3, 20, usize::MAX] {
            for (name, stat) in stats {
                let run = || stat(&data, window, ReductionOptions::default(), &mut MemoryBudget::host_default());
                let selected = run();
                let baseline = isa::baseline(run);
                assert_eq!(column_bits(&selected), column_bits(&baseline), "{name} over window {window}");
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 6 * 4 * 7);
}

#[test]
fn a_baseline_selection_ends_when_its_closure_panics() {
    let data = input(&series().remove(0));
    let run = || window::var(&data, 20, 1, 1, ReductionOptions::default(), &mut MemoryBudget::host_default()).unwrap();
    let before = run();
    assert!(std::panic::catch_unwind(|| isa::baseline(|| panic!("inside"))).is_err());
    assert_eq!(column_bits(&run()), column_bits(&before));
    assert_eq!(isa::baseline(|| isa::baseline(|| 7)), 7);
}

#[test]
fn pairwise_windows_compute_the_same_bits_on_the_baseline_and_the_fma_build() {
    let mut compared = 0;
    for x in series() {
        let y: Vec<_> = x.iter().rev().copied().collect();
        let (x, y) = (input(&x), input(&y));
        for size in [1, 3, 20, usize::MAX] {
            let evaluate = || {
                [
                    column_bits(&window::cov(&x, &y, size, 1, 1, ReductionOptions::default(), &mut MemoryBudget::host_default()).unwrap()),
                    column_bits(&window::corr(&x, &y, size, 1, ReductionOptions::default(), &mut MemoryBudget::host_default()).unwrap()),
                ]
            };
            assert_eq!(evaluate(), isa::baseline(evaluate), "pairwise window {size}");
            compared += 2;
        }
    }
    assert_eq!(compared, 6 * 4 * 2);
}

#[test]
fn triangular_average_state_and_stochastic_steps_use_the_same_rounding() {
    let data = series().remove(0);
    let row = data.len() - 1;
    let high: Vec<_> = data.iter().map(|&x| x + 0.02).collect();
    let low: Vec<_> = data.iter().map(|&x| x - 0.02).collect();
    let evaluate = || {
        let mut values = Vec::new();
        for period in [3, 4, 10] {
            let state = ind::ma_state(&data[..row], period, 5, 0).unwrap();
            let mut next = vec![0.0; state.len()];
            values.push(ind::ma_step(&data, period, 5, row, &state, &mut next).unwrap());
            values.extend(next);
            values.extend(&state);

            let state = ind::trima_state(&data[..row], period, 0).unwrap();
            let mut next = vec![0.0; state.len()];
            values.push(ind::trima_step(&data, period, row, &state, &mut next).unwrap());
            values.extend(next);
            values.extend(&state);
        }
        let stages = [(3, 5), (4, 5)];
        let state = ind::stoch_state(&high[..row], &low[..row], &data[..row], 5, &stages, 0).unwrap();
        let mut next = vec![0.0; state.len()];
        values.push(ind::stoch_step(&high, &low, &data, 5, &stages, row, &state, &mut next).unwrap());
        values.extend(&next);
        values.push(ind::stoch_step_complete(&high, &low, &data, 5, &stages, row, &state, &mut next).unwrap());
        values.extend(next);
        bits(&values)
    };
    assert_eq!(evaluate(), isa::baseline(evaluate));
}

#[test]
fn ewm_moments_compute_the_same_bits_on_the_baseline_and_the_fma_build() {
    let x = [1.0, 2.0_f64.powi(54), 0.25 * 2.0_f64.powi(54), 1.0, 2.5];
    let y = [0.0, 0.0, 4.0, -2.0, 3.0];
    let (x, y) = (input(&x), input(&y));
    for alpha in [0.25, 0.5, 1.0 / 3.0] {
        for adjust in [false, true] {
            let evaluate = || {
                [
                    column_bits(&window::ewm_var(&x, alpha, adjust, Clock::Positions, false, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap()),
                    column_bits(&window::ewm_std(&x, alpha, adjust, Clock::Positions, true, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap()),
                    column_bits(&window::ewm_cov(&x, &y, alpha, adjust, Clock::Positions, false, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap()),
                    column_bits(&window::ewm_corr(&x, &y, alpha, adjust, Clock::Positions, 1, NanPolicy::Propagate, &mut MemoryBudget::host_default()).unwrap()),
                ]
            };
            assert_eq!(evaluate(), isa::baseline(evaluate), "ewm alpha={alpha} adjust={adjust}");
        }
    }
}
