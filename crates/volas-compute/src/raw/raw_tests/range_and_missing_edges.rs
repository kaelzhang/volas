//! Finite inputs never read as a plausible wrong number: a window statistic whose
//! sums leave the `f64` range is computed from its rows scaled into range, a
//! correlation does not depend on its inputs' scale and stays within `[-1, 1]`, a
//! window holding a missing row is missing whatever its other side holds, and a bar
//! without range has no swing.

use crate::window;
use volas_core::{Column, MemoryBudget, NanPolicy, ReductionOptions, Validity};
use crate::Clock;

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

fn input(values: &[f64]) -> Column {
    Column::f64_with(values.to_vec(), Validity::from_valid_iter(values.len(), values.iter().map(|x| !x.is_nan())).unwrap()).unwrap()
}

fn same(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "row {i}: {g} != {w}");
    }
}

fn close_to(got: f64, want: f64) {
    assert!(((got - want) / want).abs() <= 4e-16, "{got} != {want}");
}

#[test]
fn a_spread_whose_squares_overflow_is_never_zero() {
    let data = [1e154, 2e154, 3e154];
    let var = window::var(&input(&data), 2, 2, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
    assert!(var[0].is_nan());
    close_to(var[1], 5e307);
    close_to(var[2], 5e307);
    let std = window::std(&input(&data), 2, 2, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
    close_to(std[1], 0.5f64.sqrt() * 1e154);
    let sem = window::sem(&input(&data), 2, 2, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
    close_to(sem[2], 5e153);
    // a variance past the range is infinite; its root is an ordinary number
    let data = [1e160, 2e160, 3e160, 4e160];
    same(&window::var(&input(&data), 3, 3, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap(), &[NAN, NAN, INF, INF]);
    close_to(window::std(&input(&data), 3, 3, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[3], 1e160);
    close_to(window::sem(&input(&data), usize::MAX, 2, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[1], 0.5f64.sqrt() * 1e160 / 2f64.sqrt());
    same(&window::var(&input(&data), usize::MAX, 1, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[..2], &[NAN, INF]);
    // a constant window is exactly flat at any magnitude, and missing rows stay out
    same(&window::var(&input(&[1e200, NAN, 1e200, INF, 1e200]), 5, 1, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap(), &[NAN, NAN, 0.0, NAN, NAN]);
    // the windows clear of a huge row read exactly what they read without it
    let mixed = window::var(&input(&[1.0, 2.0, 4.0, 1e200, 3.0, 5.0, 9.0]), 2, 2, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
    same(&mixed[1..3], &[0.5, 2.0]);
    same(&mixed[5..], &[2.0, 8.0]);
}

#[test]
fn a_mean_whose_sum_overflows_is_the_mean() {
    let data = [1e308, 1e308, 1.5e308, -1e308, NAN];
    same(&window::mean(&input(&data), 2, 2, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap(), &[NAN, 1e308, 1.25e308, 2.5e307, NAN]);
    same(&window::mean(&input(&data), usize::MAX, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[..2], &[1e308, 1e308]);
    same(&window::sum(&input(&data), 2, 2, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[..3], &[NAN, INF, INF]);
    // the deviation-based statistics center on that mean
    same(&window::dev(&input(&[1e308, 1e308, 1.5e308]), 2, 2, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap(), &[NAN, 0.0, 2.5e307]);
    same(&window::cov(&input(&[1e308, 1e308, 1.5e308]), &input(&[1.0, 1.0, 3.0]), 2, 2, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[..2], &[NAN, 0.0]);
}

#[test]
fn a_window_correlation_does_not_depend_on_scale_and_stays_within_one() {
    let (x, y) = ([1.0, 2.0, 3.0, 5.0], [1.0, 3.0, 2.0, 5.0]);
    let want = window::corr(&input(&x), &input(&y), 4, 4, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[3];
    let ewm = window::ewm_corr(&input(&x), &input(&y), 0.5, true, Clock::Positions, 0, NanPolicy::Propagate, &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
    let scaled = |v: &[f64], k: f64| v.iter().map(|a| a * k).collect::<Vec<_>>();
    for (kx, ky) in [(1e100, 1e100), (1e-100, 1e-100), (1e160, 1e160), (1e-170, 1e-170), (1e100, 1e160), (1e300, 1e-300)] {
        let (sx, sy) = (scaled(&x, kx), scaled(&y, ky));
        let got = window::corr(&input(&sx), &input(&sy), 4, 4, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap()[3];
        assert!((got - want).abs() <= 1e-14, "{kx} {ky}: {got}");
        if kx.min(ky) > 1e-161 {
            let got = window::ewm_corr(&input(&sx), &input(&sy), 0.5, true, Clock::Positions, 0, NanPolicy::Propagate, &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
            for (g, w) in got.iter().zip(&ewm).skip(1) {
                assert!((g - w).abs() <= 1e-13, "{kx} {ky}: {g} != {w}");
            }
        }
    }
    // rounding cannot carry a correlation past one
    same(&window::corr(&input(&[1e100, 2e100, 3e100]), &input(&[1e100, 2e100, 3e100]), 3, 3, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap(), &[NAN, NAN, 1.0]);
    let tiny = [1e-100, 3e-100, 2e-100];
    let got = window::ewm_corr(&input(&[1e-100, 2e-100, 3e-100]), &input(&tiny), 0.5, true, Clock::Positions, 0, NanPolicy::Propagate, &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap();
    assert!(got[1..].iter().all(|r| (-1.0..=1.0).contains(r)) && got[1] == 1.0, "{got:?}");
    // no correlation: a constant side, a single row
    assert!(window::corr(&input(&[1e-200; 4]), &input(&y), 4, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap().iter().all(|r| r.is_nan()));
    assert!(window::corr(&input(&x), &input(&y), 1, 1, ReductionOptions::default(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap().iter().all(|r| r.is_nan()));
}

#[test]
fn correl_and_beta_windows_holding_a_missing_row_are_missing() {
    use crate::indicators as prod;
    use crate::raw::codec_test_support::{capture_words, resume_one};
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    use crate::IndicatorKernel;
    let opt = prop_options();
    for bad in [NAN, INF, -INF] {
        // the other side is constant: its zero variance is no value for an incomplete window
        same(&values(prod::correl(&col(&[1.0; 4]), &col(&[1.0, bad, 2.0, 3.0]), 2, 0, opt, &mut budget()).unwrap()), &[NAN, NAN, NAN, 0.0]);
        same(&values(prod::correl(&col(&[1.0, bad, 2.0, 3.0]), &col(&[1.0; 4]), 2, 0, opt, &mut budget()).unwrap()), &[NAN, NAN, NAN, 0.0]);
        same(&values(prod::beta(&col(&[1.0; 6]), &col(&[1.0, 2.0, bad, 3.0, 4.0, 5.0]), 2, 0, opt, &mut budget()).unwrap()), &[NAN, NAN, NAN, NAN, NAN, 0.0]);
        // a return after a zero price is 0 only when the price it leads to is present
        let (x, y) = ([10.0, 20.0, 0.0, bad, 5.0, 6.0, 9.0], [10.0, 20.0, 30.0, 40.0, 50.0, 70.0, 80.0]);
        let full = values(prod::beta(&col(&x), &col(&y), 2, 0, opt, &mut budget()).unwrap());
        let missing: Vec<bool> = full.iter().map(|v| v.is_nan()).collect();
        assert_eq!(missing, [true, true, false, true, true, true, false], "{bad}: {full:?}");
        // one row at a time agrees
        let bk = IndicatorKernel::Beta { period: 2 };
        let mut state = capture_words(bk.clone(), &[&x[..3], &y[..3]], 0).unwrap();
        for (row, want) in full.iter().enumerate().skip(3) {
            let (got, next) = resume_one(bk.clone(), &[&x, &y], 0, row, &state).unwrap();
            same(&[got], &[*want]);
            state = next;
        }
        let ck = IndicatorKernel::Correlation { period: 2 };
        let mut state = capture_words(ck.clone(), &[&[1.0; 2], &[1.0, bad]], 0).unwrap();
        for (row, want) in [(2, NAN), (3, 0.0)] {
            let (got, next) = resume_one(ck.clone(), &[&[1.0; 4], &[1.0, bad, 2.0, 3.0]], 0, row, &state).unwrap();
            same(&[got], &[want]);
            state = next;
        }
    }
}

#[test]
fn dpo_carries_an_infinite_displaced_price_into_ieee_arithmetic() {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let expected = |cells: &[f64], period: usize| -> Vec<f64> {
        let shift = period / 2 + 1;
        let start = shift.max(period - 1);
        (0..cells.len())
            .map(|row| {
                if row < start {
                    NAN
                } else {
                    let mean = cells[row + 1 - period..=row].iter().sum::<f64>() / period as f64;
                    cells[row - shift] - mean
                }
            })
            .collect()
    };
    let opt = prop_options();
    for n in 1..=4 {
        for first in [INF, -INF, NAN] {
            let cells = [first, 10.0, 20.0, 30.0, 40.0, 50.0];
            let got = values(prod::dpo(&col(&cells), n, 0, opt, &mut budget()).unwrap());
            same(&got, &expected(&cells, n));
        }
    }
    let close = [10.0, 20.0, -INF, 30.0, 40.0, 50.0];
    let codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::DetrendedPrice { period: 2 },
        crate::IndicatorOptions::default(),
    )
    .unwrap();
    let mut _ws_budget = volas_core::MemoryBudget::with_cap(1 << 16);
    let mut _ws_scope = _ws_budget.scope();
    let mut ws = _ws_scope.sink("raw_tests");
    let col = volas_core::Column::f64(close.to_vec());
    let full = super::col_to_f64(codec.column(&[&col], volas_core::PhysicalRow(0), &mut MemoryBudget::unbounded()).unwrap());
    same(&full, &expected(&close, 2));
    let mut state = codec.capture(&[&col], 0, 0..2, &mut ws).unwrap();
    for (row, want) in full.iter().enumerate().skip(2) {
        let crate::resume::StepOutcome::Value(got) =
            codec.advance_row(&mut state, row, &[Some(close[row])], crate::Clock::Observations, &mut ws).unwrap()
        else { panic!("unexpected rescale decline at row {row}"); };
        let got = got.unwrap_or(f64::NAN);
        same(&[got], &[*want]);
    }
}

#[test]
fn asi_has_no_swing_on_a_bar_without_range() {
    use crate::indicators as prod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};
    let opt = prop_options();
    let (open, high, low, close) = ([100.0, 100.0, 100.0, 100.0], [100.0, 100.0, 105.0, 106.0], [100.0, 100.0, 99.0, 101.0], [100.0, 100.0, 104.0, 105.0]);
    let got = values(prod::asi(&col(&open), &col(&high), &col(&low), &col(&close), 3.0, opt, &mut budget()).unwrap());
    assert_eq!(&got[..2], &[0.0, 0.0]);
    assert!(got.iter().all(|v| v.is_finite()) && got[2] != 0.0, "{got:?}");
    same(&got[1..], &values(prod::asi(&col(&open[1..]), &col(&high[1..]), &col(&low[1..]), &col(&close[1..]), 3.0, opt, &mut budget()).unwrap()));
    let asi_k = crate::IndicatorKernel::AccumulativeSwing { limit: 3.0 };
    let state = crate::raw::codec_test_support::capture_words(asi_k.clone(), &[&open[..2], &high[..2], &low[..2], &close[..2]], 0).unwrap();
    let (out, _) = crate::raw::codec_test_support::resume_batch(asi_k, &[&open, &high, &low, &close], 0, 2, &state).unwrap();
    same(&out, &got[2..]);
}
