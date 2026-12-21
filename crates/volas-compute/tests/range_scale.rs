//! Public window statistic scale-invariance tests.
//! Raw indicator scale tests moved to inner unit tests in
//! `src/raw/indicators/range_scale_tests.rs` after `volas_compute::raw` became private.

use volas_compute::window;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, NanPolicy, ReductionOptions, Validity};
use volas_compute::Clock;

fn walk(n: usize, mut seed: u64) -> Vec<f64> {
    let mut x = 100.0;
    (0..n)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x += ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 3.0;
            x
        })
        .collect()
}

fn scaled(data: &[f64], e: i32) -> Vec<f64> {
    data.iter().map(|x| x * 2f64.powi(e)).collect()
}

fn follows(what: &str, got: &[f64], base: &[f64], e: i32, degree: u32) {
    assert_eq!(got.len(), base.len(), "{what}");
    let mut asked = 0;
    for (i, (&g, &b)) in got.iter().zip(base).enumerate() {
        let want = (0..degree).fold(b, |v, _| v * 2f64.powi(e));
        if b.is_nan() {
            assert!(g.is_nan(), "{what} 2^{e} row {i}: {g}, unscaled NaN");
        } else if want.is_finite() && (b == 0.0 || want.abs() >= f64::MIN_POSITIVE) {
            asked += 1;
            assert!(
                g == want || ((g - want) / want).abs() <= 1e-12,
                "{what} 2^{e} row {i}: {g} != {want}"
            );
        }
    }
    assert!(asked > 0 || degree == 2, "{what} 2^{e}: no row asked");
}

const EXPONENTS: [i32; 6] = [1016, 600, 300, -300, -600, -960];
const P: usize = 5;

#[test]
fn the_window_statistics_follow_their_inputs_scale() {
    let input = |v: &[f64]| {
        Column::f64_with(
            v.to_vec(),
            Validity::from_valid_iter(v.len(), v.iter().map(|x| !x.is_nan())).unwrap(),
        )
        .unwrap()
    };
    let options = ReductionOptions::default();
    let mut budget = MemoryBudget::tracked();
    let base = walk(40, 10);
    let other = walk(40, 11);
    for e in EXPONENTS {
        let data = scaled(&base, e);
        for (w, min) in [(P, P), (usize::MAX, 4)] {
            follows("var", window::var(&input(&data), w, min, 1, options, &mut budget).unwrap().as_f64().unwrap(), window::var(&input(&base), w, min, 1, options, &mut budget).unwrap().as_f64().unwrap(), e, 2);
            follows("std", window::std(&input(&data), w, min, 1, options, &mut budget).unwrap().as_f64().unwrap(), window::std(&input(&base), w, min, 1, options, &mut budget).unwrap().as_f64().unwrap(), e, 1);
            follows("sem", window::sem(&input(&data), w, min, 1, options, &mut budget).unwrap().as_f64().unwrap(), window::sem(&input(&base), w, min, 1, options, &mut budget).unwrap().as_f64().unwrap(), e, 1);
            follows("skew", window::skew(&input(&data), w, min, options, &mut budget).unwrap().as_f64().unwrap(), window::skew(&input(&base), w, min, options, &mut budget).unwrap().as_f64().unwrap(), e, 0);
            follows("kurt", window::kurt(&input(&data), w, min, options, &mut budget).unwrap().as_f64().unwrap(), window::kurt(&input(&base), w, min, options, &mut budget).unwrap().as_f64().unwrap(), e, 0);
        }
        let want = window::ewm_corr(&input(&base), &input(&other), 0.4, true, Clock::Positions, 2, NanPolicy::Propagate, &mut budget).unwrap();
        follows("ewm_corr", window::ewm_corr(&input(&data), &input(&scaled(&other, -e)), 0.4, true, Clock::Positions, 2, NanPolicy::Propagate, &mut budget).unwrap().as_f64().unwrap(), want.as_f64().unwrap(), e, 0);
    }
    let flat = [0.0, 0.0, f64::NAN, 0.0, 0.0, 3e-200, 3e-200, 3e-200, f64::INFINITY, 3e-200, 2.5, 2.5, 2.5, 2.5];
    let std = window::std(&input(&flat), 3, 2, 1, options, &mut budget).unwrap();
    for i in [1, 3, 4, 7, 12, 13] {
        assert_eq!(std.get_f64(i), 0.0, "row {i}: {std:?}");
    }
    assert!((8..=10).all(|i| std.is_valid(i) && std.get_f64(i).is_nan()));
    let d = (3e-200f64 / 3.0).sqrt() * 1e-100;
    assert!(((std.get_f64(5) - 3e-200 / 3f64.sqrt()) / std.get_f64(5)).abs() < 1e-12 && d > 0.0, "{std:?}");
    assert_eq!(window::std(&input(&[0.0; 6]), usize::MAX, 2, 1, options, &mut budget).unwrap().as_f64().unwrap()[1..], [0.0; 5]);
    let tiny = [1e-200, 2e-200, 1.5e-200, 3e-200];
    let r = window::ewm_corr(&input(&tiny), &input(&tiny), 0.5, true, Clock::Positions, 2, NanPolicy::Propagate, &mut budget).unwrap();
    assert!((1..r.len()).all(|i| r.is_valid(i) && r.get_f64(i) == 1.0), "{r:?}");
    let constant = window::ewm_corr(&input(&[2e-200; 4]), &input(&tiny), 0.5, true, Clock::Positions, 2, NanPolicy::Propagate, &mut budget).unwrap();
    assert!((0..constant.len()).all(|i| !constant.is_valid(i) || constant.get_f64(i).is_nan()), "{constant:?}");
}
