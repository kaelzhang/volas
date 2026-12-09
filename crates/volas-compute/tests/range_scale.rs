//! A window statistic is a function of its window's values, not of where their
//! magnitude puts the running sums: prices near `1e±300` have squares, products and
//! sums outside the `f64` range, and the mean, deviation, correlation, slope or fit of
//! their windows is still the ordinary number exact arithmetic gives — the unscaled
//! result scaled by the statistic's degree — on the batch pass and on every resumed row.

use volas_compute::raw::indicators as ind;
use volas_compute::window;
use volas_core::{Clock, Column, MemoryBudget, NanPolicy, ReductionOptions, Validity};

/// A deterministic random walk around 100.
fn walk(n: usize, mut seed: u64) -> Vec<f64> {
    let mut x = 100.0;
    (0..n).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        x += ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 3.0;
        x
    }).collect()
}

fn scaled(data: &[f64], e: i32) -> Vec<f64> {
    data.iter().map(|x| x * 2f64.powi(e)).collect()
}

/// `got` is `base` scaled `degree` times by `2^e`, on every row where that is a normal
/// number (a statistic that itself leaves the range is not asked for).
fn follows(what: &str, got: &[f64], base: &[f64], e: i32, degree: u32) {
    assert_eq!(got.len(), base.len(), "{what}");
    let mut asked = 0;
    for (i, (&g, &b)) in got.iter().zip(base).enumerate() {
        let want = (0..degree).fold(b, |v, _| v * 2f64.powi(e));
        if b.is_nan() {
            assert!(g.is_nan(), "{what} 2^{e} row {i}: {g}, unscaled NaN");
        } else if want.is_finite() && (b == 0.0 || want.abs() >= f64::MIN_POSITIVE) {
            asked += 1;
            assert!(g == want || ((g - want) / want).abs() <= 1e-12, "{what} 2^{e} row {i}: {g} != {want}");
        }
    }
    assert!(asked > 0 || degree == 2, "{what} 2^{e}: no row asked");
}

fn same(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{what} row {i}: {g} != {w}");
    }
}

/// The rows `cut..n` of a kernel resumed one row at a time from its state at `cut`.
fn resumed(n: usize, cut: usize, state: Option<Vec<f64>>, step: impl Fn(usize, &[f64], &mut [f64]) -> Option<f64>) -> Vec<f64> {
    let mut prev = state.expect("a state at the cut");
    let mut next = prev.clone();
    (cut..n).map(|row| {
        let v = step(row, &prev, &mut next).expect("a resumed row");
        std::mem::swap(&mut prev, &mut next);
        v
    }).collect()
}

const EXPONENTS: [i32; 6] = [1016, 600, 300, -300, -600, -960];
const P: usize = 5;

#[test]
fn a_moving_average_is_the_mean_of_rows_whose_sum_overflows() {
    same("ma", &ind::ma(&[1e308, 1e308, 1.5e308, -1e308], 2, 0), &[f64::NAN, 1e308, 1.25e308, 2.5e307]);
    let base = walk(60, 1);
    for e in EXPONENTS {
        let data = scaled(&base, e);
        follows("ma", &ind::ma(&data, P, 0), &ind::ma(&base, P, 0), e, 1);
        follows("wma", &ind::wma(&data, P, 0), &ind::wma(&base, P, 0), e, 1);
        follows("trima", &ind::trima(&data, P, 0), &ind::trima(&base, P, 0), e, 1);
        for matype in [0, 2, 5] {
            let got = resumed(60, 20, ind::ma_state(&data[..20], P, matype, 0), |r, s, n| ind::ma_step(&data, P, matype, r, s, n));
            let full = resumed(60, 20, ind::ma_state(&base[..20], P, matype, 0), |r, s, n| ind::ma_step(&base, P, matype, r, s, n));
            follows(&format!("ma_step {matype}"), &got, &full, e, 1);
        }
    }
    // typical prices that are numbers, and whose window sum is not
    let (h, l, c) = (scaled(&walk(40, 2), 1015), scaled(&walk(40, 3), 1015), scaled(&walk(40, 4), 1015));
    assert!(c[..7].iter().sum::<f64>().is_infinite() && (h[0] + l[0] + c[0]).is_finite());
    let small = |v: &[f64]| scaled(v, -1015);
    let want = ind::cci(&small(&h), &small(&l), &small(&c), 7, 0);
    follows("cci", &ind::cci(&h, &l, &c, 7, 0), &want, 0, 0);
    let got = resumed(40, 15, ind::cci_state(&h[..15], &l[..15], &c[..15], 7, 0).unwrap(), |r, s, n| ind::cci_step_in(&h, &l, &c, 7, r, s, n, None, 0).unwrap());
    follows("cci_step", &got, &want[15..], 0, 0);
}

#[test]
fn a_fit_follows_its_inputs_scale() {
    let base = walk(60, 5);
    for e in EXPONENTS {
        let data = scaled(&base, e);
        for (name, line) in [("value", ind::LinregLine::Value), ("slope", ind::LinregLine::Slope), ("intercept", ind::LinregLine::Intercept), ("forecast", ind::LinregLine::Forecast)] {
            let full = ind::linreg_pass(&base, P, line, 0, &mut ());
            let got = ind::linreg_pass(&data, P, line, 0, &mut ());
            follows(name, &got, &full, e, 1);
            let step = resumed(60, 20, ind::linreg_state(&data[..20], P, 0), |r, s, n| ind::linreg_step(&data, P, line, r, s, n));
            same(name, &step, &got[20..]);
        }
    }
}

#[test]
fn a_deviation_follows_its_inputs_scale() {
    let base = walk(60, 6);
    for e in EXPONENTS {
        let data = scaled(&base, e);
        follows("stddev", &ind::stddev(&data, P, 2.0, 0), &ind::stddev(&base, P, 2.0, 0), e, 1);
        follows("var", &ind::var(&data, P, 0), &ind::var(&base, P, 0), e, 2);
        follows("boll", &ind::boll(&data, 20, 0), &ind::boll(&base, 20, 0), e, 1);
        follows("boll_upper", &ind::boll_upper(&data, 20, 2.0, 0), &ind::boll_upper(&base, 20, 2.0, 0), e, 1);
        follows("boll_lower", &ind::boll_lower(&data, 20, 2.0, 0), &ind::boll_lower(&base, 20, 2.0, 0), e, 1);
        follows("bbw", &ind::bbw(&data, 20, 0), &ind::bbw(&base, 20, 0), e, 0);
        for nbdev in [None, Some(2.0)] {
            let full = if nbdev.is_some() { ind::stddev(&data, P, 2.0, 0) } else { ind::var(&data, P, 0) };
            let step = resumed(60, 20, ind::var_state(&data[..20], P, 0), |r, s, n| ind::var_step(&data, P, nbdev, r, s, n));
            same("var_step", &step, &full[20..]);
        }
        let full = ind::boll_upper(&data, 20, 2.0, 0);
        let step = resumed(60, 30, ind::boll_band_state(&data[..30], 20, 0), |r, s, n| ind::boll_band_step(&data, 20, 2.0, ind::BollLine::Upper, r, s, n));
        same("boll_band_step", &step, &full[30..]);
    }
}

#[test]
fn a_correlation_does_not_depend_on_either_scale() {
    let (bx, by) = (walk(60, 7), walk(60, 8));
    let base = ind::correl(&bx, &by, P, 0);
    for ex in EXPONENTS {
        for ey in [ex, -ex, 0] {
            let (x, y) = (scaled(&bx, ex), scaled(&by, ey));
            let got = ind::correl(&x, &y, P, 0);
            follows("correl", &got, &base, 0, 0);
            let step = resumed(60, 20, ind::correl_state(&x[..20], &y[..20], P, 0), |r, s, n| ind::correl_step(&x, &y, P, r, s, n));
            same("correl_step", &step, &got[20..]);
        }
    }
}

/// The population mean and deviation of `rows`, formed on the rows scaled into range.
fn spread_of(rows: &[f64]) -> (f64, f64) {
    let s = rows.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if s == 0.0 {
        return (0.0, 0.0);
    }
    let n = rows.len() as f64;
    let mean = rows.iter().map(|x| x / s).sum::<f64>() / n;
    let var = rows.iter().map(|x| (x / s - mean).powi(2)).sum::<f64>() / n;
    (mean * s, var.sqrt() * s)
}

fn near(what: &str, i: usize, got: f64, want: f64) {
    assert!(got == want || ((got - want) / want).abs() <= 1e-9, "{what} row {i}: {got} != {want}");
}

/// Stretches of zeros, of values near `1e-200`, of ordinary prices and of values near
/// `1e200`, one after another: windows that are constant at zero, constant at a level,
/// too small to square, too large to square, and mixed.
fn stretches() -> Vec<f64> {
    let w = walk(12, 9);
    let mut data = vec![0.0; 9];
    data.extend(w.iter().map(|x| x * 1e-200));
    data.extend([0.0; 7]);
    data.extend([3e-190; 6]);
    data.extend(&w);
    data.extend([101.5; 6]);
    data.extend(w.iter().map(|x| x * 1e200));
    data.extend([7e199; 6]);
    data.extend(&w);
    data
}

#[test]
fn every_window_of_mixed_magnitudes_reads_its_own_rows() {
    let data = stretches();
    let n = data.len();
    let p = 4;
    let std = ind::stddev(&data, p, 1.0, 0);
    let var = ind::var(&data, p, 0);
    let (mean, upper) = (ind::boll(&data, p, 0), ind::boll_upper(&data, p, 1.0, 0));
    for i in p - 1..n {
        let (m, d) = spread_of(&data[i + 1 - p..=i]);
        near("stddev", i, std[i], d);
        near("boll", i, mean[i], m);
        near("boll_upper", i, upper[i], m + d);
        if d * d >= f64::MIN_POSITIVE && (d * d).is_finite() {
            near("var", i, var[i], d * d);
        }
    }
    assert!(std[..p - 1].iter().all(|v| v.is_nan()));
    // a constant window has no deviation at any magnitude, exactly
    for i in [8, 26, 32, 50, 68] {
        assert_eq!((std[i], var[i]), (0.0, 0.0), "row {i}");
    }
    // every row resumes to the same bits
    for cut in [5, 14, 30, 40, 60] {
        let step = resumed(n, cut, ind::var_state(&data[..cut], p, 0), |r, s, nx| ind::var_step(&data, p, Some(1.0), r, s, nx));
        same("var_step", &step, &std[cut..]);
        let step = resumed(n, cut, ind::boll_band_state(&data[..cut], p, 0), |r, s, nx| ind::boll_band_step(&data, p, 1.0, ind::BollLine::Upper, r, s, nx));
        same("boll_band_step", &step, &upper[cut..]);
    }
}

/// Pearson's r of two windows, formed on deviations scaled into range; `None` when
/// either side is constant.
fn r_of(x: &[f64], y: &[f64]) -> Option<f64> {
    let side = |v: &[f64]| {
        let s = v.iter().fold(0.0f64, |m, a| m.max(a.abs())).max(f64::MIN_POSITIVE);
        let mean = v.iter().map(|a| a / s).sum::<f64>() / v.len() as f64;
        let d: Vec<f64> = v.iter().map(|a| a / s - mean).collect();
        let u = d.iter().fold(0.0f64, |m, a| m.max(a.abs()));
        (v.iter().any(|a| *a != v[0])).then(|| d.iter().map(|a| a / u).collect::<Vec<f64>>())
    };
    let (dx, dy) = (side(x)?, side(y)?);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    Some(dot(&dx, &dy) / (dot(&dx, &dx) * dot(&dy, &dy)).sqrt())
}

#[test]
fn a_correlation_of_mixed_magnitudes_reads_its_own_rows() {
    let x = stretches();
    let n = x.len();
    let mut y: Vec<f64> = x.iter().rev().copied().collect();
    y.rotate_left(5);
    let p = 4;
    let got = ind::correl(&x, &y, p, 0);
    for i in p - 1..n {
        match r_of(&x[i + 1 - p..=i], &y[i + 1 - p..=i]) {
            // TA-Lib CORREL: a window constant on either side has no correlation, 0
            None => assert_eq!(got[i], 0.0, "row {i}"),
            Some(r) => assert!((got[i] - r).abs() <= 1e-9, "row {i}: {} != {r}", got[i]),
        }
    }
    for cut in [5, 14, 30, 40, 60] {
        let step = resumed(n, cut, ind::correl_state(&x[..cut], &y[..cut], p, 0), |r, s, nx| ind::correl_step(&x, &y, p, r, s, nx));
        same("correl_step", &step, &got[cut..]);
    }
}

#[test]
fn a_beta_of_returns_past_the_range_reads_its_own_rows() {
    // returns near 1e160 (x) beside ordinary ones (y), then flat prices on each side
    let mut x = vec![1e-10, 3e150, 2e-10, 5e150, 1e-10, 4e150, 3e-10, 2e150, 1e-10];
    let mut y = vec![10.0, 11.0, 10.5, 12.0, 11.0, 13.0, 12.5, 14.0, 13.0];
    x.extend([5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 7.0, 6.5, 8.0, 7.0, 9.0, 8.0]);
    y.extend([13.5, 14.5, 14.0, 15.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 17.0, 16.5]);
    let (n, p) = (x.len(), 4);
    let ret = |v: &[f64], i: usize| (v[i] - v[i - 1]) / v[i - 1];
    let got = ind::beta(&x, &y, p, 0);
    for (i, &value) in got.iter().enumerate().skip(p) {
        let (rx, ry): (Vec<f64>, Vec<f64>) = (i + 1 - p..=i).map(|t| (ret(&x, t), ret(&y, t))).unzip();
        let (sx, sy) = (rx.iter().fold(0.0f64, |m, a| m.max(a.abs())).max(1e-300), ry.iter().fold(0.0f64, |m, a| m.max(a.abs())).max(1e-300));
        let (mx, my) = (rx.iter().map(|a| a / sx).sum::<f64>() / p as f64, ry.iter().map(|a| a / sy).sum::<f64>() / p as f64);
        let cxx: f64 = rx.iter().map(|a| (a / sx - mx).powi(2)).sum();
        let cxy: f64 = rx.iter().zip(&ry).map(|(a, b)| (a / sx - mx) * (b / sy - my)).sum();
        let want = if rx.iter().all(|a| *a == rx[0]) { 0.0 } else { cxy / cxx * (sy / sx) };
        assert!(value == want || ((value - want) / want).abs() <= 1e-9, "row {i}: {value} != {want}");
    }
    assert!(got[..p].iter().all(|v| v.is_nan()));
    assert!(got[p..].iter().all(|v| v.is_finite()), "{got:?}");
    for cut in [6, 11, 16] {
        let step = resumed(n, cut, ind::beta_state(&x[..cut], &y[..cut], p, 0), |r, s, nx| ind::beta_step(&x, &y, p, r, s, nx));
        same("beta_step", &step, &got[cut..]);
    }
}

#[test]
fn beta_publishes_zero_when_retiring_a_return_overflows_the_carried_sum() {
    let small = f64::from_bits(1 << 51); // 2^-1023: the large return is finite, its double is not.
    let x = [1.0; 7];
    let y = [small, -1.0, small, 1.0, small, 1.0, small];
    assert!(ind::beta(&x[..5], &y[..5], 5, 4).iter().all(|v| v.is_nan()));
    let prefix = ind::beta(&x[..6], &y[..6], 5, 4);
    assert_eq!(prefix[5], 0.0);
    let mut kernel = ind::beta_state(&x[..6], &y[..6], 5, 4).unwrap();
    let previous = kernel.clone();
    assert_eq!(ind::beta_step(&x, &y, 5, 6, &previous, &mut kernel), Some(0.0));
}

/// Returns whose cross moment cancels to zero although neither side is constant: the
/// window is read from its own returns, a beta of zero (not a reading of rounding).
#[test]
fn a_beta_whose_cross_moment_cancels_is_zero() {
    // x returns 1, -0.5, 1, -0.5 (centred: a, -a, a, -a); y returns 1, 1, 0.5, 0.5
    let x = [1.0, 2.0, 1.0, 2.0, 1.0];
    let y = [1.0, 2.0, 4.0, 6.0, 9.0];
    let got = ind::beta(&x, &y, 4, 0);
    assert!(got[..4].iter().all(|v| v.is_nan()));
    assert!(got[4].abs() < 1e-15, "{got:?}");
    let step = resumed(5, 2, ind::beta_state(&x[..2], &y[..2], 4, 0), |r, s, nx| ind::beta_step(&x, &y, 4, r, s, nx));
    same("beta_step", &step, &got[2..]);
}

#[test]
fn kst_cancels_opposite_weighted_overflows_from_finite_legs() {
    let small = f64::from_bits(6 << 52); // 2^-1017
    let mut close = [1.0; 45];
    close[..15].fill(small);
    close[15..25].fill(-small);
    // The four means are [0, -r/2, -r, r] for a finite r greater than MAX/3.
    assert_eq!(ind::kst(&close, 0)[44], 0.0);
}

#[test]
fn the_window_statistics_follow_their_inputs_scale() {
    let input = |v: &[f64]| Column::f64_with(v.to_vec(),
        Validity::from_valid_iter(v.len(), v.iter().map(|x| !x.is_nan())).unwrap()).unwrap();
    let options = ReductionOptions::default();
    let mut budget = MemoryBudget::host_default();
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
    // constant windows stay exactly flat whatever their level, missing rows skipped
    let flat = [0.0, 0.0, f64::NAN, 0.0, 0.0, 3e-200, 3e-200, 3e-200, f64::INFINITY, 3e-200, 2.5, 2.5, 2.5, 2.5];
    let std = window::std(&input(&flat), 3, 2, 1, options, &mut budget).unwrap();
    for i in [1, 3, 4, 7, 12, 13] {
        assert_eq!(std.get_f64(i), 0.0, "row {i}: {std:?}");
    }
    assert!((8..=10).all(|i| std.is_valid(i) && std.get_f64(i).is_nan()));
    let d = (3e-200f64 / 3.0).sqrt() * 1e-100; // rows [0, 0, 3e-200]: sqrt(3e-400)
    assert!(((std.get_f64(5) - 3e-200 / 3f64.sqrt()) / std.get_f64(5)).abs() < 1e-12 && d > 0.0, "{std:?}");
    assert_eq!(window::std(&input(&[0.0; 6]), usize::MAX, 2, 1, options, &mut budget).unwrap().as_f64().unwrap()[1..], [0.0; 5]);
    // a spread that leaves two series' ewm variances at exactly zero is not a constant series
    let tiny = [1e-200, 2e-200, 1.5e-200, 3e-200];
    let r = window::ewm_corr(&input(&tiny), &input(&tiny), 0.5, true, Clock::Positions, 2, NanPolicy::Propagate, &mut budget).unwrap();
    assert!((1..r.len()).all(|i| r.is_valid(i) && r.get_f64(i) == 1.0), "{r:?}");
    let constant = window::ewm_corr(&input(&[2e-200; 4]), &input(&tiny), 0.5, true, Clock::Positions, 2, NanPolicy::Propagate, &mut budget).unwrap();
    assert!((0..constant.len()).all(|i| !constant.is_valid(i) || constant.get_f64(i).is_nan()), "{constant:?}");
}

#[test]
fn out_of_range_quotient_sums_cancel_exactly_across_all_indicator_families() {
    let big = 2.0_f64.powi(600);
    let tiny = 2.0_f64.powi(-600);

    // BETA:6
    let bx = [1., 2., 2., 4., 4., 8., 8.];
    let by = [3. * tiny, big, 6. * tiny, big, -2. * tiny, big, 3. * tiny];
    assert_eq!(ind::beta(&bx, &by, 6, 0)[6].to_bits(), 0.0_f64.to_bits());

    // KST
    let mut kst_close = [1.0; 45];
    kst_close[25..28].copy_from_slice(&[3. * tiny, 6. * tiny, -2. * tiny]);
    kst_close[35..38].copy_from_slice(&[big, big, big]);
    assert_eq!(ind::kst(&kst_close, 0)[44], 9.543885808426284e182);

    // Coppock:4,4,4
    let cop = [3. * tiny, 12. * tiny, tiny, 8. * tiny, big, big, 0., -big];
    assert_eq!(ind::coppock(&cop, 4, 4, 4, 0)[7], -200.0);

    // RVI signal:1
    let z7 = [0.0; 7];
    let rh = [0., 0., 0., 3. * tiny, 6. * tiny, -14. * tiny, 16. * tiny];
    let rc = [0., 0., 0., big, -big, -big, 3. * big];
    assert_eq!(ind::relative_vigor_signal(&z7, &rh, &z7, &rc, 1, 0)[6].to_bits(), 0.0_f64.to_bits());

    // CMF:3
    let ch = [3. * tiny, 6. * tiny, 2. * tiny];
    let cl = [0., 0., 0.];
    let cc = [big, big, -big];
    let cv = [1., 1., 1.];
    assert_eq!(ind::cmf(&ch, &cl, &cc, &cv, 3, 0)[2], -1.0);

    // EMV:3 exact cancellation + overflowing midpoint distance + zero volume + subnormal scaled volume
    let r = 2.0_f64.powi(550);
    let eh = [r, big + r, 2. * big + r, r];
    let el = [0., big, 2. * big, 0.];
    let ev = [0., 1e8 * 3. * tiny * r, 1e8 * 6. * tiny * r, 1e8 * 4. * tiny * r];
    assert_eq!(ind::emv(&eh, &el, &ev, 3, 0)[3].to_bits(), 0.0_f64.to_bits());

    // EMV window wide: overflowing midpoint distance, zero volume, and subnormal scaled volume
    let emv_dist = ind::emv(&[f64::MAX, -0.5 * f64::MAX, 2.0], &[f64::MAX, -f64::MAX, 0.0], &[1.0, 0.0, 1e8], 2, 0);
    assert_eq!(emv_dist[2], f64::NEG_INFINITY);
    let tiny_vol = 2.0_f64.powi(-1000); // tiny_vol / 1e8 is subnormal
    let emv_sub = ind::emv(&[0.0, 1.0, 2.0], &[0.0, 0.0, 1.0], &[1.0, tiny_vol, tiny_vol], 2, 0);
    assert_eq!(emv_sub[2], f64::INFINITY);
}
