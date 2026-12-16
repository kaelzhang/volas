//! A window statistic is a function of its window's values, not of where their
//! magnitude puts the running sums: prices near `1e±300` have squares, products and
//! sums outside the `f64` range, and the mean, deviation, correlation, slope or fit of
//! their windows is still the ordinary number exact arithmetic gives — the unscaled
//! result scaled by the statistic's degree — on the batch pass and on every resumed row.

use crate::indicators as prod;
use crate::raw::codec_test_support::{capture_words, column_values, resume_one};
use crate::raw::indicators as ind;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::IndicatorKernel;
use volas_core::Reduction;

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

fn resumed_boll_upper(data: &[f64], period: usize, times: f64, cut: usize) -> Vec<f64> {
    let codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::Bollinger { period, times, line: ind::BollLine::Upper },
        crate::IndicatorOptions::default(),
    )
    .unwrap();
    let mut plan = volas_core::MaterializationPlan::new("range_scale boll", data.len());
    let slot = plan.push_workspace(0, 1 << 20);
    let mut _b = volas_core::MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    let col = volas_core::Column::f64(data.to_vec());
    let mut state = codec.capture(&[&col], 0, 0..cut, &ws).unwrap();
    (cut..data.len())
        .map(|row| match codec.advance_row(&mut state, row, &[Some(data[row])], crate::Clock::Observations, &ws).unwrap() {
            crate::resume::StepOutcome::Value(Some(v)) => v,
            crate::resume::StepOutcome::Value(None) => f64::NAN,
            crate::resume::StepOutcome::RescaleDeclined => panic!("unexpected rescale decline"),
        })
        .collect()
}

/// The rows `cut..n` of a kernel resumed one row at a time from its production codec state at `cut`.
fn resumed_codec(kernel: IndicatorKernel, inputs: &[&[f64]], origin: usize, cut: usize) -> Vec<f64> {
    let prefix: Vec<&[f64]> = inputs.iter().map(|s| &s[..cut]).collect();
    let mut prev = capture_words(kernel.clone(), &prefix, origin).expect("a state at the cut");
    (cut..inputs[0].len()).map(|row| {
        let (v, next) = resume_one(kernel.clone(), inputs, origin, row, &prev).expect("a resumed row");
        prev = next;
        v
    }).collect()
}

const EXPONENTS: [i32; 6] = [1016, 600, 300, -300, -600, -960];
const P: usize = 5;

#[test]
fn a_moving_average_is_the_mean_of_rows_whose_sum_overflows() {
    let opt = prop_options();
    same("ma", &values(crate::kernels::sma(&col(&[1e308, 1e308, 1.5e308, -1e308]), 2, 0, opt, &mut budget()).unwrap()), &[f64::NAN, 1e308, 1.25e308, 2.5e307]);
    let base = walk(60, 1);
    let base_c = col(&base);
    let base_ma = values(crate::kernels::sma(&base_c, P, 0, opt, &mut budget()).unwrap());
    let base_wma = values(prod::wma(&base_c, P, 0, opt, &mut budget()).unwrap());
    let base_trima = values(prod::trima(&base_c, P, 0, opt, &mut budget()).unwrap());
    for e in EXPONENTS {
        let data = scaled(&base, e);
        let data_c = col(&data);
        follows("ma", &values(crate::kernels::sma(&data_c, P, 0, opt, &mut budget()).unwrap()), &base_ma, e, 1);
        follows("wma", &values(prod::wma(&data_c, P, 0, opt, &mut budget()).unwrap()), &base_wma, e, 1);
        follows("trima", &values(prod::trima(&data_c, P, 0, opt, &mut budget()).unwrap()), &base_trima, e, 1);
        for matype in [0, 2, 5] {
            let k = IndicatorKernel::MovingAverage(ind::MaStage::new(P, matype).unwrap());
            let got = resumed_codec(k.clone(), &[&data], 0, 20);
            let full = resumed_codec(k, &[&base], 0, 20);
            follows(&format!("ma_step {matype}"), &got, &full, e, 1);
        }
    }
    // typical prices that are numbers, and whose window sum is not
    let (h, l, c) = (scaled(&walk(40, 2), 1015), scaled(&walk(40, 3), 1015), scaled(&walk(40, 4), 1015));
    assert!(c[..7].iter().sum::<f64>().is_infinite() && (h[0] + l[0] + c[0]).is_finite());
    let small = |v: &[f64]| scaled(v, -1015);
    let want = values(prod::cci(&col(&small(&h)), &col(&small(&l)), &col(&small(&c)), 7, 0, opt, &mut budget()).unwrap());
    follows("cci", &values(prod::cci(&col(&h), &col(&l), &col(&c), 7, 0, opt, &mut budget()).unwrap()), &want, 0, 0);
    let got = resumed_codec(IndicatorKernel::CommodityChannel { period: 7 }, &[&h, &l, &c], 0, 15);
    follows("cci_step", &got, &want[15..], 0, 0);
}

#[test]
fn a_fit_follows_its_inputs_scale() {
    let base = walk(60, 5);
    for e in EXPONENTS {
        let data = scaled(&base, e);
        for (name, line) in [("value", ind::LinregLine::Value), ("slope", ind::LinregLine::Slope), ("intercept", ind::LinregLine::Intercept), ("forecast", ind::LinregLine::Forecast)] {
            let k = IndicatorKernel::LinearRegression { period: P, line };
            let full = column_values(k.clone(), &[&base], 0).unwrap();
            let got = column_values(k.clone(), &[&data], 0).unwrap();
            follows(name, &got, &full, e, 1);
            let step = resumed_codec(k, &[&data], 0, 20);
            same(name, &step, &got[20..]);
        }
    }
}

#[test]
fn a_deviation_follows_its_inputs_scale() {
    let opt = prop_options();
    let base = walk(60, 6);
    let base_c = col(&base);
    let base_std = values(prod::stddev(&base_c, P, 2.0, 0, opt, &mut budget()).unwrap());
    let base_var = values(prod::var(&base_c, P, 0, opt, &mut budget()).unwrap());
    let base_boll = values(crate::kernels::sma(&base_c, 20, 0, opt, &mut budget()).unwrap());
    let base_bu = values(prod::boll_upper(&base_c, 20, 2.0, 0, opt, &mut budget()).unwrap());
    let base_bl = values(prod::boll_lower(&base_c, 20, 2.0, 0, opt, &mut budget()).unwrap());
    let base_bbw = values(prod::bbw(&base_c, 20, 0, opt, &mut budget()).unwrap());
    for e in EXPONENTS {
        let data = scaled(&base, e);
        let data_c = col(&data);
        let std_d = values(prod::stddev(&data_c, P, 2.0, 0, opt, &mut budget()).unwrap());
        let var_d = values(prod::var(&data_c, P, 0, opt, &mut budget()).unwrap());
        let bu_d = values(prod::boll_upper(&data_c, 20, 2.0, 0, opt, &mut budget()).unwrap());
        follows("stddev", &std_d, &base_std, e, 1);
        follows("var", &var_d, &base_var, e, 2);
        follows("boll", &values(crate::kernels::sma(&data_c, 20, 0, opt, &mut budget()).unwrap()), &base_boll, e, 1);
        follows("boll_upper", &bu_d, &base_bu, e, 1);
        follows("boll_lower", &values(prod::boll_lower(&data_c, 20, 2.0, 0, opt, &mut budget()).unwrap()), &base_bl, e, 1);
        follows("bbw", &values(prod::bbw(&data_c, 20, 0, opt, &mut budget()).unwrap()), &base_bbw, e, 0);
        for (full, k) in [
            (&var_d, IndicatorKernel::WindowReduction { period: P, reduction: Reduction::Var { ddof: 0 } }),
            (&std_d, IndicatorKernel::StandardDeviation { period: P, multiplier: 2.0 }),
        ] {
            let step = resumed_codec(k, &[&data], 0, 20);
            same("var_step", &step, &full[20..]);
        }
        let step = resumed_boll_upper(&data, 20, 2.0, 30);
        same("boll_band_step", &step, &bu_d[30..]);
    }
}

#[test]
fn a_correlation_does_not_depend_on_either_scale() {
    let opt = prop_options();
    let (bx, by) = (walk(60, 7), walk(60, 8));
    let base = values(prod::correl(&col(&bx), &col(&by), P, 0, opt, &mut budget()).unwrap());
    for ex in EXPONENTS {
        for ey in [ex, -ex, 0] {
            let (x, y) = (scaled(&bx, ex), scaled(&by, ey));
            let got = values(prod::correl(&col(&x), &col(&y), P, 0, opt, &mut budget()).unwrap());
            follows("correl", &got, &base, 0, 0);
            let step = resumed_codec(IndicatorKernel::Correlation { period: P }, &[&x, &y], 0, 20);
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
    let opt = prop_options();
    let data = stretches();
    let data_c = col(&data);
    let n = data.len();
    let p = 4;
    let std = values(prod::stddev(&data_c, p, 1.0, 0, opt, &mut budget()).unwrap());
    let var = values(prod::var(&data_c, p, 0, opt, &mut budget()).unwrap());
    let mean = values(crate::kernels::sma(&data_c, p, 0, opt, &mut budget()).unwrap());
    let upper = values(prod::boll_upper(&data_c, p, 1.0, 0, opt, &mut budget()).unwrap());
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
        let step = resumed_codec(IndicatorKernel::StandardDeviation { period: p, multiplier: 1.0 }, &[&data], 0, cut);
        same("var_step", &step, &std[cut..]);
        let step = resumed_boll_upper(&data, p, 1.0, cut);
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
    let opt = prop_options();
    let x = stretches();
    let n = x.len();
    let mut y: Vec<f64> = x.iter().rev().copied().collect();
    y.rotate_left(5);
    let p = 4;
    let got = values(prod::correl(&col(&x), &col(&y), p, 0, opt, &mut budget()).unwrap());
    for i in p - 1..n {
        match r_of(&x[i + 1 - p..=i], &y[i + 1 - p..=i]) {
            // TA-Lib CORREL: a window constant on either side has no correlation, 0
            None => assert_eq!(got[i], 0.0, "row {i}"),
            Some(r) => assert!((got[i] - r).abs() <= 1e-9, "row {i}: {} != {r}", got[i]),
        }
    }
    for cut in [5, 14, 30, 40, 60] {
        let step = resumed_codec(IndicatorKernel::Correlation { period: p }, &[&x, &y], 0, cut);
        same("correl_step", &step, &got[cut..]);
    }
}

#[test]
fn a_beta_of_returns_past_the_range_reads_its_own_rows() {
    let opt = prop_options();
    // returns near 1e160 (x) beside ordinary ones (y), then flat prices on each side
    let mut x = vec![1e-10, 3e150, 2e-10, 5e150, 1e-10, 4e150, 3e-10, 2e150, 1e-10];
    let mut y = vec![10.0, 11.0, 10.5, 12.0, 11.0, 13.0, 12.5, 14.0, 13.0];
    x.extend([5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 7.0, 6.5, 8.0, 7.0, 9.0, 8.0]);
    y.extend([13.5, 14.5, 14.0, 15.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0, 17.0, 16.5]);
    let p = 4;
    let ret = |v: &[f64], i: usize| (v[i] - v[i - 1]) / v[i - 1];
    let got = values(prod::beta(&col(&x), &col(&y), p, 0, opt, &mut budget()).unwrap());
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
        let step = resumed_codec(IndicatorKernel::Beta { period: p }, &[&x, &y], 0, cut);
        same("beta_step", &step, &got[cut..]);
    }
}

#[test]
fn beta_publishes_zero_when_retiring_a_return_overflows_the_carried_sum() {
    let opt = prop_options();
    let small = f64::from_bits(1 << 51); // 2^-1023: the large return is finite, its double is not.
    let x = [1.0; 7];
    let y = [small, -1.0, small, 1.0, small, 1.0, small];
    assert!(values(prod::beta(&col(&x[..5]), &col(&y[..5]), 5, 4, opt, &mut budget()).unwrap()).iter().all(|v| v.is_nan()));
    let prefix = values(prod::beta(&col(&x[..6]), &col(&y[..6]), 5, 4, opt, &mut budget()).unwrap());
    assert_eq!(prefix[5], 0.0);
    let k = IndicatorKernel::Beta { period: 5 };
    let previous = capture_words(k.clone(), &[&x[..6], &y[..6]], 4).unwrap();
    assert_eq!(resume_one(k, &[&x, &y], 4, 6, &previous).unwrap().0, 0.0);
}

/// Returns whose cross moment cancels to zero although neither side is constant: the
/// window is read from its own returns, a beta of zero (not a reading of rounding).
#[test]
fn a_beta_whose_cross_moment_cancels_is_zero() {
    let opt = prop_options();
    // x returns 1, -0.5, 1, -0.5 (centred: a, -a, a, -a); y returns 1, 1, 0.5, 0.5
    let x = [1.0, 2.0, 1.0, 2.0, 1.0];
    let y = [1.0, 2.0, 4.0, 6.0, 9.0];
    let got = values(prod::beta(&col(&x), &col(&y), 4, 0, opt, &mut budget()).unwrap());
    assert!(got[..4].iter().all(|v| v.is_nan()));
    assert!(got[4].abs() < 1e-15, "{got:?}");
    let step = resumed_codec(IndicatorKernel::Beta { period: 4 }, &[&x, &y], 0, 2);
    same("beta_step", &step, &got[2..]);
}

#[test]
fn kst_cancels_opposite_weighted_overflows_from_finite_legs() {
    let small = f64::from_bits(6 << 52); // 2^-1017
    let mut close = [1.0; 45];
    close[..15].fill(small);
    close[15..25].fill(-small);
    // The four means are [0, -r/2, -r, r] for a finite r greater than MAX/3.
    assert_eq!(values(prod::kst(&col(&close), 0, prop_options(), &mut budget()).unwrap())[44], 0.0);
}

#[test]
fn out_of_range_quotient_sums_cancel_exactly_across_all_indicator_families() {
    let opt = prop_options();
    let big = 2.0_f64.powi(600);
    let tiny = 2.0_f64.powi(-600);

    // BETA:6
    let bx = [1., 2., 2., 4., 4., 8., 8.];
    let by = [3. * tiny, big, 6. * tiny, big, -2. * tiny, big, 3. * tiny];
    assert_eq!(values(prod::beta(&col(&bx), &col(&by), 6, 0, opt, &mut budget()).unwrap())[6].to_bits(), 0.0_f64.to_bits());

    // KST
    let mut kst_close = [1.0; 45];
    kst_close[25..28].copy_from_slice(&[3. * tiny, 6. * tiny, -2. * tiny]);
    kst_close[35..38].copy_from_slice(&[big, big, big]);
    assert_eq!(values(prod::kst(&col(&kst_close), 0, opt, &mut budget()).unwrap())[44], 9.543885808426284e182);

    // Coppock:4,4,4
    let cop = [3. * tiny, 12. * tiny, tiny, 8. * tiny, big, big, 0., -big];
    assert_eq!(values(prod::coppock(&col(&cop), 4, 4, 4, 0, opt, &mut budget()).unwrap())[7], -200.0);

    // RVI signal:1
    let z7 = col(&[0.0; 7]);
    let rh = col(&[0., 0., 0., 3. * tiny, 6. * tiny, -14. * tiny, 16. * tiny]);
    let rc = col(&[0., 0., 0., big, -big, -big, 3. * big]);
    assert_eq!(values(prod::relative_vigor_signal(&z7, &rh, &z7, &rc, 1, 0, opt, &mut budget()).unwrap())[6].to_bits(), 0.0_f64.to_bits());

    // CMF:3
    let ch = col(&[3. * tiny, 6. * tiny, 2. * tiny]);
    let cl = col(&[0., 0., 0.]);
    let cc = col(&[big, big, -big]);
    let cv = col(&[1., 1., 1.]);
    assert_eq!(values(prod::cmf(&ch, &cl, &cc, &cv, 3, 0, opt, &mut budget()).unwrap())[2], -1.0);

    // EMV:3 exact cancellation + overflowing midpoint distance + zero volume + subnormal scaled volume
    let r = 2.0_f64.powi(550);
    let eh = col(&[r, big + r, 2. * big + r, r]);
    let el = col(&[0., big, 2. * big, 0.]);
    let ev = col(&[0., 1e8 * 3. * tiny * r, 1e8 * 6. * tiny * r, 1e8 * 4. * tiny * r]);
    assert_eq!(values(prod::emv(&eh, &el, &ev, 3, 0, opt, &mut budget()).unwrap())[3].to_bits(), 0.0_f64.to_bits());

    // EMV window wide: overflowing midpoint distance, zero volume, and subnormal scaled volume
    let emv_dist = values(prod::emv(&col(&[f64::MAX, -0.5 * f64::MAX, 2.0]), &col(&[f64::MAX, -f64::MAX, 0.0]), &col(&[1.0, 0.0, 1e8]), 2, 0, opt, &mut budget()).unwrap());
    assert_eq!(emv_dist[2], f64::NEG_INFINITY);
    let tiny_vol = 2.0_f64.powi(-1000); // tiny_vol / 1e8 is subnormal
    let emv_sub = values(prod::emv(&col(&[0.0, 1.0, 2.0]), &col(&[0.0, 0.0, 1.0]), &col(&[1.0, tiny_vol, tiny_vol]), 2, 0, opt, &mut budget()).unwrap());
    assert_eq!(emv_sub[2], f64::INFINITY);
}
