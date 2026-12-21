use super::*;
use volas_core::budget::MemoryBudget;

type Values = volas_core::Result<Vec<f64>>;

fn unpack(output: Column) -> Vec<f64> {
    (0..output.len()).map(|row| if output.is_valid(row) { output.get_f64(row) } else { f64::NAN }).collect()
}

fn trailing(
    data: &[f64], other: Option<&[f64]>, window: usize, minimum: usize, metric: WindowMetric,
) -> Values {
    validate_window(window, minimum)?;
    if let Some(other) = other { validate_pair(data, other)?; }
    let data = Column::f64(data.to_vec());
    let other = other.map(|values| Column::f64(values.to_vec()));
    let request = WindowRequest::Trailing {
        span: if window == usize::MAX {
            crate::coords::WindowSpan::Expanding
        } else {
            crate::coords::WindowSpan::Fixed(crate::coords::RowSpan(window))
        },
        min_periods: crate::coords::ObsCount(minimum),
        center: false,
        metric,
        options: ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() },
    };
    Ok(unpack(request.run(&data, other.as_ref(), &mut MemoryBudget::tracked()).unwrap()))
}

macro_rules! trailing_fixture {
    ($name:ident, $metric:expr $(, $param:ident: $type:ty)*) => {
        fn $name(data: &[f64], window: usize, min: usize, $($param: $type),*) -> Values {
            trailing(data, None, window, min, $metric)
        }
    };
}

trailing_fixture!(skew, WindowMetric::Skew);
trailing_fixture!(kurt, WindowMetric::Kurt);
trailing_fixture!(mode, WindowMetric::Mode);
trailing_fixture!(dev, WindowMetric::Dev);
trailing_fixture!(var, WindowMetric::Var(ddof), ddof: usize);
trailing_fixture!(std, WindowMetric::Std(ddof), ddof: usize);
trailing_fixture!(rank, WindowMetric::Rank { method, ascending, pct }, method: RankMethod, ascending: bool, pct: bool);

fn cov(data: &[f64], other: &[f64], window: usize, min: usize, ddof: usize) -> Values {
    trailing(data, Some(other), window, min, WindowMetric::Cov(ddof))
}

fn corr(data: &[f64], other: &[f64], window: usize, min: usize) -> Values {
    trailing(data, Some(other), window, min, WindowMetric::Corr)
}

fn weighted(
    x: &[f64], y: Option<&[f64]>, alpha: f64, adjust: bool, ignore_gaps: bool,
    minimum: usize, metric: EwmMetric,
) -> Values {
    validate_alpha(alpha)?;
    if let Some(y) = y { validate_pair(x, y)?; }
    let x = Column::f64(x.to_vec());
    let y = y.map(|values| Column::f64(values.to_vec()));
    let clock = if ignore_gaps { Clock::Observations } else { Clock::Positions };
    let request = WindowRequest::Ewm {
        alpha,
        adjust,
        clock,
        min_periods: crate::coords::ObsCount(minimum),
        metric,
        nan_policy: NanPolicy::Omit,
    };
    Ok(unpack(request.run(&x, y.as_ref(), &mut MemoryBudget::tracked()).unwrap()))
}

fn ewm_mean(data: &[f64], alpha: f64, adjust: bool, ignore: bool, min: usize) -> Values {
    weighted(data, None, alpha, adjust, ignore, min, EwmMetric::Mean)
}

fn ewm_var(data: &[f64], alpha: f64, adjust: bool, ignore: bool, bias: bool, min: usize) -> Values {
    weighted(data, None, alpha, adjust, ignore, min, EwmMetric::Var { bias })
}

fn ewm_std(data: &[f64], alpha: f64, adjust: bool, ignore: bool, bias: bool, min: usize) -> Values {
    weighted(data, None, alpha, adjust, ignore, min, EwmMetric::Std { bias })
}

fn ewm_cov(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore: bool, bias: bool, min: usize) -> Values {
    weighted(x, Some(y), alpha, adjust, ignore, min, EwmMetric::Cov { bias })
}

fn ewm_corr(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore: bool, min: usize) -> Values {
    weighted(x, Some(y), alpha, adjust, ignore, min, EwmMetric::Corr)
}

/// Independent direct-window oracle used by the higher-moment tests.
fn per_window(
    data: &[f64],
    window: usize,
    min_periods: usize,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    let mut buf: Vec<f64> = Vec::with_capacity(window.min(n));
    for i in 0..n {
        buf.clear();
        for &x in &data[win_start(i, window)..=i] {
            if !x.is_nan() {
                buf.push(x);
            }
        }
        if buf.len() >= min_periods.max(1) {
            out[i] = f(&buf);
        }
    }
    out
}

/// The window mean including its quotient residual, in the rows' binary units.
fn window_center(rows: &[f64]) -> Center {
    try_window_center(rows, &volas_numeric::SpillBudget::new(1 << 20)).expect("ordinary window expansion can grow")
}

/// The pre-slide evaluation: gather the present rows and compute their mean
/// directly before reducing central powers in source row order. A window whose mean
/// square deviation is outside `[2⁻²⁴⁰, 2²⁴⁰]` — its higher powers may have left the
/// `f64` range — is evaluated the same way on its rows divided by the binade of the
/// largest (these statistics do not depend on their window's scale).
fn direct_moment(data: &[f64], p: usize, min: usize, kurtosis: bool) -> Vec<f64> {
    let moment = |b: &[f64]| {
        let n = b.len() as f64;
        let center = window_center(b);
        let m2 = b.iter().map(|&x| center.deviation(x).powi(2)).sum::<f64>() / n;
        let higher = b
            .iter()
            .map(|&x| center.deviation(x).powi(if kurtosis { 4 } else { 3 }))
            .sum::<f64>()
            / n;
        let trusted = kurtosis || {
            let mag = b.iter().map(|&x| center.deviation(x).powi(3).abs()).sum::<f64>() / n;
            higher.abs() >= mag * (1.0 / (1 << 16) as f64)
        };
        let value = if m2 <= 0.0 {
            f64::NAN
        } else if kurtosis {
            ((n + 1.0) * higher / (m2 * m2) - 3.0 * (n - 1.0)) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
        } else {
            (n * (n - 1.0)).sqrt() / (n - 2.0) * higher / m2.powf(1.5)
        };
        (value, m2, trusted)
    };
    per_window(data, p, min, |b| {
        if b.len() < if kurtosis { 4 } else { 3 } {
            return f64::NAN;
        }
        if is_constant(b) {
            return if kurtosis { -3.0 } else { 0.0 };
        }
        let (value, m2, trusted) = moment(b);
        if (2f64.powi(-240)..=2f64.powi(240)).contains(&m2) {
            if trusted {
                return value;
            }
            return volas_numeric::moments::try_skew(b, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
        }
        let scale = b.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let scale = if scale > 0.0 && scale.is_finite() {
            let exp = ((scale.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            2.0_f64.powi(exp)
        } else {
            1.0
        };
        let (value, _, trusted) = moment(&b.iter().map(|x| x / scale).collect::<Vec<_>>());
        if trusted {
            value
        } else {
            volas_numeric::moments::try_skew(b, &volas_numeric::SpillBudget::new(1 << 20)).unwrap()
        }
    })
}

#[test]
fn long_window_skew_rounds_the_exact_subnormal_result() {
    let big = 2.0_f64.powi(1023);
    let mut rows = [0.0; 300];
    rows[..2].copy_from_slice(&[big, -big]);
    rows[2..12].fill(2.0_f64.powi(-52));
    let actual = skew(&rows, rows.len(), rows.len()).unwrap();
    // The exact centered moment and bias correction give -0.615… subnormal units.
    assert_eq!(actual[rows.len() - 1].to_bits(), (-f64::from_bits(1)).to_bits());
}

#[test]
fn sliding_moments_match_direct_windows_bit_for_bit() {
    let normal: Vec<_> = (0..137).map(|i| 100.0 + (i as f64 * 0.1).sin()).collect();
    let mut missing = normal.clone();
    missing[0] = f64::NAN;
    missing[7] = f64::from_bits(0x7ff8000000000028);
    missing[81] = f64::NAN;
    let mut infinite = normal.clone();
    infinite[7] = f64::INFINITY;
    infinite[81] = f64::NEG_INFINITY;
    let fixtures = [
        normal,
        missing,
        infinite,
        vec![12345.67; 137],
        (0..137)
            .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
            .collect(),
        (0..137)
            .map(|i| 12345.67 + (i as f64 * 0.1).sin() * 1e-6)
            .collect(),
        (0..137)
            .map(|i| (i as f64 * 0.33).sin() * 2.0f64.powi((i * 53 % 1800) - 900))
            .collect(),
        (0..137).map(|i| (i as f64 - 68.0) * 1e-310).collect(),
        vec![1e308; 137],
        vec![f64::NAN; 137],
        Vec::new(),
    ];
    for data in fixtures {
        for p in [0, 1, 2, 3, 4, 20, 200, usize::MAX] {
            for min in [0, 1, 3, 20] {
                if p == 0 || min > p {
                    let err: volas_core::VolasError = if p == 0 {
                        volas_core::VolasError::Value("rolling window must be >= 1".into())
                    } else {
                        WindowError::MinPeriods.into()
                    };
                    assert_eq!(skew(&data, p, min), Err(err.clone()));
                    assert_eq!(kurt(&data, p, min), Err(err));
                    continue;
                }
                for kurtosis in [false, true] {
                    let got = if kurtosis {
                        kurt(&data, p, min).unwrap()
                    } else {
                        skew(&data, p, min).unwrap()
                    };
                    let want = direct_moment(&data, p, min, kurtosis);
                    for (i, (got, want)) in got.iter().zip(want).enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "p={p}, min={min}, kurt={kurtosis}, row={i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn recursive_ewm_keeps_constants_exact_and_uses_com_one_gap_weights() {
    let mut data = [1.0, f64::NAN, f64::NAN, 1.0, f64::NAN, 3.0];
    let actual = ewm_mean(&data, 0.5, false, false, 0).unwrap();
    for (actual, expected) in actual.into_iter().zip([1.0_f64, 1.0, 1.0, 1.0, 1.0, 2.5]) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    // Ignoring gaps keeps the usual equally spaced recursive update instead.
    let actual = ewm_mean(&data, 0.5, false, true, 0).unwrap();
    for (actual, expected) in actual.into_iter().zip([1.0_f64, 1.0, 1.0, 1.0, 1.0, 2.0]) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    assert_eq!(ewm_mean(&[1.0, f64::NAN, f64::NAN, 3.0], 0.5, false, false, 0).unwrap()[3], 2.75);
    data[2] = f64::INFINITY;
    for ignore in [false, true] {
        let actual = ewm_mean(&data, 0.5, false, ignore, 0).unwrap();
        assert_eq!(&actual[..2], &[1.0, 1.0]);
        assert_eq!(&actual[2..], &[f64::INFINITY; 4]);
    }
}

#[test]
fn zero_cross_moment_needs_recovery() {
    let a = 2.0_f64.powi(500);
    let x = [a, 1., -a, -1., a, -a];
    let y = [a, 1., a, -1., -a, -a];
    for window in [6, usize::MAX] {
        assert_eq!(cov(&x, &y, window, 1, 1).unwrap()[5], 0.4);
    }
    assert_eq!(volas_numeric::moments::try_cov(&x, &y, 1, &volas_numeric::SpillBudget::new(1 << 20)).unwrap(), 0.4);
}

#[test]
fn scaled_adjacent_values_keep_the_exact_comoment() {
    let x = [1.0, 1.0 + f64::EPSILON];
    let size = 520;
    let scaled = x.map(|v| volas_numeric::ieee::shift(v, size));
    let ordinary = var(&x, 2, 2, 1).unwrap()[1];
    assert_eq!(
        var(&scaled, 2, 2, 1).unwrap()[1],
        volas_numeric::ieee::shift(ordinary, 2 * size),
    );
}

#[test]
fn ewm_recovers_decayed_mean_before_cross_product() {
    let mut x = vec![0.; 1561];
    let mut y = x.clone();
    x[0] = 2.0_f64.powi(480);
    y[1560] = x[0];
    let actual = ewm_cov(&x, &y, 0.5, false, false, false, 1).unwrap()[1560];
    assert_eq!(actual, -1.807439898827163e-181);
}

#[test]
fn scaled_ewm_uses_the_native_rounding() {
    let x = [1.0, 2.8, -4.3, 4.1, 3.3, -1.4];
    let scaled = x.map(|v| volas_numeric::ieee::shift(v, 600));
    let ordinary = ewm_std(&x, 1.0 / 3.0, true, false, false, 2).unwrap();
    let actual = ewm_std(&scaled, 1.0 / 3.0, true, false, false, 2).unwrap();
    for (&v, &expected) in actual[1..].iter().zip(&ordinary[1..]) {
        assert_eq!(v.to_bits(), volas_numeric::ieee::shift(expected, 600).to_bits());
    }
}

#[test]
fn ewm_moments_keep_center_residual_across_gaps_and_tiny_weights() {
    let upper = 1.0_f64.next_up();
    let u = upper - 1.0;
    let x = [f64::NAN, 1.0, f64::NAN, upper];
    let y = [f64::NAN, upper, f64::NAN, 1.0];
    // Leading missing row and interior gap with ignore_na=true keep native state.
    assert_eq!(ewm_var(&x, 0.5, false, true, false, 1).unwrap()[3], u * u * 0.5);
    assert_eq!(ewm_corr(&x, &y, 0.5, false, true, 1).unwrap()[3], -1.0);
    // Counted interior gap decays native weights before the next observation.
    let expected_gap = u * u * 0.5;
    assert_eq!(ewm_var(&x, 0.5, false, false, false, 1).unwrap()[3], expected_gap);
    assert_eq!(ewm_cov(&x, &y, 0.5, false, false, false, 1).unwrap()[3], -expected_gap);
    // Tiny alpha enters the wide recurrence directly and keeps the exact centre.
    let tiny = 2.0_f64.powi(-120);
    assert_eq!(ewm_corr(&[1.0, upper], &[upper, 1.0], tiny, false, false, 1).unwrap()[1], -1.0);
}

#[test]
fn ewm_mixed_magnitude_center_step_keeps_small_term_in_native_and_wide_states() {
    let jump = 2.0_f64.powi(54);
    for (alpha, biased, unbiased) in [(0.25, -0.5625, -0.96), (0.5, -0.5, -0.8)] {
        let x = [1.0, jump, alpha * jump];
        let y = [0.0, 0.0, 4.0];
        assert!((ewm_cov(&x, &y, alpha, false, false, true, 1).unwrap()[2] - biased).abs() < 1e-14);
        assert!((ewm_cov(&x, &y, alpha, false, false, false, 1).unwrap()[2] - unbiased).abs() < 1e-14);
        assert!(ewm_corr(&x, &y, alpha, false, false, 1).unwrap()[2] < 0.0);
        // Scaling into wide-exponent space preserves exact covariance and correlation.
        let xs = x.map(|v| volas_numeric::ieee::shift(v, 600));
        let ys = y.map(|v| volas_numeric::ieee::shift(v, -600));
        assert!((ewm_cov(&xs, &ys, alpha, false, false, true, 1).unwrap()[2] - biased).abs() < 1e-14);
        assert!((ewm_cov(&xs, &ys, alpha, false, false, false, 1).unwrap()[2] - unbiased).abs() < 1e-14);
    }
    // 60 missing rows trigger native -> wide promotion while preserving the centre residual.
    let mut x = vec![1.0, jump];
    let mut y = vec![0.0, 0.0];
    x.extend(std::iter::repeat_n(f64::NAN, 60));
    y.extend(std::iter::repeat_n(f64::NAN, 60));
    x.push(0.5 * jump);
    y.push(4.0);
    assert_eq!(ewm_cov(&x, &y, 0.5, false, false, false, 1).unwrap()[62], -1.0);

    // Tiny alpha enters Wide directly and exercises large exponent separation in Wide::mul_add.
    let tiny = 2.0_f64.powi(-200);
    let cov_tiny = ewm_cov(
        &[1.0, 2.0_f64.powi(120), 2.0_f64.powi(55)],
        &[0.0, 0.0, 4.0],
        tiny,
        false,
        false,
        true,
        1,
    )
    .unwrap()[2];
    assert!(cov_tiny > 0.0 && cov_tiny.is_finite());
}

#[test]
fn long_higher_moments_match_the_window_reference_after_outliers_leave() {
    let data: Vec<_> = (0..701).map(|i| match i {
        0 => 1e280,
        23 => f64::NEG_INFINITY,
        402 => f64::NAN,
        _ => 1024.0 + (i % 59) as f64 / 64.0,
    }).collect();
    for window in [301, usize::MAX] {
        for kurtosis in [false, true] {
            let got = if kurtosis { kurt(&data, window, 4) } else { skew(&data, window, 4) }.unwrap();
            let want = direct_moment(&data, window, 4, kurtosis);
            for (&got, want) in got.iter().zip(want) {
                assert!(got.is_nan() && want.is_nan() || (got - want).abs() < 2e-10, "{got} vs {want}");
            }
        }
    }
    assert_eq!(skew(&[1e308; 321], 270, 4).unwrap()[320], 0.0);
    assert_eq!(kurt(&[1e308; 321], 270, 4).unwrap()[320], -3.0);

    // A nearby center must remain independent of a large constant level.
    let data: Vec<_> = (0..611).map(|i| ((i * 139) % 223) as f64 / 128.0).collect();
    let offset: Vec<_> = data.iter().map(|x| x + 2.0_f64.powi(44)).collect();
    for (sample, expected) in [(skew(&offset, 300, 300), skew(&data, 300, 300)),
                               (kurt(&offset, 300, 300), kurt(&data, 300, 300))] {
        for (&sample, &expected) in sample.unwrap()[299..].iter().zip(&expected.unwrap()[299..]) {
            assert!((sample - expected).abs() < 2e-12, "{sample} vs {expected}");
        }
    }
}

#[test]
fn long_pairwise_windows_recover_the_scale_and_remove_missing_pairs() {
    let x: Vec<_> = (0..561).map(|i| if i == 399 { f64::NAN } else { (i % 61) as f64 / 64.0 }).collect();
    let y: Vec<_> = (0..561).map(|i| if i == 255 { f64::INFINITY } else { (i % 61) as f64 / 32.0 }).collect();
    let scaled: Vec<_> = x.iter().map(|x| volas_numeric::ieee::shift(*x, 610)).collect();
    let windows = [280, usize::MAX];
    for window in windows {
        let original = cov(&x, &y, window, 4, 1).unwrap();
        let got = cov(&scaled, &y, window, 4, 1).unwrap();
        for (&got, &original) in got[3..].iter().zip(&original[3..]) {
            assert_eq!(got.to_bits(), volas_numeric::ieee::shift(original, 610).to_bits());
        }
        let got = corr(&scaled, &y, window, 4).unwrap();
        for (row, &got) in got.iter().enumerate().skip(3) {
            if row >= 255 && row - 255 < window {
                assert!(got.is_nan(), "row {row}, window {window}");
            } else {
                assert!((got - 1.0).abs() < 2e-15);
            }
        }
        let mut omitted = y.clone();
        omitted[255] = f64::NAN;
        for &value in &corr(&scaled, &omitted, window, 4).unwrap()[3..] {
            assert!((value - 1.0).abs() < 2e-15);
        }
    }

    let mut outlier = scaled;
    outlier[0] = f64::from_bits(1);
    let counts_and_sum = cov(&outlier, &y, 280, 280, 1).unwrap();
    assert!(counts_and_sum[279].is_nan());
    let ordinary = cov(&x, &y, 280, 4, 1).unwrap();
    let after = cov(&outlier, &y, 280, 4, 1).unwrap();
    assert_eq!(after[560], volas_numeric::ieee::shift(ordinary[560], 610));

    let zero_cross = [1.0, -1.0, 1.0, -1.0].repeat(80);
    let orthogonal = [1.0, 1.0, -1.0, -1.0].repeat(80);
    assert_eq!(cov(&zero_cross, &orthogonal, 300, 300, 1).unwrap()[299], 0.0);
    assert_eq!(corr(&zero_cross, &orthogonal, 300, 300).unwrap()[299], 0.0);
    assert!(corr(&[3.0; 320], &orthogonal, 300, 300).unwrap()[299].is_nan());
}

#[test]
fn deviation_and_variance_recover_when_the_sum_exceeds_float64() {
    let x = [f64::MAX, f64::MAX, f64::MAX * 0.5];
    let want = f64::MAX * (2.0 / 9.0);
    let actual = dev(&x, 3, 3).unwrap()[2];
    assert!((actual / want - 1.0).abs() < 2e-15);
    let stddev = std(&[f64::MAX, f64::from_bits(1)], 2, 2, 1).unwrap()[1];
    assert!((stddev / f64::MAX - std::f64::consts::FRAC_1_SQRT_2).abs() < 2e-15);
    // Even variance exponent on the WideSum branch of window::range::var_at
    // (2^512 - 0)^2 / 2 = 2^1023 -> wait: [2^512, 2^-1074] has ddof=1 var ≈ 2^1023 (odd);
    // ddof=0 gives var ≈ 2^1022 (even exponent 1022).
    let even_std = std(&[2.0_f64.powi(512), f64::from_bits(1)], 2, 2, 0).unwrap()[1];
    assert_eq!(even_std, 2.0_f64.powi(511));
}

#[test]
fn long_windows_keep_values_outside_the_native_moment_range() {
    let mut mixed = vec![f64::MAX; 300];
    mixed[299] = f64::MAX / 2.0;
    let expected = f64::MAX * (299.0 / 90_000.0);
    let mean_deviation = dev(&mixed, 300, 300).unwrap()[299];
    assert!((mean_deviation / expected - 1.0).abs() < 1e-13);

    let mut x = vec![f64::NAN; 300];
    let mut y = x.clone();
    let (big, small) = (2.0_f64.powi(500), 2.0_f64.powi(-500));
    x[..4].copy_from_slice(&[big, -big, small, -small]);
    y[..4].copy_from_slice(&[small, -small, big, -big]);
    assert_eq!(corr(&x, &y, usize::MAX, 4).unwrap()[299], 2.0_f64.powi(-999));

    let x = [1e154, -1e154].repeat(150);
    assert_eq!(cov(&x, &x, 300, 300, 0).unwrap()[299], 1e308);
}

#[test]
fn ordered_windows_include_the_largest_key_and_keep_only_the_live_overlap() {
    let data: Vec<_> = (0..600).map(|i| {
        if i == 254 { f64::NAN } else { (i % 4) as f64 }
    }).collect();
    let ranks = rank(&data, 4, 1, RankMethod::Max, true, false).unwrap();
    assert_eq!(ranks[255], 3.0);
    assert_eq!(ranks[259], 4.0);
    assert_eq!(ranks[599], 4.0);
    assert_eq!(mode(&data, 4, 1).unwrap()[599], 0.0);

    let opposite = [-f64::MAX, f64::MAX];
    assert_eq!(dev(&opposite, 2, 2).unwrap()[1], f64::MAX);
}

#[test]
fn long_higher_moments_are_scale_invariant_across_exponent_range() {
    let base: Vec<f64> = (0..310).map(|i| ((i * 139) % 223) as f64 / 128.0).collect();
    let other: Vec<f64> = (0..310).map(|i| ((i * 173 + 17) % 223) as f64 / 128.0).collect();
    for window in [300, usize::MAX] {
        let ref_kurt = kurt(&base, window, 4).unwrap()[309];
        let ref_skew = skew(&base, window, 4).unwrap()[309];
        let ref_corr = corr(&base, &other, window, 4).unwrap()[309];
        assert!(ref_kurt.is_finite() && ref_skew.is_finite() && ref_corr.is_finite());
        for k in [200, -200, 300, -300, 400, -400, 500, -500, 560, -560] {
            let xs: Vec<f64> = base.iter().map(|&v| volas_numeric::ieee::shift(v, k)).collect();
            let ys: Vec<f64> = other.iter().map(|&v| volas_numeric::ieee::shift(v, -k)).collect();
            let got_kurt = kurt(&xs, window, 4).unwrap()[309];
            let got_skew = skew(&xs, window, 4).unwrap()[309];
            let got_corr = corr(&xs, &ys, window, 4).unwrap()[309];
            assert_eq!(got_kurt.to_bits(), ref_kurt.to_bits(), "kurt w={window} k={k}: {got_kurt} vs {ref_kurt}");
            assert_eq!(got_skew.to_bits(), ref_skew.to_bits(), "skew w={window} k={k}: {got_skew} vs {ref_skew}");
            assert!((got_corr - ref_corr).abs() < 1e-14, "corr w={window} k={k}: {got_corr} vs {ref_corr}");
        }
    }

    // Window 256 (direct path) vs sliding path on the exact same 256 present rows.
    let sample = &base[..256];
    for k in [0, 300, -300, 500, -500] {
        let direct_rows: Vec<f64> = sample.iter().map(|&v| volas_numeric::ieee::shift(v, k)).collect();
        let mut padded = vec![f64::NAN; 44];
        padded.extend_from_slice(&direct_rows);
        for kurtosis in [false, true] {
            let direct_val = if kurtosis {
                kurt(&direct_rows, 256, 256).unwrap()[255]
            } else {
                skew(&direct_rows, 256, 256).unwrap()[255]
            };
            let sliding_val = if kurtosis {
                kurt(&padded, 300, 256).unwrap()[299]
            } else {
                skew(&padded, 300, 256).unwrap()[299]
            };
            assert!(
                (sliding_val - direct_val).abs() < 1e-12,
                "kurt={kurtosis} k={k}: sliding={sliding_val} vs direct={direct_val}"
            );
        }
    }
}

#[test]
fn sliding_and_direct_paths_agree_across_the_inline_word_boundary() {
    // Purpose-built 300-row windows straddling the sliding word limits:
    // k distinct 60-bit-spaced powers of two give exactly k words in p1/x/y.
    // Moments slide for |p1| <= 3 and switch to direct for |p1| >= 4;
    // pairs slide for |x|, |y| <= 4 and switch to direct for |x|, |y| >= 5.
    const W: usize = 300;
    let build = |levels: usize, offset: i32| -> Vec<f64> {
        (0..W)
            .map(|i| {
                let level = (i % levels) as i32;
                let sign = if (i / levels).is_multiple_of(2) { 1.0 } else { -1.0 };
                let mantissa = 1.0 + ((i * 29) % 32) as f64 / 32.0;
                volas_numeric::ieee::shift(sign * mantissa, offset + level * 60)
            })
            .collect()
    };

    for (label, levels, expect_slide_moments, expect_slide_pairs) in [
        ("moments_sliding_boundary", 3, true, true),
        ("moments_direct_pairs_sliding", 4, false, true),
        ("all_direct_boundary", 5, false, false),
    ] {
        let xs = build(levels, -200);
        let ys = build(levels, -180);
        let spill = volas_numeric::SpillBudget::new(1 << 20);
        let mut p1 = volas_numeric::wide::WideExpansion::with_budget(&spill);
        for &v in &xs {
            p1.try_add(volas_numeric::wide::Wide::of(v)).unwrap();
        }
        assert_eq!(p1.word_count() <= 3, expect_slide_moments, "{label}: p1={}", p1.word_count());
        assert_eq!(p1.word_count() <= 4, expect_slide_pairs, "{label}: x={}", p1.word_count());

        let got_kurt = kurt(&xs, W, W).unwrap()[W - 1];
        let ref_kurt = direct_moment(&xs, W, W, true)[W - 1];
        assert!(
            (got_kurt - ref_kurt).abs() <= 1e-11 * ref_kurt.abs().max(1.0),
            "{label} kurt: {got_kurt} vs {ref_kurt}"
        );

        let got_skew = skew(&xs, W, W).unwrap()[W - 1];
        let ref_skew = direct_moment(&xs, W, W, false)[W - 1];
        assert!(
            (got_skew - ref_skew).abs() <= 1e-11 * ref_skew.abs().max(1.0),
            "{label} skew: {got_skew} vs {ref_skew}"
        );

        let got_corr = corr(&xs, &ys, W, W).unwrap()[W - 1];
        let ref_corr = volas_numeric::moments::try_corr(&xs, &ys, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
        assert!(
            (got_corr - ref_corr).abs() <= 1e-12,
            "{label} corr: {got_corr} vs {ref_corr}"
        );

        let got_cov = cov(&xs, &ys, W, W, 1).unwrap()[W - 1];
        let ref_cov = volas_numeric::moments::try_cov(&xs, &ys, 1, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
        assert!(
            (got_cov - ref_cov).abs() <= 1e-12 * ref_cov.abs().max(1.0),
            "{label} cov: {got_cov} vs {ref_cov}"
        );
    }

    // Symmetric ±pairs cancel in p1/x/y (word_count <= 1) while spilling p2/p4/xx/yy/xy
    // past INLINE_WORDS (16), exercising the higher-order word bound directly.
    let mut symmetric: Vec<f64> = (0..W)
        .map(|i| {
            let pair = (i / 2) % 20;
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            volas_numeric::ieee::shift(sign, -900 + pair as i32 * 90)
        })
        .collect();
    symmetric[W - 1] = 1.0;
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    let mut p1 = volas_numeric::wide::WideExpansion::with_budget(&budget);
    let mut p2 = volas_numeric::wide::WideExpansion::with_budget(&budget);
    for &v in &symmetric {
        let w = volas_numeric::wide::Wide::of(v);
        p1.try_add(w).unwrap();
        p2.try_add_float_product(w, w).unwrap();
    }
    assert!(p1.word_count() <= 3 && p2.word_count() > volas_numeric::wide::WideExpansion::INLINE_WORDS);
    let ref_kurt = direct_moment(&symmetric, W, W, true)[W - 1];
    assert!((kurt(&symmetric, W, W).unwrap()[W - 1] - ref_kurt).abs() <= 1e-11 * ref_kurt.abs().max(1.0));
    let ref_skew = direct_moment(&symmetric, W, W, false)[W - 1];
    assert!((skew(&symmetric, W, W).unwrap()[W - 1] - ref_skew).abs() <= 1e-11 * ref_skew.abs().max(1.0));
    assert!((corr(&symmetric, &symmetric, W, W).unwrap()[W - 1] - 1.0).abs() <= 1e-12);
}

#[test]
fn skew_cancellation_matches_across_direct_rows_boundary_and_extreme_scales() {
    // Crossing DIRECT_ROWS = 256 on a NaN row must not change the expanding skew.
    let mut arr = vec![f64::NAN; 253];
    arr.extend_from_slice(&[1.0, -1.0, 1e-16, f64::NAN]);
    let exp = skew(&arr, usize::MAX, 3).unwrap();
    assert_eq!(exp[255].to_bits(), exp[256].to_bits());
    assert!((exp[255] - (-3e-16)).abs() <= 1e-14 * 3e-16, "{:e}", exp[255]);

    // Direct (w=3), sliding (w=300 on 3 present values), and whole-column must be bit-identical.
    for xs in [
        [1.0, -1.0, 1e-15],
        [1.0, -1.0, 1e-16],
        [1.0, -1.0, 1e-20],
        [1.0, -1.0, 1e-100],
        [-1e308, 1e308, 1e200],
        [-1e308, 1e308, 1e-10],
        [1e100, -1e100, 1e-10],
    ] {
        let mut padded = vec![f64::NAN; 297];
        padded.extend_from_slice(&xs);
        let direct_val = skew(&xs, 3, 3).unwrap()[2];
        let sliding_val = skew(&padded, 300, 3).unwrap()[299];
        let whole_val = volas_numeric::moments::try_skew(&xs, &volas_numeric::SpillBudget::new(1 << 20)).unwrap();
        assert_eq!(direct_val.to_bits(), sliding_val.to_bits(), "xs={xs:?}: direct={direct_val:e} sliding={sliding_val:e}");
        assert_eq!(whole_val.to_bits(), sliding_val.to_bits(), "xs={xs:?}: whole={whole_val:e} sliding={sliding_val:e}");
    }
}

#[test]
fn window_admission_precedes_operand_read_and_allocation() {
    use volas_core::{DataFrame, VolasError};
    let n = 64;
    let raise_opts = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let requests = [
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(3)),
            min_periods: ObsCount(1),
            center: false,
            metric: WindowMetric::Mean,
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(4)),
            min_periods: ObsCount(1),
            center: true,
            metric: WindowMetric::Mean,
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(3)),
            min_periods: ObsCount(1),
            center: false,
            metric: WindowMetric::Cov(1),
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Expanding,
            min_periods: ObsCount(1),
            center: false,
            metric: WindowMetric::Sum,
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(4)),
            min_periods: ObsCount(1),
            center: true,
            metric: WindowMetric::Count,
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(3)),
            min_periods: ObsCount(1),
            center: true,
            metric: WindowMetric::Nunique,
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(3)),
            min_periods: ObsCount(1),
            center: false,
            metric: WindowMetric::First,
            options: raise_opts,
        },
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(3)),
            min_periods: ObsCount(1),
            center: false,
            metric: WindowMetric::Var(1),
            options: raise_opts,
        },
        WindowRequest::Ewm {
            alpha: 0.5,
            adjust: true,
            clock: Clock::Positions,
            min_periods: ObsCount(1),
            metric: EwmMetric::Mean,
            nan_policy: NanPolicy::Raise,
        },
    ];

    for request in requests {
        let mut data = vec![1.0; n];
        data[0] = f64::NAN;
        let col = Column::f64(data);
        let other = matches!(request, WindowRequest::Trailing { metric: WindowMetric::Cov(_), .. }).then_some(&col);
        let mut budget = MemoryBudget::with_cap(64);
        let err = request.run(&col, other, &mut budget).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "{request:?}: expected Memory, got {err:?}");
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(col.known_input_fact().is_none(), "{request:?}: scanned column before admission");

        if other.is_none() {
            let df = DataFrame::new(vec!["x".into()], vec![col.clone()], None).unwrap();
            let mut frame_budget = MemoryBudget::with_cap(64);
            let err = request.run_frame(&df, &mut frame_budget).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "run_frame {request:?}: expected Memory, got {err:?}");
            assert_eq!(frame_budget.report().reserved_bytes, 0);
            assert!(col.known_input_fact().is_none(), "run_frame {request:?}: scanned column before admission");
        }
    }

    // Observation-clock trailing window must also refuse before scanning values.
    let mut data = vec![1.0; n];
    data[0] = f64::NAN;
    let col = Column::f64(data);
    let obs_req = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(3)),
        min_periods: ObsCount(1),
        center: false,
        metric: WindowMetric::Mean,
        options: raise_opts,
    };
    let obs_opts = crate::IndicatorOptions {
        window_clock: Clock::Observations,
        nan_policy: NanPolicy::Raise,
        ..crate::IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::with_cap(64);
    let err = obs_req.run_with_options(&col, None, 0, obs_opts, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "obs: expected Memory, got {err:?}");
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(col.known_input_fact().is_none(), "obs: scanned column before admission");
}
