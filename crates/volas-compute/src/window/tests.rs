use super::*;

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
        let value = if m2 <= 0.0 {
            f64::NAN
        } else if kurtosis {
            ((n + 1.0) * higher / (m2 * m2) - 3.0 * (n - 1.0)) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
        } else {
            (n * (n - 1.0)).sqrt() / (n - 2.0) * higher / m2.powf(1.5)
        };
        (value, m2)
    };
    per_window(data, p, min, |b| {
        if b.len() < if kurtosis { 4 } else { 3 } {
            return f64::NAN;
        }
        if is_constant(b) {
            return if kurtosis { -3.0 } else { 0.0 };
        }
        let (value, m2) = moment(b);
        if (2f64.powi(-240)..=2f64.powi(240)).contains(&m2) {
            return value;
        }
        let scale = volas_core::stats::binade(b.iter().fold(0.0f64, |m, x| m.max(x.abs())));
        moment(&b.iter().map(|x| x / scale).collect::<Vec<_>>()).0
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
                    let err = if p == 0 { WindowError::Window } else { WindowError::MinPeriods };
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
    let data = [1.0, f64::NAN, f64::INFINITY, 1.0, f64::NAN, 3.0];
    let actual = ewm_mean(&data, 0.5, false, false, 0).unwrap();
    for (actual, expected) in actual.into_iter().zip([1.0_f64, 1.0, 1.0, 1.0, 1.0, 2.5]) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    // Ignoring gaps keeps the usual equally spaced recursive update instead.
    let actual = ewm_mean(&data, 0.5, false, true, 0).unwrap();
    for (actual, expected) in actual.into_iter().zip([1.0_f64, 1.0, 1.0, 1.0, 1.0, 2.0]) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

thread_local! {
    static WORK: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

// Charge actual window elements examined/moved or tree nodes visited. Fail on
// the first overrun so a quadratic kernel need not finish billions of visits.
pub(super) fn count_work(visits: usize) {
    WORK.with(|work| {
        if let Some((used, limit)) = work.get() {
            let used = used + visits;
            assert!(used <= limit, "{used} window operations exceed the limit {limit}");
            work.set(Some((used, limit)));
        }
    });
}

fn bounded_window_work(
    operation: impl Fn(&[f64], &[f64], usize) -> Vec<f64>,
    budget_per_row: usize,
) {
    const N: usize = 100_000;
    // A sawtooth forces insertion and removal in the middle of the order,
    // nonzero paired moments, and a nonconstant mean throughout the slide.
    let x: Vec<_> = (0..N).map(|i| 1.0 + ((i * 3217) % 65521) as f64 / 65536.0).collect();
    let y: Vec<_> = x.iter().map(|&x| x * x + 0.5).collect();
    for (kind, window) in [("expanding", usize::MAX), ("rolling", N / 2)] {
        WORK.set(Some((0, N * budget_per_row)));
        let out = operation(&x, &y, window);
        let (used, _) = WORK.replace(None).unwrap();
        eprintln!("{kind}: {used} operations");
        assert!(used >= N);
        assert_eq!(out.len(), N);
        assert!(out[N - 1].is_finite());
    }
}

macro_rules! complexity {
    ($name:ident, $budget:literal, $operation:expr) => {
        #[test]
        fn $name() {
            bounded_window_work($operation, $budget);
        }
    };
}

complexity!(linear_skew_work, 20, |x, _, w| skew(x, w, 4).unwrap());
complexity!(linear_kurt_work, 20, |x, _, w| kurt(x, w, 4).unwrap());
complexity!(linear_cov_work, 20, |x, y, w| cov(x, y, w, 4, 1).unwrap());
complexity!(linear_corr_work, 20, |x, y, w| corr(x, y, w, 4).unwrap());
complexity!(logarithmic_dev_work, 160, |x, _, w| dev(x, w, 4).unwrap());
complexity!(logarithmic_median_work, 160, |x, _, w| median(x, w, 4).unwrap());
complexity!(logarithmic_quantile_work, 160, |x, _, w| quantile(x, w, 4, 0.95, "linear").unwrap());
complexity!(logarithmic_rank_work, 160, |x, _, w| rank(x, w, 4, "average", true, true).unwrap());
complexity!(logarithmic_mode_work, 160, |x, _, w| mode(x, w, 4).unwrap());

#[test]
fn zero_cross_moment_needs_recovery() {
    let a = 2.0_f64.powi(500);
    let x = [a, 1., -a, -1., a, -a];
    let y = [a, 1., a, -1., -a, -a];
    for window in [6, usize::MAX] {
        assert_eq!(cov(&x, &y, window, 1, 1).unwrap()[5], 0.4);
    }
    assert_eq!(volas_core::stats::cov(&x, &y), 0.4);
}

#[test]
fn scaled_adjacent_values_keep_the_exact_comoment() {
    let x = [1.0, 1.0 + f64::EPSILON];
    let size = 520;
    let scaled = x.map(|v| volas_core::float::shift(v, size));
    let ordinary = var(&x, 2, 2, 1).unwrap()[1];
    assert_eq!(
        var(&scaled, 2, 2, 1).unwrap()[1],
        volas_core::float::shift(ordinary, 2 * size),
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
    let scaled = x.map(|v| volas_core::float::shift(v, 600));
    let ordinary = ewm_std(&x, 1.0 / 3.0, true, false, false, 2).unwrap();
    let actual = ewm_std(&scaled, 1.0 / 3.0, true, false, false, 2).unwrap();
    for (&v, &expected) in actual[1..].iter().zip(&ordinary[1..]) {
        assert_eq!(v.to_bits(), volas_core::float::shift(expected, 600).to_bits());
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
    let scaled: Vec<_> = x.iter().map(|x| volas_core::float::shift(*x, 610)).collect();
    let windows = [280, usize::MAX];
    for window in windows {
        let original = cov(&x, &y, window, 4, 1).unwrap();
        let got = cov(&scaled, &y, window, 4, 1).unwrap();
        for (&got, &original) in got[3..].iter().zip(&original[3..]) {
            assert_eq!(got.to_bits(), volas_core::float::shift(original, 610).to_bits());
        }
        let got = corr(&scaled, &y, window, 4).unwrap();
        for &got in &got[3..] {
            assert!((got - 1.0).abs() < 2e-15);
        }
    }

    let mut outlier = scaled;
    outlier[0] = f64::from_bits(1);
    let counts_and_sum = cov(&outlier, &y, 280, 280, 1).unwrap();
    assert!(counts_and_sum[279].is_nan());
    let ordinary = cov(&x, &y, 280, 4, 1).unwrap();
    let after = cov(&outlier, &y, 280, 4, 1).unwrap();
    assert_eq!(after[560], volas_core::float::shift(ordinary[560], 610));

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
    let ranks = rank(&data, 4, 1, "max", true, false).unwrap();
    assert_eq!(ranks[255], 3.0);
    assert_eq!(ranks[259], 4.0);
    assert_eq!(ranks[599], 4.0);
    assert_eq!(mode(&data, 4, 1).unwrap()[599], 0.0);

    let opposite = [-f64::MAX, f64::MAX];
    assert_eq!(dev(&opposite, 2, 2).unwrap()[1], f64::MAX);
}
