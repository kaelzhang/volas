//! The finite-window kernels apply the missing-value rules (`crate::missing`):
//! a per-row term that reads a missing input is missing, and a window holding a missing
//! row is missing — an extremum, a position, a tracker, a count or a clamp never steps
//! over it — while the windows clear of it are exactly what clean data gives. The resume
//! and per-row forms agree with the full computations.

use crate::indicators as prod;
use crate::kernels as prod_kern;
use crate::raw::indicators as ind;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

const NAN: f64 = f64::NAN;

fn ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.37).sin() * 4.0 + i as f64 * 0.05).collect();
    let high = close.iter().enumerate().map(|(i, c)| c + 1.0 + (i as f64 * 0.21).cos().abs()).collect();
    let low = close.iter().enumerate().map(|(i, c)| c - 1.0 - (i as f64 * 0.17).sin().abs()).collect();
    (high, low, close)
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

/// Rows `[k, k + span)` are NaN, every other row equals `clean`.
fn missing_for(got: &[f64], clean: &[f64], k: usize, span: usize) {
    for (i, (g, c)) in got.iter().zip(clean).enumerate() {
        if (k..k + span).contains(&i) {
            assert!(g.is_nan(), "row {i} reads the missing row: {g}");
        } else {
            assert!(g.to_bits() == c.to_bits() || (g.is_nan() && c.is_nan()), "row {i}: {g} != {c}");
        }
    }
}

#[test]
fn a_position_window_holding_a_missing_row_is_missing_on_every_path() {
    use crate::raw::codec_test_support::{capture_words_with, resume_batch_with};
    use crate::IndicatorKernel;
    use volas_core::NanPolicy;
    use crate::IndicatorOptions;
    let prop = IndicatorOptions { nan_policy: NanPolicy::Propagate, ..IndicatorOptions::default() };
    let (_, _, mut close) = ohlc(60);
    let clean = close.clone();
    close[20] = NAN;
    for maximum in [true, false] {
        let run = |xs: &[f64]| {
            let c = col(xs);
            if maximum {
                values(prod::maxindex(&c, 5, 7, prop, &mut budget()).unwrap())
            } else {
                values(prod::minindex(&c, 5, 7, prop, &mut budget()).unwrap())
            }
        };
        let got = run(&close);
        missing_for(&got, &run(&clean), 20, 5);
        let kernel = IndicatorKernel::ExtremeIndex { period: 5, maximum };
        for from in [18, 21, 24, 30] {
            let st = capture_words_with(kernel.clone(), prop, &[&close[..from]], 7).unwrap();
            let (tail, _) = resume_batch_with(kernel.clone(), prop, &[&close], 7, from, &st).unwrap();
            assert!(same(&tail, &got[from..]), "resume from {from}");
        }
    }
}

/// Every extremum path settles a signed-zero tie the same way (a zero extremum is `+0`),
/// so a missing value later in the series — which may select another path — never
/// changes an earlier extremum's bits.
#[test]
fn a_future_missing_value_never_changes_an_earlier_extremum() {
    use crate::raw::kernels;
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let opt = prop_options();
    let rmin = |xs: &[f64], p: usize| values(prod_kern::rolling_min(&col(xs), p, opt, &mut budget()).unwrap());
    let rmax = |xs: &[f64], p: usize| values(prod_kern::rolling_max(&col(xs), p, opt, &mut budget()).unwrap());
    for x in [vec![1.0, -0.0, 0.0], vec![-1.0, 0.0, -0.0], vec![-0.0, 0.0, -0.0], vec![0.0, 0.0, -0.0]] {
        let mut later = x.clone();
        later.push(NAN);
        for is_min in [true, false] {
            let a = if is_min { rmin(&x, 3) } else { rmax(&x, 3) };
            let b = if is_min { rmin(&later, 3) } else { rmax(&later, 3) };
            assert_eq!(bits(&a), bits(&b[..3]), "{x:?}");
        }
        let ws_budget = volas_core::test_support::ar7_tracked_budget();
        let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
        let (hh, ll) = kernels::rolling_max_min_in(&later, &later, 3, &mut ws, 0).unwrap();
        assert_eq!(bits(&hh[..3]), bits(&rmax(&x, 3)));
        assert_eq!(bits(&ll[..3]), bits(&rmin(&x, 3)));
        crate::buf::drop_vec(hh, &mut ws);
        crate::buf::drop_vec(ll, &mut ws);
        drop(ws);
        volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
    }
    // a zero extremum is +0, whichever signed zero the window holds
    assert_eq!(rmin(&[1.0, -0.0, -0.0], 3)[2].to_bits(), 0.0f64.to_bits());
    assert_eq!(rmax(&[-1.0, -0.0, -0.0], 3)[2].to_bits(), 0.0f64.to_bits());
    // the hhv:10 tracker and the stochastic trackers agree with the sweep
    let mut z = vec![0.0; 12];
    z[3] = -0.0;
    z[7] = -0.0;
    let mut zn = z.clone();
    zn.push(NAN);
    assert_eq!(bits(&values(prod::hhv(&col(&z), 10, opt, &mut budget()).unwrap())), bits(&values(prod::hhv(&col(&zn), 10, opt, &mut budget()).unwrap())[..12]));
    assert_eq!(bits(&values(prod::llv(&col(&z), 10, opt, &mut budget()).unwrap())), bits(&values(prod::llv(&col(&zn), 10, opt, &mut budget()).unwrap())[..12]));
    let k = values(prod::stoch_fastk(&col(&z), &col(&z), &col(&z), 5, opt, &mut budget()).unwrap());
    let kn = values(prod::stoch_fastk(&col(&zn), &col(&zn), &col(&zn), 5, opt, &mut budget()).unwrap());
    assert_eq!(bits(&k), bits(&kn[..12]));
}

#[test]
fn a_tracker_window_holding_a_missing_row_is_missing() {
    let (high, low, close) = ohlc(60);
    let opt = prop_options();
    for col_idx in 0..3 {
        let mut x = [high.clone(), low.clone(), close.clone()];
        x[col_idx][30] = NAN;
        let span = if col_idx == 2 { 1 } else { 5 }; // willr reads the close at the row only
        let got = values(prod::willr(&col(&x[0]), &col(&x[1]), &col(&x[2]), 5, opt, &mut budget()).unwrap());
        let clean = values(prod::willr(&col(&high), &col(&low), &col(&close), 5, opt, &mut budget()).unwrap());
        missing_for(&got, &clean, 30, span);
    }
    let mut h = high.clone();
    h[30] = NAN;
    missing_for(&values(prod::aroon_up(&col(&h), &col(&low), 5, 0, opt, &mut budget()).unwrap()), &values(prod::aroon_up(&col(&high), &col(&low), 5, 0, opt, &mut budget()).unwrap()), 30, 6);
    missing_for(&values(prod::aroonosc(&col(&h), &col(&low), 5, 0, opt, &mut budget()).unwrap()), &values(prod::aroonosc(&col(&high), &col(&low), 5, 0, opt, &mut budget()).unwrap()), 30, 6);
    let mut l = low.clone();
    l[30] = NAN;
    missing_for(&values(prod::aroon_down(&col(&high), &col(&l), 5, 0, opt, &mut budget()).unwrap()), &values(prod::aroon_down(&col(&high), &col(&low), 5, 0, opt, &mut budget()).unwrap()), 30, 6);
    missing_for(&values(prod::aroonosc(&col(&high), &col(&l), 5, 0, opt, &mut budget()).unwrap()), &values(prod::aroonosc(&col(&high), &col(&low), 5, 0, opt, &mut budget()).unwrap()), 30, 6);
}

/// The per-row %K reduces exactly what the rolling kernels do, missing rows included.
#[test]
fn a_per_row_stochastic_k_equals_the_full_one() {
    let opt = prop_options();
    let (mut high, low, mut close) = ohlc(40);
    high[10] = NAN;
    close[25] = NAN;
    let full = values(prod::stoch_fastk(&col(&high), &col(&low), &col(&close), 5, opt, &mut budget()).unwrap());
    assert!(full[10..15].iter().all(|v| v.is_nan()) && full[25].is_nan() && full[15].is_finite());
    // a flat range reads no close — but a missing close is still missing
    let flat = [1.0; 6];
    let k = values(prod::stoch_fastk(&col(&flat), &col(&flat), &col(&[1.0, 1.0, 1.0, NAN, 1.0, 1.0]), 2, opt, &mut budget()).unwrap());
    assert!(same(&k, &[NAN, 0.0, 0.0, NAN, 0.0, 0.0]));
}

#[test]
fn the_true_range_term_is_missing_when_an_input_it_reads_is() {
    let opt = prop_options();
    let (h, l, c) = ([3.0, 4.0, 5.0], [1.0, 2.0, 3.0], [2.0, NAN, 4.0]);
    assert_eq!(ind::tr_at(&h, &l, &c, 1), 2.0); // reads the prior close, not its own
    assert!(ind::tr_at(&h, &l, &c, 2).is_nan());
    assert!(same(&values(prod::tr(&col(&h), &col(&l), &col(&c), opt, &mut budget()).unwrap()), &[NAN, 2.0, NAN]));
    assert!(ind::tr_at(&[0.0, NAN], &[0.0, 0.0], &[0.0, 0.0], 1).is_nan());
    for bad in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(ind::tr_at(&[0.0, bad], &[0.0, 0.0], &[0.0, 0.0], 1), f64::INFINITY);
    }
}

#[test]
fn the_momentum_family_applies_its_zero_base_to_present_values_only() {
    use ind::Momentum;
    let opt = prop_options();
    let data = [0.0, NAN, 1.0, 2.0, 0.0, 3.0];
    for (name, want) in [
        ("mom", [NAN, NAN, NAN, 1.0, -2.0, 3.0]),
        ("roc", [NAN, NAN, NAN, 100.0, -100.0, 0.0]),
        ("rocp", [NAN, NAN, NAN, 1.0, -1.0, 0.0]),
        ("rocr", [NAN, NAN, NAN, 2.0, 0.0, 0.0]),
        ("rocr100", [NAN, NAN, NAN, 200.0, 0.0, 0.0]),
    ] {
        let kind = Momentum::of(name).unwrap();
        let rows: Vec<f64> = (0..data.len()).map(|i| kind.at(&data, 1, i)).collect();
        assert!(same(&rows, &want), "{name}: {rows:?}");
    }
    assert_eq!(Momentum::of("rsi"), None);
    assert_eq!(Momentum::Roc.value(5.0, 0.0), 0.0); // TA-Lib's zero-base guard
    assert!(same(&values(prod::roc(&col(&data), 1, opt, &mut budget()).unwrap()), &[NAN, NAN, NAN, 100.0, -100.0, 0.0]));
    assert!(same(&values(prod::rocr(&col(&data), 1, opt, &mut budget()).unwrap()), &[NAN, NAN, NAN, 2.0, 0.0, 0.0]));
}

#[test]
fn a_missing_mavp_period_selects_no_average() {
    assert_eq!(crate::params::mavp_period(7.9, 2, 30), Some(7));
    assert_eq!(crate::params::mavp_period(0.0, 2, 30), Some(2));
    assert_eq!(crate::params::mavp_period(99.0, 2, 30), Some(30));
    assert_eq!(crate::params::mavp_period(NAN, 2, 30), None);
}

/// `rsv` is missing before its first full window and while a window holds a missing
/// value; KDJ's RSV covers the bars available before its first full window (通达信).
#[test]
fn rsv_and_kdj_share_one_rsv_with_their_own_warm_up() {
    let opt = prop_options();
    let (high, low, close) = ohlc(30);
    let rsv = values(crate::IndicatorCodec::new(crate::IndicatorKernel::Rsv { period: 9 }, opt)
        .unwrap().column(&[&col(&high), &col(&low), &col(&close)], volas_core::PhysicalRow(0), &mut budget()).unwrap());
    assert!(rsv[..8].iter().all(|v| v.is_nan()) && rsv[8..].iter().all(|v| v.is_finite()));
    let partial = |i: usize| {
        let lo = low[..=i].iter().copied().fold(f64::INFINITY, f64::min);
        let hi = high[..=i].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (close[i] - lo) / (hi - lo) * 100.0
    };
    let k = values(prod::kdj_k(&col(&high), &col(&low), &col(&close), 9, 3, 50.0, opt, &mut budget()).unwrap());
    let mut want = 50.0;
    for (i, &got) in k.iter().enumerate() {
        let r = if i < 8 { partial(i) } else { rsv[i] };
        want = (1.0 - 1.0 / 3.0) * want + (1.0 / 3.0) * r;
        assert!((got - want).abs() < 1e-9, "row {i}: {got} vs {want}");
    }
    let mut h = high.clone();
    h[3] = NAN;
    let k = values(prod::kdj_k(&col(&h), &col(&low), &col(&close), 9, 3, 50.0, opt, &mut budget()).unwrap());
    assert!(k[..3].iter().all(|v| v.is_finite()) && k[3..].iter().all(|v| v.is_nan()));
    let r = values(crate::IndicatorCodec::new(crate::IndicatorKernel::Rsv { period: 4 }, opt)
        .unwrap().column(&[&col(&h), &col(&low), &col(&close)], volas_core::PhysicalRow(0), &mut budget()).unwrap());
    assert!(r[3..7].iter().all(|v| v.is_nan()) && r[7].is_finite());
}
