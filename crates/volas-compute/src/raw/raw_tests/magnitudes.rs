//! Kernels whose arithmetic leaves the `f64` range on the way to a result that is a
//! number: the Hilbert transform's second-degree discriminator, TA-Lib's absolute zero
//! constants, the EMA family's seeds and steps near `1.8e308`, running totals that pass
//! the range and come back — and TRIMA's state, which is three slides whatever the
//! period. Every result is the unscaled one scaled exactly by the kernel's degree, and
//! every resume continues it bit for bit.

use crate::raw::raw_tests::kernel_contract_matrix::{capture_average_steps};
use crate::indicators as prod;
use crate::raw::codec_test_support::{capture_words_with, resume_one_with};
use crate::raw::indicators as ind;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};

#[test]
fn swma_averages_four_finite_prices_even_when_doubling_overflows() {
    let opt = prop_options();
    for x in [f64::MAX, -f64::MAX] {
        let input = [x, x, x, x, -x, -x, -x, -x, f64::INFINITY, x, x, x, x];
        let out = values(prod::swma(&col(&input), 0, opt, &mut budget()).unwrap());
        assert!(out[..3].iter().all(|x| x.is_nan()));
        assert_eq!(out[3], x);
        assert_eq!(out[5], 0.0);
        assert_eq!(out[7], -x);
        assert!(out[8..12].iter().all(|x| *x == f64::INFINITY));
        assert_eq!(out[12], x);
    }
}

#[test]
fn intraday_intensity_recovers_flow_when_the_close_location_quotient_overflows() {
    let opt = prop_options();
    let high = [f64::MIN_POSITIVE];
    let low = [0.0];
    let close = [2f64.powi(20)];
    let (hc, lc, cc) = (col(&high), col(&low), col(&close));
    for (volume, want) in [(2f64.powi(-20), 2f64.powi(1023)), (-2f64.powi(-20), -2f64.powi(1023)), (0.0, 0.0), (1.0, f64::INFINITY)] {
        assert_eq!(values(prod::iii(&hc, &lc, &cc, &col(&[volume]), 0, opt, &mut budget()).unwrap()), [want], "{volume}");
    }
    // Both dividing the close location and dividing the volume overflow.
    // Their product is still normal before division.
    assert_eq!(values(prod::iii(&col(&[f64::from_bits(1)]), &lc, &col(&[2f64.powi(-40)]), &col(&[2f64.powi(-40)]), 0, opt, &mut budget()).unwrap()), [2f64.powi(995)]);
    // The unfitted close location overflows too. The positive range still
    // needs its original subnormal bits, so restore only the location's scale.
    assert_eq!(values(prod::iii(&col(&[f64::from_bits(2)]), &lc, &col(&[2f64.powi(1023)]), &col(&[f64::from_bits(1)]), 0, opt, &mut budget()).unwrap()), [2f64.powi(1023)]);
    assert_eq!(values(prod::iii(&col(&[4.0 * f64::MIN_POSITIVE]), &lc, &cc, &col(&[2f64.powi(-20)]), 0, opt, &mut budget()).unwrap()), [2f64.powi(1021)]);

    // In the same batch, unscaled quotients would produce either infinity or,
    // at zero volume, NaN. Both need the bounded magnitude recovery.
    let mut volumes = [2f64.powi(-20); 11];
    volumes[1] = 0.0;
    let mut expected = [2f64.powi(1023); 11];
    expected[1] = 0.0;
    assert_eq!(values(prod::iii(&col(&[high[0]; 11]), &col(&[0.0; 11]), &col(&[close[0]; 11]), &col(&volumes), 0, opt, &mut budget()).unwrap()), expected);
}

#[test]
fn close_location_flows_keep_their_subnormal_price_differences() {
    let opt = prop_options();
    let tiny = f64::from_bits(1);
    let [high, low, close, volume] = [col(&[4.0 * tiny]), col(&[0.0]), col(&[tiny]), col(&[1.0])];
    assert_eq!(values(prod::iii(&high, &low, &close, &volume, 0, opt, &mut budget()).unwrap()), [-0.5]);
    assert_eq!(values(prod::ad(&high, &low, &close, &volume, opt, &mut budget()).unwrap()), [-0.5]);
    assert_eq!(values(prod::cmf(&high, &low, &close, &volume, 1, 0, opt, &mut budget()).unwrap()), [-0.5]);
}

#[test]
fn accumulation_distribution_recovers_a_finite_flow_from_a_tiny_range() {
    let opt = prop_options();
    assert_eq!(values(prod::ad(&col(&[f64::MIN_POSITIVE]), &col(&[0.0]), &col(&[2f64.powi(20)]), &col(&[2f64.powi(-20)]), opt, &mut budget()).unwrap()), [2f64.powi(1023)]);
    let high = col(&[f64::MIN_POSITIVE, 2.0]);
    let low = col(&[0.0, 0.0]);
    let close = col(&[2f64.powi(20), 1.0]);
    let volume = [2f64.powi(-20), 1.0];
    assert_eq!(values(prod::cmf(&high, &low, &close, &col(&volume), 2, 0, opt, &mut budget()).unwrap())[1], 2f64.powi(1023) / (1.0 + volume[0]));
}

#[test]
fn wvad_recovers_a_finite_flow_from_a_tiny_range() {
    let opt = prop_options();
    let z = col(&[0.0]);
    assert_eq!(values(prod::wvad(&z, &col(&[f64::MIN_POSITIVE]), &z, &col(&[2f64.powi(20)]), &col(&[2f64.powi(-20)]), 1, 0, opt, &mut budget()).unwrap()), [2f64.powi(1022)]);
    assert_eq!(values(prod::wvad(&z, &col(&[4.0 * f64::MIN_POSITIVE]), &z, &col(&[2f64.powi(20)]), &col(&[2f64.powi(-20)]), 1, 0, opt, &mut budget()).unwrap()), [2f64.powi(1020)]);
    let extreme = 2f64.powi(1023);
    assert_eq!(values(prod::wvad(&col(&[-extreme]), &col(&[f64::from_bits(3)]), &z, &col(&[extreme]), &col(&[f64::from_bits(1)]), 1, 0, opt, &mut budget()).unwrap()), [(extreme / 3.0) * 2.0]);
}

#[test]
fn wvad_keeps_the_smallest_close_open_difference() {
    use volas_core::missing::InputFact;
    let opt = prop_options();
    let tiny = f64::from_bits(1);
    let [open, high, low, close, volume] = [[0.0], [4.0 * tiny], [0.0], [tiny], [1.0]];
    let want = 0.25;
    let batch = values(prod::wvad(&col(&open), &col(&high), &col(&low), &col(&close), &col(&volume), 1, 0, opt, &mut budget()).unwrap());
    assert_eq!(batch, [want]);
    let ws_budget = volas_core::test_support::ar7_tracked_budget();
    let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
    let admitted = ind::wvad_pass_with(&open, &high, &low, &close, &volume, 1, Some(InputFact::Bounded), &mut ws).unwrap();
    assert_eq!(admitted, [want]);
    crate::buf::drop_vec(admitted, &mut ws);
    drop(ws);
    volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
    let wvad_k = crate::IndicatorKernel::WilliamsVariableAccumulationDistribution { period: 1 };
    let state = capture_words_with(wvad_k.clone(), opt, &[&[], &[], &[], &[], &[]], 0).unwrap();
    assert_eq!(resume_one_with(wvad_k, opt, &[&open, &high, &low, &close, &volume], 0, 0, &state).unwrap().0, want);
}

#[test]
fn price_volume_trend_recovers_a_finite_flow_from_a_tiny_previous_close() {
    let close = [f64::MIN_POSITIVE, 2f64.powi(20)];
    let volume = [1.0, 2f64.powi(-20)];
    let expected = 2f64.powi(1022);
    let (cc, vc) = (col(&close), col(&volume));
    assert_eq!(values(prod::pvt(&cc, &vc, prop_options(), &mut budget()).unwrap()), [0.0, expected]);
    let codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Pvt),
        crate::IndicatorOptions::default(),
    )
    .unwrap();
    let ws_budget = volas_core::test_support::ar7_capped_budget_with_quantum(1 << 14, 1);
    let mut ws = ws_budget.try_reserve(0, "raw_tests").unwrap();
    let mut state = codec.capture(&[&cc, &vc], 0, 0..1, &mut ws).unwrap();
    assert_eq!(
        codec.advance_row(&mut state, 1, &[Some(close[1]), Some(volume[1])], crate::Clock::Observations, &mut ws).unwrap(),
        crate::resume::StepOutcome::Value(Some(expected)),
    );
}

#[test]
fn volume_indices_recover_a_finite_value_even_when_the_growth_factor_overflows() {
    let close = volas_core::Column::f64(vec![1.0, 2f64.powi(-52), 2f64.powi(1000)]);
    let expected = [1000.0, 1000.0 * 2f64.powi(-52), 1000.0 * 2f64.powi(1000)];
    let opts = crate::IndicatorOptions::default();
    let mut b = volas_core::test_support::ar7_tracked_budget();
    assert_eq!(super::col_to_f64(crate::indicators::nvi(&close, &volas_core::Column::f64(vec![3.0, 2.0, 1.0]), opts, &mut b).unwrap()), expected);
    assert_eq!(super::col_to_f64(crate::indicators::pvi(&close, &volas_core::Column::f64(vec![1.0, 2.0, 3.0]), opts, &mut b).unwrap()), expected);
}

#[test]
fn volume_indices_keep_empty_series_and_recover_opposite_extreme_closes() {
    let close = volas_core::Column::f64(vec![f64::MAX, -f64::MAX]);
    let empty = volas_core::Column::f64(vec![]);
    let opts = crate::IndicatorOptions::default();
    let mut b = volas_core::test_support::ar7_tracked_budget();
    assert!(crate::indicators::nvi(&empty, &empty, opts, &mut b).unwrap().is_empty());
    assert!(crate::indicators::pvi(&empty, &empty, opts, &mut b).unwrap().is_empty());
    assert_eq!(super::col_to_f64(crate::indicators::nvi(&close, &volas_core::Column::f64(vec![2.0, 1.0]), opts, &mut b).unwrap()), [1000.0, -1000.0]);
    assert_eq!(super::col_to_f64(crate::indicators::pvi(&close, &volas_core::Column::f64(vec![1.0, 2.0]), opts, &mut b).unwrap()), [1000.0, -1000.0]);
}

#[test]
fn swing_index_recovers_a_finite_update_when_the_limit_ratio_overflows() {
    let price = col(&[0.0, 2f64.powi(-100)]);
    let high = col(&[0.0, 2f64.powi(100)]);
    let low = col(&[0.0, 0.0]);
    let limit = f64::from_bits(1);
    assert_eq!(values(prod::asi(&price, &high, &low, &price, limit, prop_options(), &mut budget()).unwrap()), [0.0, 50.0 * 2f64.powi(974)]);
}

#[test]
fn zero_beta_stays_zero_when_the_ratio_of_return_scales_overflows() {
    let x = col(&[16.0, 4.0, 4.0, 7.0]);
    let prior = 2f64.powi(-1000);
    let y = col(&[prior, prior, 2f64.powi(23), 2f64.powi(23)]);
    // The x returns are [-0.75, 0.0, 0.75]. The only nonzero y return is
    // on the middle row, where the centered x return is exactly zero.
    assert_eq!(values(prod::beta(&x, &y, 3, 0, prop_options(), &mut budget()).unwrap())[3], 0.0);
}

#[test]
fn williams_percent_r_does_not_overflow_the_range_reciprocal() {
    let high = f64::MIN_POSITIVE;
    assert_eq!(values(prod::willr(&col(&[high]), &col(&[0.0]), &col(&[high / 2.0]), 1, prop_options(), &mut budget()).unwrap()), [-50.0]);
}

#[test]
fn ease_of_movement_keeps_the_subnormal_flow_of_a_tiny_nonflat_bar() {
    use volas_core::missing::InputFact;
    let opt = prop_options();
    let high = [1.0, f64::MIN_POSITIVE];
    let low = [1.0, 0.0];
    let volume = [1.0, 1e10];
    let out = values(prod::emv(&col(&high), &col(&low), &col(&volume), 1, 0, opt, &mut budget()).unwrap());
    assert_eq!(out[1], -f64::MIN_POSITIVE / 100.0);
    let ws_budget = volas_core::test_support::ar7_tracked_budget();
    let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
    for fact in [InputFact::Bounded, InputFact::Finite] {
        let batch = ind::emv_pass_with(&high, &low, &volume, 1, Some(fact), &mut ws).unwrap();
        assert_eq!(batch[1].to_bits(), out[1].to_bits());
        crate::buf::drop_vec(batch, &mut ws);
    }
    drop(ws);
    volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
    let emv_k = crate::IndicatorKernel::EaseOfMovement { period: 1 };
    let prev = capture_words_with(emv_k.clone(), opt, &[&high[..1], &low[..1], &volume[..1]], 0).unwrap();
    assert_eq!(resume_one_with(emv_k, opt, &[&high, &low, &volume], 0, 1, &prev).unwrap().0, out[1]);
}

#[test]
fn swing_recovery_keeps_its_state_when_stepped_through_the_limit_ratio_overflow() {
    let open = [0.0, 0.0];
    let high = [0.0, 1e100];
    let low = [0.0, -1e100];
    let close = [0.0, 0.0];
    let limit = 1e-300;
    let asi_k = crate::IndicatorKernel::AccumulativeSwing { limit };
    let state = crate::raw::codec_test_support::capture_words(asi_k.clone(), &[&open[..1], &high[..1], &low[..1], &close[..1]], 0).unwrap();
    assert!(crate::raw::codec_test_support::resume_one(asi_k.clone(), &[&open, &high, &low, &close], 0, 2, &state).is_err());
    let (val, next) = crate::raw::codec_test_support::resume_one(asi_k.clone(), &[&open, &high, &low, &close], 0, 1, &state).unwrap();
    assert_eq!(val, 0.0);
    let fresh = crate::raw::codec_test_support::capture_words(asi_k, &[&open, &high, &low, &close], 0).unwrap();
    assert_eq!(next, fresh);
}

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
    data.iter().map(|&x| x * 2f64.powi(e)).collect()
}

fn same(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{what} row {i}: {g} != {w}");
    }
}

/// `base` scaled `degree` times by `2^e`, exactly.
fn raised(base: &[f64], e: i32, degree: i32) -> Vec<f64> {
    base.iter().map(|&b| (0..degree).fold(b, |v, _| v * 2f64.powi(e))).collect()
}

#[test]
fn the_hilbert_family_follows_its_prices_at_every_magnitude() {
    let opt = prop_options();
    let price = walk(300, 7);
    let pc = col(&price);
    let dcp0 = values(prod::ht_dcperiod(&pc, opt, &mut budget()).unwrap());
    let dcph0 = values(prod::ht_dcphase(&pc, opt, &mut budget()).unwrap());
    let tm0 = values(prod::ht_trendmode(&pc, opt, &mut budget()).unwrap());
    let (s0, l0) = prod::ht_sine(&pc, opt, &mut budget()).unwrap();
    let (s0, l0) = (values(s0), values(l0));
    let tl0 = values(prod::ht_trendline(&pc, opt, &mut budget()).unwrap());
    let (i0, q0) = prod::ht_phasor(&pc, opt, &mut budget()).unwrap();
    let (i0, q0) = (values(i0), values(q0));
    let (m0, f0) = prod::mama(&pc, 0.5, 0.05, opt, &mut budget()).unwrap();
    let (m0, f0) = (values(m0), values(f0));
    for e in [1016, 600, -600, -960] {
        let p = col(&scaled(&price, e));
        same(&format!("ht_dcperiod 2^{e}"), &values(prod::ht_dcperiod(&p, opt, &mut budget()).unwrap()), &dcp0);
        same(&format!("ht_dcphase 2^{e}"), &values(prod::ht_dcphase(&p, opt, &mut budget()).unwrap()), &dcph0);
        same(&format!("ht_trendmode 2^{e}"), &values(prod::ht_trendmode(&p, opt, &mut budget()).unwrap()), &tm0);
        let (s, l) = prod::ht_sine(&p, opt, &mut budget()).unwrap();
        same(&format!("ht_sine 2^{e}"), &values(s), &s0);
        same(&format!("ht_sine.lead 2^{e}"), &values(l), &l0);
        same(&format!("ht_trendline 2^{e}"), &values(prod::ht_trendline(&p, opt, &mut budget()).unwrap()), &raised(&tl0, e, 1));
        let (i, q) = prod::ht_phasor(&p, opt, &mut budget()).unwrap();
        same(&format!("ht_phasor.i 2^{e}"), &values(i), &raised(&i0, e, 1));
        same(&format!("ht_phasor.q 2^{e}"), &values(q), &raised(&q0, e, 1));
        let (m, f) = prod::mama(&p, 0.5, 0.05, opt, &mut budget()).unwrap();
        same(&format!("mama 2^{e}"), &values(m), &raised(&m0, e, 1));
        same(&format!("fama 2^{e}"), &values(f), &raised(&f0, e, 1));
    }
}

#[test]
fn a_hilbert_period_follows_prices_that_fall_by_hundreds_of_binades() {
    let opt = prop_options();
    let whole: Vec<f64> = walk(120, 5).iter().map(|x| x.round()).collect();
    let mut price = scaled(&whole, 700);
    price.extend([0.0; 1500]);
    let period = values(prod::ht_dcperiod(&col(&price), opt, &mut budget()).unwrap());
    assert!(period[32..].iter().all(|p| (6.0..=50.0).contains(p)), "{period:?}");
    same("ht_dcperiod falling", &values(prod::ht_dcperiod(&col(&scaled(&price, -600)), opt, &mut budget()).unwrap()), &period);
}

/// The rows `cut..` of a Hilbert line resumed from its state over `price[..cut]`.
fn ht_resumed(price: &[f64], cut: usize, line: ind::HilbertLine) -> Vec<f64> {
    let kernel = crate::IndicatorKernel::Hilbert { line, second: false };
    let st = crate::raw::codec_test_support::capture_words(kernel.clone(), &[&price[..cut]], 0).unwrap();
    crate::raw::codec_test_support::resume_batch(kernel, &[price], 0, cut, &st).unwrap().0
}

#[test]
fn a_hilbert_resume_across_a_change_of_magnitude_is_the_full_pass() {
    let opt = prop_options();
    let mut price = walk(400, 3);
    for x in &mut price[150..280] {
        *x *= 2f64.powi(-700);
    }
    let pc = col(&price);
    let full = values(prod::ht_dcperiod(&pc, opt, &mut budget()).unwrap());
    let full_tm = values(prod::ht_trendmode(&pc, opt, &mut budget()).unwrap());
    let full_mama = values(prod::mama(&pc, 0.5, 0.05, opt, &mut budget()).unwrap().0);
    assert!(full[200..280].iter().all(|x| x.is_finite() && *x >= 6.0));
    for cut in [100, 160, 220, 300, 399] {
        let tail = ht_resumed(&price, cut, ind::HilbertLine::DcPeriod);
        same(&format!("ht_dcperiod resumed at {cut}"), &tail, &full[cut..]);
        let tail = ht_resumed(&price, cut, ind::HilbertLine::TrendMode);
        same(&format!("ht_trendmode resumed at {cut}"), &tail, &full_tm[cut..]);
        let tail = ht_resumed(&price, cut, ind::HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 });
        same(&format!("mama resumed at {cut}"), &tail, &full_mama[cut..]);
    }
    let mut big = walk(200, 5);
    for x in &mut big[150..] {
        *x *= 2f64.powi(1010);
    }
    let period = values(prod::ht_dcperiod(&col(&big), opt, &mut budget()).unwrap());
    for cut in [150, 160] {
        let tail = ht_resumed(&big, cut, ind::HilbertLine::DcPeriod);
        same("ht_dcperiod resumed across lowering", &tail, &period[cut..]);
    }
}

#[test]
fn tas_zero_constants_follow_the_price_scale() {
    let opt = prop_options();
    let close = walk(200, 11);
    let high: Vec<f64> = close.iter().map(|x| x + 1.0).collect();
    let low: Vec<f64> = close.iter().map(|x| x - 1.5).collect();
    let open: Vec<f64> = close.iter().zip(&low).map(|(c, l)| (c + l) / 2.0).collect();
    let (hc0, lc0, cc0, oc0) = (col(&high), col(&low), col(&close), col(&open));
    let bop0 = values(prod::bop(&oc0, &hc0, &lc0, &cc0, opt, &mut budget()).unwrap());
    let adx0 = values(prod::adx(&hc0, &lc0, &cc0, 14, opt, &mut budget()).unwrap());
    let dx0 = values(prod::dx(&hc0, &lc0, &cc0, 14, opt, &mut budget()).unwrap());
    let pdi0 = values(prod::plus_di(&hc0, &lc0, &cc0, 14, opt, &mut budget()).unwrap());
    let uo0 = values(prod::ultosc(&hc0, &lc0, &cc0, 7, 14, 28, 0, opt, &mut budget()).unwrap());
    let kama0 = values(prod::kama(&cc0, 10, 0, opt, &mut budget()).unwrap());
    let ab0 = values(prod::accbands_upper(&hc0, &lc0, 20, 0, opt, &mut budget()).unwrap());
    for e in [-300, -600, -960] {
        let (h, l, c, o) = (col(&scaled(&high, e)), col(&scaled(&low, e)), col(&scaled(&close, e)), col(&scaled(&open, e)));
        same(&format!("bop 2^{e}"), &values(prod::bop(&o, &h, &l, &c, opt, &mut budget()).unwrap()), &bop0);
        same(&format!("adx 2^{e}"), &values(prod::adx(&h, &l, &c, 14, opt, &mut budget()).unwrap()), &adx0);
        same(&format!("dx 2^{e}"), &values(prod::dx(&h, &l, &c, 14, opt, &mut budget()).unwrap()), &dx0);
        same(&format!("plus_di 2^{e}"), &values(prod::plus_di(&h, &l, &c, 14, opt, &mut budget()).unwrap()), &pdi0);
        same(&format!("ultosc 2^{e}"), &values(prod::ultosc(&h, &l, &c, 7, 14, 28, 0, opt, &mut budget()).unwrap()), &uo0);
        same(&format!("kama 2^{e}"), &values(prod::kama(&c, 10, 0, opt, &mut budget()).unwrap()), &raised(&kama0, e, 1));
        same(&format!("accbands 2^{e}"), &values(prod::accbands_upper(&h, &l, 20, 0, opt, &mut budget()).unwrap()), &raised(&ab0, e, 1));
    }
}

#[test]
fn the_ema_family_near_the_largest_float_is_its_own_scaled() {
    let opt = prop_options();
    let close = walk(200, 13);
    let e = 1016;
    let c0 = col(&close);
    let c = col(&scaled(&close, e));
    same("ema", &values(crate::kernels::ema_seeded(&c, 10, opt, &mut budget()).unwrap()), &raised(&values(crate::kernels::ema_seeded(&c0, 10, opt, &mut budget()).unwrap()), e, 1));
    same("smma", &values(crate::kernels::wilder(&c, 10, opt, &mut budget()).unwrap()), &raised(&values(crate::kernels::wilder(&c0, 10, opt, &mut budget()).unwrap()), e, 1));
    same("dema", &values(prod::dema(&c, 10, opt, &mut budget()).unwrap()), &raised(&values(prod::dema(&c0, 10, opt, &mut budget()).unwrap()), e, 1));
    same("tema", &values(prod::tema(&c, 10, opt, &mut budget()).unwrap()), &raised(&values(prod::tema(&c0, 10, opt, &mut budget()).unwrap()), e, 1));
    same("t3", &values(prod::t3(&c, 5, 0.7, opt, &mut budget()).unwrap()), &raised(&values(prod::t3(&c0, 5, 0.7, opt, &mut budget()).unwrap()), e, 1));
    same("trix", &values(prod::trix(&c, 9, opt, &mut budget()).unwrap()), &values(prod::trix(&c0, 9, opt, &mut budget()).unwrap()));
    let swing = [f64::MAX, -f64::MAX, f64::MAX, -f64::MAX];
    let sc = col(&swing);
    assert_eq!(values(crate::kernels::ema_seeded(&sc, 1, opt, &mut budget()).unwrap()), swing);
    let got = values(crate::kernels::ema_seeded(&sc, 3, opt, &mut budget()).unwrap());
    let low = |x: f64| x * 2f64.powi(-64);
    let seed = f64::MAX / 3.0;
    assert_eq!(got[2], seed);
    assert_eq!(got[3], ((low(-f64::MAX) - low(seed)) * 0.5 + low(seed)) * 2f64.powi(64));
}

#[test]
fn a_running_total_passes_the_range_and_comes_back() {
    let opt = prop_options();
    let v = 2f64.powi(1022);
    let real = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0];
    let volume = [v; 7];
    let got = values(prod::obv(&col(&real), &col(&volume), opt, &mut budget()).unwrap());
    assert_eq!(&got[..3], &[v, 2.0 * v, 3.0 * v]);
    assert_eq!(got[3], f64::INFINITY);
    assert_eq!(&got[4..], &[3.0 * v, 2.0 * v, v]);
    let obv_k = crate::IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Obv);
    let state = crate::raw::codec_test_support::capture_words(obv_k.clone(), &[&real[..4], &volume[..4]], 0).unwrap();
    let (tail, _) = crate::raw::codec_test_support::resume_batch(obv_k.clone(), &[&real, &volume], 0, 4, &state).unwrap();
    same("obv resumed past the range", &tail, &got[4..]);
    let tiny = volume.map(|_| 3e-321);
    let got = values(prod::obv(&col(&real), &col(&tiny), opt, &mut budget()).unwrap());
    assert_eq!(got[2], 3.0 * tiny[0]);
    let state = crate::raw::codec_test_support::capture_words(obv_k.clone(), &[&real[..4], &tiny[..4]], 0).unwrap();
    let (tail, _) = crate::raw::codec_test_support::resume_batch(obv_k, &[&real, &tiny], 0, 4, &state).unwrap();
    same("obv of tiny volumes resumed", &tail, &got[4..]);
}

#[test]
fn a_trima_state_is_three_slides_whatever_the_period() {
    let opt = prop_options();
    let mut data = walk(400, 17);
    data[..3].fill(f64::NAN); // a leading-NaN warm-up
    data[150] = f64::NAN; // and a missing row
    data[151] = f64::INFINITY;
    let dc = col(&data);
    let spill = volas_numeric::SpillBudget::new(1 << 20);
    let len2 = capture_average_steps(&ind::MaStage::new(2, 5).unwrap(), 10, 0, |j| data[j], &spill).unwrap().len();
    for period in [1, 2, 7, 30, 101] {
        let full = values(prod::trima(&dc, period, 0, opt, &mut budget()).unwrap());
        let stage = ind::MaStage::new(period, 5).unwrap();
        if period > 1 {
            assert_eq!(capture_average_steps(&stage, 10, 0, |j| data[j], &spill).unwrap().len(), len2, "period {period}");
        }
        let k = crate::IndicatorKernel::MovingAverage(stage);
        let mut prev = capture_words_with(k.clone(), opt, &[&data[..10]], 0).unwrap();
        let tail: Vec<f64> = (10..data.len()).map(|row| {
            let (v, next) = resume_one_with(k.clone(), opt, &[&data], 0, row, &prev).unwrap();
            prev = next;
            v
        }).collect();
        same(&format!("trima:{period} stepped"), &tail, &full[10..]);
    }
}

#[test]
fn a_trima_of_wildly_mixed_magnitudes_steps_as_its_full_pass() {
    let opt = prop_options();
    let mut seed = 99u64;
    let data: Vec<f64> = (0..300).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let e = ((seed >> 20) % 600) as i32 - 300;
        let sign = if (seed >> 7) & 1 == 0 { 1.0 } else { -1.0 };
        sign * 10f64.powi(e)
    }).collect();
    let dc = col(&data);
    for period in [4, 5, 9, 16] {
        let full = values(prod::trima(&dc, period, 0, opt, &mut budget()).unwrap());
        let k = crate::IndicatorKernel::MovingAverage(ind::MaStage::new(period, 5).unwrap());
        let mut prev = capture_words_with(k.clone(), opt, &[&data[..0]], 0).unwrap();
        let stepped: Vec<f64> = (0..data.len()).map(|row| {
            let (v, next) = resume_one_with(k.clone(), opt, &[&data], 0, row, &prev).unwrap();
            prev = next;
            v
        }).collect();
        same(&format!("trima:{period} of mixed magnitudes"), &stepped, &full);
    }
}

#[test]
fn bars_at_the_extremes_of_the_range_are_numbers() {
    let opt = prop_options();
    let m = f64::MAX;
    let (o, h, l, c, v) = (col(&[-m; 3]), col(&[m; 3]), col(&[-m; 3]), col(&[m; 3]), col(&[2.0; 3]));
    assert_eq!(values(prod::iii(&h, &l, &c, &v, 0, opt, &mut budget()).unwrap()), vec![2.0; 3]);
    assert_eq!(values(prod::wvad(&o, &h, &l, &c, &v, 2, 0, opt, &mut budget()).unwrap())[2], 4.0);
    let swing: Vec<f64> = (0..6).map(|i| if i % 2 == 0 { m } else { -m }).collect();
    let sc = col(&swing);
    let cci = values(prod::cci(&sc, &sc, &sc, 2, 0, opt, &mut budget()).unwrap());
    assert!(cci[1..].iter().all(|x| (x.abs() - 200.0 / 3.0).abs() < 1e-9), "{cci:?}");
    let (hi, lo) = (col(&[m * 0.6; 3]), col(&[m * 0.55; 3]));
    let upper = values(prod::accbands_upper(&hi, &lo, 1, 0, opt, &mut budget()).unwrap());
    let want = 0.6 * (1.0 + 4.0 * (0.05 / 1.15));
    assert!(upper.iter().all(|x| (x / m - want).abs() < 1e-12), "{upper:?}");
}
