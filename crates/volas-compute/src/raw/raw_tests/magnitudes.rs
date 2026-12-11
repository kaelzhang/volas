//! Kernels whose arithmetic leaves the `f64` range on the way to a result that is a
//! number: the Hilbert transform's second-degree discriminator, TA-Lib's absolute zero
//! constants, the EMA family's seeds and steps near `1.8e308`, running totals that pass
//! the range and come back — and TRIMA's state, which is three slides whatever the
//! period. Every result is the unscaled one scaled exactly by the kernel's degree, and
//! every resume continues it bit for bit.

use crate::raw::indicators as ind;

#[test]
fn swma_averages_four_finite_prices_even_when_doubling_overflows() {
    for x in [f64::MAX, -f64::MAX] {
        let input = [x, x, x, x, -x, -x, -x, -x, f64::INFINITY, x, x, x, x];
        let out = ind::swma(&input);
        assert!(out[..3].iter().all(|x| x.is_nan()));
        assert_eq!(out[3], x);
        assert_eq!(out[5], 0.0);
        assert_eq!(out[7], -x);
        assert!(out[8..12].iter().all(|x| x.is_nan()));
        assert_eq!(out[12], x);
    }
}

#[test]
fn intraday_intensity_recovers_flow_when_the_close_location_quotient_overflows() {
    let high = [f64::MIN_POSITIVE];
    let low = [0.0];
    let close = [2f64.powi(20)];
    for (volume, want) in [(2f64.powi(-20), 2f64.powi(1023)), (-2f64.powi(-20), -2f64.powi(1023)), (0.0, 0.0), (1.0, f64::INFINITY)] {
        assert_eq!(ind::iii(&high, &low, &close, &[volume]), [want], "{volume}");
    }
    // Both dividing the close location and dividing the volume overflow.
    // Their product is still normal before division.
    assert_eq!(ind::iii(&[f64::from_bits(1)], &low, &[2f64.powi(-40)], &[2f64.powi(-40)]), [2f64.powi(995)]);
    // The unfitted close location overflows too. The positive range still
    // needs its original subnormal bits, so restore only the location's scale.
    assert_eq!(ind::iii(&[f64::from_bits(2)], &low, &[2f64.powi(1023)], &[f64::from_bits(1)]), [2f64.powi(1023)]);
    assert_eq!(ind::iii(&[4.0 * f64::MIN_POSITIVE], &low, &close, &[2f64.powi(-20)]), [2f64.powi(1021)]);

    // In the same batch, unscaled quotients would produce either infinity or,
    // at zero volume, NaN. Both need the bounded magnitude recovery.
    let mut volumes = [2f64.powi(-20); 11];
    volumes[1] = 0.0;
    let mut expected = [2f64.powi(1023); 11];
    expected[1] = 0.0;
    assert_eq!(ind::iii(&[high[0]; 11], &[0.0; 11], &[close[0]; 11], &volumes), expected);
}

#[test]
fn close_location_flows_keep_their_subnormal_price_differences() {
    let tiny = f64::from_bits(1);
    let [high, low, close, volume] = [[4.0 * tiny], [0.0], [tiny], [1.0]];
    assert_eq!(ind::iii(&high, &low, &close, &volume), [-0.5]);
    assert_eq!(ind::ad(&high, &low, &close, &volume), [-0.5]);
    assert_eq!(ind::cmf(&high, &low, &close, &volume, 1, 0), [-0.5]);
}

#[test]
fn accumulation_distribution_recovers_a_finite_flow_from_a_tiny_range() {
    assert_eq!(ind::ad(&[f64::MIN_POSITIVE], &[0.0], &[2f64.powi(20)], &[2f64.powi(-20)]), [2f64.powi(1023)]);
    let high = [f64::MIN_POSITIVE, 2.0];
    let low = [0.0, 0.0];
    let close = [2f64.powi(20), 1.0];
    let volume = [2f64.powi(-20), 1.0];
    assert_eq!(ind::cmf(&high, &low, &close, &volume, 2, 0)[1], 2f64.powi(1023) / (1.0 + volume[0]));
}

#[test]
fn wvad_recovers_a_finite_flow_from_a_tiny_range() {
    assert_eq!(ind::wvad(&[0.0], &[f64::MIN_POSITIVE], &[0.0], &[2f64.powi(20)], &[2f64.powi(-20)], 1, 0), [2f64.powi(1022)]);
    assert_eq!(ind::wvad(&[0.0], &[4.0 * f64::MIN_POSITIVE], &[0.0], &[2f64.powi(20)], &[2f64.powi(-20)], 1, 0), [2f64.powi(1020)]);
    let extreme = 2f64.powi(1023);
    assert_eq!(ind::wvad(&[-extreme], &[f64::from_bits(3)], &[0.0], &[extreme], &[f64::from_bits(1)], 1, 0), [(extreme / 3.0) * 2.0]);
}

#[test]
fn wvad_keeps_the_smallest_close_open_difference() {
    use volas_core::missing::InputFact;

    let tiny = f64::from_bits(1);
    let [open, high, low, close, volume] = [[0.0], [4.0 * tiny], [0.0], [tiny], [1.0]];
    let want = 0.25;
    let batch = ind::wvad(&open, &high, &low, &close, &volume, 1, 0);
    assert_eq!(batch, [want]);
    let admitted = ind::wvad_pass_with(&open, &high, &low, &close, &volume, 1, 0, Some(InputFact::Bounded), &mut ());
    assert_eq!(admitted, [want]);
    let state = ind::wvad_state(&[], &[], &[], &[], &[], 1, 0).unwrap();
    let mut next = state.clone();
    assert_eq!(ind::wvad_step(&open, &high, &low, &close, &volume, 1, 0, &state, &mut next), Some(want));
}

#[test]
fn price_volume_trend_recovers_a_finite_flow_from_a_tiny_previous_close() {
    let close = [f64::MIN_POSITIVE, 2f64.powi(20)];
    let volume = [1.0, 2f64.powi(-20)];
    let expected = 2f64.powi(1022);
    assert_eq!(ind::pvt(&close, &volume), [0.0, expected]);
    let codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Pvt),
        volas_core::IndicatorOptions::default(),
    )
    .unwrap();
    let ws = super::test_ws(1 << 14);
    let (cc, vc) = (volas_core::Column::f64(close.to_vec()), volas_core::Column::f64(volume.to_vec()));
    let mut state = codec.capture(&[&cc, &vc], 0, 0..1, &ws).unwrap();
    assert_eq!(
        codec.advance_row(&mut state, 1, &[Some(close[1]), Some(volume[1])], volas_core::Clock::Observations, &ws).unwrap(),
        crate::resume::StepOutcome::Value(Some(expected)),
    );
}

#[test]
fn volume_indices_recover_a_finite_value_even_when_the_growth_factor_overflows() {
    let close = volas_core::Column::f64(vec![1.0, 2f64.powi(-52), 2f64.powi(1000)]);
    let expected = [1000.0, 1000.0 * 2f64.powi(-52), 1000.0 * 2f64.powi(1000)];
    let opts = volas_core::IndicatorOptions::default();
    let mut b = volas_core::MemoryBudget::host_default();
    assert_eq!(super::col_to_f64(crate::indicators::nvi(&close, &volas_core::Column::f64(vec![3.0, 2.0, 1.0]), opts, &mut b).unwrap()), expected);
    assert_eq!(super::col_to_f64(crate::indicators::pvi(&close, &volas_core::Column::f64(vec![1.0, 2.0, 3.0]), opts, &mut b).unwrap()), expected);
}

#[test]
fn volume_indices_keep_empty_series_and_recover_opposite_extreme_closes() {
    let close = volas_core::Column::f64(vec![f64::MAX, -f64::MAX]);
    let empty = volas_core::Column::f64(vec![]);
    let opts = volas_core::IndicatorOptions::default();
    let mut b = volas_core::MemoryBudget::host_default();
    assert!(crate::indicators::nvi(&empty, &empty, opts, &mut b).unwrap().is_empty());
    assert!(crate::indicators::pvi(&empty, &empty, opts, &mut b).unwrap().is_empty());
    assert_eq!(super::col_to_f64(crate::indicators::nvi(&close, &volas_core::Column::f64(vec![2.0, 1.0]), opts, &mut b).unwrap()), [1000.0, -1000.0]);
    assert_eq!(super::col_to_f64(crate::indicators::pvi(&close, &volas_core::Column::f64(vec![1.0, 2.0]), opts, &mut b).unwrap()), [1000.0, -1000.0]);
}

#[test]
fn swing_index_recovers_a_finite_update_when_the_limit_ratio_overflows() {
    let price = [0.0, 2f64.powi(-100)];
    let high = [0.0, 2f64.powi(100)];
    let low = [0.0, 0.0];
    let limit = f64::from_bits(1);
    assert_eq!(ind::asi(&price, &high, &low, &price, limit), [0.0, 50.0 * 2f64.powi(974)]);
}

#[test]
fn zero_beta_stays_zero_when_the_ratio_of_return_scales_overflows() {
    let x = [16.0, 4.0, 4.0, 7.0];
    let prior = 2f64.powi(-1000);
    let y = [prior, prior, 2f64.powi(23), 2f64.powi(23)];
    // The x returns are [-0.75, 0.0, 0.75]. The only nonzero y return is
    // on the middle row, where the centered x return is exactly zero.
    assert_eq!(ind::beta(&x, &y, 3, 0)[3], 0.0);
}

#[test]
fn williams_percent_r_does_not_overflow_the_range_reciprocal() {
    let high = f64::MIN_POSITIVE;
    assert_eq!(ind::willr(&[high], &[0.0], &[high / 2.0], 1), [-50.0]);
}

#[test]
fn ease_of_movement_keeps_the_subnormal_flow_of_a_tiny_nonflat_bar() {
    use volas_core::missing::InputFact;

    let high = [1.0, f64::MIN_POSITIVE];
    let low = [1.0, 0.0];
    let volume = [1.0, 1e10];
    let out = ind::emv(&high, &low, &volume, 1, 0);
    assert_eq!(out[1], -f64::MIN_POSITIVE / 100.0);
    for fact in [InputFact::Bounded, InputFact::Finite] {
        let batch = ind::emv_pass_with(&high, &low, &volume, 1, 0, Some(fact), &mut ());
        assert_eq!(batch[1].to_bits(), out[1].to_bits());
    }
    let prev = ind::emv_state(&high[..1], &low[..1], &volume[..1], 1, 0).unwrap();
    let mut next = vec![0.0; prev.len()];
    assert_eq!(ind::emv_step(&high, &low, &volume, 1, 1, &prev, &mut next), Some(out[1]));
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
    let price = walk(300, 7);
    for e in [1016, 600, -600, -960] {
        let p = scaled(&price, e);
        same(&format!("ht_dcperiod 2^{e}"), &ind::ht_dcperiod(&p), &ind::ht_dcperiod(&price));
        same(&format!("ht_dcphase 2^{e}"), &ind::ht_dcphase(&p), &ind::ht_dcphase(&price));
        same(&format!("ht_trendmode 2^{e}"), &ind::ht_trendmode(&p), &ind::ht_trendmode(&price));
        let (s, l) = ind::ht_sine(&p);
        let (s0, l0) = ind::ht_sine(&price);
        same(&format!("ht_sine 2^{e}"), &s, &s0);
        same(&format!("ht_sine.lead 2^{e}"), &l, &l0);
        same(&format!("ht_trendline 2^{e}"), &ind::ht_trendline(&p), &raised(&ind::ht_trendline(&price), e, 1));
        let (i, q) = ind::ht_phasor(&p);
        let (i0, q0) = ind::ht_phasor(&price);
        same(&format!("ht_phasor.i 2^{e}"), &i, &raised(&i0, e, 1));
        same(&format!("ht_phasor.q 2^{e}"), &q, &raised(&q0, e, 1));
        let (m, f) = ind::mama(&p, 0.5, 0.05);
        let (m0, f0) = ind::mama(&price, 0.5, 0.05);
        same(&format!("mama 2^{e}"), &m, &raised(&m0, e, 1));
        same(&format!("fama 2^{e}"), &f, &raised(&f0, e, 1));
    }
}

#[test]
fn a_hilbert_period_follows_prices_that_fall_by_hundreds_of_binades() {
    // whole prices near `2⁷⁰⁰` (exact sums), then flat zero ones: the transform's terms
    // decay through hundreds of binades, and the discriminator's carried `re` / `im`,
    // which cannot be raised all the way back at once, come down by steps
    let whole: Vec<f64> = walk(120, 5).iter().map(|x| x.round()).collect();
    let mut price = scaled(&whole, 700);
    price.extend([0.0; 1500]);
    let period = ind::ht_dcperiod(&price);
    assert!(period[32..].iter().all(|p| (6.0..=50.0).contains(p)), "{period:?}");
    // the period of the scaled-down prices is the same, bit for bit
    same("ht_dcperiod falling", &ind::ht_dcperiod(&scaled(&price, -600)), &period);
}

/// The rows `cut..` of a Hilbert line resumed from its state over `price[..cut]`.
fn ht_resumed(price: &[f64], cut: usize, line: ind::HilbertLine) -> Vec<f64> {
    let kernel = crate::IndicatorKernel::Hilbert { line, second: false };
    let st = crate::raw::codec_test_support::capture_words(kernel.clone(), &[&price[..cut]], 0).unwrap();
    crate::raw::codec_test_support::resume_batch(kernel, &[price], 0, cut, &st).unwrap().0
}

#[test]
fn a_hilbert_resume_across_a_change_of_magnitude_is_the_full_pass() {
    let mut price = walk(400, 3);
    for x in &mut price[150..280] {
        *x *= 2f64.powi(-700);
    }
    let full = ind::ht_dcperiod(&price);
    assert!(full[200..280].iter().all(|x| x.is_finite() && *x >= 6.0));
    for cut in [100, 160, 220, 300, 399] {
        let tail = ht_resumed(&price, cut, ind::HilbertLine::DcPeriod);
        same(&format!("ht_dcperiod resumed at {cut}"), &tail, &full[cut..]);
        let tail = ht_resumed(&price, cut, ind::HilbertLine::TrendMode);
        same(&format!("ht_trendmode resumed at {cut}"), &tail, &ind::ht_trendmode(&price)[cut..]);
        let tail = ht_resumed(&price, cut, ind::HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 });
        same(&format!("mama resumed at {cut}"), &tail, &ind::mama(&price, 0.5, 0.05).0[cut..]);
    }
    let mut big = walk(200, 5);
    for x in &mut big[150..] {
        *x *= 2f64.powi(1010);
    }
    let period = ind::ht_dcperiod(&big);
    for cut in [150, 160] {
        let tail = ht_resumed(&big, cut, ind::HilbertLine::DcPeriod);
        same("ht_dcperiod resumed across lowering", &tail, &period[cut..]);
    }
}

#[test]
fn tas_zero_constants_follow_the_price_scale() {
    let close = walk(200, 11);
    let high: Vec<f64> = close.iter().map(|x| x + 1.0).collect();
    let low: Vec<f64> = close.iter().map(|x| x - 1.5).collect();
    let open: Vec<f64> = close.iter().zip(&low).map(|(c, l)| (c + l) / 2.0).collect();
    for e in [-300, -600, -960] {
        let (h, l, c, o) = (scaled(&high, e), scaled(&low, e), scaled(&close, e), scaled(&open, e));
        same(&format!("bop 2^{e}"), &ind::bop(&o, &h, &l, &c), &ind::bop(&open, &high, &low, &close));
        same(&format!("adx 2^{e}"), &ind::adx(&h, &l, &c, 14), &ind::adx(&high, &low, &close, 14));
        same(&format!("dx 2^{e}"), &ind::dx(&h, &l, &c, 14), &ind::dx(&high, &low, &close, 14));
        same(&format!("plus_di 2^{e}"), &ind::plus_di(&h, &l, &c, 14), &ind::plus_di(&high, &low, &close, 14));
        same(&format!("ultosc 2^{e}"), &ind::ultosc(&h, &l, &c, 7, 14, 28, 0), &ind::ultosc(&high, &low, &close, 7, 14, 28, 0));
        same(&format!("kama 2^{e}"), &ind::kama(&c, 10, 0), &raised(&ind::kama(&close, 10, 0), e, 1));
        same(&format!("accbands 2^{e}"), &ind::accbands_upper(&h, &l, 20, 0), &raised(&ind::accbands_upper(&high, &low, 20, 0), e, 1));
    }
}

#[test]
fn the_ema_family_near_the_largest_float_is_its_own_scaled() {
    let close = walk(200, 13);
    // prices up to about 1.2e308: a seed's sum, `3·e1` and `x − prev` pass the range
    let e = 1016;
    let c = scaled(&close, e);
    same("ema", &ind::ema(&c, 10), &raised(&ind::ema(&close, 10), e, 1));
    same("smma", &ind::smma(&c, 10), &raised(&ind::smma(&close, 10), e, 1));
    same("dema", &ind::dema(&c, 10), &raised(&ind::dema(&close, 10), e, 1));
    same("tema", &ind::tema(&c, 10), &raised(&ind::tema(&close, 10), e, 1));
    same("t3", &ind::t3(&c, 5, 0.7), &raised(&ind::t3(&close, 5, 0.7), e, 1));
    same("trix", &ind::trix(&c, 9), &ind::trix(&close, 9));
    // an EMA step between opposite extremes: `x − prev` overflows, the average does not
    let swing = [f64::MAX, -f64::MAX, f64::MAX, -f64::MAX];
    assert_eq!(ind::ema(&swing, 1), swing);
    let got = ind::ema(&swing, 3);
    // the seed `(MAX − MAX + MAX)/3`, then the step to `−MAX` in a range that holds it
    let low = |x: f64| x * 2f64.powi(-64);
    let seed = f64::MAX / 3.0;
    assert_eq!(got[2], seed);
    assert_eq!(got[3], ((low(-f64::MAX) - low(seed)) * 0.5 + low(seed)) * 2f64.powi(64));
}

#[test]
fn a_running_total_passes_the_range_and_comes_back() {
    let v = 2f64.powi(1022);
    let real = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0];
    let volume = [v; 7];
    let got = ind::obv(&real, &volume);
    assert_eq!(&got[..3], &[v, 2.0 * v, 3.0 * v]);
    assert_eq!(got[3], f64::INFINITY);
    assert_eq!(&got[4..], &[3.0 * v, 2.0 * v, v]);
    let obv_k = crate::IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Obv);
    let state = crate::raw::codec_test_support::capture_words(obv_k.clone(), &[&real[..4], &volume[..4]], 0).unwrap();
    let (tail, _) = crate::raw::codec_test_support::resume_batch(obv_k.clone(), &[&real, &volume], 0, 4, &state).unwrap();
    same("obv resumed past the range", &tail, &got[4..]);
    let tiny = volume.map(|_| 3e-321);
    let got = ind::obv(&real, &tiny);
    assert_eq!(got[2], 3.0 * tiny[0]);
    let state = crate::raw::codec_test_support::capture_words(obv_k.clone(), &[&real[..4], &tiny[..4]], 0).unwrap();
    let (tail, _) = crate::raw::codec_test_support::resume_batch(obv_k, &[&real, &tiny], 0, 4, &state).unwrap();
    same("obv of tiny volumes resumed", &tail, &got[4..]);
}

#[test]
fn a_trima_state_is_three_slides_whatever_the_period() {
    let mut data = walk(400, 17);
    data[..3].fill(f64::NAN); // a leading-NaN warm-up
    data[150] = f64::NAN; // and a missing row
    data[151] = f64::INFINITY;
    for period in [1, 2, 7, 30, 101] {
        let full = ind::trima(&data, period, 0);
        let state = ind::trima_state(&data[..10], period, 0).unwrap();
        if period > 1 {
            // (a period of 1 is the input itself)
            assert_eq!(state.len(), ind::trima_state(&data[..10], 2, 0).unwrap().len(), "period {period}");
        }
        let (mut prev, mut next) = (state.clone(), state);
        let tail: Vec<f64> = (10..data.len()).map(|row| {
            let v = ind::trima_step(&data, period, row, &prev, &mut next).unwrap();
            std::mem::swap(&mut prev, &mut next);
            v
        }).collect();
        same(&format!("trima:{period} stepped"), &tail, &full[10..]);
    }
}

#[test]
fn a_trima_of_wildly_mixed_magnitudes_steps_as_its_full_pass() {
    // inner means of every magnitude, so the outer window's exact sum goes inexact and
    // is re-summed from the inner means its rows give — the first ones still warming up
    let mut seed = 99u64;
    let data: Vec<f64> = (0..300).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let e = ((seed >> 20) % 600) as i32 - 300;
        let sign = if (seed >> 7) & 1 == 0 { 1.0 } else { -1.0 };
        sign * 10f64.powi(e)
    }).collect();
    for period in [4, 5, 9, 16] {
        let full = ind::trima(&data, period, 0);
        let mut prev = ind::trima_state(&data[..0], period, 0).unwrap();
        let mut next = prev.clone();
        let stepped: Vec<f64> = (0..data.len()).map(|row| {
            let v = ind::trima_step(&data, period, row, &prev, &mut next).unwrap();
            std::mem::swap(&mut prev, &mut next);
            v
        }).collect();
        same(&format!("trima:{period} of mixed magnitudes"), &stepped, &full);
    }
}

#[test]
fn bars_at_the_extremes_of_the_range_are_numbers() {
    let m = f64::MAX;
    // a bar from −MAX to MAX that closes at MAX: its range and close location overflow,
    // its flow per unit of volume is 1
    let (o, h, l, c, v) = ([-m; 3], [m; 3], [-m; 3], [m; 3], [2.0; 3]);
    assert_eq!(ind::iii(&h, &l, &c, &v), vec![2.0; 3]);
    assert_eq!(ind::wvad(&o, &h, &l, &c, &v, 2, 0)[2], 4.0);
    // typical prices alternating ±MAX: their deviations from a zero mean sum past the range
    let swing: Vec<f64> = (0..6).map(|i| if i % 2 == 0 { m } else { -m }).collect();
    let cci = ind::cci(&swing, &swing, &swing, 2, 0);
    assert!(cci[1..].iter().all(|x| (x.abs() - 200.0 / 3.0).abs() < 1e-9), "{cci:?}");
    // prices near MAX of one sign: `high + low` overflows, the band edge does not
    let (hi, lo) = ([m * 0.6; 3], [m * 0.55; 3]);
    let upper = ind::accbands_upper(&hi, &lo, 1, 0);
    let want = 0.6 * (1.0 + 4.0 * (0.05 / 1.15));
    assert!(upper.iter().all(|x| (x / m - want).abs() < 1e-12), "{upper:?}");
}
