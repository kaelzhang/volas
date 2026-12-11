//! Exact differences from local price midpoints, typical prices, and sliding means.
//! Each test pins one narrow-range or cancellation case with hand-built data and
//! verifies bitwise parity across batch, bounded, captured-state, and step paths.

use crate::indicators as prod;
use crate::raw::codec_test_support::{capture_words, column_values, resume_one};
use crate::raw::indicators as ind;
use crate::raw::indicators::test_support::{budget, col, prop_options, values};
use crate::IndicatorKernel;
use volas_core::missing::InputFact;

fn cci_prod(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    values(prod::cci(&col(high), &col(low), &col(close), period, origin, prop_options(), &mut budget()).unwrap())
}

fn mfi_prod(high: &[f64], low: &[f64], close: &[f64], volume: &[f64], period: usize, origin: usize) -> Vec<f64> {
    values(prod::mfi(&col(high), &col(low), &col(close), &col(volume), period, origin, prop_options(), &mut budget()).unwrap())
}

fn emv_prod(high: &[f64], low: &[f64], volume: &[f64], period: usize, origin: usize) -> Vec<f64> {
    values(prod::emv(&col(high), &col(low), &col(volume), period, origin, prop_options(), &mut budget()).unwrap())
}

fn dkx_prod(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize) -> Vec<f64> {
    values(prod::dkx(&col(open), &col(high), &col(low), &col(close), origin, prop_options(), &mut budget()).unwrap())
}

fn dkx_ma_prod(open: &[f64], high: &[f64], low: &[f64], close: &[f64], ma: usize, origin: usize) -> Vec<f64> {
    values(prod::dkx_ma(&col(open), &col(high), &col(low), &col(close), ma, origin, prop_options(), &mut budget()).unwrap())
}

fn assert_bits_eq(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        if want.is_nan() {
            assert!(got.is_nan(), "{label}[{i}]: expected NaN, got {got}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{label}[{i}]: got {got} != {want}");
        }
    }
}

#[test]
fn dense_squeeze_momentum_retains_the_periodic_anchor_bits() {
    let close: Vec<_> = (0..12).map(|row| 100.0 + f64::from(row * 11 % 17) * 0.125).collect();
    let high: Vec<_> = close.iter().map(|value| value + 1.0).collect();
    let low: Vec<_> = close.iter().map(|value| value - 1.0).collect();
    let out = super::ttm_squeeze_momentum_f64(&high, &low, &close, 3, 0);
    assert_eq!(out[4].to_bits(), 0x3fc8_71c7_1c71_c71c);
    assert_eq!(out[7].to_bits(), 0x3fd3_aaaa_aaaa_aaac);
}

#[test]
fn squeeze_momentum_uses_the_same_residual_fit_after_compacting_missing_rows() {
    use crate::indicators::ttm_squeeze_momentum;
    use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, Validity};

    let prices: Vec<_> = (0..64).map(|row| 100.0 + (f64::from(row) * 0.3).sin() * 2.0).collect();
    let bar = |offset, start: usize| {
        let values: Vec<_> = prices[start..].iter().map(|value| value + offset).collect();
        let valid = Validity::from_valid_iter(values.len(), (start..prices.len()).map(|row| row != 3 && row != 31)).unwrap();
        Column::f64_with(values, valid).unwrap()
    };
    for clock in [Clock::Observations, Clock::Positions] {
        let options = IndicatorOptions { window_clock: clock, ..Default::default() };
        let compute = |start| ttm_squeeze_momentum(&bar(1.0, start), &bar(-1.0, start), &bar(0.0, start),
            3, start, options, &mut MemoryBudget::host_default()).unwrap();
        let full = compute(0);
        for from in [25, 31, 35] {
            let suffix = compute(from);
            let lookback = 4 + usize::from(from == 31);
            for row in lookback..suffix.len() {
                assert_eq!(suffix.is_valid(row), full.is_valid(from + row), "{clock:?}, row {}", from + row);
                if suffix.is_valid(row) {
                    assert_eq!(suffix.get_f64(row).to_bits(), full.get_f64(from + row).to_bits(),
                        "{clock:?}, row {}", from + row);
                }
            }
        }
    }
}

#[test]
fn smi_preserves_midpoint_residual_on_one_ulp_range() {
    use crate::raw::codec_test_support::{capture_words, column_values, resume_batch};
    let low = 1.0_f64;
    let high = low.next_up();
    let highs = [high; 8];
    let lows = [low; 8];

    for (close_val, expected) in [(high, 100.0_f64), (low, -100.0_f64)] {
        let closes = [close_val; 8];
        for (d, signal) in [(1, None), (3, None), (1, Some(3))] {
            let smi_k = crate::IndicatorKernel::StochasticMomentum { period: 1, smoothing: d, signal };
            let full = column_values(smi_k.clone(), &[&highs, &lows, &closes], 0).unwrap();
            assert_eq!(full[7], expected, "close={close_val} d={d} signal={signal:?}");

            let split = 4;
            let state = capture_words(smi_k.clone(), &[&highs[..split], &lows[..split], &closes[..split]], 0).unwrap();
            let (resumed, _) = resume_batch(smi_k, &[&highs, &lows, &closes], 0, split, &state).unwrap();
            assert_bits_eq("smi resumed vs full", &resumed, &full[split..]);
        }
    }
}

#[test]
fn smi_preserves_opposite_rounding_direction_negative_mirror_and_signal_transition() {
    use crate::raw::codec_test_support::column_values;
    let smi = |h: &[f64], l: &[f64], c: &[f64], k, d, signal| {
        column_values(crate::IndicatorKernel::StochasticMomentum { period: k, smoothing: d, signal }, &[h, l, c], 0).unwrap()
    };
    let u = f64::EPSILON;
    // Sum rounds up: (1 + u) + (1 + 2u) = 2 + 3u -> rounds to 2 + 4u.
    let lo_up = 1.0 + u;
    let hi_up = 1.0 + 2.0 * u;
    assert_eq!(smi(&[hi_up; 4], &[lo_up; 4], &[hi_up; 4], 1, 1, None)[3], 100.0);
    assert_eq!(smi(&[hi_up; 4], &[lo_up; 4], &[lo_up; 4], 1, 1, None)[3], -100.0);

    // Negative mirror around -1.0.
    let lo_neg = -(1.0 + u);
    let hi_neg = -1.0;
    assert_eq!(smi(&[hi_neg; 4], &[lo_neg; 4], &[hi_neg; 4], 1, 1, None)[3], 100.0);
    assert_eq!(smi(&[hi_neg; 4], &[lo_neg; 4], &[lo_neg; 4], 1, 1, None)[3], -100.0);

    // Narrow 1-ULP bars followed by a wide centred bar: signal line must be [nan, nan, 100, 50].
    let h = 1.0_f64.next_up();
    let highs = [h, h, h, 2.0];
    let lows = [1.0, 1.0, 1.0, 0.0];
    let closes = [h, h, h, 1.0];
    let sig = smi(&highs, &lows, &closes, 1, 1, Some(3));
    assert!(sig[0].is_nan() && sig[1].is_nan());
    assert_eq!(sig[2], 100.0);
    assert_eq!(sig[3], 50.0);

    // Wide-range close near midpoint: (close - low) loses low bits unless midpoint residual is kept.
    let h_wide = 64.0 + 2.0_f64.powi(-46);
    let l_wide = 2.0_f64.powi(-48);
    let c_wide = 32.0 + 2.0_f64.powi(-47);
    // Exact 2C - H - L = -2^-48; SMI = -2^-48 / (64 + 2^-46 - 2^-48) * 100.
    let want = (-2.0_f64.powi(-48) / (h_wide - l_wide)) * 100.0;
    let got = smi(&[h_wide; 4], &[l_wide; 4], &[c_wide; 4], 1, 1, None)[3];
    assert!((got - want).abs() <= want.abs() * 1e-14, "got={got}, want={want}");

    // Extreme magnitudes: 2^600, 2^-600, and MAX / next_down(MAX).
    for (lo, hi) in [
        (2.0_f64.powi(600), 2.0_f64.powi(600).next_up()),
        (2.0_f64.powi(-600), 2.0_f64.powi(-600).next_up()),
        (f64::MAX.next_down(), f64::MAX),
    ] {
        assert_eq!(smi(&[hi; 4], &[lo; 4], &[hi; 4], 1, 1, None)[3], 100.0);
        assert_eq!(smi(&[hi; 4], &[lo; 4], &[lo; 4], 1, 1, None)[3], -100.0);
    }
}

#[test]
fn cci_avoids_typical_price_rounding_distortion_on_narrow_and_extreme_ranges() {
    let u = f64::EPSILON;
    // Strictly linear typical prices: [1, 1 + u/3, 1 + 2u/3, 1 + u] -> exact CCI:3 is [nan, nan, 100, 100].
    let high = [1.0, 1.0 + u, 1.0 + u, 1.0 + u];
    let low = [1.0, 1.0, 1.0 + u, 1.0 + u];
    let close = [1.0, 1.0, 1.0, 1.0 + u];

    let full = cci_prod(&high, &low, &close, 3, 0);
    let bounded = crate::pass::ValueSink::run(Some(crate::raw::codec_test_support::workspace()), |sink| {
        Ok(ind::cci_pass_with(&high, &low, &close, 3, 0, true, sink))
    }).unwrap();
    assert!(full[0].is_nan() && full[1].is_nan());
    assert_eq!(full[2], 100.0);
    assert_eq!(full[3], 100.0);
    assert_bits_eq("cci bounded vs full", &bounded, &full);

    let k = IndicatorKernel::CommodityChannel { period: 3 };
    let mut state = capture_words(k.clone(), &[&high[..2], &low[..2], &close[..2]], 0).unwrap();
    for (row, &expected) in full.iter().enumerate().skip(2) {
        let (got, next) = resume_one(k.clone(), &[&high, &low, &close], 0, row, &state).unwrap();
        assert_eq!(got.to_bits(), expected.to_bits(), "cci step row {row}");
        state = next;
    }

    // Single-ULP step [3, 3+u, 3+u] -> exact CCI:3 = 50.0 (rounded H+L+C also loses +u at 3.0).
    let step_cci = cci_prod(&[1.0, 1.0 + u, 1.0 + u], &[1.0; 3], &[1.0; 3], 3, 0);
    assert_eq!(step_cci[2], 50.0);

    // Distinct H/L/C bars with identical typical sum (num == 0, sum_dev == 0) -> exact 0.0.
    let same_sum = cci_prod(&[1.0 + u, 1.0 + 2.0 * u], &[1.0 + u, 1.0], &[1.0, 1.0], 2, 0);
    assert_eq!(same_sum[1].to_bits(), 0.0_f64.to_bits());

    // Mixed-sign cancellation bar where naive (H + L + C) loses the middle term.
    let mix = cci_prod(&[1e16, 1e16, 1e16], &[1.0, 2.0, 3.0], &[-1e16, -1e16, -1e16], 3, 0);
    assert_eq!(mix[2], 100.0);

    // Same linear construction at 1e308 scale.
    let base = 1e308_f64;
    let hi = base.next_up();
    let big_cci = cci_prod(&[base, hi, hi, hi], &[base, base, hi, hi], &[base, base, base, hi], 3, 0);
    assert_eq!(big_cci[2], 100.0);
    assert_eq!(big_cci[3], 100.0);
}

#[test]
fn mfi_preserves_exact_typical_price_direction_on_narrow_and_extreme_ranges() {
    let u = f64::EPSILON;
    // Bar 1 rises by +u/3 with volume 1e6; bar 2 falls by -2u/3 with volume 1.
    let high = [1.0 + u; 3];
    let low = [1.0 + u, 1.0 + u, 1.0];
    let close = [1.0, 1.0 + u, 1.0];
    let volume = [1.0, 1e6, 1.0];

    let full = mfi_prod(&high, &low, &close, &volume, 2, 0);
    let banded = crate::pass::ValueSink::run(Some(crate::raw::codec_test_support::workspace()), |sink| {
        Ok(ind::mfi_pass_with(&high, &low, &close, &volume, 2, 0, Some(InputFact::WithinBand), sink))
    }).unwrap();
    assert!(full[0].is_nan() && full[1].is_nan());
    assert!((full[2] - 99.9999000001).abs() < 1e-10, "mfi={}", full[2]);
    assert_bits_eq("mfi banded vs full", &banded, &full);

    let mfi_codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::MoneyFlowIndex { period: 2 },
        volas_core::IndicatorOptions::default(),
    )
    .unwrap();
    let ws = super::test_ws(1 << 16);
    let (hc, lc, cc, vc) = (
        volas_core::Column::f64(high.to_vec()),
        volas_core::Column::f64(low.to_vec()),
        volas_core::Column::f64(close.to_vec()),
        volas_core::Column::f64(volume.to_vec()),
    );
    let mut state = mfi_codec.capture(&[&hc, &lc, &cc, &vc], 0, 0..2, &ws).unwrap();
    let step = super::unwrap_step(
        mfi_codec.advance_row(&mut state, 2, &[Some(high[2]), Some(low[2]), Some(close[2]), Some(volume[2])], volas_core::Clock::Observations, &ws).unwrap(),
    )
    .unwrap();
    assert_eq!(step.to_bits(), full[2].to_bits());

    // Exact sum falls (3 + 2u -> 3 + 1.5u) while rounded typical price rises (1.0 -> 1.0 + u).
    let flip = mfi_prod(
        &[1.0 + u, 1.0 + 2.0 * u],
        &[1.0, 1.0],
        &[1.0 + u, 1.0 - 0.5 * u],
        &[1.0, 10.0],
        1,
        0,
    );
    assert_eq!(flip[1], 0.0, "strictly falling sum must count as negative flow");

    // Equal exact sums (both 3 + 2u) with different rounded typical prices must be flat (0.0).
    let equal = mfi_prod(
        &[1.0 + u, 1.0 + 2.0 * u],
        &[1.0, 1.0],
        &[1.0 + u, 1.0],
        &[1.0, 10.0],
        1,
        0,
    );
    assert_eq!(equal[1], 0.0, "equal exact sums must be flat");

    // Same rising/falling construction at 1e308 scale, plus an overflowing window with a flat bar.
    let base = 1e308_f64;
    let hi = base.next_up();
    let big = mfi_prod(&[hi; 3], &[hi, hi, base], &[base, hi, base], &volume, 2, 0);
    assert!((big[2] - 99.9999000001).abs() < 1e-10, "big mfi={}", big[2]);
    let big_flat = mfi_prod(&[hi; 3], &[hi; 3], &[base, hi, hi], &[1.0, 1e6, 1e6], 2, 0);
    assert_eq!(big_flat[2], 100.0);

    // Mixed-sign cancellation bars where naive (H + L + C) loses the middle term.
    let mix = mfi_prod(&[1e17; 4], &[3.0, 6.0, 9.0, 12.0], &[-1e17; 4], &[10.0; 4], 2, 0);
    let mix_banded = crate::pass::ValueSink::run(Some(crate::raw::codec_test_support::workspace()), |sink| {
        Ok(ind::mfi_pass_with(&[1e17; 4], &[3.0, 6.0, 9.0, 12.0], &[-1e17; 4], &[10.0; 4], 2, 0, Some(InputFact::WithinBand), sink))
    }).unwrap();
    assert_eq!(mix[2], 100.0);
    assert_eq!(mix[3], 100.0);
    assert_bits_eq("mfi mixed-sign banded vs full", &mix_banded, &mix);
}

#[test]
fn emv_avoids_midpoint_rounding_before_bar_to_bar_difference() {
    let u = f64::EPSILON;
    let high = [1.0, 1.0 + u, 1.0 + 2.0 * u];
    let low = [1.0, 1.0, 1.0 + u];
    let volume = [1.0; 3];
    // Bar 1: distance = +u/2, range = u, box = 1e-8 / u -> term = 0.5 * 1e8 * u^2.
    // Bar 2: distance = +u,   range = u, box = 1e-8 / u -> term = 1.0 * 1e8 * u^2.
    let want1 = 0.5 * 1e8 * u * u;
    let want2 = 1e8 * u * u;

    let full = emv_prod(&high, &low, &volume, 1, 0);
    let banded = ind::emv_pass_with(&high, &low, &volume, 1, 0, Some(InputFact::WithinBand), &mut ());
    assert!(full[0].is_nan());
    assert!((full[1] - want1).abs() <= want1 * 1e-14, "bar1 got={} want={want1}", full[1]);
    assert!((full[2] - want2).abs() <= want2 * 1e-14, "bar2 got={} want={want2}", full[2]);
    assert_bits_eq("emv banded vs full", &banded, &full);

    let k = IndicatorKernel::EaseOfMovement { period: 1 };
    let mut state = capture_words(k.clone(), &[&high[..1], &low[..1], &volume[..1]], 0).unwrap();
    for (row, &expected) in full.iter().enumerate().skip(1) {
        let (got, next) = resume_one(k.clone(), &[&high, &low, &volume], 0, row, &state).unwrap();
        assert_eq!(got.to_bits(), expected.to_bits(), "emv step row {row}");
        state = next;
    }

    // Four-term cancellation across large opposite-signed components:
    // 2^-45 is representable at -156.0, yet 100.0 - (-156.0 + 2^-45) rounds to 256.0.
    // Exact (2^60 + 100) - ((2^60 + 256) + (-156 + 2^-45)) = -2^-45 -> distance = -2^-46.
    let big = 2.0_f64.powi(60);
    let tiny = 2.0_f64.powi(-45);
    let cancel_h = [big + 256.0, big];
    let cancel_l = [-156.0 + tiny, 100.0];
    let cancel_v = [1e8, 1e8];
    let cancel = emv_prod(&cancel_h, &cancel_l, &cancel_v, 1, 0);
    let want_cancel = -(0.5 * tiny) * (big - 100.0);
    assert!((cancel[1] - want_cancel).abs() <= want_cancel.abs() * 1e-12, "got={} want={want_cancel}", cancel[1]);
}

#[test]
fn ttm_squeeze_momentum_preserves_nested_midpoint_and_sma_residuals() {
    let u = f64::EPSILON;

    // Case 1: close at low of 1-ULP range -> exact delta = -u/4.
    let sq1 = super::ttm_squeeze_momentum_f64(&[1.0 + u; 6], &[1.0; 6], &[1.0; 6], 3, 0);
    assert_eq!(sq1[5], -0.25 * u);

    // Case 2: close at high of 1-ULP range -> exact delta = +u/4.
    let sq2 = super::ttm_squeeze_momentum_f64(&[1.0 + u; 6], &[1.0; 6], &[1.0 + u; 6], 3, 0);
    assert_eq!(sq2[5], 0.25 * u);

    // Case 3: flat HH/LL with 1-ULP SMA residual -> exact linreg values [-5u/6, +u/6].
    let sq3 = super::ttm_squeeze_momentum_f64(
        &[1.0 + u; 6],
        &[1.0 + u; 6],
        &[1.0, 1.0, 1.0 + u, 1.0, 1.0, 1.0 + u],
        3,
        0,
    );
    assert!((sq3[4] - (-5.0 / 6.0 * u)).abs() <= u * 1e-14, "sq3[4]={}", sq3[4]);
    assert!((sq3[5] - (1.0 / 6.0 * u)).abs() <= u * 1e-14, "sq3[5]={}", sq3[5]);

    // Case 4: midpoint deviation (-1) cancels SMA deviation (+1 - 2u):
    // mid = 5, SMA = (2 + 4u + 4)/2 = 3 + 2u, outer sum 5 + (3 + 2u) rounds to 8 -> exact delta = -u.
    let sq4 = super::ttm_squeeze_momentum_f64(&[9.0; 3], &[1.0; 3], &[4.0, 2.0 + 4.0 * u, 4.0], 2, 0);
    assert_eq!(sq4[2], -u, "sq4[2]={}", sq4[2]);

    // Missing high propagates NaN through the wide residual path even when close is finite;
    // an all-missing series yields all NaNs.
    let sq_nan = super::ttm_squeeze_momentum_f64(&[1.0, f64::NAN, 1.0, 1.0], &[1.0; 4], &[1.0; 4], 2, 0);
    assert!(sq_nan[1].is_nan() && sq_nan[2].is_nan());
    assert!(super::ttm_squeeze_momentum_f64(&[f64::NAN; 4], &[f64::NAN; 4], &[f64::NAN; 4], 2, 0)
        .iter().all(|x| x.is_nan()));

    // Bounded path re-anchors when a three-scale window overflows two-word compensation.
    let spike = [1e35, 1e20, 1.3, 2.7, 3.1, 4.9];
    let sq_spike = super::ttm_squeeze_momentum_f64(&spike, &spike, &spike, 3, 0);
    assert!(sq_spike[5].is_finite());

    // Overflowing delta recovers via lowered exact regression.
    let m = f64::MAX;
    let sq_wide = super::ttm_squeeze_momentum_f64(&[-m; 4], &[-m; 4], &[-m, m, -m, m], 2, 0);
    assert!(sq_wide[2].is_finite() || sq_wide[2].is_infinite());
    assert!(sq_wide[3].is_infinite() && sq_wide[3].is_sign_positive());
}

#[test]
fn dpo_preserves_sma_rounding_residual_in_displaced_difference() {
    let u = f64::EPSILON;
    let opt = prop_options();
    assert!(prod::dpo(&col(&[1.0, 2.0]), 0, 0, opt, &mut budget()).is_err());
    assert!(values(prod::dpo(&col(&[1.0, 2.0]), 5, 0, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
    for (close, want) in [
        ([1.0, 1.0, 1.0 + u], -u / 3.0),
        ([1.0 + u, 1.0, 1.0], 2.0 * u / 3.0),
    ] {
        let full = values(prod::dpo(&col(&close), 3, 0, opt, &mut budget()).unwrap());
        assert!(full[0].is_nan() && full[1].is_nan());
        assert!((full[2] - want).abs() <= want.abs() * 1e-14, "dpo got={} want={want}", full[2]);

        let dpo_codec = crate::IndicatorCodec::new(
            crate::IndicatorKernel::DetrendedPrice { period: 3 },
            volas_core::IndicatorOptions::default(),
        )
        .unwrap();
        let ws = super::test_ws(1 << 16);
        let col = volas_core::Column::f64(close.to_vec());
        let mut state = dpo_codec.capture(&[&col], 0, 0..2, &ws).unwrap();
        let step = super::unwrap_step(
            dpo_codec.advance_row(&mut state, 2, &[Some(close[2])], volas_core::Clock::Observations, &ws).unwrap(),
        )
        .unwrap();
        assert_eq!(step.to_bits(), full[2].to_bits());
    }
}

#[test]
fn dkx_weighted_mean_recovery_keeps_product_remainders() {
    for k in [1.0_f64, 2.0, 3.0] {
        let d = -(1.5 + k * f64::EPSILON) * 2.0_f64.powi(1022);
        let open = [-2.0 * d; 25];
        let high = [-2.0 * d; 25];
        let low = [d; 25];
        let close = [d; 25];

        let scale = 2.0_f64.powi(-64);
        let s_open = open.map(|x| x * scale);
        let s_high = high.map(|x| x * scale);
        let s_low = low.map(|x| x * scale);
        let s_close = close.map(|x| x * scale);

        let dkx = dkx_prod(&open, &high, &low, &close, 0);
        let dkx_ctrl = dkx_prod(&s_open, &s_high, &s_low, &s_close, 0);
        assert_eq!(dkx[24], 0.0, "k={k}: expected exact 0.0, got {}", dkx[24]);
        assert_eq!(dkx[24], dkx_ctrl[24] / scale, "k={k}: dkx diverged from scaled control");

        let dkx_ma = dkx_ma_prod(&open, &high, &low, &close, 3, 0);
        let dkx_ma_ctrl = dkx_ma_prod(&s_open, &s_high, &s_low, &s_close, 3, 0);
        assert_eq!(dkx_ma[24], 0.0, "k={k}: expected exact 0.0 for dkx_ma, got {}", dkx_ma[24]);
        assert_eq!(dkx_ma[24], dkx_ma_ctrl[24] / scale, "k={k}: dkx_ma diverged from scaled control");

        for ma in [None, Some(3)] {
            let split = 21;
            let expected = if ma.is_some() { &dkx_ma } else { &dkx };
            let comp = ind::FiniteComposition::dkx(ma).unwrap();
            let dk = IndicatorKernel::FiniteComposition(comp);
            let mut state = capture_words(dk.clone(), &[&open[..split], &high[..split], &low[..split], &close[..split]], 0).unwrap();
            for (row, &want) in expected.iter().enumerate().skip(split) {
                let (got, next) = resume_one(dk.clone(), &[&open, &high, &low, &close], 0, row, &state).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "k={k} ma={ma:?} row={row}");
                state = next;
            }
        }
    }

    // Preserves a tiny residual surviving mixed-sign overflow cancellation.
    let big = 1.5 * 2.0_f64.powi(1022);
    let tiny = 6.0e-300;
    let res = dkx_prod(&[tiny; 20], &[2.0 * big; 20], &[big; 20], &[-big; 20], 0);
    assert_eq!(res[19], 1.0e-300);
}

#[test]
fn smi_subnormal_midpoint_residual_preserves_exact_ratio() {
    let q = f64::from_bits(1);
    let h = 2.0_f64.powi(-800);
    let c = h * 0.5;
    let highs = [h; 8];
    let lows = [q; 8];
    let closes = [c; 8];
    // Exact: 100 * (2*c - h - q) / (h - q) = -100 * 2^-1074 / 2^-800 = -100 * 2^-274.
    let expected = -100.0 * 2.0_f64.powi(-274);

    let scale = 2.0_f64.powi(500);
    let s_highs = highs.map(|x| x * scale);
    let s_lows = lows.map(|x| x * scale);
    let s_closes = closes.map(|x| x * scale);

    use crate::raw::codec_test_support::{capture_words, column_values, resume_batch};
    let smi = |h: &[f64], l: &[f64], c: &[f64], k, d, signal| {
        column_values(crate::IndicatorKernel::StochasticMomentum { period: k, smoothing: d, signal }, &[h, l, c], 0).unwrap()
    };
    for (d, signal) in [(1, None), (3, None), (1, Some(3))] {
        let full = smi(&highs, &lows, &closes, 1, d, signal);
        let control = smi(&s_highs, &s_lows, &s_closes, 1, d, signal);
        assert_eq!(full[7].to_bits(), expected.to_bits(), "d={d} signal={signal:?}: got {}", full[7]);
        assert_eq!(full[7].to_bits(), control[7].to_bits(), "d={d} signal={signal:?}: diverged from scaled control");

        let split = 4;
        let smi_k = crate::IndicatorKernel::StochasticMomentum { period: 1, smoothing: d, signal };
        let state = capture_words(smi_k.clone(), &[&highs[..split], &lows[..split], &closes[..split]], 0).unwrap();
        let (resumed, _) = resume_batch(smi_k, &[&highs, &lows, &closes], 0, split, &state).unwrap();
        assert_bits_eq("smi subnormal resumed vs full", &resumed, &full[split..]);
    }

    // Wide bar with subnormal low: exact SMI = -100 * ulp(0) is still representable.
    let wide = smi(&[1.0; 6], &[q; 6], &[0.5; 6], 1, 3, None);
    assert_eq!(wide[5].to_bits(), (-100.0 * q).to_bits());

    // Identity exit from a lowered 1e308 bar directly into the subnormal-residual bar.
    let h_seq = [1e308, h, h];
    let l_seq = [-1e308, q, q];
    let c_seq = [0.0, c, c];
    let exited = smi(&h_seq, &l_seq, &c_seq, 1, 1, None);
    assert_eq!(exited[2].to_bits(), expected.to_bits());
}

#[test]
fn cci_wide_window_near_zero_last_deviation_avoids_sign_flip_and_zeroing() {
    let u = f64::EPSILON;
    let s = 2.0_f64.powi(-18);

    // Case 1: wide window whose last-row deviation is near zero and flips sign if tp rounds early.
    let close = [1.0 - s, 1.0 + s, 1.0];
    let high = [close[0], close[1] + 5.0 * u, 1.0 + 2.0 * u];
    let low = close;
    let scale = 2.0_f64.powi(-1000);
    let ctrl = cci_prod(
        &high.map(|x| x * scale),
        &low.map(|x| x * scale),
        &close.map(|x| x * scale),
        3,
        0,
    );
    let full = cci_prod(&high, &low, &close, 3, 0);
    let bounded = crate::pass::ValueSink::run(Some(crate::raw::codec_test_support::workspace()), |sink| {
        Ok(ind::cci_pass_with(&high, &low, &close, 3, 0, true, sink))
    }).unwrap();
    assert!(full[2] < 0.0, "expected negative CCI, got {}", full[2]);
    assert_eq!(full[2].to_bits(), ctrl[2].to_bits());
    assert_bits_eq("cci sign-flip bounded vs full", &bounded, &full);

    let k3 = IndicatorKernel::CommodityChannel { period: 3 };
    let state = capture_words(k3.clone(), &[&high[..2], &low[..2], &close[..2]], 0).unwrap();
    let (step, _) = resume_one(k3.clone(), &[&high, &low, &close], 0, 2, &state).unwrap();
    assert_eq!(step.to_bits(), full[2].to_bits());

    // Case 2: wide window where rounded typical prices yield num == 0 while exact num < 0.
    let high_zero = [close[0], close[1] + u, 1.0];
    let zero_out = cci_prod(&high_zero, &low, &close, 3, 0);
    let zero_ctrl = cci_prod(
        &high_zero.map(|x| x * scale),
        &low.map(|x| x * scale),
        &close.map(|x| x * scale),
        3,
        0,
    );
    assert!(zero_out[2] < 0.0, "expected negative nonzero CCI, got {}", zero_out[2]);
    assert_eq!(zero_out[2].to_bits(), zero_ctrl[2].to_bits());

    // Case 3: opposite-sign bars cancel center to 0 while sum_dev is large; exact num = -u/9.
    let opp_h = [1.0 + u, -1.0, 0.0];
    let opp_l = [1.0, -1.0, 0.0];
    let opp_c = [1.0, -1.0, 0.0];
    let opp = cci_prod(&opp_h, &opp_l, &opp_c, 3, 0);
    let want_opp = (-u / 9.0) / (0.015 * (2.0 / 3.0));
    assert!((opp[2] - want_opp).abs() <= want_opp.abs() * 1e-12, "opp={} want={want_opp}", opp[2]);

    // Case 4: both sides of the recovery threshold (below and above 2^-20 of the window scale).
    for offset in [2.0_f64.powi(-21), 2.0_f64.powi(-19)] {
        let c_t = [1.0 - s, 1.0 + s, 1.0 + offset];
        let h_t = [c_t[0], c_t[1] + 5.0 * u, c_t[2] + 2.0 * u];
        let got = cci_prod(&h_t, &c_t, &c_t, 3, 0)[2];
        let ref_val = cci_prod(
            &h_t.map(|x| x * scale),
            &c_t.map(|x| x * scale),
            &c_t.map(|x| x * scale),
            3,
            0,
        )[2];
        assert!(got > 0.0 && ref_val > 0.0);
        assert!((got - ref_val).abs() <= ref_val.abs() * 1e-9, "offset={offset}: got={got} ref={ref_val}");
    }

    // Case 5: non-finite and amortized CCI paths apply the same trust rule and scale parity.
    let nan_h = [f64::NAN, high[0], high[1], high[2]];
    let nan_l = [f64::NAN, low[0], low[1], low[2]];
    let nan_c = [f64::NAN, close[0], close[1], close[2]];
    assert_eq!(cci_prod(&nan_h, &nan_l, &nan_c, 3, 0)[3].to_bits(), full[2].to_bits());

    let spike_h = [1e308, 1e308, 1e308, high[0], high[1], high[2]];
    let spike_l = [1e308, 1e308, 1e308, low[0], low[1], low[2]];
    let spike_c = [1e308, 1e308, 1e308, close[0], close[1], close[2]];
    assert_eq!(cci_prod(&spike_h, &spike_l, &spike_c, 3, 0)[5].to_bits(), full[2].to_bits());

    let hi_scale = 2.0_f64.powi(1021);
    let hi_h = high.map(|x| x * hi_scale);
    let hi_l = low.map(|x| x * hi_scale);
    let hi_c = close.map(|x| x * hi_scale);
    assert_eq!(cci_prod(&hi_h, &hi_l, &hi_c, 3, 0)[2].to_bits(), full[2].to_bits());
    let hi_st = capture_words(k3.clone(), &[&hi_h[..2], &hi_l[..2], &hi_c[..2]], 0).unwrap();
    let (hi_step, _) = resume_one(k3, &[&hi_h, &hi_l, &hi_c], 0, 2, &hi_st).unwrap();
    assert_eq!(hi_step.to_bits(), full[2].to_bits());

    // Finite sum and sum_dev where `n * |center| + sum_dev` overflows rescales instead of
    // switching to a differently-rounded path, keeping bitwise scale and batch/step parity.
    let wide_base = [1.0, 2.0, 3.0, 8.0];
    let wide_ref = cci_prod(&wide_base, &wide_base, &wide_base, 4, 0)[3];
    let wide_hi = wide_base.map(|x| x * 2.0_f64.powi(1020));
    assert_eq!(cci_prod(&wide_hi, &wide_hi, &wide_hi, 4, 0)[3].to_bits(), wide_ref.to_bits());
    let wide_nan = [f64::NAN, wide_hi[0], wide_hi[1], wide_hi[2], wide_hi[3]];
    assert_eq!(cci_prod(&wide_nan, &wide_nan, &wide_nan, 4, 0)[4].to_bits(), wide_ref.to_bits());
    let k4 = IndicatorKernel::CommodityChannel { period: 4 };
    let w_st = capture_words(k4.clone(), &[&wide_hi[..3], &wide_hi[..3], &wide_hi[..3]], 0).unwrap();
    let (w_step, _) = resume_one(k4, &[&wide_hi, &wide_hi, &wide_hi], 0, 3, &w_st).unwrap();
    assert_eq!(w_step.to_bits(), wide_ref.to_bits());
}

#[test]
fn cci_recovery_is_prefix_invariant_and_matches_incremental_step() {
    let base_neg = [1e308, 1e308, -1e308, -1e308];
    let base_pos = [-1e308, -1e308, 1e308, 1e308];
    let k4 = IndicatorKernel::CommodityChannel { period: 4 };
    for base in [base_neg, base_pos] {
        let short = cci_prod(&base, &base, &base, 4, 0);
        let st = capture_words(k4.clone(), &[&base[..3], &base[..3], &base[..3]], 0).unwrap();
        let (step, _) = resume_one(k4.clone(), &[&base, &base, &base], 0, 3, &st).unwrap();
        assert_eq!(step.to_bits(), short[3].to_bits(), "short batch vs step");

        for suffix in [1.0, 1e-300, f64::NAN] {
            let mut ext = base.to_vec();
            ext.push(suffix);
            let long = cci_prod(&ext, &ext, &ext, 4, 0);
            assert_eq!(
                long[3].to_bits(),
                short[3].to_bits(),
                "suffix {suffix} changed historical CCI at row 3: short={} long={}",
                short[3],
                long[3]
            );
            let mut st_ext = capture_words(k4.clone(), &[&ext[..3], &ext[..3], &ext[..3]], 0).unwrap();
            for (r, &want) in long.iter().enumerate().skip(3) {
                let (got, next) = resume_one(k4.clone(), &[&ext, &ext, &ext], 0, r, &st_ext).unwrap();
                if want.is_nan() {
                    assert!(got.is_nan(), "suffix {suffix} row {r}");
                } else {
                    assert_eq!(got.to_bits(), want.to_bits(), "suffix {suffix} row {r}");
                }
                st_ext = next;
            }
        }
    }

    // Returning to small sub-normal-residual windows after an extreme spike must match
    // the standalone window and incremental step bit-for-bit.
    let tiny = 2.0_f64.powi(-990);
    let tail = [tiny, tiny, 1.5 * tiny];
    let standalone = cci_prod(&tail, &tail, &tail, 3, 0)[2];
    let after_spike = [1e308, 1e308, 1e308, tail[0], tail[1], tail[2]];
    let full = cci_prod(&after_spike, &after_spike, &after_spike, 3, 0);
    assert_eq!(full[5].to_bits(), standalone.to_bits(), "post-spike tiny window");
    let k3 = IndicatorKernel::CommodityChannel { period: 3 };
    let mut st = capture_words(k3.clone(), &[&after_spike[..2], &after_spike[..2], &after_spike[..2]], 0).unwrap();
    for (r, &want) in full.iter().enumerate().skip(2) {
        let (got, next) = resume_one(k3.clone(), &[&after_spike, &after_spike, &after_spike], 0, r, &st).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "post-spike step row {r}");
        st = next;
    }

    // Wide-span 5-row windows (last bar tiny or huge) must agree across batch, prefix, and step.
    let k5 = IndicatorKernel::CommodityChannel { period: 5 };
    for win in [
        [1e308, 1e308, -1e308, -1e308, 1.0],
        [1.0, 1e308, 1e308, -1e308, -1e308],
    ] {
        let mut ext = win.to_vec();
        ext.push(1e-300);
        let short = cci_prod(&win, &win, &win, 5, 0);
        let long = cci_prod(&ext, &ext, &ext, 5, 0);
        assert_eq!(short[4].to_bits(), long[4].to_bits());
        let st = capture_words(k5.clone(), &[&win[..4], &win[..4], &win[..4]], 0).unwrap();
        let (step, _) = resume_one(k5.clone(), &[&win, &win, &win], 0, 4, &st).unwrap();
        assert_eq!(step.to_bits(), short[4].to_bits());
    }
}

#[test]
fn cci_keeps_infinite_windows_valid_and_recovers_after_eviction() {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    use volas_core::{Clock, Column, IndicatorOptions, MaterializationPlan, MemoryBudget};

    let mut budget = MemoryBudget::host_default();
    let mut plan = MaterializationPlan::new("CCI checkpoint", 5);
    let slot = plan.push_workspace(0, 1 << 16);
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    let codec = IndicatorCodec::new(
        IndicatorKernel::CommodityChannel { period: 2 }, IndicatorOptions::default(),
    ).unwrap();
    for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
        let highs = [2.0, 3.0, infinity, 5.0, 6.0];
        let lows = [1.0, 2.0, 3.0, 4.0, 5.0];
        let closes = lows;
        let columns = [highs, lows, closes].map(|data| Column::f64(data.to_vec()));
        let inputs = [&columns[0], &columns[1], &columns[2]];
        let full = codec.column(&inputs, 0, &mut budget).unwrap();
        assert!(!full.is_valid(0));
        for row in 1..5 {
            assert!(full.is_valid(row));
        }
        let payload = full.as_f64().unwrap();
        let clean = cci_prod(&highs[3..], &lows[3..], &closes[3..], 2, 3);
        assert_bits_eq("batch", &payload[2..], &[f64::NAN, f64::NAN, clean[1]]);
        let pass = codec.capture_pass(&inputs, 0, 0..3, &[], &workspace).unwrap();
        assert!(pass.values.is_valid(2));
        assert!(pass.values.get_f64(2).is_nan());
        let mut state = codec.restore(&pass.after, &workspace).unwrap();
        for row in 3..5 {
            let bar = [highs[row], lows[row], closes[row]].map(Some);
            let value = super::unwrap_step(
                codec.advance_row(&mut state, row, &bar, Clock::Observations, &workspace).unwrap(),
            )
            .unwrap();
            assert_bits_eq("resume", &[value], &payload[row..=row]);
        }
    }
}

#[test]
fn linreg_batch_and_step_share_lossless_scaling_criterion() {
    let a = 2.0_f64.powi(1023);
    let lines = [
        ind::LinregLine::Value,
        ind::LinregLine::Slope,
        ind::LinregLine::Intercept,
        ind::LinregLine::Angle,
        ind::LinregLine::Forecast,
    ];
    let check_series = |label: &str, data: &[f64], period: usize| {
        for line in lines {
            let k = IndicatorKernel::LinearRegression { period, line };
            let full = column_values(k.clone(), &[data], 0).unwrap();
            let mut st = capture_words(k.clone(), &[&data[..period - 1]], 0).unwrap();
            for (r, &want) in full.iter().enumerate().skip(period - 1) {
                let (got, nx) = resume_one(k.clone(), &[data], 0, r, &st).unwrap();
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{label} {line:?} row {r}: step={got:e} ({:#018x}) batch={want:e} ({:#018x})",
                    got.to_bits(),
                    want.to_bits()
                );
                st = nx;
            }
        }
    };

    // Lossless subnormal scaling at spans 1022, 1023, 1043, 1074 and lossy at 1075 / 1+eps.
    check_series("span_1022", &[a, a, 2.0, a], 3);
    check_series("span_1023", &[a, a, 1.0, a], 3);
    check_series("span_1043", &[a, a, 2.0_f64.powi(-20), a], 3);
    check_series("span_1074_lossless", &[a, a, 2.0_f64.powi(-51), a], 3);
    check_series("span_1075_lossy", &[a, a, 2.0_f64.powi(-52), a], 3);
    check_series("span_1023_lossy_mantissa", &[a, a, 1.0 + f64::EPSILON, a], 3);

    // Slope period 4 case with non-dyadic multiples of 2^1023 and 1.0.
    let slope_case = [a, 1.0, 0.7 * a, 0.2 * a].repeat(3);
    check_series("slope_period_4", &slope_case, 4);

    // Exact cancellation of the high word exposes a subnormal-shifted low residual.
    let b = 2.0_f64.powi(1022);
    check_series("high_cancel_low_residual", &[0.75 * b, 1.5 * b, 0.75 * b, 1.0, 0.75 * b], 4);

    // All-subnormal window (scale clamped to MIN_POSITIVE = 2^-1022) and subnormal+huge recovery.
    let sub_hi = 2.0_f64.powi(-1050);
    let sub_lo = f64::from_bits(1);
    check_series("all_subnormal", &[sub_hi, sub_lo, sub_hi, 3.0 * sub_lo], 3);
    check_series("huge_and_subnormal", &[a, a, sub_lo, a], 3);
}
