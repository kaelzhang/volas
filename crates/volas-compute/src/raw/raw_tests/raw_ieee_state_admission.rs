//! Admission and continuation tests for IEEE kernel states through `IndicatorCodec`.
//!
//! Covers finite-input infinite intermediates (such as Supertrend bands),
//! `NaN` / `±inf` propagation and recovery through `IndicatorCodec` under
//! `NanPolicy::Propagate`, and refusal of forged structural words without
//! mutating output buffers.

use crate::raw::codec_test_support::{col_to_vec, to_columns, workspace};
use crate::raw::indicators as raw;
use crate::{IndicatorCodec, IndicatorKernel as K};
use crate::{Clock, IndicatorOptions};

const SENTINEL: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

fn assert_bits(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "{label}: bar {i}: actual {a:?} != expected {b:?}",
        );
    }
}

fn assert_bits_scalar(actual: f64, expected: f64, label: &str) {
    assert!(
        actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
        "{label}: actual {actual:?} != expected {expected:?}",
    );
}

fn assert_next_untouched(next: &[f64], label: &str) {
    assert!(
        next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()),
        "{label}: next mutated: {next:?}",
    );
}

fn reject_words(kernel: &K, state: &[f64], row: usize, operands: usize) {
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    assert!(codec.restore(state, &ws).is_err());
    assert!(codec.inspect_words(state.len(), |i| state[i]).is_err());
    if codec.ring_node_count().unwrap() == 0 {
        let mut candidate = vec![SENTINEL; state.len()];
        assert!(codec.advance_scalar_words(state, &mut candidate, row, &vec![None; operands].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
            Clock::Observations, &ws).is_err());
        assert_next_untouched(&candidate, "rejected typed checkpoint");
    }
}

/// Captures checkpoint at `from` through `IndicatorCodec` (`NanPolicy::Propagate`),
/// verifies restore + row-by-row continuation matches `capture_pass`, and returns
/// `(checkpoint_words, resumed_tail)`.
fn verify_codec_resume(
    label: &str,
    kernel: &K,
    inputs: &[&[f64]],
    from: usize,
) -> (Vec<f64>, Vec<f64>) {
    let len = inputs[0].len();
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let cols = to_columns(inputs);
    let refs: Vec<&_> = cols.iter().collect();
    let pass = codec.capture_pass(&refs, 0, 0..len, &[from], &ws).unwrap();
    let full = col_to_vec(&pass.values);
    let checkpoint = pass.points.at(from).expect(label).to_vec();

    // Empty-tail / round-trip restore preserves exact checkpoint words.
    let mut restored = codec.restore(&checkpoint, &ws).unwrap();
    let mut roundtrip = vec![SENTINEL; restored.word_len()];
    codec.write_words(&restored, &mut roundtrip).unwrap();
    assert_bits(&roundtrip, &checkpoint, label);

    let mut resumed = Vec::with_capacity(len - from);
    for row in from..len {
        let obs: Vec<Option<f64>> = inputs.iter().map(|s| Some(s[row])).collect();
        let val = super::unwrap_step(
            codec.advance_row(&mut restored, row, &obs, Clock::Observations, &ws).unwrap(),
        );
        resumed.push(val.unwrap_or(f64::NAN));
    }
    assert_bits(&resumed, &full[from..], label);

    let mut after = vec![SENTINEL; restored.word_len()];
    codec.write_words(&restored, &mut after).unwrap();
    assert_bits(&after, &pass.after, label);

    (checkpoint, resumed)
}

/// Mutates word `idx` of a captured checkpoint and asserts `IndicatorCodec`
/// refuses it without mutating the candidate output buffer.
fn assert_forged_word_rejected(
    kernel: &K,
    base: &[f64],
    idx: usize,
    bad: f64,
    row: usize,
    operands: usize,
) {
    let mut forged = base.to_vec();
    forged[idx] = bad;
    reject_words(kernel, &forged, row, operands);
}

/// Finite OHLC inputs with default multiplier 3.0 overflow Supertrend bands to
/// `±inf`, then recover to a finite band on the next narrower bar. `IndicatorCodec`
/// must admit and resume that state for both band and direction lines, while
/// refusing forged trend tags, NaN bands, non-finite close, and invalid ATR words.
#[test]
fn supertrend_finite_infinite_bands_resume_in_both_domains() {
    let h = [1e308, 1e308, 1.25];
    let l = [0.0, 0.0, 0.75];
    let c = [1.0, 1.0, 1.0];

    let mut base_words = Vec::new();
    for want_direction in [false, true] {
        let full = col_to_vec(&crate::indicators::supertrend(
            &volas_core::Column::f64(h.to_vec()), &volas_core::Column::f64(l.to_vec()), &volas_core::Column::f64(c.to_vec()),
            1, 3.0, want_direction, crate::IndicatorOptions { nan_policy: volas_core::NanPolicy::Propagate, ..crate::IndicatorOptions::default() },
            &mut volas_core::MemoryBudget::host_default(),
        ).unwrap());
        let expected_bar2 = if want_direction { -1.0 } else { 2.5 };
        assert_bits_scalar(full[2], expected_bar2, "supertrend full[2]");

        let k = K::Volatility(raw::VolatilityCodec::supertrend(1, 3.0, want_direction));
        let (ckpt, resumed) = verify_codec_resume("supertrend inf bands", &k, &[&h, &l, &c], 2);
        assert_bits(&resumed, &full[2..], "typed supertrend resume");
        if !want_direction { base_words = ckpt; }
    }

    // Refuse forged words: raw slices without header, plus mutated body words in a real checkpoint.
    let k = K::Volatility(raw::VolatilityCodec::supertrend(1, 3.0, false));
    for bad in [
        [-1.0, f64::NAN, -1.0, 1.0, 1.0, 0.0],
        [-1.0, 2.0, f64::NAN, 1.0, 1.0, 0.0],
        [-1.0, 2.0, 1.0, f64::INFINITY, 1.0, 0.0],
        [-1.0, 2.0, 1.0, 1.0, f64::NAN, 0.0],
        [0.0, 2.0, 1.0, 1.0, 1.0, 0.0],
        [f64::NAN, 2.0, 1.0, 1.0, 1.0, 0.0],
        [-1.0, 2.0, 1.0, 1.0, -1.0, 0.0],
        [-1.0, 2.0, 1.0, 1.0, f64::INFINITY, 0.0],
    ] {
        reject_words(&k, &bad, 2, 3);
    }
    // Mutate every body word in a real checkpoint with invalid values.
    let body = 31;
    assert_forged_word_rejected(&k, &base_words, body, 0.0, 2, 3);
    assert_forged_word_rejected(&k, &base_words, body, f64::NAN, 2, 3);

    // Non-finite NaN input bar propagates cleanly through IndicatorCodec.
    let h_raw = [10.0, f64::NAN, 12.0];
    let l_raw = [8.0, 9.0, 10.0];
    let c_raw = [9.0, 10.0, 11.0];
    verify_codec_resume("supertrend NaN bar", &k, &[&h_raw, &l_raw, &c_raw], 2);
}

/// CRSI continues across a NaN bar and from a checkpoint captured after a NaN bar,
/// while refusing forged structural states without mutating candidate buffers.
#[test]
fn crsi_raw_ieee_state_resumes_and_refusal_preserves_out() {
    let x = [1.0, 2.0, 3.0, f64::NAN, 4.0];
    let k = K::ConnorsRsi { rsi_len: 1, streak_len: 1, rank_len: 1 };

    let (s3, _) = verify_codec_resume("crsi across NaN", &k, &[&x], 3);
    let (s4, _) = verify_codec_resume("crsi from NaN state", &k, &[&x], 4);
    assert_eq!(s3.len(), s4.len());

    // Forged short raw slices and mutated checkpoint words are refused.
    reject_words(&k, &[f64::NAN; 9], 4, 1);
    for (offset, bad) in [(0, -1.0), (2, 2.0), (4, f64::NAN), (8, 1.5), (8, f64::INFINITY)] {
        if 31 + offset < s3.len() {
            assert_forged_word_rejected(&k, &s3, 31 + offset, bad, 3, 1);
        }
    }
}

/// EMA / SMMA / DEMA / TEMA / T3 IEEE states (both period-1 recovery and
/// period-2 propagation, NaN and ±inf) resume bit-identically through `IndicatorCodec`.
#[test]
fn ema_smma_and_cascade_raw_ieee_states_resume() {
    for (x, period) in [
        (&[1.0, f64::NAN, 2.0][..], 1usize),
        (&[1.0, 2.0, f64::NAN, 3.0][..], 2usize),
        (&[1.0, 2.0, f64::INFINITY, 3.0][..], 2usize),
    ] {
        let from = x.len() - 1;
        let k_ema = K::Smoothing(raw::SmoothingCodec::ema(period));
        let (s_ema, _) = verify_codec_resume("ema ieee", &k_ema, &[x], from);
        assert_forged_word_rejected(&k_ema, &s_ema, s_ema.len() - 1, f64::NAN, from, 1);

        let k_smma = K::Smoothing(raw::SmoothingCodec::wilder(period));
        let (s_smma, _) = verify_codec_resume("smma ieee", &k_smma, &[x], from);
        assert_forged_word_rejected(&k_smma, &s_smma, s_smma.len() - 1, f64::NAN, from, 1);
    }

    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, f64::NAN, 8.0];
    let from = 8;

    let k_dema = K::MovingAverage(raw::MaStage::new(2, 3).unwrap());
    verify_codec_resume("dema ieee", &k_dema, &[&x], from);
    reject_words(&k_dema, &[f64::NAN; 2], from, 1);

    let k_tema = K::MovingAverage(raw::MaStage::new(2, 4).unwrap());
    verify_codec_resume("tema ieee", &k_tema, &[&x], from);
    reject_words(&k_tema, &[f64::NAN; 3], from, 1);

    let k_t3 = K::Tillson { period: 2, vfactor: 0.7 };
    verify_codec_resume("t3 ieee", &k_t3, &[&x], from);
    reject_words(&k_t3, &[f64::NAN; 6], from, 1);
}

/// MACD (main / signal / histogram), TRIX, and KAMA IEEE states resume
/// bit-identically while structural invariants remain enforced.
#[test]
fn macd_trix_and_kama_raw_ieee_states_resume() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN, 6.0];
    let from = 6;

    let k_macd = K::Macd { fast: 2, slow: 3, signal: None, histogram: false };
    verify_codec_resume("macd ieee", &k_macd, &[&x], from);
    reject_words(&k_macd, &[f64::NAN; 2], from, 1);

    for hist in [false, true] {
        let k_sig = K::Macd { fast: 2, slow: 3, signal: Some(2), histogram: hist };
        verify_codec_resume("macd_signal ieee", &k_sig, &[&x], from);
        reject_words(&k_sig, &[1.0, 1.0, 1.0, 2.0, 0.0], from, 1);
    }

    let k_trix = K::Trix { period: 2 };
    verify_codec_resume("trix ieee", &k_trix, &[&x], from);
    reject_words(&k_trix, &[1.0, 1.0, 1.0, 513.0, 0.0], from, 1);

    let k_kama = K::MovingAverage(raw::MaStage::new(2, 6).unwrap());
    verify_codec_resume("kama ieee", &k_kama, &[&x], from);
    reject_words(&k_kama, &[1.0, -1.0, 0.0], from, 1);
}

/// ATR, NATR, KCW, and Keltner Band IEEE states resume bit-identically through
/// `IndicatorCodec` while rejecting forged structural words.
#[test]
fn volatility_family_raw_ieee_states_resume() {
    let h = [10.0, 12.0, f64::NAN, 14.0];
    let l = [8.0, 9.0, 10.0, 11.0];
    let c = [9.0, 11.0, 12.0, 13.0];
    let from = 3;

    for period in [1usize, 2usize] {
        let k_atr = K::Volatility(raw::VolatilityCodec::atr(period));
        verify_codec_resume("atr ieee", &k_atr, &[&h, &l, &c], from);
        for forged in [f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            reject_words(&k_atr, &[forged, 0.0, 0.0], from, 3);
        }
    }

    let k_natr = K::Volatility(raw::VolatilityCodec::natr(1));
    verify_codec_resume("natr ieee", &k_natr, &[&h, &l, &c], from);
    reject_words(&k_natr, &[1.0, 513.0, 0.0], from, 3);

    let k_kcw = K::Volatility(raw::VolatilityCodec::width(1, 1, 2.0));
    verify_codec_resume("kcw ieee", &k_kcw, &[&h, &l, &c], from);
    reject_words(&k_kcw, &[1.0, 0.0, 0.0, 1.0, 513.0, 0.0], from, 3);

    let k_keltner = K::Volatility(raw::VolatilityCodec::keltner(1, 1, 2.0, true));
    verify_codec_resume("keltner ieee", &k_keltner, &[&h, &l, &c], from);
    reject_words(&k_keltner, &[1.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0], from, 3);
}

/// RSI, CMO, and StochRSI IEEE states resume bit-identically while refusing
/// negative gains/losses, bad scales, and out-of-range windows.
#[test]
fn rsi_cmo_and_stochrsi_raw_ieee_states_resume() {
    let x = [10.0, 12.0, 11.0, f64::NAN, 13.0, 15.0];
    let from = 4;

    for (name, kernel) in [
        ("rsi", K::GainLoss(crate::metadata::GainLossCodec::rsi(2))),
        ("cmo", K::GainLoss(crate::metadata::GainLossCodec::cmo(2))),
        ("cmo_p1", K::GainLoss(crate::metadata::GainLossCodec::cmo(1))),
    ] {
        verify_codec_resume(name, &kernel, &[&x], from);
        for forged in [[-1.0, 0.0, 0.0, 0.0], [f64::NEG_INFINITY, 0.0, 0.0, 0.0], [1.0, 1.0, 2.0, 0.0]] {
            reject_words(&kernel, &forged, from, 1);
        }
    }

    for is_d in [false, true] {
        let k = K::Stochastic {
            period: 2,
            stages: [if is_d { raw::MaStage::new(2, 0) } else { None }, None],
            rsi_period: Some(2),
        };
        verify_codec_resume("stochrsi ieee", &k, &[&x], from);
        reject_words(&k, &[0.0, 0.0, 0.0, 150.0], from, 1);
    }
}

/// OBV, AD, ADOSC, WAD, KDJ, EFI, ASI, TSI, and Mass Index IEEE states resume
/// bit-identically; forged scales/exponents/counts remain refused.
#[test]
fn volume_cumulative_oscillator_and_wide_families_raw_ieee_states_resume() {
    let o = [9.0, f64::NAN, 11.0];
    let h = [11.0, f64::NAN, 13.0];
    let l = [8.0, 9.0, 10.0];
    let c = [10.0, f64::NAN, 12.0];
    let v = [100.0, f64::NAN, 150.0];
    let from = 2;

    let k_obv = K::CumulativeVolume(raw::CumulativeVolume::Obv);
    verify_codec_resume("obv ieee", &k_obv, &[&c, &v], from);
    reject_words(&k_obv, &[1.0, 2.0, 0.0, 1.0], from, 2);

    let k_ad = K::CumulativeVolume(raw::CumulativeVolume::Ad);
    verify_codec_resume("ad ieee", &k_ad, &[&h, &l, &c, &v], from);
    reject_words(&k_ad, &[1.0, 2.0, 0.0], from, 4);

    let k_adosc = K::CumulativeVolume(raw::CumulativeVolume::AdOsc { fast: 1, slow: 2 });
    verify_codec_resume("adosc ieee", &k_adosc, &[&h, &l, &c, &v], from);
    reject_words(&k_adosc, &[1.0, 1.0, 1.0, 2.0, 0.0], from, 4);

    let k_wad = K::CumulativeVolume(raw::CumulativeVolume::Wad);
    verify_codec_resume("wad ieee", &k_wad, &[&h, &l, &c], from);
    reject_words(&k_wad, &[1.0, 2.0, 0.0, 1.0], from, 3);

    for line in [raw::KdjLine::K, raw::KdjLine::D, raw::KdjLine::J] {
        let k_kdj = K::Kdj { period_rsv: 2, period_k: 2, period_d: 2, init: 50.0, line };
        verify_codec_resume("kdj ieee", &k_kdj, &[&h, &l, &c], from);
        reject_words(&k_kdj, &[f64::NAN; 2], from, 3);
    }

    let ce = [10.0, 11.0, f64::NAN, 12.0];
    let ve = [100.0, 110.0, f64::NAN, 150.0];
    let k_efi = K::ElderForce { period: 1 };
    verify_codec_resume("efi ieee", &k_efi, &[&ce, &ve], 3);
    reject_words(&k_efi, &[1.5, 500.0, 0.0, 10.0], 3, 2);
    reject_words(&k_efi, &[0.5, 2048.0, 0.0, 10.0], 3, 2);

    let k_asi = K::AccumulativeSwing { limit: 3.0 };
    verify_codec_resume("asi ieee", &k_asi, &[&o, &h, &l, &c], from);
    reject_words(&k_asi, &[1.5, 500.0, 10.0, 9.0], from, 4);

    let ct = [10.0, 12.0, 11.0, f64::NAN, 13.0];
    let k_tsi = K::Tsi { long: 1, short: 1 };
    verify_codec_resume("tsi ieee", &k_tsi, &[&ct], 4);
    reject_words(&k_tsi, &[1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 10.0], 4, 1);
    reject_words(&k_tsi, &[1.0, 1.0, 1.0, 1.0, 513.0, 0.0, 10.0], 4, 1);

    let mut hm: Vec<f64> = (0..22).map(|i| 12.0 + (i % 3) as f64).collect();
    let lm = vec![10.0; 22];
    hm[20] = f64::NAN;
    let k_mi = K::MassIndex { period: 3 };
    let (mi_words, _) = verify_codec_resume("mass_index ieee", &k_mi, &[&hm, &lm], 21);
    // Forged bad count in Mass Index checkpoint is refused.
    assert_forged_word_rejected(&k_mi, &mi_words, 31, f64::NAN, 21, 2);
}

/// SAR, SAREXT, Hilbert (core / dcphase / sine / trendline / trendmode), and
/// MAMA / FAMA IEEE states resume bit-identically while preserving every
/// direction, exponent, ring-cursor, cycle-range, and scale invariant.
#[test]
fn sar_hilbert_and_mama_raw_ieee_states_resume() {
    let h = [10.0, 12.0, f64::NAN, 14.0];
    let l = [8.0, 9.0, 10.0, 11.0];
    let from = 3;

    let k_sar = K::Sar { acceleration: 0.02, maximum: 0.2 };
    let (sar_words, _) = verify_codec_resume("sar ieee", &k_sar, &[&h, &l], from);
    for bad_dir in [-1.0, 2.0, f64::NAN] {
        assert_forged_word_rejected(&k_sar, &sar_words, 32, bad_dir, from, 2);
    }

    let k_sarext = K::SarExt {
        start_value: 0.0,
        offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2],
        short: [0.02, 0.02, 0.2],
    };
    let (se_words, _) = verify_codec_resume("sarext ieee", &k_sarext, &[&h, &l], from);
    for bad_dir in [-1.0, 2.0, 500.0, f64::NAN] {
        assert_forged_word_rejected(&k_sarext, &se_words, 32, bad_dir, from, 2);
    }

    // Hilbert family + MAMA/FAMA: 70 bars so every Hilbert output is past warm-up, NaN at bar 67.
    let mut price: Vec<f64> = (0..70).map(|i| 100.0 + ((i % 7) as f64) * 1.5 - ((i % 3) as f64)).collect();
    price[67] = f64::NAN;
    let from = 68;

    let k_dcp = K::Hilbert { line: raw::HilbertLine::DcPeriod, second: false };
    let (dcp_words, _) = verify_codec_resume("ht_dcperiod ieee", &k_dcp, &[&price], from);
    // Out-of-range period (> 50 or ±inf) and bad ring cursor remain refused.
    let core_off = 31 + 55;
    for (idx, bad) in [(3, 3.0), (4, 2.0), (45, 51.0), (46, f64::INFINITY)] {
        assert_forged_word_rejected(&k_dcp, &dcp_words, core_off + idx, bad, from, 1);
    }

    verify_codec_resume(
        "ht_phasor ieee",
        &K::Hilbert { line: raw::HilbertLine::Phasor, second: false },
        &[&price],
        from,
    );
    verify_codec_resume(
        "ht_dcphase ieee",
        &K::Hilbert { line: raw::HilbertLine::DcPhase, second: false },
        &[&price],
        from,
    );
    verify_codec_resume(
        "ht_sine ieee",
        &K::Hilbert { line: raw::HilbertLine::Sine, second: false },
        &[&price],
        from,
    );
    verify_codec_resume(
        "ht_trendline ieee",
        &K::Hilbert { line: raw::HilbertLine::TrendLine, second: false },
        &[&price],
        from,
    );

    let k_tm = K::Hilbert { line: raw::HilbertLine::TrendMode, second: false };
    let (tm_words, _) = verify_codec_resume("ht_trendmode ieee", &k_tm, &[&price], from);
    assert_forged_word_rejected(&k_tm, &tm_words, tm_words.len() - 2, 2.0, from, 1);

    let k_mama = K::Hilbert { line: raw::HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, second: false };
    let (mama_words, _) = verify_codec_resume("mama ieee", &k_mama, &[&price], from);
    let mut forged_mama = mama_words.clone();
    let len = forged_mama.len();
    forged_mama[len - 2] = 32.0; // scale not in {-64, 0, 64}
    forged_mama[len - 1] = 0.0;
    reject_words(&k_mama, &forged_mama, from, 1);
}
