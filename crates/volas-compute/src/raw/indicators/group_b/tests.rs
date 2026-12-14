use super::*;
use crate::raw::codec_test_support::{capture_words, resume_batch, workspace};
use crate::raw::indicators::{CumulativeVolume, VolatilityCodec};
use crate::raw::indicators::test_support::*;
use crate::{IndicatorCodec, IndicatorKernel};
use crate::{Clock, IndicatorOptions};

#[test]
fn a_declined_keltner_resume_leaves_candidate_untouched() {
    let close = [10.0, 11.0, 12.0];
    let kernel = IndicatorKernel::Volatility(VolatilityCodec::keltner(2, 2, 2.0, true));
    let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let mut candidate = vec![-0.0, f64::from_bits(0x7ff8_0000_0000_1234)];
    let before: Vec<u64> = candidate.iter().map(|v| v.to_bits()).collect();
    assert!(codec.advance_scalar_words(&[9.0, 1.0], &mut candidate, 0, &[Some(close[0]); 3].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    assert_eq!(candidate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before);
}

#[test]
fn cumulative_capture_on_empty_resumes_full_series() {
    let (high, low, close) = ohlc(20);
    let open: Vec<f64> = close.iter().map(|c| c - 0.3).collect();
    let (hc, lc, cc, oc) = (col(&high), col(&low), col(&close), col(&open));
    let wad_full = values(crate::indicators::wad(&hc, &lc, &cc, obs_options(), &mut budget()).unwrap());
    let wad_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Wad);
    let st = capture_words(wad_k.clone(), &[&[], &[], &[]], 0).unwrap();
    let (tail, _) = resume_batch(wad_k, &[&high, &low, &close], 0, 0, &st).unwrap();
    assert_bits(&tail, &wad_full, "wad empty");

    let asi_full = values(crate::indicators::asi(&oc, &hc, &lc, &cc, 3.0, obs_options(), &mut budget()).unwrap());
    let asi_k = IndicatorKernel::AccumulativeSwing { limit: 3.0 };
    let st = capture_words(asi_k.clone(), &[&[], &[], &[], &[]], 0).unwrap();
    let (tail, _) = resume_batch(asi_k, &[&open, &high, &low, &close], 0, 0, &st).unwrap();
    assert_bits(&tail, &asi_full, "asi empty");
}

/// wad / asi resume, fed the carried state of a full compute over the head `[0, from)`,
/// reproduces the tail of a full compute over the whole input — bit-for-bit.
#[test]
fn cumulative_resume_is_bit_identical_to_full() {
    let (high, low, close) = ohlc(160);
    let open: Vec<f64> = close.iter().map(|c| c - 0.3).collect();
    let (hc, lc, cc, oc) = (col(&high), col(&low), col(&close), col(&open));
    let wad_full = values(crate::indicators::wad(&hc, &lc, &cc, obs_options(), &mut budget()).unwrap());
    let asi_full = values(crate::indicators::asi(&oc, &hc, &lc, &cc, 3.0, obs_options(), &mut budget()).unwrap());
    let wad_k = IndicatorKernel::CumulativeVolume(CumulativeVolume::Wad);
    let asi_k = IndicatorKernel::AccumulativeSwing { limit: 3.0 };
    for &from in &[1usize, 2, 40, 80, 159] {
        let st = capture_words(wad_k.clone(), &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
        let (tail, _) = resume_batch(wad_k.clone(), &[&high, &low, &close], 0, from, &st).unwrap();
        assert_bits(&tail, &wad_full[from..], "wad");

        let st = capture_words(asi_k.clone(), &[&open[..from], &high[..from], &low[..from], &close[..from]], 0).unwrap();
        let (tail, _) = resume_batch(asi_k.clone(), &[&open, &high, &low, &close], 0, from, &st).unwrap();
        assert_bits(&tail, &asi_full[from..], "asi");
    }
}

/// Supertrend blanks before its ATR seeds, and its resume reproduces a full recompute
/// bit-for-bit — including the recursive band-tightening and trend flips.
#[test]
fn supertrend_resume_and_guards() {
    let (high, low, close) = ohlc(160);
    let (hc, lc, cc) = (col(&high), col(&low), col(&close));
    let short_st = values(crate::indicators::supertrend(&col(&high[..5]), &col(&low[..5]), &col(&close[..5]), 10, 3.0, false, obs_options(), &mut budget()).unwrap());
    assert!(short_st.iter().all(|x| x.is_nan()));
    let line_full = values(crate::indicators::supertrend(&hc, &lc, &cc, 10, 3.0, false, obs_options(), &mut budget()).unwrap());
    let dir_full = values(crate::indicators::supertrend(&hc, &lc, &cc, 10, 3.0, true, obs_options(), &mut budget()).unwrap());
    let line_k = IndicatorKernel::Volatility(VolatilityCodec::supertrend(10, 3.0, false));
    let dir_k = IndicatorKernel::Volatility(VolatilityCodec::supertrend(10, 3.0, true));
    for &from in &[5usize, 11, 20, 80, 159] {
        let st = capture_words(line_k.clone(), &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
        let (line, _) = resume_batch(line_k.clone(), &[&high, &low, &close], 0, from, &st).unwrap();
        assert_bits(&line, &line_full[from..], "supertrend");
        let st = capture_words(dir_k.clone(), &[&high[..from], &low[..from], &close[..from]], 0).unwrap();
        let (dir, _) = resume_batch(dir_k.clone(), &[&high, &low, &close], 0, from, &st).unwrap();
        assert_bits(&dir, &dir_full[from..], "supertrend.direction");
    }
}

#[test]
fn mike_lines_agree_with_their_scalar_support_and_resistance_formulas() {
    let high = [8.0];
    let low = [3.0];
    let close = [4.0];
    let cases = [
        (MikeLine::WeakR, 7.0), (MikeLine::MidR, 10.0), (MikeLine::StrongR, 13.0),
        (MikeLine::WeakS, 2.0), (MikeLine::MidS, 0.0), (MikeLine::StrongS, -2.0),
    ];
    for (line, expected) in cases {
        let typical = 5.0;
        let (hi, lo) = (high[0], low[0]);
        let scalar = match line {
            MikeLine::WeakR => 2.0 * typical - lo,
            MikeLine::MidR => typical + hi - lo,
            MikeLine::StrongR => mike_strong_value(hi, lo),
            MikeLine::WeakS => 2.0 * typical - hi,
            MikeLine::MidS => typical - hi + lo,
            MikeLine::StrongS => mike_strong_value(lo, hi),
        };
        assert_eq!(scalar, expected);
        let got = values(crate::indicators::mike(&col(&high), &col(&low), &col(&close), 1, line, 0, prop_options(), &mut budget()).unwrap());
        assert_eq!(got, [expected]);
    }
}
