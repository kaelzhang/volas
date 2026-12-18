//! Decoder-boundary tests for kernel word decoders (`IndicatorCodec::decode_state`).
//!
//! Covers the 58-case tamper matrix (48 refusals + 10 positive IEEE bit-preservation
//! round-trips), recursive MA/MACDEXT carried tails, `stoch_momentum`, SAR/SAREXT,
//! `linearreg`/`wma` counts, `rsi:5` NaN vs ±inf, `atr:5` short slots, 8 non-MAVP
//! malformed kernel decoders, extra kernel words, `ema:2` vs `smma:2`, `atr:2` vs
//! `natr:2`, `stddev:3` narrow-dispersion consistency, `supertrend:1,1` 9-ULP
//! direction encodings, and `ht_trendmode` max run count (`2^31 - 1`).

mod support;

use support::{
    assert_invalid_state, capture_record, encode_record, ohlcv, price_walk, with_budget,
    HILBERT_CORE, MASS_CASCADE, MASS_CASCADE_CURSOR, Ohlcv, SMOOTH_SCALE, SMOOTH_STAGE,
    SMOOTH_VALUE,
};
use volas_compute::metadata::{
    CumulativeVolume, DirectionalLine, GainLossCodec, HilbertLine, KdjLine, LinregLine, MaStage,
    Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep};
use volas_compute::IndicatorOptions;
use volas_core::{Column, Scalar};

fn codec(kernel: IndicatorKernel) -> IndicatorCodec {
    IndicatorCodec::new(kernel, IndicatorOptions::default()).expect("valid codec")
}

fn ma_stage(period: usize, matype: usize) -> MaStage {
    MaStage::new(period, matype).expect("valid ma stage")
}

enum Inputs {
    Close,
    Hl,
    Hlc,
    Ohlc,
    Cv,
    Hlcv,
}

fn select_columns(data: &Ohlcv, inputs: Inputs) -> Vec<&Column> {
    match inputs {
        Inputs::Close => vec![&data.close],
        Inputs::Hl => vec![&data.high, &data.low],
        Inputs::Hlc => vec![&data.high, &data.low, &data.close],
        Inputs::Ohlc => vec![&data.open, &data.high, &data.low, &data.close],
        Inputs::Cv => vec![&data.close, &data.volume],
        Inputs::Hlcv => vec![&data.high, &data.low, &data.close, &data.volume],
    }
}

fn apply_body_edits(body: &mut [f64], edits: &[(isize, f64)]) {
    let len = body.len() as isize;
    for &(slot, value) in edits {
        let idx = if slot < 0 { (len + slot) as usize } else { slot as usize };
        body[idx] = value;
    }
}

#[test]
fn tamper_matrix_kernel_states_refuse_invalid_and_preserve_ieee_payloads() {
    let n = 90;
    let data = ohlcv(n);
    let mama_line = HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 };

    // (label, kernel, inputs, body_edits, expect_ieee_bit_preserve)
    type KernelTamperCase<'a> = (&'a str, IndicatorKernel, Inputs, Vec<(isize, f64)>, bool);
    let cases: Vec<KernelTamperCase<'_>> = vec![
        ("rsi:5 neg avg", IndicatorKernel::GainLoss(GainLossCodec::rsi(5)), Inputs::Close, vec![(5, -10.0)], false),
        ("rsi:5 nan tag", IndicatorKernel::GainLoss(GainLossCodec::rsi(5)), Inputs::Close, vec![(2, f64::NAN)], false),
        ("cmo:5 neg", IndicatorKernel::GainLoss(GainLossCodec::cmo(5)), Inputs::Close, vec![(4, -5.0)], false),
        ("adxr:5 -999", IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 5 }, Inputs::Hlc, vec![(6, -999.0)], false),
        ("adxr:5 150", IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 5 }, Inputs::Hlc, vec![(6, 150.0)], false),
        ("dx:5 -1", IndicatorKernel::Directional { line: DirectionalLine::Dx, period: 5 }, Inputs::Hlc, vec![(5, -1.0)], false),
        ("adx:5 inf", IndicatorKernel::Directional { line: DirectionalLine::Adx, period: 5 }, Inputs::Hlc, vec![(6, f64::INFINITY)], false),
        ("plus_dm:5 -1", IndicatorKernel::Directional { line: DirectionalLine::PlusMovement, period: 5 }, Inputs::Hl, vec![(23, -1.0)], false),
        ("plus_di:5 nan poison", IndicatorKernel::Directional { line: DirectionalLine::PlusIndicator, period: 5 }, Inputs::Hlc, vec![(19, f64::NAN)], false),
        ("crsi:3,2,5 inf", IndicatorKernel::ConnorsRsi { rsi_len: 3, streak_len: 2, rank_len: 5 }, Inputs::Close, vec![(-1, f64::INFINITY)], false),
        ("crsi:3,2,5 1.5", IndicatorKernel::ConnorsRsi { rsi_len: 3, streak_len: 2, rank_len: 5 }, Inputs::Close, vec![(-1, 1.5)], false),
        ("ema:5 nan", IndicatorKernel::Smoothing(SmoothingCodec::ema(5)), Inputs::Close, vec![(0, f64::NAN)], false),
        ("smma:5 inf", IndicatorKernel::Smoothing(SmoothingCodec::wilder(5)), Inputs::Close, vec![(2, f64::INFINITY)], false),
        ("dema:5 scale inf", IndicatorKernel::MovingAverage(ma_stage(5, 3)), Inputs::Close, vec![((SMOOTH_STAGE + SMOOTH_SCALE + 1) as isize, f64::INFINITY)], false),
        ("tema:5 nan", IndicatorKernel::MovingAverage(ma_stage(5, 4)), Inputs::Close, vec![((2 * SMOOTH_STAGE + SMOOTH_VALUE) as isize, f64::NAN)], false),
        ("t3:5,0.7 nan", IndicatorKernel::Tillson { period: 5, vfactor: 0.7 }, Inputs::Close, vec![((5 * SMOOTH_STAGE + SMOOTH_VALUE) as isize, f64::NAN)], false),
        ("macd:3,6 nan", IndicatorKernel::Macd { fast: 3, slow: 6, signal: None, histogram: false }, Inputs::Close, vec![(SMOOTH_VALUE as isize, f64::NAN)], false),
        ("macd.signal:3,6,4 nan", IndicatorKernel::Macd { fast: 3, slow: 6, signal: Some(4), histogram: false }, Inputs::Close, vec![((2 * SMOOTH_STAGE + SMOOTH_VALUE) as isize, f64::NAN)], false),
        ("kdj.d:9,3,3 inf", IndicatorKernel::Kdj { period_rsv: 9, period_k: 3, period_d: 3, init: 50.0, line: KdjLine::D }, Inputs::Hlc, vec![(-4, f64::INFINITY)], false),
        ("obv inf", IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv), Inputs::Cv, vec![(2, f64::INFINITY)], false),
        ("ad nan (ieee)", IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad), Inputs::Hlcv, vec![(0, f64::NAN)], true),
        ("adosc:3,6 inf (ieee)", IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast: 3, slow: 6 }), Inputs::Hlcv, vec![(3, f64::INFINITY)], true),
        ("wad inf", IndicatorKernel::CumulativeVolume(CumulativeVolume::Wad), Inputs::Hlc, vec![(2, f64::INFINITY)], false),
        ("pvt inf", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvt), Inputs::Cv, vec![(2, f64::INFINITY)], false),
        ("nvi inf", IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi), Inputs::Cv, vec![(1, f64::INFINITY)], false),
        ("pvi nan", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvi), Inputs::Cv, vec![(2, f64::NAN)], false),
        ("efi:5 inf (ieee)", IndicatorKernel::ElderForce { period: 5 }, Inputs::Cv, vec![(1, f64::INFINITY)], true),
        ("efi:5 scale inf", IndicatorKernel::ElderForce { period: 5 }, Inputs::Cv, vec![(8, f64::INFINITY)], false),
        ("efi:5 nan", IndicatorKernel::ElderForce { period: 5 }, Inputs::Cv, vec![(0, f64::NAN)], false),
        ("asi:3.0 inf", IndicatorKernel::AccumulativeSwing { limit: 3.0 }, Inputs::Ohlc, vec![(2, f64::INFINITY)], false),
        ("asi:3.0 nan", IndicatorKernel::AccumulativeSwing { limit: 3.0 }, Inputs::Ohlc, vec![(4, f64::NAN)], false),
        ("keltner.upper:5,5,2.0 nan", IndicatorKernel::Volatility(VolatilityCodec::keltner(5, 5, 2.0, true)), Inputs::Hlc, vec![(SMOOTH_VALUE as isize, f64::NAN)], false),
        ("keltner.upper:5,5,2.0 scale inf", IndicatorKernel::Volatility(VolatilityCodec::keltner(5, 5, 2.0, true)), Inputs::Hlc, vec![((SMOOTH_STAGE + 10) as isize, f64::INFINITY)], false),
        ("kcw:5,5,2.0 scale nan", IndicatorKernel::Volatility(VolatilityCodec::width(5, 5, 2.0)), Inputs::Hlc, vec![((SMOOTH_STAGE + 10) as isize, f64::NAN)], false),
        ("natr:5 nan (ieee)", IndicatorKernel::Volatility(VolatilityCodec::natr(5)), Inputs::Hlc, vec![(3, f64::NAN)], true),
        ("atr:5 inf (ieee)", IndicatorKernel::Volatility(VolatilityCodec::atr(5)), Inputs::Hlc, vec![(3, f64::INFINITY)], true),
        ("trix:5 nan", IndicatorKernel::Trix { period: 5 }, Inputs::Close, vec![((SMOOTH_STAGE + SMOOTH_VALUE) as isize, f64::NAN)], false),
        ("tsi:6,3 neg abs", IndicatorKernel::Tsi { long: 6, short: 3 }, Inputs::Close, vec![((1 + 2 * SMOOTH_STAGE + SMOOTH_VALUE) as isize, -1.0)], false),
        ("tsi:6,3 inf (ieee)", IndicatorKernel::Tsi { long: 6, short: 3 }, Inputs::Close, vec![(0, f64::INFINITY)], true),
        ("mass_index:5 nan", IndicatorKernel::MassIndex { period: 5 }, Inputs::Hl, vec![((MASS_CASCADE_CURSOR + SMOOTH_VALUE) as isize, f64::NAN)], false),
        ("kama:5 nan", IndicatorKernel::MovingAverage(ma_stage(5, 6)), Inputs::Close, vec![(38, f64::NAN)], false),
        ("maxindex:5 nan", IndicatorKernel::ExtremeIndex { period: 5, maximum: true }, Inputs::Close, vec![(39, f64::NAN)], false),
        ("minindex:5 inf", IndicatorKernel::ExtremeIndex { period: 5, maximum: false }, Inputs::Close, vec![(39, f64::INFINITY)], false),
        ("supertrend.direction:5,3.0 nan", IndicatorKernel::Volatility(VolatilityCodec::supertrend(5, 3.0, true)), Inputs::Hlc, vec![(3, f64::NAN)], false),
        ("supertrend.direction:5,3.0 0.0", IndicatorKernel::Volatility(VolatilityCodec::supertrend(5, 3.0, true)), Inputs::Hlc, vec![(3, 0.0)], false),
        ("supertrend:5,3.0 bands nan (ieee)", IndicatorKernel::Volatility(VolatilityCodec::supertrend(5, 3.0, false)), Inputs::Hlc, vec![(4, f64::NAN), (5, f64::NAN)], true),
        ("supertrend:5,3.0 scale inf", IndicatorKernel::Volatility(VolatilityCodec::supertrend(5, 3.0, false)), Inputs::Hlc, vec![(10, f64::INFINITY)], false),
        ("mama.fama nan (ieee)", IndicatorKernel::Hilbert { line: mama_line, second: true }, Inputs::Close, vec![((HILBERT_CORE + 62) as isize, f64::NAN)], true),
        ("ht_dcperiod -100", IndicatorKernel::Hilbert { line: HilbertLine::DcPeriod, second: false }, Inputs::Close, vec![((HILBERT_CORE + 45) as isize, -100.0), ((HILBERT_CORE + 46) as isize, -100.0)], false),
        ("ht_dcperiod nan (ieee)", IndicatorKernel::Hilbert { line: HilbertLine::DcPeriod, second: false }, Inputs::Close, vec![((HILBERT_CORE + 45) as isize, f64::NAN)], true),
        ("ht_dcperiod core+3 inf", IndicatorKernel::Hilbert { line: HilbertLine::DcPeriod, second: false }, Inputs::Close, vec![((HILBERT_CORE + 3) as isize, f64::INFINITY)], false),
        ("ht_dcphase -100", IndicatorKernel::Hilbert { line: HilbertLine::DcPhase, second: false }, Inputs::Close, vec![((HILBERT_CORE + 45) as isize, -100.0), ((HILBERT_CORE + 46) as isize, -100.0)], false),
        ("ht_dcphase core+61 nan", IndicatorKernel::Hilbert { line: HilbertLine::DcPhase, second: false }, Inputs::Close, vec![((HILBERT_CORE + 61) as isize, f64::NAN)], false),
        ("ht_trendline -100", IndicatorKernel::Hilbert { line: HilbertLine::TrendLine, second: false }, Inputs::Close, vec![((HILBERT_CORE + 45) as isize, -100.0), ((HILBERT_CORE + 46) as isize, -100.0)], false),
        ("ht_trendline inf (ieee)", IndicatorKernel::Hilbert { line: HilbertLine::TrendLine, second: false }, Inputs::Close, vec![((HILBERT_CORE + 61) as isize, f64::INFINITY)], true),
        ("ht_sine -100", IndicatorKernel::Hilbert { line: HilbertLine::Sine, second: false }, Inputs::Close, vec![((HILBERT_CORE + 45) as isize, -100.0), ((HILBERT_CORE + 46) as isize, -100.0)], false),
        ("ht_trendmode -100", IndicatorKernel::Hilbert { line: HilbertLine::TrendMode, second: false }, Inputs::Close, vec![((HILBERT_CORE + 45) as isize, -100.0), ((HILBERT_CORE + 46) as isize, -100.0)], false),
        ("ht_trendmode tag 2.0", IndicatorKernel::Hilbert { line: HilbertLine::TrendMode, second: false }, Inputs::Close, vec![(-1, 2.0)], false),
    ];

    assert_eq!(cases.len(), 58);
    assert_eq!(cases.iter().filter(|c| c.4).count(), 10);
    assert_eq!(cases.iter().filter(|c| !c.4).count(), 48);

    with_budget(Some(8 << 20), |ws| {
        for (label, kernel, inputs, edits, expect_ieee_preserve) in cases {
            let c = codec(kernel);
            let cols = select_columns(&data, inputs);
            let mut record = capture_record(&c, &cols, 0, 0..n, ws);
            apply_body_edits(record.body_mut(), &edits);
            let packed = record.pack();
            if expect_ieee_preserve {
                let decoded = c
                    .decode_state(&packed, ws)
                    .unwrap_or_else(|e| panic!("{label}: expected IEEE payload acceptance, got {e:?}"));
                let roundtrip = encode_record(&c, &decoded, ws);
                assert_eq!(
                    roundtrip.word_bits(),
                    record.word_bits(),
                    "{label}: IEEE payload bits must round-trip bit-for-bit"
                );
            } else {
                assert_invalid_state(c.decode_state(&packed, ws), label);
            }
        }
    });
}

#[test]
fn recursive_ma_stage_corrupt_carried_tail_is_refused() {
    let n = 60;
    let data = ohlcv(n);
    let cases: Vec<(&str, IndicatorKernel, Inputs, isize)> = vec![
        (
            "apo:2,4,6",
            IndicatorKernel::MovingAverageDifference {
                fast: ma_stage(2, 6),
                slow: ma_stage(4, 6),
                signal: None,
                histogram: false,
            },
            Inputs::Close,
            -2,
        ),
        (
            "ppo:2,4,6",
            IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 4, 6).expect("ppo kama")),
            Inputs::Close,
            -2,
        ),
        (
            "macdext.signal:2,6,4,6,3,6",
            IndicatorKernel::MovingAverageDifference {
                fast: ma_stage(2, 6),
                slow: ma_stage(4, 6),
                signal: Some(ma_stage(3, 6)),
                histogram: false,
            },
            Inputs::Close,
            -12,
        ),
        (
            "stoch.k:4,2,6",
            IndicatorKernel::Stochastic {
                period: 4,
                stages: [Some(ma_stage(2, 6)), None],
                rsi_period: None,
            },
            Inputs::Hlc,
            -2,
        ),
        (
            "stochf.d:4,2,6",
            IndicatorKernel::Stochastic {
                period: 4,
                stages: [Some(ma_stage(2, 6)), None],
                rsi_period: None,
            },
            Inputs::Hlc,
            -2,
        ),
        (
            "stochrsi.d:4,4,2,6",
            IndicatorKernel::Stochastic {
                period: 4,
                stages: [Some(ma_stage(2, 6)), None],
                rsi_period: Some(4),
            },
            Inputs::Close,
            -2,
        ),
    ];

    with_budget(Some(8 << 20), |ws| {
        for (label, kernel, inputs, tail_offset) in cases {
            let c = codec(kernel);
            let cols = select_columns(&data, inputs);
            let mut record = capture_record(&c, &cols, 0, 0..n, ws);
            apply_body_edits(record.body_mut(), &[(tail_offset, f64::NAN)]);
            assert_invalid_state(c.decode_state(&record.pack(), ws), label);
        }
    });
}

#[test]
fn stoch_momentum_corrupt_ema_value_or_observation_position_is_refused() {
    let n = 40;
    let data = ohlcv(n);
    let kernels = [
        ("stoch_momentum:2,3", IndicatorKernel::StochasticMomentum { period: 2, smoothing: 3, signal: None }),
        ("stoch_momentum.signal:2,3,2", IndicatorKernel::StochasticMomentum { period: 2, smoothing: 3, signal: Some(2) }),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel) in kernels {
            let c = codec(kernel);
            let base = capture_record(&c, &[&data.high, &data.low, &data.close], 0, 0..n, ws);
            for (kind, offset) in [("ema-value", 4_usize), ("observation-position", 2)] {
                let mut forged = base.clone();
                forged.body_mut()[55 + offset] = f64::NAN;
                assert_invalid_state(
                    c.decode_state(&forged.pack(), ws),
                    &format!("{label} {kind}"),
                );
            }
        }
    });
}

#[test]
fn sar_and_sarext_invalid_direction_or_exponent_is_refused() {
    let n = 25;
    let data = ohlcv(n);
    let sar = IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let sarext = IndicatorKernel::SarExt {
        start_value: 0.0,
        offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2],
        short: [0.02, 0.02, 0.2],
    };

    let cases: Vec<(&str, IndicatorKernel, f64)> = vec![
        ("sar -1.0", sar.clone(), -1.0),
        ("sar nan", sar.clone(), f64::NAN),
        ("sar 2.0", sar, 2.0),
        ("sarext -1.0", sarext.clone(), -1.0),
        ("sarext 500.0", sarext.clone(), 500.0),
        ("sarext 2.0", sarext.clone(), 2.0),
        ("sarext nan", sarext, f64::NAN),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel, bad_dir) in cases {
            let c = codec(kernel);
            let mut record = capture_record(&c, &[&data.high, &data.low], 0, 0..n, ws);
            record.body_mut()[1] = bad_dir;
            assert_invalid_state(c.decode_state(&record.pack(), ws), label);
        }
    });
}

#[test]
fn linreg_and_wma_out_of_bound_counts_are_refused() {
    let n = 25;
    let data = ohlcv(n);
    let kernels = [
        ("linearreg:5", IndicatorKernel::LinearRegression { period: 5, line: LinregLine::Value }),
        ("wma:5", IndicatorKernel::MovingAverage(ma_stage(5, 2))),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel) in kernels {
            let c = codec(kernel);
            let base = capture_record(&c, &[&data.close], 0, 0..n, ws);
            for slot in [0_usize, 2] {
                let mut forged = base.clone();
                forged.body_mut()[slot] = 999.0;
                assert_invalid_state(
                    c.decode_state(&forged.pack(), ws),
                    &format!("{label} slot={slot}"),
                );
            }
        }
    });
}

#[test]
fn rsi_nan_without_poison_is_refused_while_infinities_preserve_bits() {
    let n = 60;
    let close_vals = price_walk(n, 11);
    let close = Column::f64(close_vals.clone());
    let c = codec(IndicatorKernel::GainLoss(GainLossCodec::rsi(5)));

    with_budget(Some(4 << 20), |ws| {
        let base = capture_record(&c, &[&close], 0, 0..n, ws);
        assert_eq!(base.body()[0], 6.0);
        assert_eq!(base.body()[2], 1.0);
        assert_eq!(base.body()[3], close_vals[n - 1]);

        // NaN without poisoned activity tag must be refused.
        let mut with_nan = base.clone();
        with_nan.body_mut()[3] = f64::NAN;
        assert_invalid_state(c.decode_state(&with_nan.pack(), ws), "rsi:5 unpoisoned NaN");

        // ±inf are admitted and round-trip bit-for-bit.
        for inf in [f64::INFINITY, f64::NEG_INFINITY] {
            let mut with_inf = base.clone();
            with_inf.body_mut()[3] = inf;
            let decoded = c.decode_state(&with_inf.pack(), ws).expect("rsi:5 inf must be admitted");
            let roundtrip = encode_record(&c, &decoded, ws);
            assert_eq!(roundtrip.word_bits(), with_inf.word_bits());
        }
    });
}

#[test]
fn atr_short_slot_counts_are_refused() {
    let n = 60;
    let close_vals = price_walk(n, 11);
    let high = Column::f64(close_vals.iter().map(|v| v + 1.0).collect());
    let low = Column::f64(close_vals.iter().map(|v| v - 1.0).collect());
    let close = Column::f64(close_vals.clone());
    let c = codec(IndicatorKernel::Volatility(VolatilityCodec::atr(5)));

    with_budget(Some(4 << 20), |ws| {
        let base = capture_record(&c, &[&high, &low, &close], 0, 0..n, ws);
        assert_eq!(base.body()[0], 1.0);
        assert_eq!(base.body()[6], close_vals[n - 1]);

        let body_start = base.body_offset();
        let mut none = base.clone();
        none.words.truncate(body_start);
        assert_invalid_state(c.decode_state(&none.pack(), ws), "atr:5 zero body slots");

        let mut two = base.clone();
        two.words.remove(body_start + 6);
        assert_invalid_state(c.decode_state(&two.pack(), ws), "atr:5 missing trailing slot");
    });
}

#[test]
fn malformed_non_mavp_kernel_decoders_are_refused() {
    let n = 30;
    let close_vals: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    let data = Ohlcv {
        open: Column::f64(close_vals.iter().map(|c| c - 0.5).collect()),
        high: Column::f64(close_vals.iter().map(|c| c + 1.0).collect()),
        low: Column::f64(close_vals.iter().map(|c| c - 1.0).collect()),
        close: Column::f64(close_vals),
        volume: Column::f64(vec![100.0; n]),
        periods: Column::f64(vec![3.0; n]),
    };

    // (label, kernel, inputs, slot, switch_to_warmup, bad_value)
    let cases: Vec<(&str, IndicatorKernel, Inputs, usize, bool, f64)> = vec![
        ("atr:2 neg", IndicatorKernel::Volatility(VolatilityCodec::atr(2)), Inputs::Hlc, 3, false, -1.0),
        ("rsi:2 scale hi", IndicatorKernel::GainLoss(GainLossCodec::rsi(2)), Inputs::Close, 6, false, 2.0),
        ("obv scale lo", IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv), Inputs::Cv, 1, false, 2.0),
        ("mass_index:2 nan count", IndicatorKernel::MassIndex { period: 2 }, Inputs::Hl, MASS_CASCADE + 3 + 6, false, f64::NAN),
        ("stoch_momentum:2,2 warmup count", IndicatorKernel::StochasticMomentum { period: 2, smoothing: 2, signal: None }, Inputs::Hlc, 59, true, 99.0),
        ("ma:2 neg seen", IndicatorKernel::MovingAverage(ma_stage(2, 0)), Inputs::Close, 2, false, -1.0),
        ("efi:2 scale hi", IndicatorKernel::ElderForce { period: 2 }, Inputs::Cv, 8, false, 5.0),
        ("asi:3 wide exp", IndicatorKernel::AccumulativeSwing { limit: 3.0 }, Inputs::Ohlc, 1, false, 5.0),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel, inputs, slot, switch_to_warmup, bad_value) in cases {
            let c = codec(kernel);
            let cols = select_columns(&data, inputs);
            let mut record = capture_record(&c, &cols, 0, 0..n, ws);
            let body = record.body_mut();
            if switch_to_warmup {
                body[slot - 4] = 0.0;
            }
            body[slot] = bad_value;
            assert_invalid_state(c.decode_state(&record.pack(), ws), label);
        }
    });
}

#[test]
fn extra_kernel_word_is_refused() {
    let close = Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let kernels = [
        ("ema:3", IndicatorKernel::Smoothing(SmoothingCodec::ema(3))),
        ("ma:2", IndicatorKernel::MovingAverage(ma_stage(2, 0))),
        ("mom:2", IndicatorKernel::LaggedMomentum { period: 2, metric: Momentum::Mom }),
    ];

    with_budget(Some(4 << 20), |ws| {
        for (label, kernel) in kernels {
            let c = codec(kernel);
            let mut record = capture_record(&c, &[&close], 0, 0..6, ws);
            record.words.push(0.0);
            assert_invalid_state(c.decode_state(&record.pack(), ws), &format!("{label} extra word"));
        }
    });
}

#[test]
fn smoother_and_volatility_observer_cross_codec_mismatches_are_refused() {
    let prices = Column::f64(vec![8.0, 12.0, 18.0, 10.0]);

    with_budget(Some(4 << 20), |ws| {
        // ema:2 vs smma:2
        let ema = codec(IndicatorKernel::Smoothing(SmoothingCodec::ema(2)));
        let smma = codec(IndicatorKernel::Smoothing(SmoothingCodec::wilder(2)));
        let ema_rec = capture_record(&ema, &[&prices], 0, 0..4, ws);
        let smma_rec = capture_record(&smma, &[&prices], 0, 0..4, ws);
        assert_invalid_state(ema.decode_state(&smma_rec.pack(), ws), "smma:2 decoded by ema:2");
        assert_invalid_state(smma.decode_state(&ema_rec.pack(), ws), "ema:2 decoded by smma:2");

        // atr:2 vs natr:2
        let atr = codec(IndicatorKernel::Volatility(VolatilityCodec::atr(2)));
        let natr = codec(IndicatorKernel::Volatility(VolatilityCodec::natr(2)));
        let atr_rec = capture_record(&atr, &[&prices, &prices, &prices], 0, 0..4, ws);
        let natr_rec = capture_record(&natr, &[&prices, &prices, &prices], 0, 0..4, ws);
        assert_invalid_state(atr.decode_state(&natr_rec.pack(), ws), "natr:2 decoded by atr:2");
        assert_invalid_state(natr.decode_state(&atr_rec.pack(), ws), "atr:2 decoded by natr:2");
    });
}

#[test]
fn stddev_narrow_dispersion_sum_inconsistent_with_samples_is_refused() {
    let close = Column::f64(vec![1.0, 3.0, 5.0, 7.0]);
    let c = codec(IndicatorKernel::StandardDeviation { period: 3, multiplier: 1.0 });

    with_budget(Some(4 << 20), |ws| {
        let base = capture_record(&c, &[&close], 0, 0..4, ws);
        // Samples in the 3-row window are 3, 5, 7 -> sum = 15, low = 0, exact = 1.
        assert_eq!(
            [base.body()[14].to_bits(), base.body()[15].to_bits(), base.body()[16].to_bits()],
            [15.0_f64.to_bits(), 0.0_f64.to_bits(), 1.0_f64.to_bits()]
        );

        let mut forged = base.clone();
        forged.body_mut()[14] = 16.0;
        assert_invalid_state(c.decode_state(&forged.pack(), ws), "stddev:3 inconsistent narrow sum");

        // Untampered record decodes and steps to sqrt(8 / 3) on close = 9.0.
        let mut restored = c.decode_state(&base.pack(), ws).expect("valid stddev:3 decodes");
        let extended = Column::f64(vec![1.0, 3.0, 5.0, 7.0, 9.0]);
        let step = c
            .step(&mut restored, IndicatorInput { columns: &[&extended], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(4), ws)
            .expect("step stddev:3");
        let IndicatorStep::Value(Scalar::F64(val)) = step else {
            panic!("expected F64 value from stddev:3 step, got {step:?}");
        };
        let expected = (8.0_f64 / 3.0_f64).sqrt();
        assert!((val - expected).abs() <= 1e-15 * expected, "got {val}, expected {expected}");
    });
}

#[test]
fn supertrend_admits_exactly_the_nine_direction_encodings_per_sign() {
    let high = Column::f64(vec![2.0, 2.0, 3.0]);
    let low = Column::f64(vec![1.0, 1.0, 2.0]);
    let close = Column::f64(vec![1.0, 1.0, 3.0]);
    let c = codec(IndicatorKernel::Volatility(VolatilityCodec::supertrend(1, 1.0, false)));

    with_budget(Some(4 << 20), |ws| {
        let base = capture_record(&c, &[&high, &low, &close], 0, 0..3, ws);
        let one_bits = 1.0_f64.to_bits();
        let prev_one = f64::from_bits(one_bits - 1);
        let nine_ulp = f64::from_bits(one_bits + 9);

        for sign in [-1.0_f64, 1.0_f64] {
            for code in 0..9_u64 {
                let mut valid = base.clone();
                valid.body_mut()[3] = f64::from_bits(one_bits + code).copysign(sign);
                c.decode_state(&valid.pack(), ws).unwrap_or_else(|e| {
                    panic!("supertrend sign={sign} code={code} should be admitted, got {e:?}")
                });
            }
            for bad_mag in [0.0_f64, prev_one, nine_ulp, f64::INFINITY, f64::NAN] {
                let mut invalid = base.clone();
                invalid.body_mut()[3] = bad_mag.copysign(sign);
                assert_invalid_state(
                    c.decode_state(&invalid.pack(), ws),
                    &format!("supertrend sign={sign} bad_mag={bad_mag:?}"),
                );
            }
        }
    });
}

#[test]
fn ht_trendmode_run_at_longest_count_continues_without_wrap_or_panic() {
    let n = 200;
    let walk = price_walk(n + 1, 4);
    let close = Column::f64(walk[..n].to_vec());
    let extended = Column::f64(walk);
    let c = codec(IndicatorKernel::Hilbert { line: HilbertLine::TrendMode, second: false });

    with_budget(Some(4 << 20), |ws| {
        let mut record = capture_record(&c, &[&close], 0, 0..n, ws);
        let body = record.body_mut();
        let idx = body.len() - 4;
        body[idx] = ((1_u64 << 31) - 1) as f64;

        let mut restored = c
            .decode_state(&record.pack(), ws)
            .expect("ht_trendmode max run count must be admitted");
        let step = c
            .step(&mut restored, IndicatorInput { columns: &[&extended], origin: volas_core::PhysicalRow(0) }, volas_core::PhysicalRow(n), ws)
            .expect("ht_trendmode step must not wrap or panic");
        let IndicatorStep::Value(Scalar::F64(val)) = step else {
            panic!("expected F64 value from ht_trendmode, got {step:?}");
        };
        assert!(val == 0.0 || val == 1.0, "expected trendmode 0.0 or 1.0, got {val}");
    });
}
