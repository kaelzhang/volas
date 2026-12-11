use volas_core::Column;
use crate::indicators as prod;
use crate::kernels as kprod;
use crate::pass::{StateSink, StateSinkTestExt, States};
use crate::raw::codec_test_support::{capture_words, column_values};
use crate::raw::indicators::test_support::{budget, col, obs_options, prop_options, values};
use crate::raw::{indicators as ind, kernels};
use crate::{IndicatorCodec, IndicatorKernel};

fn bits(values: &[f64]) -> Vec<u64> {
    values
        .iter()
        .map(|x| {
            if x.is_nan() {
                f64::NAN.to_bits()
            } else {
                x.to_bits()
            }
        })
        .collect()
}

#[test]
fn cascade_seeds_at_its_first_complete_row() {
    let data = [10.0, f64::NAN, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0];
    let first = values(prod::ema(&col(&[10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]), 3, obs_options(), &mut budget()).unwrap());
    let second = values(prod::ema(&col(&first), 3, obs_options(), &mut budget()).unwrap());
    let mut expected = vec![f64::NAN];
    expected.extend(second);
    let ws = crate::raw::codec_test_support::workspace();
    assert_eq!(bits(&kernels::ema_cascade_in::<2>(&data, 3, &ws, 0).unwrap()), bits(&expected));
    assert!(kernels::ema_cascade_final::<2>(&data[..5], 3).is_none());
    assert_eq!(
        kernels::ema_cascade_final::<2>(&data[..6], 3),
        Some([16.0, 14.0])
    );
}

#[test]
fn cascaded_indicators_do_not_emit_from_unseeded_stages() {
    let data = [
        10.0,
        f64::NAN,
        12.0,
        14.0,
        16.0,
        18.0,
        20.0,
        22.0,
        24.0,
        26.0,
        28.0,
        30.0,
        32.0,
        34.0,
        36.0,
        38.0,
    ];
    let opt = obs_options();
    let dc = col(&data);
    for (name, vals, first) in [
        ("DEMA", values(prod::dema(&dc, 3, opt, &mut budget()).unwrap()), 5),
        ("TEMA", values(prod::tema(&dc, 3, opt, &mut budget()).unwrap()), 7),
        ("T3", values(prod::t3(&dc, 3, 0.7, opt, &mut budget()).unwrap()), 13),
        ("TRIX", values(prod::trix(&dc, 3, opt, &mut budget()).unwrap()), 8),
    ] {
        assert_eq!(
            vals.iter().position(|x| x.is_finite()),
            Some(first),
            "{name}"
        );
    }
    let dc5 = col(&data[..5]);
    let dc7 = col(&data[..7]);
    let dc13 = col(&data[..13]);
    assert!(values(prod::dema(&dc5, 3, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
    assert!(values(prod::tema(&dc7, 3, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
    assert!(values(prod::t3(&dc13, 3, 0.7, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
    assert!(values(prod::trix(&dc7, 3, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));
}

#[test]
fn candle_input_shape_is_checked_in_both_directions() {
    let prices = col(&[3.0; 40]);
    let short = col(&[2.0]);
    let (prod::CandleColumnPattern::Plain(doji), _) = prod::candle_column_pattern("doji").unwrap() else { unreachable!() };
    assert!(doji(&prices, &prices, &prices, &short, 0, prop_options(), &mut budget()).is_err());
    assert!(doji(&short, &prices, &prices, &prices, 0, prop_options(), &mut budget()).is_err());
}

#[test]
fn batch_resume_rejects_impossible_offsets() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::IndicatorKernel;
    let prices: Vec<_> = (0..80).map(|i| 40.0 + f64::from(i % 17)).collect();
    let p = prices.as_slice();
    let i = p.len() + 1;
    let cases = [
        ("adosc, zero", IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::AdOsc { fast: 2, slow: 4 }), vec![p, p, p, p], 0usize),
        ("adosc, past end", IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::AdOsc { fast: 2, slow: 4 }), vec![p, p, p, p], i),
        ("sar", IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 }, vec![p, p], i),
        ("sarext", IndicatorKernel::SarExt { start_value: 0.0, offset_on_reverse: 0.0, long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2] }, vec![p, p], i),
        ("ht_dcperiod", IndicatorKernel::Hilbert { line: ind::HilbertLine::DcPeriod, second: false }, vec![p], i),
        ("ht_phasor", IndicatorKernel::Hilbert { line: ind::HilbertLine::Phasor, second: false }, vec![p], i),
        ("ht_dcphase", IndicatorKernel::Hilbert { line: ind::HilbertLine::DcPhase, second: false }, vec![p], i),
        ("ht_sine", IndicatorKernel::Hilbert { line: ind::HilbertLine::Sine, second: false }, vec![p], i),
        ("ht_trendline", IndicatorKernel::Hilbert { line: ind::HilbertLine::TrendLine, second: false }, vec![p], i),
        ("ht_trendmode", IndicatorKernel::Hilbert { line: ind::HilbertLine::TrendMode, second: false }, vec![p], i),
        ("mama", IndicatorKernel::Hilbert { line: ind::HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, second: false }, vec![p], i),
    ];
    let mut accepted = Vec::new();
    for (name, kernel, inputs, offset) in cases {
        let state = capture_words(kernel.clone(), &inputs, 0).unwrap();
        if resume_batch(kernel, &inputs, 0, offset, &state).is_ok() {
            accepted.push(name);
        }
    }
    assert!(accepted.is_empty(), "{accepted:?}");
}

#[test]
fn state_entries_check_lengths_even_without_rows() {
    for (name, kernel, a, b) in [
        ("imi", IndicatorKernel::IntradayMomentum { period: 3 }, &[1.0][..], &[][..]),
        ("correl", IndicatorKernel::Correlation { period: 3 }, &[][..], &[1.0][..]),
        ("beta", IndicatorKernel::Beta { period: 3 }, &[][..], &[1.0][..]),
    ] {
        assert!(capture_words(kernel, &[a, b], 0).is_err(), "{name}");
    }
}

#[test]
fn sar_steps_reject_mismatched_columns_before_writing() {
    use crate::raw::codec_test_support::resume_one;
    use crate::IndicatorKernel;
    let high = [2.0; 4];
    let low = [1.0; 3];
    let sar_k = IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 };
    let ext_k = IndicatorKernel::SarExt {
        start_value: 0.0, offset_on_reverse: 0.0,
        long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2],
    };
    assert!(resume_one(sar_k, &[&high, &low], 0, 2, &[0.0; 6]).is_err());
    assert!(resume_one(ext_k, &[&high, &low], 0, 2, &[0.0; 7]).is_err());
}

#[test]
fn empty_stochrsi_resume_admits_its_ma_state() {
    use crate::raw::codec_test_support::{capture_words, resume_batch};
    use crate::IndicatorKernel;
    let prices: Vec<_> = (0..90).map(|i| 40.0 + f64::from(i % 17)).collect();
    for matype in 0..=8 {
        let ma = ind::MaStage::new(4, matype).unwrap();
        let kernel = IndicatorKernel::Stochastic { period: 1, stages: [Some(ma), None], rsi_period: Some(3) };
        let mut state = capture_words(kernel.clone(), &[&prices], 0).unwrap();
        let (tail, empty) = resume_batch(kernel.clone(), &[&prices], 0, prices.len(), &state).unwrap();
        assert_eq!(bits(&state), bits(&empty), "MA {matype}");
        assert!(tail.is_empty());
        let start = state.len() - 4;
        for word in &mut state[start..] {
            *word = f64::NAN;
        }
        assert!(resume_batch(kernel, &[&prices], 0, prices.len(), &state).is_err(), "MA {matype}");
    }
}

#[test]
fn smi_validates_and_captures_marks_at_the_pass_boundary() {
    let prices: Vec<_> = (0..32).map(|i| 40.0 + f64::from(i % 17)).collect();
    let highs: Vec<_> = prices.iter().map(|x| x + 1.0).collect();
    let lows: Vec<_> = prices.iter().map(|x| x - 1.0).collect();
    let cols = [Column::f64(highs), Column::f64(lows), Column::f64(prices)];
    let refs: Vec<&Column> = cols.iter().collect();
    let codec = crate::IndicatorCodec::new(
        crate::IndicatorKernel::StochasticMomentum { period: 3, smoothing: 2, signal: Some(2) },
        volas_core::IndicatorOptions::default(),
    ).unwrap();
    let ws = crate::raw::codec_test_support::workspace();
    let canonical = codec.capture_pass(&refs, 0, 0..32, &[10, 15], &ws).unwrap();
    assert_eq!(canonical.points.iter().map(|(end, _)| end).collect::<Vec<_>>(), vec![10, 15]);
    assert!(matches!(
        codec.capture_pass(&refs, 0, 0..32, &[15, 10, 15, usize::MAX, 0], &ws),
        Err(volas_core::VolasError::Value(_))
    ));
}

#[test]
fn shifted_mark_schedules_keep_each_remaining_row_once() {
    let parent = States::with_marks(vec![8, 6, 0, 4, 6, usize::MAX]);
    let mut child = parent.shifted(4);
    assert_eq!(child.marks(), [2, 4, usize::MAX - 4]);
    for row in 0..6 {
        child.record(row, 6, |words| words.push(row as f64));
    }
    child.restore_offset(4);
    assert_eq!(
        child.points.iter().map(|(end, _)| end).collect::<Vec<_>>(),
        [6, 8]
    );
    assert_eq!(parent.marks(), [4, 6, 8, usize::MAX]);
}

fn encode_words(codec: &IndicatorCodec, state: &crate::IndicatorState) -> Vec<f64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words
}

fn assert_warmup_capture(name: &str, codec: &IndicatorCodec, inputs: &[&Column], origin: usize, len: usize) {
    let ws = crate::raw::codec_test_support::workspace();
    let pass = codec.capture_pass(inputs, origin, 0..len, &[1], &ws)
        .unwrap_or_else(|e| panic!("{name}: capture_pass failed: {e}"));
    let first = encode_words(codec, &codec.capture(inputs, origin, 0..1, &ws).unwrap());
    let before = encode_words(codec, &codec.capture(inputs, origin, 0..len - 1, &ws).unwrap());
    let after = encode_words(codec, &codec.capture(inputs, origin, 0..len, &ws).unwrap());
    let (_, mark1) = pass.points.iter().find(|(end, _)| *end == origin + 1).unwrap();
    assert_eq!(bits(mark1), bits(&first), "{name}: first mark");
    assert_eq!(bits(&pass.before), bits(&before), "{name}: before");
    assert_eq!(bits(&pass.after), bits(&after), "{name}: after");
}

#[test]
fn first_complete_window_keeps_early_checkpoints() {
    let x = [2.0, 4.0, 3.0, 5.0];
    let y = [3.0, 5.0, 4.0, 6.0];
    let origin = 17;
    let opt = prop_options();
    let (xc, yc) = (col(&x), col(&y));
    let (xc3, yc3) = (col(&x[..3]), col(&y[..3]));
    assert_warmup_capture(
        "sum",
        &IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 3, reduction: volas_core::Reduction::Sum }, opt).unwrap(),
        &[&xc3], origin, 3,
    );
    assert_warmup_capture(
        "var",
        &IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 3, reduction: volas_core::Reduction::Var { ddof: 0 } }, opt).unwrap(),
        &[&xc3], origin, 3,
    );
    assert_warmup_capture(
        "beta",
        &IndicatorCodec::new(IndicatorKernel::Beta { period: 3 }, opt).unwrap(),
        &[&xc, &yc], origin, 4,
    );
    assert_warmup_capture(
        "imi",
        &IndicatorCodec::new(IndicatorKernel::IntradayMomentum { period: 3 }, opt).unwrap(),
        &[&xc3, &yc3], origin, 3,
    );
    assert_warmup_capture(
        "cci",
        &IndicatorCodec::new(IndicatorKernel::CommodityChannel { period: 3 }, opt).unwrap(),
        &[&xc3, &yc3, &xc3], origin, 3,
    );
}

#[test]
fn empty_history_does_not_admit_zero_period() {
    let opt = volas_core::IndicatorOptions::default();
    for (name, kernel) in [
        ("mass_index", IndicatorKernel::MassIndex { period: 0 }),
        ("sum", IndicatorKernel::WindowReduction { period: 0, reduction: volas_core::Reduction::Sum }),
        ("var", IndicatorKernel::WindowReduction { period: 0, reduction: volas_core::Reduction::Var { ddof: 0 } }),
        ("beta", IndicatorKernel::Beta { period: 0 }),
        ("imi", IndicatorKernel::IntradayMomentum { period: 0 }),
        ("correl", IndicatorKernel::Correlation { period: 0 }),
    ] {
        assert!(IndicatorCodec::new(kernel, opt).is_err(), "{name}");
    }
}

#[test]
fn position_bounds_are_checked_before_state_capture() {
    let prices = col(&[1.0, 2.0, 3.0]);
    let ws = crate::raw::codec_test_support::workspace();
    let var_c = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 2, reduction: volas_core::Reduction::Var { ddof: 0 } }, prop_options()).unwrap();
    let sum_c = IndicatorCodec::new(IndicatorKernel::WindowReduction { period: 2, reduction: volas_core::Reduction::Sum }, prop_options()).unwrap();
    assert!(var_c.capture(&[&prices], usize::MAX - 1, 0..3, &ws).is_err());
    assert!(sum_c.capture_pass(&[&prices], usize::MAX - 1, 0..3, &[], &ws).is_err());
}

#[test]
fn missing_first_flow_preserves_the_cold_beta_and_mfi_checkpoints() {
    let x = col(&[2.0, f64::NAN, 3.0, 5.0]);
    let y = col(&[3.0, 5.0, 4.0, 6.0]);
    let origin = 17;
    let codec = IndicatorCodec::new(IndicatorKernel::Beta { period: 3 }, prop_options()).unwrap();
    assert_warmup_capture("beta", &codec, &[&x, &y], origin, 4);
}

#[test]
fn sma_values_need_no_absolute_position() {
    let value_only_origin = usize::MAX - 1;
    let opt = prop_options();
    let ws = crate::raw::codec_test_support::workspace();
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(ind::MaStage::new(2, 0).unwrap()), opt).unwrap();
    for data in [[2.0, 4.0, 6.0, 8.0], [2.0, f64::NAN, 6.0, 8.0]] {
        let dc = col(&data);
        let ref_vals = values(kprod::sma(&dc, 2, 0, opt, &mut budget()).unwrap());
        assert_eq!(bits(&kernels::sma_pass(&data, 2, value_only_origin, &mut ())), bits(&ref_vals));
        assert!(kprod::sma(&dc, 2, value_only_origin, opt, &mut budget()).is_err());
        assert!(codec.capture_pass(&[&dc], value_only_origin, 0..4, &[], &ws).is_err());
    }
}

#[test]
fn dpo_values_need_no_absolute_position() {
    let opt = prop_options();
    let ws = crate::raw::codec_test_support::workspace();
    assert!(prod::dpo(&col(&[1.0]), 1, usize::MAX, opt, &mut budget()).is_err());
    let single = values(prod::dpo(&col(&[1.0]), 1, 0, opt, &mut budget()).unwrap());
    assert!(single[0].is_nan());

    let value_only_origin = usize::MAX - 1;
    let codec = IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: 2 }, opt).unwrap();
    for data in [[2.0, 4.0, 6.0, 8.0], [2.0, f64::NAN, 6.0, 8.0]] {
        let dc = col(&data);
        let ref_vals = values(prod::dpo(&dc, 2, 0, opt, &mut budget()).unwrap());
        assert!(prod::dpo(&dc, 2, value_only_origin, opt, &mut budget()).is_err());
        assert!(codec.capture_pass(&[&dc], value_only_origin, 0..4, &[], &ws).is_err());

        let valid = codec.capture_pass(&[&dc], 17, 0..4, &[], &ws).unwrap();
        assert_eq!(bits(&values(valid.values)), bits(&ref_vals));
        let expected_after = encode_words(&codec, &codec.capture(&[&dc], 17, 0..4, &ws).unwrap());
        assert_eq!(bits(&valid.after), bits(&expected_after));
    }
}

#[test]
fn shifting_a_value_only_sink_keeps_publication_disabled() {
    ().shifted(4);
    ().restore_offset(4);
    assert!(().marks().is_empty());
    assert_eq!(().next_end(5, 8), 8);
}

#[test]
fn accbands_zero_period_stays_missing_after_an_overflowing_edge() {
    // High = 2·low, so the upper edge is 7/3 times high and overflows.
    let out = crate::pass::ValueSink::run(Some(crate::raw::codec_test_support::workspace()), |sink| {
        Ok(ind::accbands_band_pass(&[f64::MAX], &[f64::MAX / 2.0], 0, 0, true, false, sink))
    }).unwrap();
    assert_eq!(bits(&out), [f64::NAN.to_bits()]);
}

#[test]
fn trima_rebuilds_the_outer_sum_of_three_separated_inner_means() {
    // The inner means round to 2^119, 2^59 and 1. Their sum needs three words.
    let hi = 2.0_f64.powi(120);
    let vals = values(prod::trima(&col(&[hi, 2.0_f64.powi(60), 1.0, 1.0]), 4, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(bits(&vals[..3]), [f64::NAN.to_bits(); 3]);
    assert_eq!(vals[3].to_bits(), (hi / 6.0).to_bits());
}

#[test]
fn rsi_seed_does_not_raise_the_large_gain_to_retain_a_tiny_loss() {
    let tiny = f64::from_bits(1);
    // The loss (one subnormal bit) rounds to zero after division by three.
    // The gain is already too large to raise.
    let vals = values(prod::rsi(&col(&[0.0, tiny, 0.0, 2.0_f64.powi(900)]), 3, prop_options(), &mut budget()).unwrap());
    assert_eq!(bits(&vals), [f64::NAN.to_bits(), f64::NAN.to_bits(), f64::NAN.to_bits(), 100.0_f64.to_bits()]);
}

#[test]
fn trima_repairs_an_outer_sum_that_overflows_before_the_old_mean_leaves() {
    // Two inner observations and even the temporary sum of three fit.
    // The fourth outer term takes the temporary sum to 2^1024.
    let quarter = 2.0_f64.powi(1022);
    let vals = values(prod::trima(&col(&[quarter; 5]), 4, 0, prop_options(), &mut budget()).unwrap());
    assert_eq!(bits(&vals), [
        f64::NAN.to_bits(), f64::NAN.to_bits(), f64::NAN.to_bits(),
        quarter.to_bits(), quarter.to_bits(),
    ]);
}

#[test]
fn finite_sum_reserves_its_result_without_a_recovery_workspace() {
    use volas_core::{BufferKind, IndicatorOptions, MemoryBudget, Reduction, VolasError};

    let prices = Column::f64(vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Sum },
        IndicatorOptions::default(),
    ).unwrap();
    let bytes = BufferKind::f64_with_missing_prefix(prices.len()).bytes() as u64;
    let mut exact = MemoryBudget::with_cap(Some(bytes));
    let result = codec.column(&[&prices], 0, &mut exact).unwrap();
    assert_eq!(exact.committed(), u128::from(bytes));
    assert!(!result.is_valid(0) && !result.is_valid(1));
    assert_eq!(&result.as_f64().unwrap()[2..], &[7.0, 14.0, 28.0, 56.0]);
    let mut short = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(codec.column(&[&prices], 0, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short.committed(), 0);

    let wide = [2.0_f64.powi(200), 2.0_f64.powi(100), 1.0, -2.0_f64.powi(100), 2.0, 3.0];
    let prices = Column::f64(wide.to_vec());
    let mut no_recovery = MemoryBudget::with_cap(Some(bytes));
    assert!(matches!(codec.column(&[&prices], 0, &mut no_recovery), Err(VolasError::Memory(_))));
    assert_eq!(no_recovery.committed(), 0);
    let result = codec.column(&[&prices], 0, &mut MemoryBudget::host_default()).unwrap();
    assert!(!result.is_valid(0) && !result.is_valid(1));
    let expected = column_values(IndicatorKernel::WindowReduction { period: 3, reduction: Reduction::Sum }, &[&wide], 0).unwrap();
    assert_eq!(bits(&result.as_f64().unwrap()[2..]), bits(&expected[2..]));
}
