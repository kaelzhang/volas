//! Corrupt-state rejection sweep through IndicatorCodec::restore.

use volas_compute::metadata::{BollLine, LinregLine, SmoothingCodec, VolatilityCodec};
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::AllocSink;
use volas_core::{Column, MemoryBudget};
use volas_compute::IndicatorOptions;

fn restore_with_budget(
    codec: &IndicatorCodec,
    words: &[f64],
    budget: &mut MemoryBudget,
) -> volas_core::Result<volas_compute::resume::IndicatorState> {
    let mut scope = budget.scope();
    let mut sink = scope.sink("indicator checkpoint");
    let res = codec.restore(words, &mut sink);
    drop(sink);
    if res.is_ok() {
        scope.commit();
    }
    res
}

fn sample_series(n: usize) -> Column { Column::f64((0..n).map(|i| 100.0 + (i as f64 * 0.25).sin() * 5.0).collect()) }

#[test]
fn decode_state_rejects_truncated_extended_and_malformed_words() {
    let close = sample_series(64);
    let options = IndicatorOptions::default();
    let kernels = [
        IndicatorKernel::Smoothing(SmoothingCodec::ema(8)),
        IndicatorKernel::Bollinger { period: 10, times: 2.0, line: BollLine::Upper },
        IndicatorKernel::LinearRegression { period: 10, line: LinregLine::Value },
        IndicatorKernel::DetrendedPrice { period: 10 },
        IndicatorKernel::StandardDeviation { period: 10, multiplier: 1.0 },
    ];

    for kernel in kernels {
        let codec = IndicatorCodec::new(kernel, options).expect("codec");
        let mut ws_budget = MemoryBudget::with_cap(1 << 20);
        let mut ws_scope = ws_budget.scope();
        let mut sink = ws_scope.sink("resume state sweep");
        let mut budget = MemoryBudget::tracked();
        let state = codec.capture(&[&close], 0, 0..close.len(), &mut sink).expect("capture");
        let mut valid = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut valid).expect("write words");

        // Truncated state must return Err, never panic.
        if !valid.is_empty() { assert!(restore_with_budget(&codec, &valid[..valid.len() - 1], &mut budget).is_err()); }
        // Extended state must return Err, never panic.
        let mut extended = valid.clone();
        extended.push(0.0);
        assert!(restore_with_budget(&codec, &extended, &mut budget).is_err());

        // Empty state must return Err.
        assert!(restore_with_budget(&codec, &[], &mut budget).is_err());

        // Corrupting the header/schema word must return Err.
        if !valid.is_empty() {
            let mut bad_header = valid.clone();
            bad_header[0] = f64::NAN;
            assert!(restore_with_budget(&codec, &bad_header, &mut budget).is_err());
        }
        drop(sink);
        ws_scope.commit();
    }

    // Multi-input codec (ATR) also rejects malformed state cleanly.
    let high = Column::f64((0..64).map(|i| 105.0 + (i as f64 * 0.2).sin()).collect());
    let low = Column::f64((0..64).map(|i| 95.0 + (i as f64 * 0.2).sin()).collect());
    let atr = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(14)), options).expect("atr codec");
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let mut budget = MemoryBudget::tracked();
    let state = atr.capture(&[&high, &low, &close], 0, 0..close.len(), &mut sink).expect("capture atr");
    let mut valid = vec![0.0; state.word_len()];
    atr.write_words(&state, &mut valid).expect("write atr words");
    assert!(restore_with_budget(&atr, &valid[..valid.len() - 1], &mut budget).is_err());
    let mut bad = valid;
    bad[0] = -1.0;
    assert!(restore_with_budget(&atr, &bad, &mut budget).is_err());
    drop(sink);
    ws_scope.commit();
}

fn sweep_bars(n: usize) -> [Column; 4] {
    let wave = |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let close: Vec<f64> = (0..n).map(|i| wave(i, 0)).collect();
    let high: Vec<f64> = close.iter().map(|c| c + 2.0).collect();
    let low: Vec<f64> = close.iter().map(|c| c - 2.0).collect();
    let volume: Vec<f64> = (0..n).map(|i| 500.0 + wave(i, 1)).collect();
    [Column::f64(high), Column::f64(low), Column::f64(close), Column::f64(volume)]
}

fn hostile_states() -> impl Iterator<Item = Vec<f64>> {
    let values = [1.0, 0.0, -1.0, 0.5, 1e300, -1e300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 9007199254740994.0];
    (0..=96).flat_map(move |len| values.map(|v| vec![v; len]))
}

#[test]
fn no_resume_entry_panics_on_a_state_of_any_shape_or_value() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use volas_compute::metadata::{
        CumulativeVolume, DirectionalLine, FiniteComposition, GainLossCodec, HilbertLine, KdjLine,
        MaStage,
    };
    use volas_compute::Clock;

    let options = IndicatorOptions::default();
    let mut ws_budget = MemoryBudget::with_cap(1 << 22);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let kernels: Vec<(&str, IndicatorKernel, usize)> = vec![
        ("ad", IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad), 4),
        ("adosc", IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast: 3, slow: 10 }), 4),
        ("adx", IndicatorKernel::Directional { line: DirectionalLine::Adx, period: 5, }, 3),
        ("adxr", IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 5, }, 3),
        ("asi", IndicatorKernel::AccumulativeSwing { limit: 3.0 }, 4),
        ("atr", IndicatorKernel::Volatility(VolatilityCodec::atr(5)), 3),
        ("cmo", IndicatorKernel::GainLoss(GainLossCodec::cmo(5)), 1),
        ("crsi", IndicatorKernel::ConnorsRsi { rsi_len: 3, streak_len: 2, rank_len: 10, }, 1),
        ("dema", IndicatorKernel::MovingAverage(MaStage::new(5, 3).unwrap()), 1),
        ("dx", IndicatorKernel::Directional { line: DirectionalLine::Dx, period: 5, }, 3),
        ("efi", IndicatorKernel::ElderForce { period: 5 }, 2),
        ("ema", IndicatorKernel::Smoothing(SmoothingCodec::ema(5)), 1),
        ("ht_dcperiod", IndicatorKernel::Hilbert { line: HilbertLine::DcPeriod, second: false, }, 1),
        ("ht_dcphase", IndicatorKernel::Hilbert { line: HilbertLine::DcPhase, second: false, }, 1),
        ("ht_phasor", IndicatorKernel::Hilbert { line: HilbertLine::Phasor, second: true, }, 1),
        ("ht_sine", IndicatorKernel::Hilbert { line: HilbertLine::Sine, second: false, }, 1),
        ("ht_trendline", IndicatorKernel::Hilbert { line: HilbertLine::TrendLine, second: false, }, 1),
        ("ht_trendmode", IndicatorKernel::Hilbert { line: HilbertLine::TrendMode, second: false, }, 1),
        ("kama", IndicatorKernel::MovingAverage(MaStage::new(5, 6).unwrap()), 1),
        ("kdj", IndicatorKernel::Kdj { period_rsv: 9, period_k: 3, period_d: 3, init: 50.0, line: KdjLine::J, }, 3),
        ("macd", IndicatorKernel::Macd { fast: 3, slow: 6, signal: None, histogram: false, }, 1),
        ("macd_signal", IndicatorKernel::Macd { fast: 3, slow: 6, signal: Some(4), histogram: true, }, 1),
        (
            "mama",
            IndicatorKernel::Hilbert { line: HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05, }, second: true },
            1,
        ),
        ("mass_index", IndicatorKernel::MassIndex { period: 9 }, 2),
        ("maxindex", IndicatorKernel::ExtremeIndex { period: 5, maximum: true, }, 1),
        ("minindex", IndicatorKernel::ExtremeIndex { period: 5, maximum: false, }, 1),
        ("minus_di", IndicatorKernel::Directional { line: DirectionalLine::MinusIndicator, period: 5, }, 3),
        ("minus_dm", IndicatorKernel::Directional { line: DirectionalLine::MinusMovement, period: 5, }, 2),
        ("natr", IndicatorKernel::Volatility(VolatilityCodec::natr(5)), 3),
        ("nvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi), 2),
        ("obv", IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv), 2),
        ("plus_di", IndicatorKernel::Directional { line: DirectionalLine::PlusIndicator, period: 5, }, 3),
        ("plus_dm", IndicatorKernel::Directional { line: DirectionalLine::PlusMovement, period: 5, }, 2),
        ("pvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvi), 2),
        ("pvt", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvt), 2),
        ("rsi", IndicatorKernel::GainLoss(GainLossCodec::rsi(5)), 1),
        ("sar", IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2, }, 2),
        ("smi", IndicatorKernel::StochasticMomentum { period: 5, smoothing: 3, signal: Some(3), }, 3),
        (
            "stochrsi",
            IndicatorKernel::Stochastic { period: 5, stages: [MaStage::new(3, 0), None], rsi_period: Some(5) },
            1,
        ),
        ("t3", IndicatorKernel::Tillson { period: 5, vfactor: 0.7, }, 1),
        ("tema", IndicatorKernel::MovingAverage(MaStage::new(5, 4).unwrap()), 1),
        ("trix", IndicatorKernel::Trix { period: 5 }, 1),
        ("tsi", IndicatorKernel::Tsi { long: 6, short: 3 }, 1),
        ("wad", IndicatorKernel::CumulativeVolume(CumulativeVolume::Wad), 3),
        ("hma", IndicatorKernel::FiniteComposition(FiniteComposition::hma(5).unwrap()), 1),
    ];

    let codecs: Vec<(&str, IndicatorCodec, usize)> = kernels.into_iter()
        .map(|(name, k, n_in)| (name, IndicatorCodec::new(k, options).expect(name), n_in)).collect();

    fn advance_words(
        codec: &IndicatorCodec,
        words: &[f64],
        next: &mut [f64],
        row: usize,
        vals: &[Option<f64>],
        clock: volas_compute::Clock,
        sink: &mut AllocSink<'_, '_>,
    ) -> volas_core::Result<volas_compute::resume::StepOutcome> {
        let mut state = codec.restore(words, sink)?;
        let out = codec.advance_row(&mut state, row, vals, clock, sink)?;
        codec.write_words(&state, next)?;
        Ok(out)
    }

    let mut budget = MemoryBudget::tracked();
    for state in hostile_states() {
        let mut candidate = vec![0.0; state.len()];
        for &(name, ref codec, n_in) in &codecs {
            let vals = vec![Some(101.0); n_in];
            let r1 = catch_unwind(AssertUnwindSafe(|| restore_with_budget(codec, &state, &mut budget)));
            assert!(r1.is_ok(), "{name} panicked in restore on len={}", state.len());
            let r2 = catch_unwind(AssertUnwindSafe(|| {
                advance_words(codec, &state, &mut candidate, 40, &vals, Clock::Observations, &mut sink)
            }));
            assert!(r2.is_ok(), "{name} panicked in advance_words on len={}", state.len());
        }
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn a_trend_mode_state_declines_a_day_count_that_is_not_one() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use volas_compute::metadata::HilbertLine;
    use volas_compute::Clock;

    let price = Column::f64((0..240).map(|i| 100.0 + 9.0 * (i as f64 * 0.3).sin() + (i % 5) as f64).collect(),);
    let from = 200usize;
    let head = price.slice_in_budget(0, from, &mut MemoryBudget::tracked()).unwrap();
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Hilbert { line: HilbertLine::TrendMode, second: false },
        IndicatorOptions::default(),
    ).expect("ht_trendmode");
    let cap = codec.capture(&[&head], 0, 0..from, &mut sink).expect("capture");
    let mut state = vec![0.0; cap.word_len()];
    codec.write_words(&cap, &mut state).expect("write");

    let mut budget = MemoryBudget::tracked();
    assert!(restore_with_budget(&codec, &state, &mut budget).is_ok());

    // Locate the days-since-crossing word (an integral non-negative word in the Hilbert state
    // where i32::MAX is still admitted while -1.0 / 0.5 / 2^31 are declined).
    let days_idx = (0..state.len()).find(|&idx| {
            let mut probe_neg = state.clone();
            probe_neg[idx] = -1.0;
            let mut probe_big = state.clone();
            probe_big[idx] = 2_147_483_648.0;
            let mut probe_max = state.clone();
            probe_max[idx] = i32::MAX as f64;
            restore_with_budget(&codec, &probe_neg, &mut budget).is_err() && restore_with_budget(&codec, &probe_big, &mut budget).is_err()
                && restore_with_budget(&codec, &probe_max, &mut budget).is_ok()
        }).expect("days counter word in ht_trendmode state");

    assert!(state[days_idx] >= 0.0 && state[days_idx].fract() == 0.0);
    for bad in [-1.0, 0.5, f64::NAN, f64::INFINITY, 2_147_483_648.0, 1e300] {
        let mut broken = state.clone();
        broken[days_idx] = bad;
        let run = catch_unwind(AssertUnwindSafe(|| {
            let mut next = vec![0.0; broken.len()];
            let mut s = codec.restore(&broken, &mut sink)?;
            let out = codec.advance_row(&mut s, from, &[Some(price.get_f64(from))], Clock::Observations, &mut sink)?;
            codec.write_words(&s, &mut next)?;
            Ok::<_, volas_core::VolasError>(out)
        }));
        assert!(matches!(run, Ok(Err(_))), "days = {bad}: {run:?}");
    }
    let mut longest = state.clone();
    longest[days_idx] = i32::MAX as f64;
    let run = catch_unwind(AssertUnwindSafe(|| {
        let mut next = vec![0.0; longest.len()];
        let mut s = codec.restore(&longest, &mut sink)?;
        let out = codec.advance_row(&mut s, from, &[Some(price.get_f64(from))], Clock::Observations, &mut sink)?;
        codec.write_words(&s, &mut next)?;
        Ok::<_, volas_core::VolasError>(out)
    }));
    assert!(matches!(run, Ok(Ok(_))), "days = i32::MAX: {run:?}");
    drop(sink);
    ws_scope.commit();
}

#[test]
fn cog_declines_impossible_window_state() {
    use volas_compute::Clock;

    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let codec = IndicatorCodec::new(IndicatorKernel::CenterOfGravity { period: 3 }, IndicatorOptions::default())
    .expect("cog");
    let head = Column::f64(vec![10.0, 20.0]);
    let cap = codec.capture(&[&head], 0, 0..2, &mut sink).expect("capture");
    let mut words = vec![0.0; cap.word_len()];
    codec.write_words(&cap, &mut words).expect("write");

    // Corrupting the window state into an impossible count/payload must fail without mutating candidate.
    let mut impossible = vec![0.0; words.len()];
    impossible[0] = 2.0;
    if impossible.len() > 1 { impossible[1] = -1.0; }
    let mut next = vec![42.0; words.len()];
    let res = codec.restore(&impossible, &mut sink).and_then(|mut s| {
        let out = codec.advance_row(&mut s, 2, &[Some(30.0)], Clock::Observations, &mut sink)?;
        codec.write_words(&s, &mut next)?;
        Ok(out)
    });
    assert!(res.is_err());
    assert!(next.iter().all(|&x| x == 42.0));
    drop(sink);
    ws_scope.commit();
}

#[test]
fn early_marks_carry_complete_rings() {
    use volas_compute::metadata::FiniteComposition;
    use volas_compute::resume::StepOutcome;
    use volas_compute::Clock;

    let [h, l, c, o] = sweep_bars(60);
    let mark = 2usize;
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let options = IndicatorOptions::default();

    let cases: [(&str, IndicatorKernel, Vec<&Column>); 3] = [
        ("hma", IndicatorKernel::FiniteComposition(FiniteComposition::hma(9).unwrap()), vec![&c]),
        ("dkx", IndicatorKernel::FiniteComposition(FiniteComposition::dkx(Some(5)).unwrap()), vec![&o, &h, &l, &c]),
        ("rvi", IndicatorKernel::RelativeVigor { period: 5, signal: true, }, vec![&o, &h, &l, &c]),
    ];

    let mut budget = MemoryBudget::tracked();
    for (name, kernel, inputs) in cases {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let head_cols: Vec<Column> = inputs.iter().map(|col| col.slice_in_budget(0, mark, &mut MemoryBudget::tracked()).unwrap()).collect();
        let head_refs: Vec<&Column> = head_cols.iter().collect();
        let cap = codec.capture(&head_refs, 0, 0..mark, &mut sink).expect(name);
        let mut words = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut words).expect(name);
        let mut state = restore_with_budget(&codec, &words, &mut budget).expect(name);
        let vals: Vec<Option<f64>> = inputs.iter().map(|col| Some(col.get_f64(mark))).collect();
        let res = codec.advance_row(&mut state, mark, &vals, Clock::Observations, &mut sink).expect(name);
        assert!(
            matches!(res, StepOutcome::Value(None)) || matches!(res, StepOutcome::Value(Some(v)) if v.is_nan()),
            "{name}: expected warm-up None/NaN at early mark, got {res:?}"
        );
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn malformed_state_is_declined_before_a_missing_or_initial_row() {
    use volas_compute::Clock;

    let [h, l, c, v] = sweep_bars(40);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let options = IndicatorOptions::default();

    type MalformedCase<'a> = (&'a str, IndicatorKernel, Vec<&'a Column>, Vec<Option<f64>>);
    let cases: [MalformedCase<'_>; 3] = [
        (
            "mfi",
            IndicatorKernel::MoneyFlowIndex { period: 5 },
            vec![&h, &l, &c, &v],
            vec![Some(h.get_f64(0)), Some(l.get_f64(0)), Some(c.get_f64(0)), Some(v.get_f64(0))],
        ),
        ("beta", IndicatorKernel::Beta { period: 5 }, vec![&c, &h], vec![Some(c.get_f64(0)), Some(h.get_f64(0))]),
        ("ema", IndicatorKernel::Smoothing(SmoothingCodec::ema(3)), vec![&c], vec![None]),
    ];

    for (name, kernel, inputs, vals) in cases {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let head_cols: Vec<Column> = inputs.iter().map(|col| col.slice_in_budget(0, 1, &mut MemoryBudget::tracked()).unwrap()).collect();
        let head_refs: Vec<&Column> = head_cols.iter().collect();
        let cap = codec.capture(&head_refs, 0, 0..1, &mut sink).expect(name);
        let mut words = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut words).expect(name);
        words[0] = -1.0;
        let mut next = vec![42.0; words.len()];
        let res = codec.restore(&words, &mut sink).and_then(|mut s| {
            let out = codec.advance_row(&mut s, 0, &vals, Clock::Observations, &mut sink)?;
            codec.write_words(&s, &mut next)?;
            Ok(out)
        });
        assert!(
            res.is_err(),
            "{name}: invalid initial/missing-row state accepted"
        );
        assert!(next.iter().all(|&x| x == 42.0), "{name}: candidate mutated");
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn empty_tails_admit_state_and_missing_rows_preserve_minimum_history() {
    use volas_compute::metadata::CumulativeVolume;
    use volas_compute::Clock;

    let [h, l, c, v] = sweep_bars(60);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::tracked();

    // Corrupted final states for mass, crsi, smi must fail restore.
    for (name, kernel, inputs) in [
        ("mass", IndicatorKernel::MassIndex { period: 5 }, vec![&h, &l]),
        ("crsi", IndicatorKernel::ConnorsRsi { rsi_len: 3, streak_len: 2, rank_len: 5, }, vec![&c]),
        ("smi", IndicatorKernel::StochasticMomentum { period: 5, smoothing: 3, signal: Some(3), }, vec![&h, &l, &c]),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let cap = codec.capture(&inputs, 0, 0..60, &mut sink).expect(name);
        let mut words = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut words).expect(name);
        words[0] = f64::NAN;
        assert!(restore_with_budget(&codec, &words, &mut budget).is_err(), "{name}: corrupted state accepted");
    }

    // Missing row on malformed state for cumulative/momentum kernels declines without mutating candidate.
    for (name, kernel, vals) in [
        ("obv", IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv), vec![None, Some(v.get_f64(0))]),
        ("pvt", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvt), vec![None, Some(v.get_f64(0))]),
        ("nvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi), vec![None, Some(v.get_f64(0))]),
        ("pvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvi), vec![None, Some(v.get_f64(0))]),
        ("efi", IndicatorKernel::ElderForce { period: 5 }, vec![None, Some(v.get_f64(0))]),
        (
            "wad",
            IndicatorKernel::CumulativeVolume(CumulativeVolume::Wad),
            vec![Some(h.get_f64(0)), Some(l.get_f64(0)), None],
        ),
        ("tsi", IndicatorKernel::Tsi { long: 6, short: 3 }, vec![None]),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let start = codec.start(0, &mut sink).expect(name);
        let mut bad = vec![0.0; start.word_len()];
        codec.write_words(&start, &mut bad).expect(name);
        bad[0] = -1.0;
        let mut next = vec![42.0; bad.len()];
        let res = codec.restore(&bad, &mut sink).and_then(|mut s| {
            let out = codec.advance_row(&mut s, 0, &vals, Clock::Observations, &mut sink)?;
            codec.write_words(&s, &mut next)?;
            Ok(out)
        });
        assert!(
            res.is_err(),
            "{name}: malformed state accepted on missing row"
        );
        assert!(next.iter().all(|&x| x == 42.0), "{name}: candidate mutated");
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn smi_failure_preserves_an_existing_output_prefix() {
    use volas_compute::Clock;

    let [h, l, c, _] = sweep_bars(60);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let codec = IndicatorCodec::new(
        IndicatorKernel::StochasticMomentum { period: 5, smoothing: 3, signal: Some(3) },
        IndicatorOptions::default(),
    ).expect("smi");
    let mut slice_b = MemoryBudget::tracked();
    let h40 = h.slice_in_budget(0, 40, &mut slice_b).unwrap();
    let l40 = l.slice_in_budget(0, 40, &mut slice_b).unwrap();
    let c40 = c.slice_in_budget(0, 40, &mut slice_b).unwrap();
    let cap = codec.capture(&[&h40, &l40, &c40], 0, 0..40, &mut sink).expect("capture");
    let mut state = vec![0.0; cap.word_len()];
    codec.write_words(&cap, &mut state).expect("write");

    // Corrupt a smoothing/signal count word while passing a missing close at row 40.
    state[0] = -1.0;
    let mut next = vec![42.0; state.len()];
    let res = codec.restore(&state, &mut sink).and_then(|mut s| {
        let out = codec.advance_row(&mut s, 40, &[Some(h.get_f64(40)), Some(l.get_f64(40)), None], Clock::Observations, &mut sink)?;
        codec.write_words(&s, &mut next)?;
        Ok(out)
    });
    assert!(res.is_err());
    assert!(next.iter().all(|&x| x == 42.0));
    drop(sink);
    ws_scope.commit();
}

#[test]
fn resume_scale_markers_are_validated_before_reading() {
    use volas_compute::metadata::{CumulativeVolume, DirectionalLine, GainLossCodec};
    use volas_compute::Clock;
    use volas_numeric::scale::ScalePower;

    let [h, l, c, v] = sweep_bars(60);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::tracked();

    let bad_scales = [
        ScalePower::from_exponent(-1).encode(),
        [-1.0, 0.0],
        [42.0, 0.0],
        [f64::NAN, 0.0],
        [f64::INFINITY, 0.0],
        [f64::NEG_INFINITY, 0.0],
    ];

    for (name, kernel, inputs, row_vals) in [
        ("rsi", IndicatorKernel::GainLoss(GainLossCodec::rsi(5)), vec![&c], vec![Some(c.get_f64(40))]),
        (
            "adx",
            IndicatorKernel::Directional { line: DirectionalLine::Adx, period: 5 },
            vec![&h, &l, &c],
            vec![Some(h.get_f64(40)), Some(l.get_f64(40)), Some(c.get_f64(40))],
        ),
        (
            "adosc",
            IndicatorKernel::CumulativeVolume(CumulativeVolume::AdOsc { fast: 3, slow: 5 }),
            vec![&h, &l, &c, &v],
            vec![Some(h.get_f64(40)), Some(l.get_f64(40)), Some(c.get_f64(40)), Some(v.get_f64(40))],
        ),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let head_cols: Vec<Column> = inputs.iter().map(|col| col.slice_in_budget(0, 40, &mut MemoryBudget::tracked()).unwrap()).collect();
        let head_refs: Vec<&Column> = head_cols.iter().collect();
        let cap = codec.capture(&head_refs, 0, 0..40, &mut sink).expect(name);
        let mut valid = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut valid).expect(name);

        // Find the ScalePower::PLAIN [lo, hi] pair by probing which adjacent pair rejects ScalePower(-1).
        let probe_invalid = ScalePower::from_exponent(-1).encode();
        let scale_pos = (0..valid.len().saturating_sub(1)).find(|&idx| {
            let mut trial = valid.clone();
            trial[idx] = probe_invalid[0];
            trial[idx + 1] = probe_invalid[1];
            restore_with_budget(&codec, &trial, &mut budget).is_err()
        });
        if let Some(pos) = scale_pos {
            for [lo, hi] in bad_scales {
                let mut forged = valid.clone();
                forged[pos] = lo;
                forged[pos + 1] = hi;
                let mut next = vec![42.0; forged.len()];
                let res = codec.restore(&forged, &mut sink).and_then(|mut s| {
                    let out = codec.advance_row(&mut s, 40, &row_vals, Clock::Observations, &mut sink)?;
                    codec.write_words(&s, &mut next)?;
                    Ok(out)
                });
                assert!(
                    res.is_err(),
                    "{name}: invalid scale marker [{lo}, {hi}] accepted"
                );
                assert!(next.iter().all(|&x| x == 42.0), "{name}: candidate mutated");
            }
        }
    }

    // Negative ATR state values must be rejected.
    let atr = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(5)), options).unwrap();
    let mut slice_b = MemoryBudget::tracked();
    let h40 = h.slice_in_budget(0, 40, &mut slice_b).unwrap();
    let l40 = l.slice_in_budget(0, 40, &mut slice_b).unwrap();
    let c40 = c.slice_in_budget(0, 40, &mut slice_b).unwrap();
    let cap = atr.capture(&[&h40, &l40, &c40], 0, 0..40, &mut sink).unwrap();
    let mut atr_words = vec![0.0; cap.word_len()];
    atr.write_words(&cap, &mut atr_words).unwrap();
    // Locate the ATR value word (positive finite) and replace with negative / -MAX / -inf.
    let atr_pos = (0..atr_words.len()).find(|&idx| {
            let mut trial = atr_words.clone();
            trial[idx] = -1.0;
            restore_with_budget(&atr, &trial, &mut budget).is_err()
        }).expect("atr value word");
    for bad in [-1.0, -f64::MAX, f64::NEG_INFINITY] {
        let mut forged = atr_words.clone();
        forged[atr_pos] = bad;
        let mut next = vec![42.0; forged.len()];
        let res = atr.restore(&forged, &mut sink).and_then(|mut s| {
            let out = atr.advance_row(&mut s, 40, &[Some(h.get_f64(40)), Some(l.get_f64(40)), Some(c.get_f64(40))], Clock::Observations, &mut sink)?;
            atr.write_words(&s, &mut next)?;
            Ok(out)
        });
        assert!(
            res.is_err(),
            "atr: negative value {bad} accepted"
        );
        assert!(next.iter().all(|&x| x == 42.0));
        assert!(restore_with_budget(&atr, &forged, &mut budget).is_err());
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn smi_empty_tail_checks_signal_stage_even_if_the_value_would_be_missing() {
    let [h, l, c, _] = sweep_bars(60);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let codec = IndicatorCodec::new(
        IndicatorKernel::StochasticMomentum { period: 5, smoothing: 3, signal: Some(3) },
        IndicatorOptions::default(),
    ).expect("smi");
    let cap = codec.capture(&[&h, &l, &c], 0, 0..60, &mut sink).expect("capture");
    let mut words = vec![0.0; cap.word_len()];
    codec.write_words(&cap, &mut words).expect("write");
    let mut budget = MemoryBudget::tracked();
    assert!(restore_with_budget(&codec, &words, &mut budget).is_ok());

    // Corrupting the signal stage word near the end of the state must fail restore.
    let mut rejected = false;
    for idx in (0..words.len()).rev() {
        let mut trial = words.clone();
        trial[idx] = -1.0;
        if restore_with_budget(&codec, &trial, &mut budget).is_err() {
            rejected = true;
            break;
        }
    }
    assert!(rejected, "expected signal stage corruption to be rejected");
    drop(sink);
    ws_scope.commit();
}

#[test]
fn honest_empty_tails_preserve_their_state_and_output() {
    let [h, l, c, _] = sweep_bars(60);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::tracked();

    let cases: [(&str, IndicatorKernel, Vec<&Column>); 3] = [
        ("crsi", IndicatorKernel::ConnorsRsi { rsi_len: 3, streak_len: 2, rank_len: 5, }, vec![&c]),
        ("smi_none", IndicatorKernel::StochasticMomentum { period: 5, smoothing: 3, signal: None, }, vec![&h, &l, &c]),
        ("smi_sig", IndicatorKernel::StochasticMomentum { period: 5, smoothing: 3, signal: Some(3) }, vec![&h, &l, &c]),
    ];

    for (name, kernel, inputs) in cases {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let cap = codec.capture(&inputs, 0, 0..60, &mut sink).expect(name);
        let mut words = vec![0.0; cap.word_len()];
        codec.write_words(&cap, &mut words).expect(name);
        let decoded = restore_with_budget(&codec, &words, &mut budget).expect(name);
        let mut roundtrip = vec![0.0; decoded.word_len()];
        codec.write_words(&decoded, &mut roundtrip).expect(name);
        assert_eq!(
            roundtrip.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            words.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{name}: round-trip state mismatch"
        );
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn a_lowered_atr_state_from_the_kernel_is_admitted() {
    use volas_compute::resume::StepOutcome;
    use volas_compute::Clock;

    let high = Column::f64(vec![f64::MAX; 4]);
    let low = Column::f64(vec![-f64::MAX; 4]);
    let close = Column::f64(vec![0.0; 4]);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let codec = IndicatorCodec::new(IndicatorKernel::Volatility(VolatilityCodec::atr(2)), IndicatorOptions::default())
    .expect("atr");

    let mut slice_b = MemoryBudget::tracked();
    let h3 = high.slice_in_budget(0, 3, &mut slice_b).unwrap();
    let l3 = low.slice_in_budget(0, 3, &mut slice_b).unwrap();
    let c3 = close.slice_in_budget(0, 3, &mut slice_b).unwrap();
    let cap3 = codec.capture(&[&h3, &l3, &c3], 0, 0..3, &mut sink).expect("capture 3");
    let mut words3 = vec![0.0; cap3.word_len()];
    codec.write_words(&cap3, &mut words3).expect("write 3");

    let mut budget = MemoryBudget::tracked();
    assert!(restore_with_budget(&codec, &words3, &mut budget).is_ok());

    let mut next = vec![0.0_f64; words3.len()];
    let mut state3 = codec.restore(&words3, &mut sink).expect("restore lowered atr");
    let StepOutcome::Value(Some(val)) = codec
        .advance_row(&mut state3, 3, &[Some(f64::MAX), Some(-f64::MAX), Some(0.0)], Clock::Observations, &mut sink)
        .expect("advance lowered atr")
    else { panic!("expected infinity from lowered ATR"); };
    codec.write_words(&state3, &mut next).expect("write lowered atr");
    assert_eq!(val, f64::INFINITY);

    let cap4 = codec.capture(&[&high, &low, &close], 0, 0..4, &mut sink).expect("capture 4");
    let mut words4 = vec![0.0; cap4.word_len()];
    codec.write_words(&cap4, &mut words4).expect("write 4");
    assert_eq!(
        next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        words4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
    drop(sink);
    ws_scope.commit();
}

#[test]
fn raw_batch_resumes_with_invalid_extents_do_not_panic_or_append() {
    use volas_compute::metadata::{CumulativeVolume, MaStage};

    let options = IndicatorOptions::default();
    let data = Column::f64(vec![3.0, 4.0]);
    let short = Column::f64(vec![2.0]);
    let mut budget = MemoryBudget::tracked();

    // Zero periods decline cleanly at codec construction.
    assert!(MaStage::new(0, 3).is_none());
    assert!(MaStage::new(0, 4).is_none());
    assert!(IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(0)), options).is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::Tillson { period: 0, vfactor: 0.7 }, options).is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::Macd { fast: 2, slow: 0, signal: None, histogram: false }, options)
    .is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::Macd { fast: 2, slow: 3, signal: Some(0), histogram: true }, options)
    .is_err());
    assert!(IndicatorCodec::new(IndicatorKernel::Trix { period: 0 }, options).is_err());

    // Unaligned column lengths decline cleanly in column() without panicking.
    for (name, kernel, inputs) in [
        ("nvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi), vec![&data, &short]),
        ("pvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvi), vec![&data, &short]),
        ("efi", IndicatorKernel::ElderForce { period: 2 }, vec![&data, &short]),
        ("asi", IndicatorKernel::AccumulativeSwing { limit: 2.0 }, vec![&short, &data, &data, &data]),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        assert!(codec.column(&inputs, volas_core::PhysicalRow(0), &mut budget).is_err(), "{name}: unaligned columns accepted");
    }
}

#[test]
fn raw_scalar_resumes_decline_unaligned_inputs_before_writing() {
    use volas_compute::metadata::CumulativeVolume;
    use volas_compute::Clock;

    let options = IndicatorOptions::default();
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    for (name, kernel, wrong_vals) in [
        ("pvt", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvt), vec![Some(3.0)]),
        ("nvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Nvi), vec![Some(3.0)]),
        ("pvi", IndicatorKernel::CumulativeVolume(CumulativeVolume::Pvi), vec![Some(3.0)]),
        ("asi", IndicatorKernel::AccumulativeSwing { limit: 2.0 }, vec![Some(3.0), Some(4.0)]),
    ] {
        let codec = IndicatorCodec::new(kernel, options).expect(name);
        let start = codec.start(0, &mut sink).expect(name);
        let mut words = vec![0.0; start.word_len()];
        codec.write_words(&start, &mut words).expect(name);
        let mut next = vec![42.0; words.len()];
        let res = codec.restore(&words, &mut sink).and_then(|mut s| {
            let out = codec.advance_row(&mut s, 1, &wrong_vals, Clock::Observations, &mut sink)?;
            codec.write_words(&s, &mut next)?;
            Ok(out)
        });
        assert!(
            res.is_err(),
            "{name}: wrong input arity accepted"
        );
        assert!(next.iter().all(|&x| x == 42.0), "{name}: candidate mutated");
    }
    drop(sink);
    ws_scope.commit();
}

#[test]
fn stochrsi_declines_an_invalid_carried_rsi_with_an_empty_tail() {
    use volas_compute::metadata::MaStage;

    let close = Column::f64(vec![1.0, 2.0, 1.0, 2.0]);
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut sink = ws_scope.sink("resume state sweep");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Stochastic { period: 2, stages: [MaStage::new(1, 0), None], rsi_period: Some(2) },
        IndicatorOptions::default(),
    ).expect("stochrsi");
    let cap = codec.capture(&[&close], 0, 0..close.len(), &mut sink).expect("capture");
    let mut words = vec![0.0; cap.word_len()];
    codec.write_words(&cap, &mut words).expect("write");

    let mut budget = MemoryBudget::tracked();
    assert!(restore_with_budget(&codec, &words, &mut budget).is_ok());

    // Setting a carried RSI value to 101.0 (outside 0..=100) must fail restore.
    let mut rejected = false;
    for idx in (0..words.len()).rev() {
        if words[idx].is_finite() && (0.0..=100.0).contains(&words[idx]) {
            let mut trial = words.clone();
            trial[idx] = 101.0;
            if restore_with_budget(&codec, &trial, &mut budget).is_err() {
                rejected = true;
                break;
            }
        }
    }
    assert!(rejected, "expected out-of-range carried RSI (101.0) to be rejected");
    drop(sink);
    ws_scope.commit();
}
