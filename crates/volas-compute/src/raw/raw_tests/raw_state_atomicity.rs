//! Hostile states against the published raw continuation surface.

use crate::raw::raw_tests::kernel_contract_matrix::{capture_average_steps, capture_ppo_steps, step_with_retained_prices, step_from_shared_prices};
use std::panic::{catch_unwind, AssertUnwindSafe};
use crate::raw::indicators as ind;

const SENTINEL: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

#[test]
fn index_resume_rejects_the_largest_row_without_writing_state() {
    use crate::raw::codec_test_support::{capture_words, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use crate::{Clock, IndicatorOptions};
    let kernel = IndicatorKernel::ExtremeIndex { period: 1, maximum: true };
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let st = capture_words(kernel, &[&[1.0]], 0).unwrap();
    let mut live = codec.restore(&st, &ws).unwrap();
    assert!(codec.advance_row(&mut live, usize::MAX, &[Some(1.0)], Clock::Observations, &ws).is_err());
}

#[test]
fn finite_ma_steps_reject_the_largest_row_before_reading_a_term() {
    for matype in [0, 2, 5] {
        let stage = ind::MaStage::new(2, matype).unwrap();
        let state = stage.initial(stage.lookback() + 1, 0).unwrap();
        let mut next = vec![42.0; state.len()];
        let budget = volas_numeric::SpillBudget::new(1 << 20);
        let result = stage.step(usize::MAX, |_| panic!("invalid row reached the term"), &state, &mut next, &budget).unwrap();
        assert_eq!(result, None, "matype {matype}");
        assert_eq!(next, vec![42.0; state.len()], "matype {matype}");
    }
}

fn check_step(name: &str, data: &[f64], step: impl Fn(&[f64], &mut [f64], usize) -> Option<f64>, faults: &mut Vec<String>) {
    let trima_words = ind::MaStage::new(3, 5).unwrap().state_len();
    for len in (0..=96).chain(std::iter::once(trima_words)) {
        for word in std::iter::once(len).chain(0..len.min(24)) {
            let mut state = vec![0.0; len];
            if word < len { state[word] = -1.0; }
            for row in [0, 40, data.len() - 1, data.len()] {
                let mut next = vec![SENTINEL; state.len()];
                let result = catch_unwind(AssertUnwindSafe(|| step(&state, &mut next, row)));
                if result.is_err() || (matches!(result, Ok(None)) && next.iter().any(|x| x.to_bits() != SENTINEL.to_bits())) {
                    faults.push(format!("{name}: len={len}, word={word}, row={row}"));
                    return;
                }
            }
        }
    }
}

fn check_codec(
    name: &str,
    kernel: crate::IndicatorKernel,
    operands: usize,
    data: &[f64],
    ws: &volas_core::materialization::AdmittedWorkspace,
    faults: &mut Vec<String>,
) {
    let codec = crate::IndicatorCodec::new(kernel, crate::IndicatorOptions::default()).unwrap();
    let borrowed = codec.ring_node_count().unwrap() == 0;
    for len in 0..=96 {
        for word in std::iter::once(len).chain(0..len.min(24)) {
            let mut state = vec![0.0; len];
            if word < len { state[word] = -1.0; }
            for row in [0, 40, data.len() - 1, data.len()] {
                let row_vals = vec![data.get(row).copied(); operands];
                let res = catch_unwind(AssertUnwindSafe(|| {
                    let _ = codec.inspect_words(state.len(), |i| state[i]);
                    let _ = codec.restore(&state, ws);
                    if borrowed {
                        let mut next = vec![SENTINEL; state.len()];
                        if codec.advance_scalar_words(&state, &mut next, row, &row_vals.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), crate::Clock::Observations, ws).is_err()
                            && next.iter().any(|x| x.to_bits() != SENTINEL.to_bits())
                        {
                            return false;
                        }
                    }
                    true
                }));
                if !matches!(res, Ok(true)) {
                    faults.push(format!("{name}: len={len}, word={word}, row={row}"));
                    return;
                }
            }
        }
    }
}

#[test]
fn declined_raw_continuations_preserve_outputs() {
    use crate::column_kernel::gain_loss::GainLossCodec;
    use crate::IndicatorKernel as K;
    let data = std::array::from_fn::<_, 64, _>(|i| 3.0 + (i % 7) as f64);
    let mut faults = Vec::new();
    let ws = crate::raw::codec_test_support::workspace();

    check_step("mama_resume_one", &data, |state, next, row| ind::mama_resume_one(&data, 0.5, 0.5, false, row, state, next), &mut faults);
    check_step("dema_resume_one", &data, |state, next, row| ind::dema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("tema_resume_one", &data, |state, next, row| ind::tema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("t3_resume_one", &data, |state, next, row| ind::t3_resume_one(&data, 3, 0.5, row, state, next), &mut faults);
    check_step("kama_resume_one", &data, |state, next, row| ind::kama_resume_one(&data, 3, row, state, next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap(), &mut faults);
    check_step("ema_resume_one", &data, |state, next, row| ind::ema_resume_one(&data, 3, row, state, next), &mut faults);

    for (name, kernel, ops) in [
        ("hv", K::HistoricalVolatility { period: 3, annualization: 0.5 }, 1usize),
        ("accbands", K::AccelerationBand { period: 3, upper: false }, 2),
        ("emv", K::EaseOfMovement { period: 3 }, 3),
        ("cmf", K::ChaikinMoneyFlow { period: 3 }, 4),
        ("coppock", K::Coppock { period: 3, long: 3, short: 3 }, 1),
        ("rvi", K::RelativeVigor { period: 3, signal: false }, 4),
        ("dkx", K::FiniteComposition(ind::FiniteComposition::dkx(Some(3)).unwrap()), 4),
        ("wvad", K::WilliamsVariableAccumulationDistribution { period: 3 }, 5),
        ("vr", K::VolumeRatio { period: 3 }, 2),
        ("sum", K::WindowReduction { period: 3, reduction: volas_core::Reduction::Sum }, 1),
        ("ultosc", K::UltimateOscillator { periods: [3, 3, 3] }, 3),
        ("imi", K::IntradayMomentum { period: 3 }, 2),
        ("cci", K::CommodityChannel { period: 3 }, 3),
        ("cog", K::CenterOfGravity { period: 3 }, 1),
        ("linreg", K::LinearRegression { period: 3, line: ind::LinregLine::Value }, 1),
        ("beta", K::Beta { period: 3 }, 2),
        ("stoch", K::Stochastic { period: 3, stages: [ind::MaStage::new(3, 0), ind::MaStage::new(3, 1)], rsi_period: None }, 3),
        ("trima", K::MovingAverage(ind::MaStage::new(3, 5).unwrap()), 1),
        ("sma", K::MovingAverage(ind::MaStage::new(3, 0).unwrap()), 1),
        ("vwma", K::VolumeWeightedAverage { period: 3 }, 2),
        ("hma", K::FiniteComposition(ind::FiniteComposition::hma(3).unwrap()), 1),
        ("bbi", K::FiniteComposition(ind::FiniteComposition::bbi([3, 3, 3, 3]).unwrap()), 1),
        ("crsi", K::ConnorsRsi { rsi_len: 3, streak_len: 3, rank_len: 3 }, 1),
        ("efi", K::ElderForce { period: 3 }, 2),
        ("mass_index", K::MassIndex { period: 3 }, 2),
        ("tsi", K::Tsi { long: 3, short: 3 }, 1),
        ("smi", K::StochasticMomentum { period: 3, smoothing: 3, signal: Some(3) }, 3),
        ("asi", K::AccumulativeSwing { limit: 0.5 }, 4),
        ("wad", K::CumulativeVolume(ind::CumulativeVolume::Wad), 3),
        ("supertrend", K::Volatility(ind::VolatilityCodec::supertrend(3, 0.5, false)), 3),
        ("ht_dcperiod", K::Hilbert { line: ind::HilbertLine::DcPeriod, second: false }, 1),
        ("ht_phasor", K::Hilbert { line: ind::HilbertLine::Phasor, second: false }, 1),
        ("ht_dcphase", K::Hilbert { line: ind::HilbertLine::DcPhase, second: false }, 1),
        ("ht_sine", K::Hilbert { line: ind::HilbertLine::Sine, second: false }, 1),
        ("ht_trendline", K::Hilbert { line: ind::HilbertLine::TrendLine, second: false }, 1),
        ("ht_trendmode", K::Hilbert { line: ind::HilbertLine::TrendMode, second: false }, 1),
        ("mama", K::Hilbert { line: ind::HilbertLine::Mama { fast_limit: 0.5, slow_limit: 0.05 }, second: false }, 1),
        ("kdj", K::Kdj { period_rsv: 3, period_k: 3, period_d: 3, init: 50.0, line: ind::KdjLine::J }, 3),
        ("maxindex", K::ExtremeIndex { period: 3, maximum: true }, 1),
        ("minindex", K::ExtremeIndex { period: 3, maximum: false }, 1),
        ("trix", K::Trix { period: 3 }, 1),
        ("stochrsi", K::Stochastic { period: 3, stages: [None, None], rsi_period: Some(3) }, 1),
        ("rsi", K::GainLoss(GainLossCodec::rsi(3)), 1),
        ("cmo", K::GainLoss(GainLossCodec::cmo(3)), 1),
        ("dema", K::MovingAverage(ind::MaStage::new(3, 3).unwrap()), 1),
        ("tema", K::MovingAverage(ind::MaStage::new(3, 4).unwrap()), 1),
        ("t3", K::Tillson { period: 3, vfactor: 0.5 }, 1),
        ("kama", K::MovingAverage(ind::MaStage::new(3, 6).unwrap()), 1),
        ("ema", K::Smoothing(ind::SmoothingCodec::ema(3)), 1),
        ("smma", K::Smoothing(ind::SmoothingCodec::wilder(3)), 1),
        ("macd", K::Macd { fast: 3, slow: 3, signal: None, histogram: false }, 1),
        ("macd_signal", K::Macd { fast: 3, slow: 3, signal: Some(3), histogram: false }, 1),
        ("sar", K::Sar { acceleration: 0.5, maximum: 0.5 }, 2),
        ("sarext", K::SarExt { start_value: 0.5, offset_on_reverse: 0.5, long: [0.5; 3], short: [0.5; 3] }, 2),
        ("atr", K::Volatility(ind::VolatilityCodec::atr(3)), 3),
        ("natr", K::Volatility(ind::VolatilityCodec::natr(3)), 3),
        ("keltner", K::Volatility(ind::VolatilityCodec::keltner(3, 3, 0.5, false)), 3),
        ("kcw", K::Volatility(ind::VolatilityCodec::width(3, 3, 0.5)), 3),
        ("obv", K::CumulativeVolume(ind::CumulativeVolume::Obv), 2),
        ("ad", K::CumulativeVolume(ind::CumulativeVolume::Ad), 4),
        ("adosc", K::CumulativeVolume(ind::CumulativeVolume::AdOsc { fast: 3, slow: 3 }), 4),
    ] {
        check_codec(name, kernel, ops, &data, &ws, &mut faults);
    }
    assert!(faults.is_empty(), "continuation panicked or partially wrote: {faults:?}");
}

/// Every moving-average stage, by each of its published steps: a state it declines
/// leaves `next` as handed in, whatever the state's length and words.
#[test]
fn declined_stage_steps_preserve_outputs() {
    let data = std::array::from_fn::<_, 64, _>(|i| 3.0 + (i % 7) as f64);
    let term = |i: usize| data.get(i).copied().unwrap_or(f64::NAN);
    let mut faults = Vec::new();
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    for matype in 0..=8 {
        let stage = ind::MaStage::new(3, matype).unwrap();
        check_step(&format!("MaStage({matype}).step"), &data, |state, next, row| stage.step(row, term, state, next, &budget).unwrap(), &mut faults);
        check_step(&format!("MaStage({matype}).step_chained"), &data, |state, next, row| step_with_retained_prices(&stage, row, term(row), state, next, &budget).unwrap(), &mut faults);
        check_step(&format!("MaStage({matype}).step_over"), &data, |state, next, _| {
            let own = state.len().checked_sub(if stage.kind().finite().is_some() { 0 } else { stage.lookback().saturating_add(2) })?;
            step_from_shared_prices(&stage, &state[..own], &state[own..], &mut next[..own], &budget).unwrap()
        }, &mut faults);
    }
    assert!(faults.is_empty(), "a declined stage step panicked or partially wrote: {faults:?}");
}

/// A recursive stage one row before its seed whose carried inputs cannot seed it (every
/// one missing): the seed declines and `next` stays as handed in.
#[test]
fn a_stage_seed_from_missing_carried_inputs_declines_without_writing() {
    let mut declined = 0;
    for matype in [1, 3, 4, 6, 7, 8] {
        let stage = ind::MaStage::new(3, matype).unwrap();
        let mut state = stage.initial(stage.lookback() + 1, 0).unwrap();
        let carried = stage.lookback().saturating_add(2);
        let at = state.len() - carried;
        state[0] = (carried - 2) as f64; // one row short of the seed
        state[at..].fill(f64::NAN);
        let mut next = vec![SENTINEL; state.len()];
        let budget = volas_numeric::SpillBudget::new(1 << 20);
        match stage.step(0, |_| 1.0, &state, &mut next, &budget).unwrap() {
            None => {
                declined += 1;
                assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()), "ma(3, {matype}) wrote a declined seed");
            }
            Some(value) => assert!(value.is_nan(), "ma(3, {matype}) seeded {value} from missing inputs"),
        }
    }
    assert!(declined > 0);
}

#[test]
fn a_declined_mama_stage_preserves_both_ordinary_and_shared_tail_outputs() {
    let data = std::array::from_fn::<_, 64, _>(|i| 10.0 + (i % 5) as f64);
    let stage = ind::MaStage::new(3, 7).unwrap();
    let budget = volas_numeric::SpillBudget::new(1 << 20);
    let mut state = capture_average_steps(&stage, data.len() - 1, 0, |i| data[i], &budget).unwrap();
    let own_len = 1 + ind::MAMA_STATE_LEN;
    state[own_len - 2] = 42.0; // MAMA's scale marker
    let (own, tail) = state.split_at(own_len);
    let mut next = vec![SENTINEL; state.len()];
    let full = stage.step(data.len() - 1, |i| data[i], &state, &mut next, &budget).unwrap();
    let untouched = next.iter().all(|x| x.to_bits() == SENTINEL.to_bits());
    next.fill(SENTINEL);
    let shared = step_from_shared_prices(&stage, own, tail, &mut next[..own_len], &budget).unwrap();
    assert!(full.is_none() && shared.is_none());
    assert!(untouched && next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
}

#[test]
fn recursive_ppo_declined_step_preserves_caller_next_buffer() {
    let seed: Vec<f64> = (0..40).map(|i| 10.0 + (i % 5) as f64).collect();
    let mut faults = Vec::new();
    for matype in [1, 3, 4, 6, 7, 8] {
        for (fast, slow) in [(1, 2), (2, 3)] {
            let ppo = ind::RecursivePpo::new(fast, slow, matype).unwrap();
            let fast_stage = if fast == 1 { ind::MaStage::ema(1) } else { ind::MaStage::new(fast, matype).unwrap() };
            let slow_stage = ind::MaStage::new(slow, matype).unwrap();
            let fast_len = fast_stage.state_len();

            // 1. Bad slow stage count: fast succeeds, slow declines -> next untouched (finite & missing input).
            let mut bad_count = capture_ppo_steps(ppo, &seed, 0).unwrap();
            bad_count[fast_len] = -1.0;
            for input in [12.0, 0.0, f64::NAN] {
                let mut next = vec![SENTINEL; bad_count.len()];
                assert!(ppo.step(input, seed.len(), &bad_count, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none(),
                    "matype {matype} ({fast},{slow}) input {input} bad slow count");
                assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()),
                    "matype {matype} ({fast},{slow}) input {input} partial write on bad slow count");
            }

            // 2. Slow seeding failure (EMA-family and KAMA decline NaN seeds; KAMA/MAMA reject pre-seed or dual scale).
            let mut next = vec![SENTINEL; bad_count.len()];
            if matches!(matype, 1 | 3 | 4 | 6 | 8) {
                let mut bad_seed = capture_ppo_steps(ppo, &seed, 0).unwrap();
                let slow_carried = slow_stage.lookback().saturating_add(2);
                let slow_tail_start = fast_len + slow_stage.state_len() - slow_carried;
                bad_seed[fast_len] = (slow_carried - 2) as f64;
                bad_seed[slow_tail_start..fast_len + slow_stage.state_len()].fill(f64::NAN);
                for input in [12.0, 0.0] {
                    next.fill(SENTINEL);
                    assert!(ppo.step(input, seed.len(), &bad_seed, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none(),
                        "matype {matype} ({fast},{slow}) input {input} slow seed failure");
                    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()),
                        "matype {matype} ({fast},{slow}) input {input} partial write on slow seed failure");
                }
                if matype == 6 {
                    let valid = capture_ppo_steps(ppo, &seed, 0).unwrap();
                    let slow_decay_idx = valid.len() - 2;
                    let mut pre_seed_scaled = valid;
                    pre_seed_scaled[fast_len] = 1.0;
                    pre_seed_scaled[slow_decay_idx] = 512.0;
                    assert!(!ppo.admits(&pre_seed_scaled));
                    for input in [0.0, f64::NAN] {
                        next.fill(SENTINEL);
                        assert!(ppo.step(input, seed.len(), &pre_seed_scaled, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none());
                        assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
                    }
                }
            } else if matype == 7 {
                // Reject invalid scales, scales before seeding, and a second encoded MAMA scale.
                let valid = capture_ppo_steps(ppo, &seed, 0).unwrap();
                let mama_scale_idx = fast_len + ind::MAMA_STATE_LEN - 1;
                let mut bad_mama_scale = valid.clone();
                bad_mama_scale[mama_scale_idx] = 42.0;
                next.fill(SENTINEL);
                assert!(ppo.step(0.0, seed.len(), &bad_mama_scale, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none());
                assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));

                let mut pre_seed_scaled = valid.clone();
                pre_seed_scaled[fast_len] = 5.0;
                pre_seed_scaled[mama_scale_idx] = 512.0;
                assert!(!ppo.admits(&pre_seed_scaled));
                for input in [0.0, f64::NAN] {
                    next.fill(SENTINEL);
                    assert!(ppo.step(input, seed.len(), &pre_seed_scaled, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none());
                    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
                }

                let mut dual_scale = valid.clone();
                dual_scale[mama_scale_idx..mama_scale_idx + 2].copy_from_slice(&volas_numeric::scale::ScalePower::LOWERED.encode());
                dual_scale.extend_from_slice(&[512.0, 0.0]);
                next.extend_from_slice(&[SENTINEL; 2]);
                assert!(!ppo.admits(&dual_scale));
                for input in [0.0, f64::NAN] {
                    next.fill(SENTINEL);
                    assert!(ppo.step(input, seed.len(), &dual_scale, &mut next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap().is_none());
                    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
                }
            }

            check_step(&format!("RecursivePpo({fast},{slow},{matype})"), &seed, |state, next, row| {
                ppo.step(seed.get(row).copied().unwrap_or(f64::NAN), row, state, next, &volas_numeric::SpillBudget::new(1 << 20)).unwrap()
            }, &mut faults);
        }
    }
    assert!(faults.is_empty(), "RecursivePpo panicked or partially wrote: {faults:?}");
}

mod preview_failures {
    use crate::{indicators as prod, IndicatorCodec, IndicatorKernel};
    use crate::raw::indicators::test_support::{budget as host_budget, col, prop_options, values as col_values};
    use volas_core::materialization::MemoryBudget;
    use volas_core::{Reduction, VolasError};
    use crate::Clock;
    use super::super::window_recovery_admission::{check_bits, encode_words, workspace};

    #[test]
    fn restoring_a_window_pass_reports_refusal_and_captures_points() {
        let prices = (0..72).map(|i| 2.0_f64.powi(-1020 + (i % 35) * 60)).collect::<Vec<_>>();
        let period = 36;
        let rows = prices.len();
        let result_bytes = rows as u128 * size_of::<f64>() as u128;
        let pc = col(&prices);
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction { period, reduction: Reduction::Sum },
            prop_options(),
        ).unwrap();
        let expected = col_values(codec.column(&[&pc], 0, &mut host_budget()).unwrap());

        let tight = workspace(result_bytes as u64 + 512);
        assert!(matches!(codec.capture_pass(&[&pc], 0, 0..rows, &[period], &tight), Err(VolasError::Memory(_))));

        let ample = workspace(1 << 20);
        let capture = codec.capture_pass(&[&pc], 0, 0..rows, &[period], &ample).unwrap();
        check_bits(&col_values(capture.values), &expected);
        assert!(capture.points.iter().any(|(end, _)| end == period));
    }

    #[test]
    fn cmf_step_reports_memory_separately_from_state_decline() {
        let high = [2.0; 4];
        let low = [0.0; 4];
        let close = [0.5, 1.25, 1.5, 0.5];
        let volume = [f64::MAX; 4];
        let period = 3;
        let row = 2;
        let cols = [col(&high), col(&low), col(&close), col(&volume)];
        let refs = [&cols[0], &cols[1], &cols[2], &cols[3]];
        let codec = IndicatorCodec::new(IndicatorKernel::ChaikinMoneyFlow { period }, prop_options()).unwrap();
        let ample = workspace(1 << 20);
        let mut state = codec.capture(&refs, 0, 0..row, &ample).unwrap();
        let short = workspace(512);
        let bar = [Some(high[row]), Some(low[row]), Some(close[row]), Some(volume[row])];
        assert!(matches!(codec.advance_row(&mut state, row, &bar, Clock::Observations, &short), Err(VolasError::Memory(_))));
        assert!(matches!(codec.restore(&[], &short), Err(VolasError::Value(_))));

        let actual = crate::raw::raw_tests::unwrap_step(
            codec.advance_row(&mut state, row, &bar, Clock::Observations, &ample).unwrap(),
        ).unwrap();
        let expected = col_values(prod::cmf(&cols[0], &cols[1], &cols[2], &cols[3], period, 0, prop_options(), &mut host_budget()).unwrap());
        assert_eq!(actual.to_bits(), expected[row].to_bits());
    }

    #[test]
    fn ordinary_warmup_can_publish_missing_values_and_terminal_states() {
        let close = [1.0, 2.0, 1.0, 2.0];
        let volume = [1.0; 4];
        let cc = col(&close);
        let vc = col(&volume);
        let codec = IndicatorCodec::new(IndicatorKernel::VolumeRatio { period: 3 }, prop_options()).unwrap();
        let captured = codec.capture_pass(&[&cc, &vc], 0, 0..4, &[], &workspace(1 << 20)).unwrap();
        let vals = col_values(captured.values);
        assert!(vals[..3].iter().all(|value| value.is_nan()));
        assert!(vals[3].is_finite());
        let expected = col_values(prod::vr(&cc, &vc, 3, 0, prop_options(), &mut host_budget()).unwrap());
        check_bits(&vals, &expected);
        assert!(!captured.after.is_empty());
    }

    #[test]
    fn cmf_partial_window_admits_the_money_flow_term_before_publishing() {
        let high = [f64::MAX; 2];
        let low = [-f64::MAX; 2];
        let close = [1.0; 2];
        let volume = [f64::MAX; 2];
        let period = 2;
        let cols = [col(&high), col(&low), col(&close), col(&volume)];
        let refs = [&cols[0], &cols[1], &cols[2], &cols[3]];
        let codec = IndicatorCodec::new(IndicatorKernel::ChaikinMoneyFlow { period }, prop_options()).unwrap();
        let ample = workspace(1 << 20);
        let mut state = codec.capture(&refs, 0, 0..0, &ample).unwrap();
        let bar0 = [Some(high[0]), Some(low[0]), Some(close[0]), Some(volume[0])];
        assert!(matches!(codec.advance_row(&mut state, 0, &bar0, Clock::Observations, &workspace(0)), Err(VolasError::Memory(_))));
        assert!(crate::raw::raw_tests::unwrap_step(codec.advance_row(&mut state, 0, &bar0, Clock::Observations, &ample).unwrap()).is_none());
        let reference = codec.capture(&refs, 0, 0..1, &ample).unwrap();
        check_bits(&encode_words(&codec, &state), &encode_words(&codec, &reference));

        // Three structural columns fit, and no full window reaches the ratio ring.
        let cap = 3 * high.len() as u64 * size_of::<f64>() as u64;
        let output = prod::cmf(&cols[0], &cols[1], &cols[2], &cols[3], period + 1, 0, prop_options(), &mut MemoryBudget::with_cap(Some(cap)));
        assert!(matches!(output, Err(VolasError::Memory(_))));
    }

    #[test]
    fn vr_step_admits_its_sma_recovery_before_publishing() {
        let close = [0.0, 1.0, 0.0, 0.0, 1.0];
        let volume = [0.0, f64::MAX, f64::MAX / 4.0, f64::MAX / 4.0, f64::MAX];
        let period = 4;
        let row = 4;
        let cc = col(&close);
        let vc = col(&volume);
        let codec = IndicatorCodec::new(IndicatorKernel::VolumeRatio { period }, prop_options()).unwrap();
        let ample = workspace(1 << 20);
        let mut state = codec.capture(&[&cc, &vc], 0, 0..row, &ample).unwrap();
        let bar = [Some(close[row]), Some(volume[row])];
        assert!(matches!(codec.advance_row(&mut state, row, &bar, Clock::Observations, &workspace(0)), Err(VolasError::Memory(_))));
        let actual = crate::raw::raw_tests::unwrap_step(
            codec.advance_row(&mut state, row, &bar, Clock::Observations, &ample).unwrap(),
        ).unwrap();
        let expected = col_values(prod::vr(&cc, &vc, period, 0, prop_options(), &mut host_budget()).unwrap());
        assert!(expected[row].is_finite());
        assert_eq!(actual.to_bits(), expected[row].to_bits());
    }

}
