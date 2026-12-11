//! Hostile states against the published raw continuation surface.

use std::panic::{catch_unwind, AssertUnwindSafe};
use crate::raw::indicators as ind;

const SENTINEL: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

#[test]
fn index_resume_rejects_the_largest_row_without_writing_state() {
    use crate::raw::codec_test_support::{capture_words, workspace};
    use crate::{IndicatorCodec, IndicatorKernel};
    use volas_core::{Clock, IndicatorOptions};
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
        let result = stage.step(usize::MAX, |_| panic!("invalid row reached the term"), &state, &mut next);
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
    let codec = crate::IndicatorCodec::new(kernel, volas_core::IndicatorOptions::default()).unwrap();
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
                        if codec.advance_words(&state, &mut next, row, &row_vals, volas_core::Clock::Observations, ws).is_err()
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

    check_step("hv_step", &data, |state, next, row| ind::hv_step(&data, 3, 0.5, row, state, next), &mut faults);
    check_step("accbands_band_step", &data, |state, next, row| ind::accbands_band_step(&data, &data, 3, false, row, state, next), &mut faults);
    check_step("emv_step", &data, |state, next, row| ind::emv_step(&data, &data, &data, 3, row, state, next), &mut faults);
    check_step("cmf_step", &data, |state, next, row| ind::cmf_step_in(&data, &data, &data, &data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("coppock_step", &data, |state, next, row| ind::coppock_step_in(&data, 3, 3, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("relative_vigor_step", &data, |state, next, row| ind::relative_vigor_step(&data, &data, &data, &data, 3, false, row, state, next), &mut faults);
    check_step("dkx_step", &data, |state, next, row| ind::dkx_step(&data, &data, &data, &data, Some(3), row, state, next), &mut faults);
    check_step("wvad_step", &data, |state, next, row| ind::wvad_step(&data, &data, &data, &data, &data, 3, row, state, next), &mut faults);
    check_step("vr_step", &data, |state, next, row| ind::vr_step_in(&data, &data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("mama_resume_one", &data, |state, next, row| ind::mama_resume_one(&data, 0.5, 0.5, false, row, state, next), &mut faults);
    check_step("sum_step", &data, |state, next, row| ind::sum_step_in(&data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("ultosc_step", &data, |state, next, row| ind::ultosc_step(&data, &data, &data, 3, 3, 3, row, state, next), &mut faults);
    check_step("imi_step", &data, |state, next, row| ind::imi_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("cci_step", &data, |state, next, row| ind::cci_step_in(&data, &data, &data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("cog_step", &data, |state, next, row| ind::cog_step(&data, 3, row, state, next), &mut faults);
    check_step("linreg_step", &data, |state, next, row| ind::linreg_step(&data, 3, ind::LinregLine::Value, row, state, next), &mut faults);
    check_step("var_step", &data, |state, next, row| ind::var_step(&data, 3, Some(1.0), row, state, next), &mut faults);
    check_step("correl_step", &data, |state, next, row| ind::correl_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("beta_step", &data, |state, next, row| ind::beta_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("stoch_step", &data, |state, next, row| ind::stoch_step(&data, &data, &data, 3, &[(3, 0), (3, 1)], row, state, next), &mut faults);
    check_step("stoch_step_complete", &data, |state, next, row| ind::stoch_step_complete(&data, &data, &data, 3, &[(3, 0), (3, 1)], row, state, next), &mut faults);
    check_step("dema_resume_one", &data, |state, next, row| ind::dema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("tema_resume_one", &data, |state, next, row| ind::tema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("t3_resume_one", &data, |state, next, row| ind::t3_resume_one(&data, 3, 0.5, row, state, next), &mut faults);
    check_step("trima_step", &data, |state, next, row| ind::trima_step(&data, 3, row, state, next), &mut faults);
    check_step("kama_resume_one", &data, |state, next, row| ind::kama_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("ema_resume_one", &data, |state, next, row| ind::ema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("ma_step", &data, |state, next, row| ind::ma_step(&data, 3, 0, row, state, next), &mut faults);
    check_step("vwma_step", &data, |state, next, row| ind::vwma_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("hma_step", &data, |state, next, row| ind::hma_step(&data, 3, row, state, next), &mut faults);
    check_step("bbi_step", &data, |state, next, row| ind::bbi_step(&data, 3, 3, 3, 3, row, state, next), &mut faults);

    for (name, kernel, ops) in [
        ("crsi", K::ConnorsRsi { rsi_len: 3, streak_len: 3, rank_len: 3 }, 1usize),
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
    for matype in 0..=8 {
        let stage = ind::MaStage::new(3, matype).unwrap();
        check_step(&format!("MaStage({matype}).step"), &data, |state, next, row| stage.step(row, term, state, next), &mut faults);
        check_step(&format!("MaStage({matype}).step_chained"), &data, |state, next, row| stage.step_chained(row, term(row), state, next), &mut faults);
        check_step(&format!("MaStage({matype}).step_over"), &data, |state, next, _| {
            let own = state.len().checked_sub(stage.carried_inputs())?;
            stage.step_over(&state[..own], &state[own..], &mut next[..own])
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
        let carried = stage.carried_inputs();
        let at = state.len() - carried;
        state[0] = (carried - 2) as f64; // one row short of the seed
        state[at..].fill(f64::NAN);
        let mut next = vec![SENTINEL; state.len()];
        match stage.step(0, |_| 1.0, &state, &mut next) {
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
    let mut state = stage.state(data.len() - 1, 0, |i| data[i]).unwrap();
    let own_len = 1 + ind::MAMA_STATE_LEN;
    state[own_len - 2] = 42.0; // MAMA's scale marker
    let (own, tail) = state.split_at(own_len);
    let mut next = vec![SENTINEL; state.len()];
    let full = stage.step(data.len() - 1, |i| data[i], &state, &mut next);
    let untouched = next.iter().all(|x| x.to_bits() == SENTINEL.to_bits());
    next.fill(SENTINEL);
    let shared = stage.step_over(own, tail, &mut next[..own_len]);
    assert!(full.is_none() && shared.is_none());
    assert!(untouched && next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
}

#[test]
fn bank_resume_at_the_largest_single_period_preserves_an_empty_tail() {
    let stage = ind::MaStage::ema(usize::MAX);
    let words = [42.0, 0.0, 0.0];
    let mut state = words;
    assert!(stage.advance_periods(usize::MAX, &[], Some(0), &mut state).is_some());
    assert_eq!(state, words);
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
            let mut bad_count = ppo.state(&seed, 0).unwrap();
            bad_count[fast_len] = -1.0;
            for input in [12.0, 0.0, f64::NAN] {
                let mut next = vec![SENTINEL; bad_count.len()];
                assert!(ppo.step(input, seed.len(), &bad_count, &mut next).is_none(),
                    "matype {matype} ({fast},{slow}) input {input} bad slow count");
                assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()),
                    "matype {matype} ({fast},{slow}) input {input} partial write on bad slow count");
            }

            // 2. Slow seeding failure (EMA-family and KAMA decline NaN seeds; KAMA/MAMA reject pre-seed or dual scale).
            let mut next = vec![SENTINEL; bad_count.len()];
            if matches!(matype, 1 | 3 | 4 | 6 | 8) {
                let mut bad_seed = ppo.state(&seed, 0).unwrap();
                let slow_carried = slow_stage.carried_inputs();
                let slow_tail_start = fast_len + slow_stage.state_len() - slow_carried;
                bad_seed[fast_len] = (slow_carried - 2) as f64;
                bad_seed[slow_tail_start..fast_len + slow_stage.state_len()].fill(f64::NAN);
                for input in [12.0, 0.0] {
                    next.fill(SENTINEL);
                    assert!(ppo.step(input, seed.len(), &bad_seed, &mut next).is_none(),
                        "matype {matype} ({fast},{slow}) input {input} slow seed failure");
                    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()),
                        "matype {matype} ({fast},{slow}) input {input} partial write on slow seed failure");
                }
                if matype == 6 {
                    let valid = ppo.state(&seed, 0).unwrap();
                    let slow_decay_idx = valid.len() - 2;
                    let mut pre_seed_scaled = valid;
                    pre_seed_scaled[fast_len] = 1.0;
                    pre_seed_scaled[slow_decay_idx] = 512.0;
                    assert!(!ppo.admits(&pre_seed_scaled));
                    for input in [0.0, f64::NAN] {
                        next.fill(SENTINEL);
                        assert!(ppo.step(input, seed.len(), &pre_seed_scaled, &mut next).is_none());
                        assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
                    }
                }
            } else if matype == 7 {
                // Reject invalid scales, scales before seeding, and a second encoded MAMA scale.
                let valid = ppo.state(&seed, 0).unwrap();
                let mama_scale_idx = fast_len + ind::MAMA_STATE_LEN - 1;
                let mut bad_mama_scale = valid.clone();
                bad_mama_scale[mama_scale_idx] = 42.0;
                next.fill(SENTINEL);
                assert!(ppo.step(0.0, seed.len(), &bad_mama_scale, &mut next).is_none());
                assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));

                let mut pre_seed_scaled = valid.clone();
                pre_seed_scaled[fast_len] = 5.0;
                pre_seed_scaled[mama_scale_idx] = 512.0;
                assert!(!ppo.admits(&pre_seed_scaled));
                for input in [0.0, f64::NAN] {
                    next.fill(SENTINEL);
                    assert!(ppo.step(input, seed.len(), &pre_seed_scaled, &mut next).is_none());
                    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
                }

                let mut dual_scale = valid.clone();
                dual_scale[mama_scale_idx..mama_scale_idx + 2].copy_from_slice(&volas_numeric::scale::ScalePower::LOWERED.encode());
                dual_scale.extend_from_slice(&[512.0, 0.0]);
                next.extend_from_slice(&[SENTINEL; 2]);
                assert!(!ppo.admits(&dual_scale));
                for input in [0.0, f64::NAN] {
                    next.fill(SENTINEL);
                    assert!(ppo.step(input, seed.len(), &dual_scale, &mut next).is_none());
                    assert!(next.iter().all(|x| x.to_bits() == SENTINEL.to_bits()));
                }
            }

            check_step(&format!("RecursivePpo({fast},{slow},{matype})"), &seed, |state, next, row| {
                ppo.step(seed.get(row).copied().unwrap_or(f64::NAN), row, state, next)
            }, &mut faults);
        }
    }
    assert!(faults.is_empty(), "RecursivePpo panicked or partially wrote: {faults:?}");
}
