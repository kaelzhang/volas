//! Hostile states against the published raw continuation surface.

use std::panic::{catch_unwind, AssertUnwindSafe};
use volas_compute::raw::indicators as ind;

const SENTINEL: f64 = f64::from_bits(0x7ff8_0000_0000_0042);

#[test]
fn index_resume_rejects_the_largest_row_without_writing_state() {
    let mut next = [42.0; 2];
    assert_eq!(ind::index_resume_one(&[1.0], 1, usize::MAX, 0, true, &[0.0, 1.0], &mut next), None);
    assert_eq!(next, [42.0; 2]);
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

fn check_resume(name: &str, data: &[f64], resume: impl Fn(&[f64], &mut Vec<f64>, usize) -> Option<Vec<f64>>, faults: &mut Vec<String>) {
    for len in 0..=96 {
        for word in std::iter::once(len).chain(0..len.min(24)) {
            let mut state = vec![0.0; len];
            if word < len { state[word] = -1.0; }
            for from in [0, 40, data.len(), data.len() + 1] {
                let mut out = vec![SENTINEL];
                let result = catch_unwind(AssertUnwindSafe(|| resume(&state, &mut out, from)));
                if result.is_err() || (matches!(result, Ok(None)) && out.iter().map(|x| x.to_bits()).ne([SENTINEL.to_bits()])) {
                    faults.push(format!("{name}: len={len}, word={word}, from={from}"));
                    return;
                }
            }
        }
    }
}

#[test]
fn declined_raw_continuations_preserve_outputs() {
    let data = std::array::from_fn::<_, 64, _>(|i| 3.0 + (i % 7) as f64);
    let mut faults = Vec::new();

    check_step("boll_band_step", &data, |state, next, row| ind::boll_band_step(&data, 3, 0.5, ind::BollLine::Upper, row, state, next), &mut faults);
    check_step("hv_step", &data, |state, next, row| ind::hv_step(&data, 3, 0.5, row, state, next), &mut faults);
    check_step("accbands_band_step", &data, |state, next, row| ind::accbands_band_step(&data, &data, 3, false, row, state, next), &mut faults);
    check_resume("adxr_resume", &data, |state, out, from| ind::adxr_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_step("adxr_resume_one", &data, |state, next, row| ind::adxr_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    check_step("crsi_resume_one", &data, |state, next, row| ind::crsi_resume_one(&data, 3, 3, 3, row, state, next), &mut faults);
    check_resume("crsi_resume", &data, |state, out, from| ind::crsi_resume(&data, 3, 3, 3, from, state, out), &mut faults);
    check_resume("efi_resume", &data, |state, out, from| ind::efi_resume(&data, &data, 3, from, state.try_into().ok()?, out), &mut faults);
    check_step("efi_resume_one", &data, |state, next, row| ind::efi_resume_one(&data, &data, 3, row, state, next), &mut faults);
    check_step("emv_step", &data, |state, next, row| ind::emv_step(&data, &data, &data, 3, row, state, next), &mut faults);
    check_resume("mass_index_resume", &data, |state, out, from| ind::mass_index_resume(&data, &data, 3, from, state, out), &mut faults);
    check_step("mass_index_resume_one", &data, |state, next, row| ind::mass_index_resume_one(&data, &data, 3, row, state, next), &mut faults);
    check_resume("tsi_resume", &data, |state, out, from| ind::tsi_resume(&data, 3, 3, from, state.try_into().ok()?, out), &mut faults);
    check_resume("tsi_resume_with", &data, |state, out, from| ind::tsi_resume_with(&data, 3, 3, from, state.try_into().ok()?, false, out), &mut faults);
    check_step("tsi_resume_one", &data, |state, next, row| ind::tsi_resume_one(&data, 3, 3, row, state, next), &mut faults);
    check_resume("pvt_resume", &data, |state, out, from| ind::pvt_resume(&data, &data, from, state.try_into().ok()?, out), &mut faults);
    check_resume("nvi_resume", &data, |state, out, from| ind::nvi_resume(&data, &data, from, state.try_into().ok()?, out), &mut faults);
    check_resume("pvi_resume", &data, |state, out, from| ind::pvi_resume(&data, &data, from, state.try_into().ok()?, out), &mut faults);
    check_step("pvt_resume_one", &data, |state, next, row| ind::pvt_resume_one(&data, &data, row, state, next), &mut faults);
    check_step("nvi_resume_one", &data, |state, next, row| ind::nvi_resume_one(&data, &data, row, state, next), &mut faults);
    check_step("pvi_resume_one", &data, |state, next, row| ind::pvi_resume_one(&data, &data, row, state, next), &mut faults);
    check_step("cmf_step", &data, |state, next, row| ind::cmf_step_in(&data, &data, &data, &data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("dpo_step", &data, |state, next, row| ind::dpo_step(&data, 3, row, state, next), &mut faults);
    check_step("kst_step", &data, |state, next, row| ind::kst_step(&data, row, state, next), &mut faults);
    check_step("coppock_step", &data, |state, next, row| ind::coppock_step_in(&data, 3, 3, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("relative_vigor_step", &data, |state, next, row| ind::relative_vigor_step(&data, &data, &data, &data, 3, false, row, state, next), &mut faults);
    check_step("dkx_step", &data, |state, next, row| ind::dkx_step(&data, &data, &data, &data, Some(3), row, state, next), &mut faults);
    check_step("wvad_step", &data, |state, next, row| ind::wvad_step(&data, &data, &data, &data, &data, 3, row, state, next), &mut faults);
    check_step("vr_step", &data, |state, next, row| ind::vr_step_in(&data, &data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_resume("stoch_momentum_resume", &data, |state, out, from| ind::stoch_momentum_resume(&data, &data, &data, 3, 3, Some(3), from, state, out), &mut faults);
    check_resume("asi_resume", &data, |state, out, from| ind::asi_resume(&data, &data, &data, &data, 0.5, from, state.try_into().ok()?, out), &mut faults);
    check_step("asi_resume_one", &data, |state, next, row| ind::asi_resume_one(&data, &data, &data, &data, 0.5, row, state, next), &mut faults);
    check_resume("wad_resume", &data, |state, out, from| ind::wad_resume(&data, &data, &data, from, state.try_into().ok()?, out), &mut faults);
    check_resume("supertrend_resume", &data, |state, out, from| ind::supertrend_resume(&data, &data, &data, 3, 0.5, false, from, state, out), &mut faults);
    check_step("wad_resume_one", &data, |state, next, row| ind::wad_resume_one(&data, &data, &data, row, state, next), &mut faults);
    check_step("supertrend_resume_one", &data, |state, next, row| ind::supertrend_resume_one(&data, &data, &data, 3, 0.5, false, row, state, next), &mut faults);
    check_resume("ht_dcperiod_resume", &data, |state, out, from| ind::ht_dcperiod_resume(&data, from, state, out), &mut faults);
    check_step("ht_dcperiod_resume_one", &data, |state, next, row| ind::ht_dcperiod_resume_one(&data, row, state, next), &mut faults);
    check_resume("ht_phasor_resume", &data, |state, out, from| ind::ht_phasor_resume(&data, false, from, state, out), &mut faults);
    check_resume("ht_dcphase_resume", &data, |state, out, from| ind::ht_dcphase_resume(&data, from, state, out), &mut faults);
    check_resume("ht_sine_resume", &data, |state, out, from| ind::ht_sine_resume(&data, false, from, state, out), &mut faults);
    check_resume("ht_trendline_resume", &data, |state, out, from| ind::ht_trendline_resume(&data, from, state, out), &mut faults);
    check_resume("ht_trendmode_resume", &data, |state, out, from| ind::ht_trendmode_resume(&data, from, state, out), &mut faults);
    check_resume("mama_resume", &data, |state, out, from| ind::mama_resume(&data, 0.5, 0.5, false, from, state, out), &mut faults);
    check_step("mama_resume_one", &data, |state, next, row| ind::mama_resume_one(&data, 0.5, 0.5, false, row, state, next), &mut faults);
    check_resume("kdj_resume", &data, |state, out, from| ind::kdj_resume(&data, &data, &data, 3, 3, 3, ind::KdjLine::J, from, state, out), &mut faults);
    check_resume("maxindex_resume", &data, |state, out, from| ind::maxindex_resume(&data, 3, from, 0, state, out), &mut faults);
    check_resume("minindex_resume", &data, |state, out, from| ind::minindex_resume(&data, 3, from, 0, state, out), &mut faults);
    check_step("sum_step", &data, |state, next, row| ind::sum_step_in(&data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_step("index_resume_one", &data, |state, next, row| ind::index_resume_one(&data, 3, row, 0, false, state, next), &mut faults);
    check_step("mfi_step", &data, |state, next, row| ind::mfi_step(&data, &data, &data, &data, 3, row, state, next), &mut faults);
    check_resume("trix_resume", &data, |state, out, from| ind::trix_resume(&data, 3, from, state.try_into().ok()?, out), &mut faults);
    check_step("ultosc_step", &data, |state, next, row| ind::ultosc_step(&data, &data, &data, 3, 3, 3, row, state, next), &mut faults);
    check_step("imi_step", &data, |state, next, row| ind::imi_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("trix_resume_one", &data, |state, next, row| ind::trix_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("cci_step", &data, |state, next, row| ind::cci_step_in(&data, &data, &data, 3, row, state, next, None, 0).unwrap(), &mut faults);
    check_resume("stochrsi_resume", &data, |state, out, from| ind::stochrsi_resume(&data, 3, 3, false, 3, 0, from, state, out), &mut faults);
    check_resume("rsi_resume", &data, |state, out, from| ind::rsi_resume(&data, 3, from, state, out), &mut faults);
    check_resume("cmo_resume", &data, |state, out, from| ind::cmo_resume(&data, 3, from, state, out), &mut faults);
    check_step("rsi_resume_one", &data, |state, next, row| ind::rsi_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("cmo_resume_one", &data, |state, next, row| ind::cmo_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("cog_step", &data, |state, next, row| ind::cog_step(&data, 3, row, state, next), &mut faults);
    check_step("linreg_step", &data, |state, next, row| ind::linreg_step(&data, 3, ind::LinregLine::Value, row, state, next), &mut faults);
    check_step("var_step", &data, |state, next, row| ind::var_step(&data, 3, Some(1.0), row, state, next), &mut faults);
    check_step("correl_step", &data, |state, next, row| ind::correl_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("beta_step", &data, |state, next, row| ind::beta_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("stoch_step", &data, |state, next, row| ind::stoch_step(&data, &data, &data, 3, &[(3, 0), (3, 1)], row, state, next), &mut faults);
    check_step("stoch_step_complete", &data, |state, next, row| ind::stoch_step_complete(&data, &data, &data, 3, &[(3, 0), (3, 1)], row, state, next), &mut faults);
    check_resume("dema_resume", &data, |state, out, from| ind::dema_resume(&data, 3, from, state.try_into().ok()?, out), &mut faults);
    check_resume("tema_resume", &data, |state, out, from| ind::tema_resume(&data, 3, from, state.try_into().ok()?, out), &mut faults);
    check_resume("t3_resume", &data, |state, out, from| ind::t3_resume(&data, 3, 0.5, from, state.try_into().ok()?, out), &mut faults);
    check_step("dema_resume_one", &data, |state, next, row| ind::dema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("tema_resume_one", &data, |state, next, row| ind::tema_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("t3_resume_one", &data, |state, next, row| ind::t3_resume_one(&data, 3, 0.5, row, state, next), &mut faults);
    check_step("trima_step", &data, |state, next, row| ind::trima_step(&data, 3, row, state, next), &mut faults);
    check_resume("kama_resume", &data, |state, out, from| ind::kama_resume(&data, 3, from, state, out), &mut faults);
    check_step("kama_resume_one", &data, |state, next, row| ind::kama_resume_one(&data, 3, row, state, next), &mut faults);
    check_resume("ema_resume", &data, |state, out, from| ind::ema_resume(&data, 3, from, state, out), &mut faults);
    check_step("ema_resume_one", &data, |state, next, row| ind::ema_resume_one(&data, 3, row, state, next), &mut faults);
    check_resume("smma_resume", &data, |state, out, from| ind::smma_resume(&data, 3, from, state, out), &mut faults);
    check_step("smma_resume_one", &data, |state, next, row| ind::smma_resume_one(&data, 3, row, state, next), &mut faults);
    check_step("ma_step", &data, |state, next, row| ind::ma_step(&data, 3, 0, row, state, next), &mut faults);
    check_step("vwma_step", &data, |state, next, row| ind::vwma_step(&data, &data, 3, row, state, next), &mut faults);
    check_step("hma_step", &data, |state, next, row| ind::hma_step(&data, 3, row, state, next), &mut faults);
    check_step("bbi_step", &data, |state, next, row| ind::bbi_step(&data, 3, 3, 3, 3, row, state, next), &mut faults);
    check_resume("macd_resume", &data, |state, out, from| ind::macd_resume(&data, 3, 3, from, state.try_into().ok()?, out), &mut faults);
    check_resume("macd_signal_resume", &data, |state, out, from| ind::macd_signal_resume(&data, 3, 3, 3, false, from, state.try_into().ok()?, out), &mut faults);
    check_step("macd_resume_one", &data, |state, next, row| ind::macd_resume_one(&data, 3, 3, row, state, next), &mut faults);
    check_step("macd_signal_resume_one", &data, |state, next, row| ind::macd_signal_resume_one(&data, 3, 3, 3, false, row, state, next), &mut faults);
    check_resume("sar_resume", &data, |state, out, from| ind::sar_resume(&data, &data, 0.5, 0.5, from, state, out), &mut faults);
    check_resume("sar_resume_with", &data, |state, out, from| ind::sar_resume_with(&data, &data, 0.5, 0.5, from, state, out, false), &mut faults);
    check_resume("sarext_resume", &data, |state, out, from| ind::sarext_resume(&data, &data, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, from, state, out), &mut faults);
    check_resume("sarext_resume_with", &data, |state, out, from| ind::sarext_resume_with(&data, &data, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, from, state, out, false), &mut faults);
    check_step("sar_resume_one", &data, |state, next, row| ind::sar_resume_one(&data, &data, 0.5, 0.5, row, state, next), &mut faults);
    check_step("sarext_resume_one", &data, |state, next, row| ind::sarext_resume_one(&data, &data, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, row, state, next), &mut faults);
    check_resume("atr_resume", &data, |state, out, from| ind::atr_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_step("atr_resume_one", &data, |state, next, row| ind::atr_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    check_step("natr_resume_one", &data, |state, next, row| ind::natr_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    check_resume("natr_resume", &data, |state, out, from| ind::natr_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_resume("keltner_band_resume", &data, |state, out, from| ind::keltner_band_resume(&data, &data, &data, 3, 3, 0.5, false, from, state, out), &mut faults);
    check_resume("kcw_resume", &data, |state, out, from| ind::kcw_resume(&data, &data, &data, 3, 3, 0.5, from, state, out), &mut faults);
    check_step("keltner_band_resume_one", &data, |state, next, row| ind::keltner_band_resume_one(&data, &data, &data, 3, 3, 0.5, false, row, state, next), &mut faults);
    check_step("kcw_resume_one", &data, |state, next, row| ind::kcw_resume_one(&data, &data, &data, 3, 3, 0.5, row, state, next), &mut faults);
    check_resume("obv_resume", &data, |state, out, from| ind::obv_resume(&data, &data, from, state.try_into().ok()?, out), &mut faults);
    check_resume("ad_resume", &data, |state, out, from| ind::ad_resume(&data, &data, &data, &data, from, state.try_into().ok()?, out), &mut faults);
    check_resume("adosc_resume", &data, |state, out, from| ind::adosc_resume(&data, &data, &data, &data, 3, 3, from, state, out), &mut faults);
    check_step("obv_resume_one", &data, |state, next, row| ind::obv_resume_one(&data, &data, row, state, next), &mut faults);
    check_step("ad_resume_one", &data, |state, next, row| ind::ad_resume_one(&data, &data, &data, &data, row, state, next), &mut faults);
    check_resume("plus_dm_resume", &data, |state, out, from| ind::plus_dm_resume(&data, &data, 3, from, state, out), &mut faults);
    check_step("plus_dm_resume_one", &data, |state, next, row| ind::plus_dm_resume_one(&data, &data, 3, row, state, next), &mut faults);
    check_resume("minus_dm_resume", &data, |state, out, from| ind::minus_dm_resume(&data, &data, 3, from, state, out), &mut faults);
    check_step("minus_dm_resume_one", &data, |state, next, row| ind::minus_dm_resume_one(&data, &data, 3, row, state, next), &mut faults);
    check_resume("plus_di_resume", &data, |state, out, from| ind::plus_di_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_step("plus_di_resume_one", &data, |state, next, row| ind::plus_di_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    check_resume("minus_di_resume", &data, |state, out, from| ind::minus_di_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_step("minus_di_resume_one", &data, |state, next, row| ind::minus_di_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    check_resume("dx_resume", &data, |state, out, from| ind::dx_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_step("dx_resume_one", &data, |state, next, row| ind::dx_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    check_resume("adx_resume", &data, |state, out, from| ind::adx_resume(&data, &data, &data, 3, from, state, out), &mut faults);
    check_step("adx_resume_one", &data, |state, next, row| ind::adx_resume_one(&data, &data, &data, 3, row, state, next), &mut faults);
    assert!(faults.is_empty(), "raw continuation panicked or partially wrote: {faults:?}");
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
