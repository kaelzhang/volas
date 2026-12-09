//! Every published resume entry of [`volas_compute::indicators`] — a resume over new rows
//! (`*_resume`) and a single-row resume (`*_resume_one`) — takes its state as words a
//! caller hands back. Words of any length and any value are declined (`None`) or resumed:
//! never a panic. A state slice shorter than the kernel reads is the case this guards
//! first; each word set to a value outside a state's domain is the second.

use std::panic::{catch_unwind, AssertUnwindSafe};
use volas_compute::raw::indicators as ind;

fn bars(n: usize) -> [Vec<f64>; 4] {
    let wave = |i: usize, k: usize| 100.0 + 9.0 * ((i * (k + 3)) as f64 * 0.37).sin() + (i % 7) as f64;
    let close: Vec<f64> = (0..n).map(|i| wave(i, 0)).collect();
    let high = close.iter().map(|c| c + 2.0).collect();
    let low = close.iter().map(|c| c - 2.0).collect();
    let volume = (0..n).map(|i| 500.0 + wave(i, 1)).collect();
    [high, low, close, volume]
}

type Resume<'a> = Box<dyn Fn(&[f64], &mut Vec<f64>) + 'a>;
type Step<'a> = Box<dyn Fn(&[f64], &mut [f64]) + 'a>;
type CheckedStep<'a> = Box<dyn Fn(&[f64], &mut [f64]) -> Option<f64> + 'a>;

/// The words handed in: every length up to past the widest state, each filled with one
/// value from inside and outside every state's domain.
fn hostile_states() -> impl Iterator<Item = Vec<f64>> {
    let values = [1.0, 0.0, -1.0, 0.5, 1e300, -1e300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 9007199254740994.0];
    (0..=96).flat_map(move |len| values.map(|v| vec![v; len]))
}

#[test]
fn no_resume_entry_panics_on_a_state_of_any_shape_or_value() {
    let [h, l, c, v] = bars(60);
    let (h, l, c, v) = (&h[..], &l[..], &c[..], &v[..]);
    let (from, row) = (40, 40);
    let resumes: Vec<(&str, Resume)> = vec![
        ("ad", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::ad_resume(h, l, c, v, from, state, o); } })),
        ("adosc", Box::new(|s, o| { ind::adosc_resume(h, l, c, v, 3, 10, from, s, o); })),
        ("adx", Box::new(|s, o| { ind::adx_resume(h, l, c, 5, from, s, o); })),
        ("adxr", Box::new(|s, o| { ind::adxr_resume(h, l, c, 5, from, s, o); })),
        ("asi", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::asi_resume(c, h, l, c, 3.0, from, state, o); } })),
        ("atr", Box::new(|s, o| { ind::atr_resume(h, l, c, 5, from, s, o); })),
        ("cmo", Box::new(|s, o| { ind::cmo_resume(c, 5, from, s, o); })),
        ("crsi", Box::new(|s, o| { ind::crsi_resume(c, 3, 2, 10, from, s, o); })),
        ("dema", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::dema_resume(c, 5, from, state, o); } })),
        ("dx", Box::new(|s, o| { ind::dx_resume(h, l, c, 5, from, s, o); })),
        ("efi", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::efi_resume(c, v, 5, from, state, o); } })),
        ("ema", Box::new(|s, o| { ind::ema_resume(c, 5, from, s, o); })),
        ("ht_dcperiod", Box::new(|s, o| { ind::ht_dcperiod_resume(c, from, s, o); })),
        ("ht_dcphase", Box::new(|s, o| { ind::ht_dcphase_resume(c, from, s, o); })),
        ("ht_phasor", Box::new(|s, o| { ind::ht_phasor_resume(c, true, from, s, o); })),
        ("ht_sine", Box::new(|s, o| { ind::ht_sine_resume(c, false, from, s, o); })),
        ("ht_trendline", Box::new(|s, o| { ind::ht_trendline_resume(c, from, s, o); })),
        ("ht_trendmode", Box::new(|s, o| { ind::ht_trendmode_resume(c, from, s, o); })),
        ("kama", Box::new(|s, o| { ind::kama_resume(c, 5, from, s, o); })),
        ("kcw", Box::new(|s, o| { ind::kcw_resume(c, h, l, 5, 5, 2.0, from, s, o); })),
        ("kdj", Box::new(|s, o| { ind::kdj_resume(h, l, c, 9, 3, 3, ind::KdjLine::J, from, s, o); })),
        ("kdj:0", Box::new(|s, o| { ind::kdj_resume(h, l, c, 9, 0, 0, ind::KdjLine::J, from, s, o); })),
        ("keltner_band", Box::new(|s, o| { ind::keltner_band_resume(c, h, l, 5, 5, 2.0, true, from, s, o); })),
        ("macd", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::macd_resume(c, 3, 6, from, state, o); } })),
        ("macd_signal", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::macd_signal_resume(c, 3, 6, 4, true, from, state, o); } })),
        ("mama", Box::new(|s, o| { ind::mama_resume(c, 0.5, 0.05, true, from, s, o); })),
        ("mass_index", Box::new(|s, o| { ind::mass_index_resume(h, l, 9, from, s, o); })),
        ("maxindex", Box::new(|s, o| { ind::maxindex_resume(c, 5, from, 0, s, o); })),
        ("minindex", Box::new(|s, o| { ind::minindex_resume(c, 5, from, 0, s, o); })),
        ("minus_di", Box::new(|s, o| { ind::minus_di_resume(h, l, c, 5, from, s, o); })),
        ("minus_dm", Box::new(|s, o| { ind::minus_dm_resume(h, l, 5, from, s, o); })),
        ("natr", Box::new(|s, o| { ind::natr_resume(h, l, c, 5, from, s, o); })),
        ("nvi", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::nvi_resume(c, v, from, state, o); } })),
        ("obv", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::obv_resume(c, v, from, state, o); } })),
        ("plus_di", Box::new(|s, o| { ind::plus_di_resume(h, l, c, 5, from, s, o); })),
        ("plus_dm", Box::new(|s, o| { ind::plus_dm_resume(h, l, 5, from, s, o); })),
        ("pvi", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::pvi_resume(c, v, from, state, o); } })),
        ("pvt", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::pvt_resume(c, v, from, state, o); } })),
        ("rsi", Box::new(|s, o| { ind::rsi_resume(c, 5, from, s, o); })),
        ("sar", Box::new(|s, o| { ind::sar_resume(h, l, 0.02, 0.2, from, s, o); })),
        ("sarext", Box::new(|s, o| { ind::sarext_resume(h, l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, s, o); })),
        ("smma", Box::new(|s, o| { ind::smma_resume(c, 5, from, s, o); })),
        ("stoch_momentum", Box::new(|s, o| { ind::stoch_momentum_resume(h, l, c, 5, 3, Some(3), from, s, o); })),
        ("stochrsi", Box::new(|s, o| { ind::stochrsi_resume(c, 5, 5, true, 3, 0, from, s, o); })),
        ("supertrend", Box::new(|s, o| { ind::supertrend_resume(h, l, c, 5, 3.0, true, from, s, o); })),
        ("t3", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::t3_resume(c, 5, 0.7, from, state, o); } })),
        ("tema", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::tema_resume(c, 5, from, state, o); } })),
        ("trix", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::trix_resume(c, 5, from, state, o); } })),
        ("tsi", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::tsi_resume(c, 6, 3, from, state, o); } })),
        ("wad", Box::new(|s, o| { if let Ok(state) = s.try_into() { ind::wad_resume(h, l, c, from, state, o); } })),
    ];
    let steps: Vec<(&str, Step)> = vec![
        ("ad", Box::new(|s, n| { ind::ad_resume_one(h, l, c, v, row, s, n); })),
        ("adx", Box::new(|s, n| { ind::adx_resume_one(h, l, c, 5, row, s, n); })),
        ("adxr", Box::new(|s, n| { ind::adxr_resume_one(h, l, c, 5, row, s, n); })),
        ("asi", Box::new(|s, n| { ind::asi_resume_one(c, h, l, c, 3.0, row, s, n); })),
        ("atr", Box::new(|s, n| { ind::atr_resume_one(h, l, c, 5, row, s, n); })),
        ("cmo", Box::new(|s, n| { ind::cmo_resume_one(c, 5, row, s, n); })),
        ("crsi", Box::new(|s, n| { ind::crsi_resume_one(c, 3, 2, 10, row, s, n); })),
        ("dema", Box::new(|s, n| { ind::dema_resume_one(c, 5, row, s, n); })),
        ("dx", Box::new(|s, n| { ind::dx_resume_one(h, l, c, 5, row, s, n); })),
        ("efi", Box::new(|s, n| { ind::efi_resume_one(c, v, 5, row, s, n); })),
        ("ema", Box::new(|s, n| { ind::ema_resume_one(c, 5, row, s, n); })),
        ("ht_dcperiod", Box::new(|s, n| { ind::ht_dcperiod_resume_one(c, row, s, n); })),
        ("index:max", Box::new(|s, n| { ind::index_resume_one(c, 5, row, 0, true, s, n); })),
        ("index:min", Box::new(|s, n| { ind::index_resume_one(c, 5, row, 0, false, s, n); })),
        ("kama", Box::new(|s, n| { ind::kama_resume_one(c, 5, row, s, n); })),
        ("kcw", Box::new(|s, n| { ind::kcw_resume_one(c, h, l, 5, 5, 2.0, row, s, n); })),
        ("keltner_band", Box::new(|s, n| { ind::keltner_band_resume_one(c, h, l, 5, 5, 2.0, false, row, s, n); })),
        ("macd", Box::new(|s, n| { ind::macd_resume_one(c, 3, 6, row, s, n); })),
        ("macd_signal", Box::new(|s, n| { ind::macd_signal_resume_one(c, 3, 6, 4, false, row, s, n); })),
        ("mama", Box::new(|s, n| { ind::mama_resume_one(c, 0.5, 0.05, true, row, s, n); })),
        ("mass_index", Box::new(|s, n| { ind::mass_index_resume_one(h, l, 9, row, s, n); })),
        ("minus_di", Box::new(|s, n| { ind::minus_di_resume_one(h, l, c, 5, row, s, n); })),
        ("minus_dm", Box::new(|s, n| { ind::minus_dm_resume_one(h, l, 5, row, s, n); })),
        ("natr", Box::new(|s, n| { ind::natr_resume_one(h, l, c, 5, row, s, n); })),
        ("nvi", Box::new(|s, n| { ind::nvi_resume_one(c, v, row, s, n); })),
        ("obv", Box::new(|s, n| { ind::obv_resume_one(c, v, row, s, n); })),
        ("plus_di", Box::new(|s, n| { ind::plus_di_resume_one(h, l, c, 5, row, s, n); })),
        ("plus_dm", Box::new(|s, n| { ind::plus_dm_resume_one(h, l, 5, row, s, n); })),
        ("pvi", Box::new(|s, n| { ind::pvi_resume_one(c, v, row, s, n); })),
        ("pvt", Box::new(|s, n| { ind::pvt_resume_one(c, v, row, s, n); })),
        ("rsi", Box::new(|s, n| { ind::rsi_resume_one(c, 5, row, s, n); })),
        ("sar", Box::new(|s, n| { ind::sar_resume_one(h, l, 0.02, 0.2, row, s, n); })),
        ("sarext", Box::new(|s, n| { ind::sarext_resume_one(h, l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, row, s, n); })),
        ("smma", Box::new(|s, n| { ind::smma_resume_one(c, 5, row, s, n); })),
        ("supertrend", Box::new(|s, n| { ind::supertrend_resume_one(h, l, c, 5, 3.0, true, row, s, n); })),
        ("t3", Box::new(|s, n| { ind::t3_resume_one(c, 5, 0.7, row, s, n); })),
        ("tema", Box::new(|s, n| { ind::tema_resume_one(c, 5, row, s, n); })),
        ("trix", Box::new(|s, n| { ind::trix_resume_one(c, 5, row, s, n); })),
        ("tsi", Box::new(|s, n| { ind::tsi_resume_one(c, 6, 3, row, s, n); })),
        ("wad", Box::new(|s, n| { ind::wad_resume_one(h, l, c, row, s, n); })),
    ];
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut panicked = std::collections::BTreeSet::new();
    for state in hostile_states() {
        for (name, resume) in &resumes {
            if catch_unwind(AssertUnwindSafe(|| resume(&state, &mut Vec::new()))).is_err() {
                panicked.insert(format!("{name}_resume({} x {})", state.len(), state.first().copied().unwrap_or(0.0)));
            }
        }
        for (name, step) in &steps {
            let mut next = state.clone();
            if catch_unwind(AssertUnwindSafe(|| step(&state, &mut next))).is_err() {
                panicked.insert(format!("{name}_resume_one({} x {})", state.len(), state.first().copied().unwrap_or(0.0)));
            }
        }
    }
    std::panic::set_hook(hook);
    assert!(panicked.is_empty(), "{} panics: {:?}", panicked.len(), panicked);
}

/// A bank of recursive averages seeds from complete input: a missing value in the rows
/// it seeds from is input outside its domain, declined (`None`) — never a panic over a
/// seed that cannot complete.
#[test]
fn a_seed_bank_over_a_missing_input_declines() {
    use volas_compute::raw::indicators::MaStage;
    // past the widest warm-up (T3 10's: 54 rows)
    let data: Vec<f64> = (0..80).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect();
    for matype in [1, 3, 4, 8] {
        let stage = MaStage::new(10, matype).unwrap();
        // a period's words in the bank: its state without the count and the inputs it carries
        let width = stage.state_len() - stage.carried_inputs() - 1;
        let lookback = stage.lookback();
        let mut states = vec![0.0; 9 * width];
        assert!(stage.advance_periods(2, &data, None, &mut states).is_some(), "MA type {matype}");
        for bad in [f64::NAN, f64::INFINITY] {
            let mut holed = data.clone();
            holed[lookback - 1] = bad;
            let mut states = vec![0.0; 9 * width];
            let run = catch_unwind(AssertUnwindSafe(|| stage.advance_periods(2, &holed, None, &mut states)));
            if bad.is_nan() {
                assert!(matches!(run, Ok(None)), "MA type {matype}, NaN in the seed rows: {run:?}");
            } else {
                assert!(matches!(run, Ok(Some(()))), "MA type {matype}, infinity in the seed rows: {run:?}");
                for (i, got) in states.chunks_exact(width).enumerate() {
                    let period = i + 2;
                    let start = lookback - MaStage::new(period, matype).unwrap().lookback();
                    let prices = &holed[start..];
                    let expected = match matype {
                        1 => ind::ema_final_state(prices, period),
                        3 => ind::dema_final_state(prices, period),
                        4 => ind::tema_final_state(prices, period),
                        8 => ind::t3_final_state(prices, period),
                        _ => unreachable!(),
                    }.unwrap();
                    for (&actual, expected) in got.iter().zip(expected) {
                        assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan(),
                            "MA type {matype}, period {period}: {actual} vs {expected}");
                    }
                }
            }
        }
    }
}

/// `HT_TRENDMODE` carries the days since its last SineWave crossing: a count. A state
/// naming any other (negative, fractional, past what the counter holds) is declined;
/// the largest count it holds stays the largest, never wrapped.
#[test]
fn a_trend_mode_state_declines_a_day_count_that_is_not_one() {
    let price: Vec<f64> = (0..240).map(|i| 100.0 + 9.0 * (i as f64 * 0.3).sin() + (i % 5) as f64).collect();
    let from = 200;
    let state = ind::ht_trendmode_state(&price[..from]).unwrap();
    let days = state.len() - 4;
    let mut out = Vec::new();
    assert!(ind::ht_trendmode_resume(&price, from, &state, &mut out).is_some());
    assert!(state[days] >= 0.0 && state[days].fract() == 0.0, "{}", state[days]);
    for bad in [-1.0, 0.5, f64::NAN, f64::INFINITY, 2_147_483_648.0, 1e300] {
        let mut broken = state.clone();
        broken[days] = bad;
        let run = catch_unwind(AssertUnwindSafe(|| ind::ht_trendmode_resume(&price, from, &broken, &mut Vec::new())));
        assert!(matches!(run, Ok(None)), "days = {bad}: {run:?}");
    }
    let mut longest = state.clone();
    longest[days] = i32::MAX as f64;
    let run = catch_unwind(AssertUnwindSafe(|| ind::ht_trendmode_resume(&price, from, &longest, &mut Vec::new())));
    assert!(matches!(run, Ok(Some(_))), "days = i32::MAX: {run:?}");
}

#[test]
fn cog_declines_impossible_window_state() {
    let mut next = [42.0; 7];
    assert_eq!(ind::cog_step(&[10.0, 20.0, 30.0], 3, 2,
        &[0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0], &mut next), None);
    assert_eq!(next, [42.0; 7]);
}

#[test]
fn recursive_stage_ignores_marks_outside_the_pass() {
    use volas_compute::{pass::States, raw::indicators::MaStage};
    let mut sink = States::with_marks(vec![0, 2, usize::MAX]);
    let stage = MaStage::new(3, 1).unwrap();
    assert_eq!(stage.pass(&[1., 2., 3., 4.], 0, &mut sink).unwrap()[2..], [2., 3.]);
    assert_eq!(sink.points.iter().map(|(end, _)| end).collect::<Vec<_>>(), [2]);
}

#[test]
fn early_marks_carry_complete_rings() {
    use volas_compute::{pass::KernelPass, raw::indicators as raw};
    let [h, l, c, o] = bars(60);
    let mark = 2;
    let hma = KernelPass::run_marked(&[mark], |s| volas_core::Column::f64(raw::hma_pass(&c, 9, 0, s))).unwrap();
    let dkx = KernelPass::run_marked(&[mark], |s| volas_core::Column::f64(raw::dkx_ma_pass(&o, &h, &l, &c, 5, 0, s))).unwrap();
    let rvi = KernelPass::run_marked(&[mark], |s| volas_core::Column::f64(raw::relative_vigor_signal_pass(&o, &h, &l, &c, 5, 0, s))).unwrap();
    let mut rejected = Vec::new();
    for (name, pass, step) in [
        ("hma", hma, Box::new(|s: &[f64], n: &mut [f64]| raw::hma_step(&c, 9, mark, s, n)) as CheckedStep<'_>),
        ("dkx", dkx, Box::new(|s, n| raw::dkx_step(&o, &h, &l, &c, Some(5), mark, s, n))),
        ("rvi", rvi, Box::new(|s, n| raw::relative_vigor_step(&o, &h, &l, &c, 5, true, mark, s, n))),
    ] {
        let Some(state) = pass.points.at(mark) else {
            rejected.push(name);
            continue;
        };
        let mut next = state.to_vec();
        if !step(state, &mut next).is_some_and(f64::is_nan) {
            rejected.push(name);
        }
    }
    assert!(rejected.is_empty(), "early checkpoints rejected: {rejected:?}");
}

#[test]
fn malformed_state_is_declined_before_a_missing_or_initial_row() {
    use volas_compute::raw::indicators as raw;
    let [h, l, c, v] = bars(40);
    let mfi = raw::mfi_state(&h[..1], &l[..1], &c[..1], &v[..1], 5, 0).unwrap();
    let beta = raw::beta_state(&c[..1], &h[..1], 5, 0).unwrap();
    let stage = raw::MaStage::ema(3);
    let mut rejected = Vec::new();
    for (name, mut state, step) in [
        ("mfi", mfi, Box::new(|s: &[f64], n: &mut [f64]| raw::mfi_step(&h, &l, &c, &v, 5, 0, s, n)) as CheckedStep<'_>),
        ("beta", beta, Box::new(|s, n| raw::beta_step(&c, &h, 5, 0, s, n))),
        ("ema stage", stage.initial(c.len(), 0).unwrap(), Box::new(|s, n| stage.step(0, |_| f64::NAN, s, n))),
    ] {
        let word = if name == "ema stage" { 0 } else { state.len() - 1 };
        state[word] = -1.0;
        let mut next = vec![42.0; state.len()];
        if step(&state, &mut next).is_some() || next.iter().any(|&x| x != 42.0) {
            rejected.push(name);
        }
    }
    assert!(rejected.is_empty(), "invalid initial/missing-row state accepted: {rejected:?}");
}

#[test]
fn empty_tails_admit_state_and_missing_rows_preserve_minimum_history() {
    use volas_compute::raw::indicators as raw;
    let [h, l, c, v] = bars(60);
    let mut out = vec![42.0];
    let mut rejected = Vec::new();
    let mut mass = raw::mass_index_final_state(&h, &l, 5, 0).unwrap();
    let mut crsi = raw::crsi_final_state(&c, 3, 2, 5).unwrap();
    let mut smi = raw::stoch_momentum_final_state(&h, &l, &c, 5, 3, Some(3)).unwrap();
    mass[2] = f64::NAN;
    crsi[2] = 42.0;
    *smi.last_mut().unwrap() = f64::NAN;
    for (name, result) in [
        ("mass", raw::mass_index_resume(&h, &l, 5, 60, &mass, &mut out)),
        ("crsi", raw::crsi_resume(&c, 3, 2, 5, 60, &crsi, &mut out)),
        ("smi", raw::stoch_momentum_resume(&h, &l, &c, 5, 3, Some(3), 60, &smi, &mut out)),
    ] {
        if result.is_some() { rejected.push(name); }
    }
    assert_eq!(out, [42.0]);
    let missing = [f64::NAN];
    let mut next = [42.0; 3];
    let mut index_next = [42.0; 5];
    let index_state = [1.0, 0.0, 0.0, 3.0, 3.0];
    for (name, result) in [
        ("obv", ind::obv_resume_one(&missing, &v[..1], 0, &[1.; 3], &mut next)),
        ("pvt", ind::pvt_resume_one(&missing, &v[..1], 0, &[1.; 3], &mut next)),
        ("nvi", ind::nvi_resume_one(&missing, &v[..1], 0, &index_state, &mut index_next)),
        ("pvi", ind::pvi_resume_one(&missing, &v[..1], 0, &index_state, &mut index_next)),
        ("efi", ind::efi_resume_one(&missing, &v[..1], 5, 0, &[1., 0., 0., 1.], &mut next)),
        ("wad", ind::wad_resume_one(&h[..1], &l[..1], &missing, 0, &[1.; 3], &mut next)),
    ] {
        if result.is_some() { rejected.push(name); }
    }
    if ind::tsi_resume_one(&missing, 6, 3, 0, &[1.; 6], &mut [42.; 6]).is_some() {
        rejected.push("tsi");
    }
    assert!(rejected.is_empty(), "invalid empty-tail or missing-row inputs accepted: {rejected:?}");
    assert_eq!(index_next, [42.0; 5]);
    assert_eq!(next, [42.0; 3]);
}

#[test]
fn smi_failure_preserves_an_existing_output_prefix() {
    use volas_compute::raw::indicators as raw;
    let [h, l, mut c, _] = bars(60);
    let stage_len = raw::MaStage::ema(3).state_len();
    let mut state = raw::stoch_momentum_final_state(&h[..40], &l[..40], &c[..40], 5, 3, Some(3)).unwrap();
    // The price smoothers are warming up and the signal count is malformed.
    state[..4 * stage_len].fill(0.0);
    state[4 * stage_len] = -1.0;
    c[40] = f64::NAN;
    let mut out = vec![42.0];
    assert!(raw::stoch_momentum_resume(&h, &l, &c, 5, 3, Some(3), 40, &state, &mut out).is_none());
    assert_eq!(out, [42.0]);
}

#[test]
fn resume_scale_markers_are_validated_before_reading() {
    use volas_compute::raw::indicators as raw;
    use volas_numeric::scale::ScalePower;
    let [h, l, c, v] = bars(60);
    let mut out = vec![42.0];
    let mut accepted = Vec::new();
    for [lo, hi] in [
        ScalePower::from_exponent(-1).encode(),
        [-1.0, 0.0],
        [42.0, 0.0],
        [f64::NAN, 0.0],
        [f64::INFINITY, 0.0],
        [f64::NEG_INFINITY, 0.0],
    ] {
        let mut rsi_next = [42.0; 4];
        if raw::rsi_resume_one(&c, 5, 40, &[1.0, 1.0, lo, hi], &mut rsi_next).is_some()
            || rsi_next != [42.0; 4]
        {
            accepted.push(("rsi", [lo, hi]));
        }
        if raw::adx_resume(&h, &l, &c, 5, 40, &[1.0, 1.0, 1.0, lo, hi, 1.0], &mut out).is_some() {
            accepted.push(("adx", [lo, hi]));
        }
        if raw::adosc_resume(&h, &l, &c, &v, 3, 5, 40, &[1.0, 1.0, 1.0, lo, hi], &mut out).is_some() {
            accepted.push(("adosc", [lo, hi]));
        }
    }
    for bad in [-1.0, -f64::MAX, f64::NEG_INFINITY] {
        let mut atr_next = [42.0; 3];
        if raw::atr_resume_one(&h, &l, &c, 5, 40, &[bad, 0.0, 0.0], &mut atr_next).is_some()
            || atr_next != [42.0; 3]
        {
            accepted.push(("atr", [bad, 0.0]));
        }
        if raw::atr_resume(&h, &l, &c, 5, 60, &[bad, 0.0, 0.0], &mut out).is_some() {
            accepted.push(("atr empty tail", [bad, 0.0]));
        }
    }
    assert!(accepted.is_empty(), "invalid scale markers accepted: {accepted:?}");
    assert_eq!(out, [42.0]);
}

#[test]
fn smi_empty_tail_checks_signal_stage_even_if_the_value_would_be_missing() {
    use volas_compute::raw::indicators as raw;
    let [h, l, c, _] = bars(60);
    let mut state = raw::stoch_momentum_final_state(&h, &l, &c, 5, 3, Some(3)).unwrap();
    let signal_count = 4 * raw::MaStage::ema(3).state_len();
    state[signal_count] = -1.0;
    let mut out = vec![42.0];
    assert!(raw::stoch_momentum_resume(&h, &l, &c, 5, 3, Some(3), 60, &state, &mut out).is_none());
    assert_eq!(out, [42.0]);
}

#[test]
fn honest_empty_tails_preserve_their_state_and_output() {
    use volas_compute::raw::indicators as raw;
    let [h, l, c, _] = bars(60);
    let mut out = vec![42.0];
    let state = raw::crsi_final_state(&c, 3, 2, 5).unwrap();
    assert_eq!(raw::crsi_resume(&c, 3, 2, 5, c.len(), &state, &mut out), Some(state));
    for signal in [None, Some(3)] {
        let state = raw::stoch_momentum_final_state(&h, &l, &c, 5, 3, signal).unwrap();
        let next = raw::stoch_momentum_resume(&h, &l, &c, 5, 3, signal, c.len(), &state, &mut out).unwrap();
        assert_eq!(next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            state.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    assert_eq!(out, [42.0]);
}

#[test]
fn a_lowered_atr_state_from_the_kernel_is_admitted() {
    use volas_compute::raw::indicators as raw;
    let high = [f64::MAX; 4];
    let low = [-f64::MAX; 4];
    let close = [0.0; 4];
    let state = raw::atr_final_state(&high[..3], &low[..3], &close[..3], 2).unwrap();
    assert!(state[0].is_finite() && state[0] > 0.0);
    assert_eq!(&state[1..], &volas_numeric::scale::ScalePower::LOWERED.encode());
    let mut out = vec![42.0];
    let after = raw::atr_resume(&high, &low, &close, 2, 3, &state, &mut out).unwrap();
    assert_eq!(out, [42.0, f64::INFINITY]);
    assert_eq!(after, raw::atr_final_state(&high, &low, &close, 2).unwrap());
}

#[test]
fn raw_batch_resumes_with_invalid_extents_do_not_panic_or_append() {
    use volas_compute::raw::indicators as raw;

    let data = [3.0, 4.0];
    let short = [2.0];
    let mut faults = Vec::new();
    macro_rules! declines {
        ($name:expr, |$out:ident| $call:expr) => {{
            let mut $out = vec![-0.0, 42.0];
            let result = catch_unwind(AssertUnwindSafe(|| $call));
            if !matches!(result, Ok(None)) || $out.iter().map(|x| x.to_bits()).ne([(-0.0_f64).to_bits(), 42.0_f64.to_bits()]) {
                faults.push($name);
            }
        }};
    }
    declines!("ema/from", |out| raw::ema_resume(&data, 2, 3, &[3.0, 0.0, 0.0], &mut out));
    declines!("ema/period", |out| raw::ema_resume(&data, 0, 1, &[3.0, 0.0, 0.0], &mut out));
    declines!("smma", |out| raw::smma_resume(&data, 2, 3, &[3.0, 0.0, 0.0], &mut out));
    declines!("dema", |out| raw::dema_resume(&data, 0, 1, &[3.0; 2], &mut out));
    declines!("tema", |out| raw::tema_resume(&data, 0, 1, &[3.0; 3], &mut out));
    declines!("t3", |out| raw::t3_resume(&data, 0, 0.7, 1, &[3.0; 6], &mut out));
    declines!("macd", |out| raw::macd_resume(&data, 2, 0, 1, &[3.0; 2], &mut out));
    declines!("macd_signal", |out| raw::macd_signal_resume(&data, 2, 3, 0, true, 1, &[3.0, 3.0, 3.0, 0.0, 0.0], &mut out));
    declines!("trix", |out| raw::trix_resume(&data, 0, 1, &[3.0; 5], &mut out));
    declines!("nvi", |out| raw::nvi_resume(&data, &short, 1, &[1.0, 0.0, 0.0, 3.0, 3.0], &mut out));
    declines!("pvi", |out| raw::pvi_resume(&data, &short, 1, &[1.0, 0.0, 0.0, 3.0, 3.0], &mut out));
    declines!("efi", |out| raw::efi_resume(&data, &short, 2, 1, &[3.0, 0.0, 0.0, 3.0], &mut out));
    declines!("asi", |out| raw::asi_resume(&short, &data, &data, &data, 2.0, 1, &[3.0; 4], &mut out));
    assert!(faults.is_empty(), "invalid extents panicked or changed output: {faults:?}");
}

#[test]
fn raw_scalar_resumes_decline_unaligned_inputs_before_writing() {
    use volas_compute::raw::indicators as raw;

    let data = [3.0, 4.0];
    let short = [2.0];
    let mut faults = Vec::new();
    for (name, step) in [
        ("pvt", Box::new(|s: &[f64], n: &mut [f64]| raw::pvt_resume_one(&data, &short, 1, s, n)) as CheckedStep),
        ("nvi", Box::new(|s, n| raw::nvi_resume_one(&data, &short, 1, s, n))),
        ("pvi", Box::new(|s, n| raw::pvi_resume_one(&data, &short, 1, s, n))),
        ("asi", Box::new(|s, n| raw::asi_resume_one(&short, &data, &data, &data, 2.0, 1, s, n))),
    ] {
        let index = matches!(name, "nvi" | "pvi");
        let width = if index { 5 } else if name == "asi" { 4 } else { 3 };
        let mut next = vec![42.0; width];
        let result = catch_unwind(AssertUnwindSafe(|| {
            if index {
                step(&[1.0, 0.0, 0.0, 3.0, 3.0], &mut next)
            } else {
                step(&vec![0.0; width], &mut next)
            }
        }));
        if !matches!(result, Ok(None)) || next != vec![42.0; width] {
            faults.push(name);
        }
    }
    assert!(faults.is_empty(), "unaligned inputs panicked or changed output: {faults:?}");
}

#[test]
fn stochrsi_declines_an_invalid_carried_rsi_with_an_empty_tail() {
    use volas_compute::raw::indicators as raw;

    // The final snapshot retains one RSI value for fast K. Its domain is 0..=100.
    let close = [1.0, 2.0, 1.0, 2.0];
    let mut state = raw::stochrsi_final_state(&close, 2, 2, false, 1, 0, 0).unwrap();
    let mut output = vec![42.0];
    assert!(raw::stochrsi_resume(&close, 2, 2, false, 1, 0, close.len(), &state, &mut output).is_some());
    *state.last_mut().unwrap() = 101.0;
    assert!(raw::stochrsi_resume(&close, 2, 2, false, 1, 0, close.len(), &state, &mut output).is_none());
    assert_eq!(output, [42.0]);
}
