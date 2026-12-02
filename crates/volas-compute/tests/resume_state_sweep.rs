//! Every published resume entry of [`volas_compute::indicators`] — a resume over new rows
//! (`*_resume`) and a single-row resume (`*_resume_one`) — takes its state as words a
//! caller hands back. Words of any length and any value are declined (`None`) or resumed:
//! never a panic. A state slice shorter than the kernel reads is the case this guards
//! first; each word set to a value outside a state's domain is the second.

use std::panic::{catch_unwind, AssertUnwindSafe};
use volas_compute::indicators as ind;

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
        ("ad", Box::new(|s, o| { ind::ad_resume(h, l, c, v, from, s, o); })),
        ("adosc", Box::new(|s, o| { ind::adosc_resume(h, l, c, v, 3, 10, from, s, o); })),
        ("adx", Box::new(|s, o| { ind::adx_resume(h, l, c, 5, from, s, o); })),
        ("adxr", Box::new(|s, o| { ind::adxr_resume(h, l, c, 5, from, s, o); })),
        ("asi", Box::new(|s, o| { ind::asi_resume(c, h, l, c, 3.0, from, s, o); })),
        ("atr", Box::new(|s, o| { ind::atr_resume(h, l, c, 5, from, s, o); })),
        ("cmo", Box::new(|s, o| { ind::cmo_resume(c, 5, from, s, o); })),
        ("crsi", Box::new(|s, o| { ind::crsi_resume(c, 3, 2, 10, from, s, o); })),
        ("dema", Box::new(|s, o| { ind::dema_resume(c, 5, from, s, o); })),
        ("dx", Box::new(|s, o| { ind::dx_resume(h, l, c, 5, from, s, o); })),
        ("efi", Box::new(|s, o| { ind::efi_resume(c, v, 5, from, s, o); })),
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
        ("macd", Box::new(|s, o| { ind::macd_resume(c, 3, 6, from, s, o); })),
        ("macd_signal", Box::new(|s, o| { ind::macd_signal_resume(c, 3, 6, 4, true, from, s, o); })),
        ("mama", Box::new(|s, o| { ind::mama_resume(c, 0.5, 0.05, true, from, s, o); })),
        ("mass_index", Box::new(|s, o| { ind::mass_index_resume(h, l, 9, from, s, o); })),
        ("maxindex", Box::new(|s, o| { ind::maxindex_resume(c, 5, from, 0, s, o); })),
        ("minindex", Box::new(|s, o| { ind::minindex_resume(c, 5, from, 0, s, o); })),
        ("minus_di", Box::new(|s, o| { ind::minus_di_resume(h, l, c, 5, from, s, o); })),
        ("minus_dm", Box::new(|s, o| { ind::minus_dm_resume(h, l, 5, from, s, o); })),
        ("natr", Box::new(|s, o| { ind::natr_resume(h, l, c, 5, from, s, o); })),
        ("nvi", Box::new(|s, o| { ind::nvi_resume(c, v, from, s, o); })),
        ("obv", Box::new(|s, o| { ind::obv_resume(c, v, from, s, o); })),
        ("plus_di", Box::new(|s, o| { ind::plus_di_resume(h, l, c, 5, from, s, o); })),
        ("plus_dm", Box::new(|s, o| { ind::plus_dm_resume(h, l, 5, from, s, o); })),
        ("pvi", Box::new(|s, o| { ind::pvi_resume(c, v, from, s, o); })),
        ("pvt", Box::new(|s, o| { ind::pvt_resume(c, v, from, s, o); })),
        ("rsi", Box::new(|s, o| { ind::rsi_resume(c, 5, from, s, o); })),
        ("sar", Box::new(|s, o| { ind::sar_resume(h, l, 0.02, 0.2, from, s, o); })),
        ("sarext", Box::new(|s, o| { ind::sarext_resume(h, l, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, from, s, o); })),
        ("smma", Box::new(|s, o| { ind::smma_resume(c, 5, from, s, o); })),
        ("stoch_momentum", Box::new(|s, o| { ind::stoch_momentum_resume(h, l, c, 5, 3, Some(3), from, s, o); })),
        ("stochrsi", Box::new(|s, o| { ind::stochrsi_resume(c, 5, 5, true, 3, 0, from, s, o); })),
        ("supertrend", Box::new(|s, o| { ind::supertrend_resume(h, l, c, 5, 3.0, true, from, s, o); })),
        ("t3", Box::new(|s, o| { ind::t3_resume(c, 5, 0.7, from, s, o); })),
        ("tema", Box::new(|s, o| { ind::tema_resume(c, 5, from, s, o); })),
        ("trix", Box::new(|s, o| { ind::trix_resume(c, 5, from, s, o); })),
        ("tsi", Box::new(|s, o| { ind::tsi_resume(c, 6, 3, from, s, o); })),
        ("wad", Box::new(|s, o| { ind::wad_resume(h, l, c, from, s, o); })),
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
            assert!(matches!(run, Ok(None)), "MA type {matype}, a {bad} in the seed rows: {run:?}");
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
