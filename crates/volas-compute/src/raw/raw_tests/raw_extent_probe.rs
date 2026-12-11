use std::panic::{catch_unwind, AssertUnwindSafe};
use crate::raw::{indicators as ind, kernels};

#[test]
fn raw_entries_do_not_index_past_an_input() {
    let full = [3.0; 64];
    let short = [2.0];
    let mut failures = Vec::new();
    macro_rules! probe {
        ($name:literal, $count:expr, |$input:ident, $state:ident| $call:expr) => {{
            for at in 0..$count {
                let mut $input = [&full[..]; $count];
                $input[at] = &short;
                let mut failed = false;
                for width in 0..=96 {
                    let $state = vec![0.0; width];
                    if catch_unwind(AssertUnwindSafe(|| { let _ = $call; })).is_err() {
                        failed = true;
                        break;
                    }
                }
                if failed { failures.push(($name, at)); }
            }
        }};
    }

    probe!("accbands_band_pass", 2, |input, _state| ind::accbands_band_pass(input[0], input[1], 3, 0, false, false, &mut ()));
    probe!("accbands_upper", 2, |input, _state| ind::accbands_upper(input[0], input[1], 3, 0));
    probe!("accbands_upper_pass", 2, |input, _state| ind::accbands_upper_pass(input[0], input[1], 3, 0, &mut ()));
    probe!("accbands_lower", 2, |input, _state| ind::accbands_lower(input[0], input[1], 3, 0));
    probe!("accbands_lower_pass", 2, |input, _state| ind::accbands_lower_pass(input[0], input[1], 3, 0, &mut ()));
    probe!("accbands_band_state", 2, |input, _state| ind::accbands_band_state(input[0], input[1], 3, false, 0));
    probe!("accbands_band_step", 2, |input, state| ind::accbands_band_step(input[0], input[1], 3, false, 20, &state, &mut state.clone()));
    probe!("plus_dm", 2, |input, _state| ind::plus_dm(input[0], input[1], 3));
    probe!("plus_dm_with", 2, |input, _state| ind::plus_dm_with(input[0], input[1], 3, false));
    probe!("minus_dm", 2, |input, _state| ind::minus_dm(input[0], input[1], 3));
    probe!("minus_dm_with", 2, |input, _state| ind::minus_dm_with(input[0], input[1], 3, false));
    probe!("plus_di", 3, |input, _state| ind::plus_di(input[0], input[1], input[2], 3));
    probe!("plus_di_with", 3, |input, _state| ind::plus_di_with(input[0], input[1], input[2], 3, false));
    probe!("minus_di", 3, |input, _state| ind::minus_di(input[0], input[1], input[2], 3));
    probe!("minus_di_with", 3, |input, _state| ind::minus_di_with(input[0], input[1], input[2], 3, false));
    probe!("dx", 3, |input, _state| ind::dx(input[0], input[1], input[2], 3));
    probe!("dx_with", 3, |input, _state| ind::dx_with(input[0], input[1], input[2], 3, false));
    probe!("adx", 3, |input, _state| ind::adx(input[0], input[1], input[2], 3));
    probe!("adx_with", 3, |input, _state| ind::adx_with(input[0], input[1], input[2], 3, false));
    probe!("adxr", 3, |input, _state| ind::adxr(input[0], input[1], input[2], 3));
    probe!("adxr_with", 3, |input, _state| ind::adxr_with(input[0], input[1], input[2], 3, false));
    probe!("efi", 2, |input, _state| ind::efi(input[0], input[1], 3));
    probe!("emv", 3, |input, _state| ind::emv(input[0], input[1], input[2], 3, 0));
    probe!("emv_pass", 3, |input, _state| ind::emv_pass(input[0], input[1], input[2], 3, 0, &mut ()));
    probe!("emv_pass_with", 3, |input, _state| ind::emv_pass_with(input[0], input[1], input[2], 3, 0, None, &mut ()));
    probe!("emv_state", 3, |input, _state| ind::emv_state(input[0], input[1], input[2], 3, 0));
    probe!("emv_step", 3, |input, state| ind::emv_step(input[0], input[1], input[2], 3, 20, &state, &mut state.clone()));
    probe!("mass_index", 2, |input, _state| ind::mass_index(input[0], input[1], 3, 0));
    probe!("mass_index_with", 2, |input, _state| ind::mass_index_with(input[0], input[1], 3, 0, false));
    probe!("pvt", 2, |input, _state| ind::pvt(input[0], input[1]));
    probe!("cmf", 4, |input, _state| ind::cmf(input[0], input[1], input[2], input[3], 3, 0));
    probe!("cmf_pass", 4, |input, _state| ind::cmf_pass(input[0], input[1], input[2], input[3], 3, 0, &mut ()));
    probe!("cmf_state", 4, |input, _state| ind::cmf_state(input[0], input[1], input[2], input[3], 3, 0).unwrap());
    probe!("cmf_step", 4, |input, state| ind::cmf_step_in(input[0], input[1], input[2], input[3], 3, 20, &state, &mut state.clone(), None, 0).unwrap());
    probe!("cdp", 3, |input, _state| ind::cdp(input[0], input[1], input[2], ind::CdpLine::Cdp));
    probe!("cdp_with", 3, |input, _state| ind::cdp_with(input[0], input[1], input[2], ind::CdpLine::Cdp, false));
    probe!("pivot_points", 3, |input, _state| ind::pivot_points(input[0], input[1], input[2], ind::PivotLine::Pp));
    probe!("pivot_points_with", 3, |input, _state| ind::pivot_points_with(input[0], input[1], input[2], ind::PivotLine::Pp, false));
    probe!("relative_vigor_state", 4, |input, _state| ind::relative_vigor_state(input[0], input[1], input[2], input[3], 3, false, 0));
    probe!("relative_vigor_step", 4, |input, state| ind::relative_vigor_step(input[0], input[1], input[2], input[3], 3, false, 20, &state, &mut state.clone()));
    probe!("dkx_state", 4, |input, _state| ind::dkx_state(input[0], input[1], input[2], input[3], Some(3), 0));
    probe!("dkx_step", 4, |input, state| ind::dkx_step(input[0], input[1], input[2], input[3], Some(3), 20, &state, &mut state.clone()));
    probe!("wvad_state", 5, |input, _state| ind::wvad_state(input[0], input[1], input[2], input[3], input[4], 3, 0));
    probe!("wvad_step", 5, |input, state| ind::wvad_step(input[0], input[1], input[2], input[3], input[4], 3, 20, &state, &mut state.clone()));
    probe!("vr_state", 2, |input, _state| ind::vr_state(input[0], input[1], 3, 0).unwrap());
    probe!("vr_step", 2, |input, state| ind::vr_step_in(input[0], input[1], 3, 20, &state, &mut state.clone(), None, 0).unwrap());
    probe!("relative_vigor", 4, |input, _state| ind::relative_vigor(input[0], input[1], input[2], input[3], 3, 0));
    probe!("relative_vigor_pass", 4, |input, _state| ind::relative_vigor_pass(input[0], input[1], input[2], input[3], 3, 0, &mut ()));
    probe!("relative_vigor_pass_with", 4, |input, _state| ind::relative_vigor_pass_with(input[0], input[1], input[2], input[3], 3, 0, false, &mut ()));
    probe!("relative_vigor_signal", 4, |input, _state| ind::relative_vigor_signal(input[0], input[1], input[2], input[3], 3, 0));
    probe!("relative_vigor_signal_pass", 4, |input, _state| ind::relative_vigor_signal_pass(input[0], input[1], input[2], input[3], 3, 0, &mut ()));
    probe!("relative_vigor_signal_pass_with", 4, |input, _state| ind::relative_vigor_signal_pass_with(input[0], input[1], input[2], input[3], 3, 0, false, &mut ()));
    probe!("stoch_momentum_pass", 3, |input, _state| ind::stoch_momentum_pass(input[0], input[1], input[2], 3, 3, Some(3), &mut ()));
    probe!("stoch_momentum_pass_with", 3, |input, _state| ind::stoch_momentum_pass_with(input[0], input[1], input[2], 3, 3, Some(3), false, &mut ()));
    probe!("asi", 4, |input, _state| ind::asi(input[0], input[1], input[2], input[3], 0.5));
    probe!("asi_pass", 4, |input, _state| ind::asi_pass(input[0], input[1], input[2], input[3], 0.5, &mut ()));
    probe!("vr", 2, |input, _state| ind::vr(input[0], input[1], 3, 0));
    probe!("vr_pass", 2, |input, _state| ind::vr_pass(input[0], input[1], 3, 0, &mut ()));
    probe!("vr_pass_with", 2, |input, _state| ind::vr_pass_with(input[0], input[1], 3, 0, false, &mut ()));
    probe!("dkx", 4, |input, _state| ind::dkx(input[0], input[1], input[2], input[3], 0));
    probe!("dkx_pass", 4, |input, _state| ind::dkx_pass(input[0], input[1], input[2], input[3], 0, &mut ()));
    probe!("dkx_ma", 4, |input, _state| ind::dkx_ma(input[0], input[1], input[2], input[3], 3, 0));
    probe!("dkx_ma_pass", 4, |input, _state| ind::dkx_ma_pass(input[0], input[1], input[2], input[3], 3, 0, &mut ()));
    probe!("wvad", 5, |input, _state| ind::wvad(input[0], input[1], input[2], input[3], input[4], 3, 0));
    probe!("wvad_pass", 5, |input, _state| ind::wvad_pass(input[0], input[1], input[2], input[3], input[4], 3, 0, &mut ()));
    probe!("wvad_pass_with", 5, |input, _state| ind::wvad_pass_with(input[0], input[1], input[2], input[3], input[4], 3, 0, None, &mut ()));
    probe!("wad", 3, |input, _state| ind::wad(input[0], input[1], input[2]));
    probe!("wad_with", 3, |input, _state| ind::wad_with(input[0], input[1], input[2], false));
    probe!("mike", 3, |input, _state| ind::mike(input[0], input[1], input[2], 3, ind::MikeLine::WeakR));
    probe!("mike_with", 3, |input, _state| ind::mike_with(input[0], input[1], input[2], 3, ind::MikeLine::WeakR, false));
    probe!("stoch_momentum", 3, |input, _state| ind::stoch_momentum(input[0], input[1], input[2], 3, 3));
    probe!("stoch_momentum_signal", 3, |input, _state| ind::stoch_momentum_signal(input[0], input[1], input[2], 3, 3, 3));
    probe!("ichimoku", 3, |input, _state| ind::ichimoku(input[0], input[1], input[2], 3, 3, 3, ind::IchimokuLine::Tenkan));
    probe!("ichimoku_with", 3, |input, _state| ind::ichimoku_with(input[0], input[1], input[2], 3, 3, 3, ind::IchimokuLine::Tenkan, false));
    probe!("supertrend", 3, |input, _state| ind::supertrend(input[0], input[1], input[2], 3, 0.5, false));
    probe!("kdj_k", 3, |input, _state| ind::kdj_k(input[0], input[1], input[2], 3, 3, 0.5));
    probe!("kdj_d", 3, |input, _state| ind::kdj_d(input[0], input[1], input[2], 3, 3, 3, 0.5));
    probe!("kdj_j", 3, |input, _state| ind::kdj_j(input[0], input[1], input[2], 3, 3, 3, 0.5));
    probe!("aroon_up", 2, |input, _state| ind::aroon_up(input[0], input[1], 3));
    probe!("aroon_up_with", 2, |input, _state| ind::aroon_up_with(input[0], input[1], 3, false));
    probe!("aroon_down", 2, |input, _state| ind::aroon_down(input[0], input[1], 3));
    probe!("aroon_down_with", 2, |input, _state| ind::aroon_down_with(input[0], input[1], 3, false));
    probe!("aroonosc", 2, |input, _state| ind::aroonosc(input[0], input[1], 3));
    probe!("aroonosc_with", 2, |input, _state| ind::aroonosc_with(input[0], input[1], 3, false));
    probe!("bop", 4, |input, _state| ind::bop(input[0], input[1], input[2], input[3]));
    probe!("mfi", 4, |input, _state| ind::mfi(input[0], input[1], input[2], input[3], 3, 0));
    probe!("mfi_pass", 4, |input, _state| ind::mfi_pass(input[0], input[1], input[2], input[3], 3, 0, &mut ()));
    probe!("mfi_pass_with", 4, |input, _state| ind::mfi_pass_with(input[0], input[1], input[2], input[3], 3, 0, None, &mut ()));
    probe!("mfi_complete", 4, |input, _state| ind::mfi_complete(input[0], input[1], input[2], input[3], 3, 0));
    probe!("willr", 3, |input, _state| ind::willr(input[0], input[1], input[2], 3));
    probe!("willr_with", 3, |input, _state| ind::willr_with(input[0], input[1], input[2], 3, false));
    probe!("imi", 2, |input, _state| ind::imi(input[0], input[1], 3, 0));
    probe!("imi_pass", 2, |input, _state| ind::imi_pass(input[0], input[1], 3, 0, &mut ()));
    probe!("imi_pass_with", 2, |input, _state| ind::imi_pass_with(input[0], input[1], 3, 0, false, &mut ()));
    probe!("cci", 3, |input, _state| ind::cci(input[0], input[1], input[2], 3, 0));
    probe!("cci_pass", 3, |input, _state| ind::cci_pass(input[0], input[1], input[2], 3, 0, &mut ()));
    probe!("cci_pass_with", 3, |input, _state| ind::cci_pass_with(input[0], input[1], input[2], 3, 0, false, &mut ()));
    probe!("ultosc", 3, |input, _state| ind::ultosc(input[0], input[1], input[2], 3, 3, 3, 0));
    probe!("ultosc_pass", 3, |input, _state| ind::ultosc_pass(input[0], input[1], input[2], 3, 3, 3, 0, &mut ()));
    probe!("ultosc_state", 3, |input, _state| ind::ultosc_state(input[0], input[1], input[2], 3, 3, 3, 0));
    probe!("ultosc_step", 3, |input, state| ind::ultosc_step(input[0], input[1], input[2], 3, 3, 3, 20, &state, &mut state.clone()));
    probe!("imi_state", 2, |input, _state| ind::imi_state(input[0], input[1], 3, 0));
    probe!("imi_step", 2, |input, state| ind::imi_step(input[0], input[1], 3, 20, &state, &mut state.clone()));
    probe!("cci_state", 3, |input, _state| ind::cci_state(input[0], input[1], input[2], 3, 0).unwrap());
    probe!("cci_step", 3, |input, state| ind::cci_step_in(input[0], input[1], input[2], 3, 20, &state, &mut state.clone(), None, 0).unwrap());
    probe!("rsv", 3, |input, _state| ind::rsv(input[0], input[1], input[2], 3));
    probe!("donchian", 2, |input, _state| ind::donchian(input[0], input[1], 3));
    probe!("midprice", 2, |input, _state| ind::midprice(input[0], input[1], 3));
    probe!("midprice_with", 2, |input, _state| ind::midprice_with(input[0], input[1], 3, false));
    probe!("correl", 2, |input, _state| ind::correl(input[0], input[1], 3, 0));
    probe!("beta", 2, |input, _state| ind::beta(input[0], input[1], 3, 0));
    probe!("correl_state", 2, |input, _state| ind::correl_state(input[0], input[1], 3, 0));
    probe!("correl_step", 2, |input, state| ind::correl_step(input[0], input[1], 3, 20, &state, &mut state.clone()));
    probe!("beta_state", 2, |input, _state| ind::beta_state(input[0], input[1], 3, 0));
    probe!("beta_step", 2, |input, state| ind::beta_step(input[0], input[1], 3, 20, &state, &mut state.clone()));
    probe!("stoch_fastk", 3, |input, _state| ind::stoch_fastk(input[0], input[1], input[2], 3));
    probe!("stoch_fastk_with", 3, |input, _state| ind::stoch_fastk_with(input[0], input[1], input[2], 3, false));
    probe!("stochf_d_default_sma", 3, |input, _state| ind::stochf_d_default_sma(input[0], input[1], input[2], false));
    probe!("stoch_d_default_sma", 3, |input, _state| ind::stoch_d_default_sma(input[0], input[1], input[2], false));
    probe!("stoch_fastk_at", 3, |input, _state| ind::stoch_fastk_at(input[0], input[1], input[2], 3, 3));
    probe!("stoch_state", 3, |input, _state| ind::stoch_state(input[0], input[1], input[2], 3, &[(3, 0)], 0));
    probe!("stoch_step", 3, |input, state| ind::stoch_step(input[0], input[1], input[2], 3, &[(3, 0)], 20, &state, &mut state.clone()));
    probe!("stoch_step_complete", 3, |input, state| ind::stoch_step_complete(input[0], input[1], input[2], 3, &[(3, 0)], 20, &state, &mut state.clone()));
    probe!("style", 2, |input, _state| ind::style(ind::Style::Bullish, input[0], input[1]));
    probe!("avgprice", 4, |input, _state| ind::avgprice(input[0], input[1], input[2], input[3]));
    probe!("avgprice_with", 4, |input, _state| ind::avgprice_with(input[0], input[1], input[2], input[3], false));
    probe!("medprice", 2, |input, _state| ind::medprice(input[0], input[1]));
    probe!("medprice_with", 2, |input, _state| ind::medprice_with(input[0], input[1], false));
    probe!("typprice", 3, |input, _state| ind::typprice(input[0], input[1], input[2]));
    probe!("typprice_with", 3, |input, _state| ind::typprice_with(input[0], input[1], input[2], false));
    probe!("wclprice", 3, |input, _state| ind::wclprice(input[0], input[1], input[2]));
    probe!("wclprice_with", 3, |input, _state| ind::wclprice_with(input[0], input[1], input[2], false));
    probe!("vwma", 2, |input, _state| ind::vwma(input[0], input[1], 3, 0));
    probe!("vwma_pass", 2, |input, _state| ind::vwma_pass(input[0], input[1], 3, 0, &mut ()));
    probe!("vwma_pass_with", 2, |input, _state| ind::vwma_pass_with(input[0], input[1], 3, 0, false, &mut ()));
    probe!("vwma_state", 2, |input, _state| ind::vwma_state(input[0], input[1], 3, 0));
    probe!("vwma_step", 2, |input, state| ind::vwma_step(input[0], input[1], 3, 20, &state, &mut state.clone()));
    probe!("sar", 2, |input, _state| ind::sar(input[0], input[1], 0.5, 0.5));
    probe!("sar_with", 2, |input, _state| ind::sar_with(input[0], input[1], 0.5, 0.5, false));
    probe!("sarext", 2, |input, _state| ind::sarext(input[0], input[1], 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5));
    probe!("sarext_with", 2, |input, _state| ind::sarext_with(input[0], input[1], 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, false));
    probe!("sarext_pass_with", 2, |input, _state| ind::sarext_pass_with(input[0], input[1], 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, false, &mut ()));
    probe!("tr", 3, |input, _state| ind::tr(input[0], input[1], input[2]));
    probe!("tr_with", 3, |input, _state| ind::tr_with(input[0], input[1], input[2], false));
    probe!("tr_at", 3, |input, _state| ind::tr_at(input[0], input[1], input[2], 3));
    probe!("atr", 3, |input, _state| ind::atr(input[0], input[1], input[2], 3));
    probe!("atr_with", 3, |input, _state| ind::atr_with(input[0], input[1], input[2], 3, false));
    probe!("natr", 3, |input, _state| ind::natr(input[0], input[1], input[2], 3));
    probe!("tr_complete", 3, |input, _state| ind::tr_complete(input[0], input[1], input[2]));
    probe!("keltner_band", 3, |input, _state| ind::keltner_band(input[0], input[1], input[2], 3, 3, 0.5, false));
    probe!("kcw", 3, |input, _state| ind::kcw(input[0], input[1], input[2], 3, 3, 0.5));
    probe!("obv", 2, |input, _state| ind::obv(input[0], input[1]));
    probe!("ad", 4, |input, _state| ind::ad(input[0], input[1], input[2], input[3]));
    probe!("adosc", 4, |input, _state| ind::adosc(input[0], input[1], input[2], input[3], 3, 3));
    probe!("iii", 4, |input, _state| ind::iii(input[0], input[1], input[2], input[3]));
    probe!("rolling_max_min", 2, |input, _state| kernels::rolling_max_min(input[0], input[1], 3));
    probe!("correl_pass", 2, |input, _state| ind::correl_pass(input[0], input[1], 3, 0, &mut ()));
    probe!("beta_pass", 2, |input, _state| ind::beta_pass(input[0], input[1], 3, 0, &mut ()));
    // the entries that take their aligned columns as one array
    probe!("relative_vigor_batch", 4, |input, _state| ind::relative_vigor_batch([input[0], input[1], input[2], input[3]], 3, 0, None, true, &mut ()));
    probe!("ultosc_pass_with", 3, |input, _state| ind::ultosc_pass_with([input[0], input[1], input[2]], [3, 3, 3], 0, false, &mut ()));
    // Production IndicatorCodec capture/resume reject unaligned inputs without panicking.
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::IndicatorKernel as K;
    for (name, count, kernel) in [
        ("efi", 2usize, K::ElderForce { period: 3 }),
        ("mass_index", 2, K::MassIndex { period: 3 }),
        ("smi", 3, K::StochasticMomentum { period: 3, smoothing: 3, signal: Some(3) }),
        ("asi", 4, K::AccumulativeSwing { limit: 0.5 }),
        ("wad", 3, K::CumulativeVolume(ind::CumulativeVolume::Wad)),
        ("supertrend", 3, K::Volatility(ind::VolatilityCodec::supertrend(3, 0.5, false))),
        ("kdj", 3, K::Kdj { period_rsv: 3, period_k: 3, period_d: 3, init: 0.5, line: ind::KdjLine::J }),
        ("sar", 2, K::Sar { acceleration: 0.5, maximum: 0.5 }),
        ("sarext", 2, K::SarExt { start_value: 0.5, offset_on_reverse: 0.5, long: [0.5; 3], short: [0.5; 3] }),
        ("atr", 3, K::Volatility(ind::VolatilityCodec::atr(3))),
        ("natr", 3, K::Volatility(ind::VolatilityCodec::natr(3))),
        ("keltner", 3, K::Volatility(ind::VolatilityCodec::keltner(3, 3, 0.5, false))),
        ("kcw", 3, K::Volatility(ind::VolatilityCodec::width(3, 3, 0.5))),
        ("obv", 2, K::CumulativeVolume(ind::CumulativeVolume::Obv)),
        ("ad", 4, K::CumulativeVolume(ind::CumulativeVolume::Ad)),
        ("adosc", 4, K::CumulativeVolume(ind::CumulativeVolume::AdOsc { fast: 3, slow: 3 })),
    ] {
        for at in 0..count {
            let mut input = vec![&full[..]; count];
            input[at] = &short;
            assert!(capture_words(kernel.clone(), &input, 0).is_err(), "{name} capture slot {at}");
            assert!(resume_batch(kernel.clone(), &input, 0, 20, &[]).is_err(), "{name} resume slot {at}");
            assert!(resume_one(kernel.clone(), &input, 0, 20, &[]).is_err(), "{name} step slot {at}");
        }
    }
    assert!(failures.is_empty(), "raw unaligned inputs caused panic: {failures:?}");
}
