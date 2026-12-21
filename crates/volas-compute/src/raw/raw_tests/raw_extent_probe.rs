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

    let mut _ws_budget = volas_core::MemoryBudget::tracked();
    let mut _ws_scope = _ws_budget.scope();
    let mut ws = _ws_scope.sink("raw extent probe");
    probe!("accbands_band_pass", 2, |input, _state| ind::accbands_band_pass(input[0], input[1], 3, false, false, &mut ws));
    probe!("emv_pass", 3, |input, _state| ind::emv_pass(input[0], input[1], input[2], 3, &mut ws));
    probe!("emv_pass_with", 3, |input, _state| ind::emv_pass_with(input[0], input[1], input[2], 3, None, &mut ws));
    probe!("cmf_pass", 4, |input, _state| ind::cmf_pass(input[0], input[1], input[2], input[3], 3, &mut ws));
    probe!("relative_vigor_pass", 4, |input, _state| ind::relative_vigor_pass(input[0], input[1], input[2], input[3], 3, &mut ws));
    probe!("relative_vigor_pass_with", 4, |input, _state| ind::relative_vigor_pass_with(input[0], input[1], input[2], input[3], 3, false, &mut ws));
    probe!("relative_vigor_signal_pass", 4, |input, _state| ind::relative_vigor_signal_pass(input[0], input[1], input[2], input[3], 3, &mut ws));
    probe!("relative_vigor_signal_pass_with", 4, |input, _state| ind::relative_vigor_signal_pass_with(input[0], input[1], input[2], input[3], 3, false, &mut ws));
    probe!("vr_pass_with", 2, |input, _state| ind::vr_pass_with(input[0], input[1], 3, 0, false, &mut ws).map(|v| v.as_slice().to_vec()));
    probe!("wvad_pass", 5, |input, _state| ind::wvad_pass(input[0], input[1], input[2], input[3], input[4], 3, &mut ws));
    probe!("wvad_pass_with", 5, |input, _state| ind::wvad_pass_with(input[0], input[1], input[2], input[3], input[4], 3, None, &mut ws));
    probe!("ichimoku_in", 3, |input, _state| ind::ichimoku_in(input[0], input[1], input[2], 3, 3, 3, ind::IchimokuLine::Tenkan, false, &mut ws).unwrap().as_slice().to_vec());
    probe!("mfi_pass", 4, |input, _state| ind::mfi_pass(input[0], input[1], input[2], input[3], 3, 0, &mut ws));
    probe!("imi_pass", 2, |input, _state| ind::imi_pass(input[0], input[1], 3, 0, &mut ws));
    probe!("imi_pass_with", 2, |input, _state| ind::imi_pass_with(input[0], input[1], 3, 0, false, &mut ws));
    probe!("cci_pass", 3, |input, _state| ind::cci_pass(input[0], input[1], input[2], 3, &mut ws));
    probe!("cci_pass_with", 3, |input, _state| ind::cci_pass_with(input[0], input[1], input[2], 3, false, &mut ws));
    probe!("tr_at", 3, |input, _state| ind::tr_at(input[0], input[1], input[2], 3));
    probe!("rolling_max_min_in", 2, |input, _state| kernels::rolling_max_min_in(input[0], input[1], 3, &mut ws, 0).unwrap());
    probe!("beta_pass", 2, |input, _state| ind::beta_pass(input[0], input[1], 3, 0, &mut ws));
    // the entries that take their aligned columns as one array
    probe!("relative_vigor_batch", 4, |input, _state| ind::relative_vigor_batch([input[0], input[1], input[2], input[3]], 3, None, true, &mut ws));
    probe!("ultosc_pass_with", 3, |input, _state| ind::ultosc_pass_with([input[0], input[1], input[2]], [3, 3, 3], 0, false, &mut ws));
    // Production IndicatorCodec capture/resume reject unaligned inputs without panicking.
    use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one};
    use crate::IndicatorKernel as K;
    for (name, count, kernel) in [
        ("accbands_upper", 2usize, K::AccelerationBand { period: 3, upper: true }),
        ("accbands_lower", 2, K::AccelerationBand { period: 3, upper: false }),
        ("plus_dm", 2, K::Directional { line: ind::DirectionalLine::PlusMovement, period: 3 }),
        ("minus_dm", 2, K::Directional { line: ind::DirectionalLine::MinusMovement, period: 3 }),
        ("plus_di", 3, K::Directional { line: ind::DirectionalLine::PlusIndicator, period: 3 }),
        ("minus_di", 3, K::Directional { line: ind::DirectionalLine::MinusIndicator, period: 3 }),
        ("dx", 3, K::Directional { line: ind::DirectionalLine::Dx, period: 3 }),
        ("adx", 3, K::Directional { line: ind::DirectionalLine::Adx, period: 3 }),
        ("adxr", 3, K::Directional { line: ind::DirectionalLine::Adxr, period: 3 }),
        ("efi", 2, K::ElderForce { period: 3 }),
        ("emv", 3, K::EaseOfMovement { period: 3 }),
        ("mass_index", 2, K::MassIndex { period: 3 }),
        ("pvt", 2, K::CumulativeVolume(ind::CumulativeVolume::Pvt)),
        ("cmf", 4, K::ChaikinMoneyFlow { period: 3 }),
        ("rvi", 4, K::RelativeVigor { period: 3, signal: false }),
        ("rvi_signal", 4, K::RelativeVigor { period: 3, signal: true }),
        ("dkx", 4, K::FiniteComposition(ind::FiniteComposition::dkx(Some(3)).unwrap())),
        ("wvad", 5, K::WilliamsVariableAccumulationDistribution { period: 3 }),
        ("vr", 2, K::VolumeRatio { period: 3 }),
        ("smi", 3, K::StochasticMomentum { period: 3, smoothing: 3, signal: Some(3) }),
        ("asi", 4, K::AccumulativeSwing { limit: 0.5 }),
        ("wad", 3, K::CumulativeVolume(ind::CumulativeVolume::Wad)),
        ("supertrend", 3, K::Volatility(ind::VolatilityCodec::supertrend(3, 0.5, false))),
        ("kdj", 3, K::Kdj { period_rsv: 3, period_k: 3, period_d: 3, init: 0.5, line: ind::KdjLine::J }),
        ("imi", 2, K::IntradayMomentum { period: 3 }),
        ("cci", 3, K::CommodityChannel { period: 3 }),
        ("ultosc", 3, K::UltimateOscillator { periods: [3, 3, 3] }),
        ("correl", 2, K::Correlation { period: 3 }),
        ("beta", 2, K::Beta { period: 3 }),
        ("stoch", 3, K::Stochastic { period: 3, stages: [ind::MaStage::new(3, 0), None], rsi_period: None }),
        ("vwma", 2, K::VolumeWeightedAverage { period: 3 }),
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
