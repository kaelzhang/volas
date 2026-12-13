//! Bit-level checks for NA observation, capture and continuation.
use crate::indicators as ind;
use crate::kernels as kern;
use crate::raw::{indicators as raw, kernels as raw_kern};
use crate::{IndicatorCodec, IndicatorKernel, IndicatorState};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, MaterializationPlan, MemoryBudget, Validity};
use crate::{Clock, IndicatorOptions};

const N: usize = 400;
const FROM: usize = 300;
/// A complete row right after a row missing every input.
const ROW: usize = 304;
const MISSING_ROW: usize = 303;
/// A new row missing one input (`close`).
const MISSING_CLOSE: usize = 310;

struct Data { open: Vec<f64>, high: Vec<f64>, low: Vec<f64>, close: Vec<f64>, volume: Vec<f64> }

fn data() -> Data {
    let t = |i: usize| i as f64;
    let close: Vec<f64> = (0..N).map(|i| 100.0 + 0.05 * t(i) + 6.0 * (t(i) * 0.3).sin() + 2.0 * (t(i) * 0.11).cos())
        .collect();
    let open: Vec<f64> = (0..N).map(|i| close[i] - 0.5 * (t(i) * 0.7).sin()).collect();
    let high = (0..N).map(|i| close[i].max(open[i]) + 1.0 + (t(i) * 0.37).sin().abs()).collect();
    let low = (0..N).map(|i| close[i].min(open[i]) - 1.0 - (t(i) * 0.23).cos().abs()).collect();
    let volume = (0..N).map(|i| 1000.0 + 300.0 * (t(i) * 0.17).sin().abs()).collect();
    let mut d = Data { open, high, low, close, volume };
    let nan = f64::NAN;
    for c in [&mut d.open, &mut d.high, &mut d.low, &mut d.close, &mut d.volume] {
        for i in [0, 1, 2, 100, 230, MISSING_ROW] {
            c[i] = nan; // a leading run, an interior row and a new row, in every input
        }
    }
    d.close[3] = nan; // the leading run, staggered
    d.high[4] = nan;
    d.close[150] = nan; // interior rows of one input
    d.close[151] = nan;
    d.high[200] = nan;
    d.low[201] = nan;
    d.volume[250] = nan;
    d.open[260] = nan;
    d.close[310] = nan; // a new row of one input
    d
}

/// The rows where every input is present.
fn kept(x: &[&[f64]]) -> Vec<usize> { (0..x[0].len()).filter(|&i| x.iter().all(|c| !c[i].is_nan())).collect() }

fn deleted(x: &[&[f64]], rows: &[usize]) -> Vec<Vec<f64>> {
    x.iter().map(|c| rows.iter().map(|&i| c[i]).collect()).collect()
}

fn reference_observations(x: &[&[f64]]) -> (Vec<usize>, Vec<Vec<f64>>) {
    let rows = kept(x);
    let compact = deleted(x, &rows);
    (rows, compact)
}

fn refs(x: &[Vec<f64>]) -> Vec<&[f64]> { x.iter().map(|c| c.as_slice()).collect() }

fn bits(v: &[f64]) -> Vec<u64> { v.iter().map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() }).collect() }

trait Flat { fn flat(self) -> Vec<Vec<f64>>; }

impl Flat for Vec<f64> { fn flat(self) -> Vec<Vec<f64>> { vec![self] } }
impl Flat for (Vec<f64>, Vec<f64>) { fn flat(self) -> Vec<Vec<f64>> { vec![self.0, self.1] } }
impl Flat for Option<Vec<f64>> { fn flat(self) -> Vec<Vec<f64>> { self.into_iter().collect() } }
impl Flat for Column {
    fn flat(self) -> Vec<Vec<f64>> {
        vec![(0..self.len()).map(|row| { if self.is_valid(row) { self.get_f64(row) } else { f64::NAN } }).collect()]
    }
}
impl Flat for (Column, Column) {
    fn flat(self) -> Vec<Vec<f64>> { [self.0, self.1].into_iter().flat_map(Flat::flat).collect() }
}
impl Flat for Option<Column> { fn flat(self) -> Vec<Vec<f64>> { self.into_iter().flat_map(Flat::flat).collect() } }

fn options() -> IndicatorOptions {
    IndicatorOptions { window_clock: Clock::Observations, ..IndicatorOptions::default() }
}

fn columns(data: &[&[f64]]) -> Vec<Column> {
    data.iter().map(|values| {
        Column::f64_with(values.to_vec(), Validity::from_valid_iter(values.len(), values.iter().map(|v| !v.is_nan())).unwrap()).unwrap()
    }).collect()
}

type Series<'a, T> = &'a dyn Fn(&[T]) -> Vec<Vec<f64>>;

fn series(name: &str, x: &[&[f64]], typed: Series<'_, Column>) {
    let (rows, compact) = reference_observations(x);
    let input = columns(x);
    let got = typed(&input);
    let compact_got = typed(&columns(&refs(&compact)));
    assert_eq!(got.len(), compact_got.len(), "{name}");
    for (g, c) in got.iter().zip(compact_got) {
        let mut full = vec![f64::NAN; x[0].len()];
        for (&i, v) in rows.iter().zip(c) { full[i] = v; }
        assert_eq!(bits(g), bits(&full), "{name}: observation clock");
    }
}

fn codec(name: &str) -> IndicatorCodec {
    use crate::metadata::GainLossCodec as GainLoss;
    use raw::{CumulativeVolume as Volume, DirectionalLine as Direction,
        HilbertLine as Hilbert, MaStage, SmoothingCodec, VolatilityCodec as Volatility};
    use IndicatorKernel as K;
    let name = ["_final_state", "_resume_one", "_resume", "_state", "_final"].into_iter()
        .find_map(|suffix| name.strip_suffix(suffix)).unwrap_or(name);
    let kernel = match name {
        "ad" => K::CumulativeVolume(Volume::Ad),
        "adosc" => K::CumulativeVolume(Volume::AdOsc { fast: 3, slow: 6 }),
        "nvi" => K::CumulativeVolume(Volume::Nvi),
        "pvi" => K::CumulativeVolume(Volume::Pvi),
        "obv" => K::CumulativeVolume(Volume::Obv),
        "pvt" => K::CumulativeVolume(Volume::Pvt),
        "wad" => K::CumulativeVolume(Volume::Wad),
        "adx" => K::Directional { line: Direction::Adx, period: 5 },
        "adxr" => K::Directional { line: Direction::Adxr, period: 5 },
        "dx" => K::Directional { line: Direction::Dx, period: 5 },
        "minus_di" => K::Directional { line: Direction::MinusIndicator, period: 5 },
        "plus_di" => K::Directional { line: Direction::PlusIndicator, period: 5 },
        "minus_dm" => K::Directional { line: Direction::MinusMovement, period: 5 },
        "plus_dm" => K::Directional { line: Direction::PlusMovement, period: 5 },
        "asi" => K::AccumulativeSwing { limit: 300.0 },
        "atr" => K::Volatility(Volatility::atr(5)),
        "natr" => K::Volatility(Volatility::natr(5)),
        "keltner_band" => K::Volatility(Volatility::keltner(5, 5, 2.0, true)),
        "supertrend" => K::Volatility(Volatility::supertrend(5, 2.0, false)),
        "cmo" => K::GainLoss(GainLoss::cmo(5)),
        "rsi" => K::GainLoss(GainLoss::rsi(5)),
        "ema" => K::Smoothing(SmoothingCodec::ema(5)),
        "smma" => K::Smoothing(SmoothingCodec::wilder(5)),
        "dema" => K::MovingAverage(MaStage::new(5, 3).unwrap()),
        "tema" => K::MovingAverage(MaStage::new(5, 4).unwrap()),
        "kama" => K::MovingAverage(MaStage::new(5, 6).unwrap()),
        "efi" => K::ElderForce { period: 5 },
        "ht_core" | "ht_dcperiod" => K::Hilbert { line: Hilbert::DcPeriod, second: false },
        "ht_dcphase" => K::Hilbert { line: Hilbert::DcPhase, second: false },
        "ht_phasor" => K::Hilbert { line: Hilbert::Phasor, second: true },
        "ht_sine" => K::Hilbert { line: Hilbert::Sine, second: true },
        "ht_trendline" => K::Hilbert { line: Hilbert::TrendLine, second: false },
        "ht_trendmode" => K::Hilbert { line: Hilbert::TrendMode, second: false },
        "mama" => K::Hilbert { line: Hilbert::Mama { fast_limit: 0.5, slow_limit: 0.05 }, second: true },
        "kdj" => K::Kdj { period_rsv: 5, period_k: 3, period_d: 3, init: 50.0, line: raw::KdjLine::J },
        "macd" => K::Macd { fast: 3, slow: 6, signal: None, histogram: false },
        "macd_signal" => K::Macd { fast: 3, slow: 6, signal: Some(4), histogram: true },
        "stochrsi" => K::Stochastic { period: 3, stages: [MaStage::new(3, 0), None], rsi_period: Some(5) },
        "sar" => K::Sar { acceleration: 0.02, maximum: 0.2 },
        "sarext" => K::SarExt { start_value: 0.0, offset_on_reverse: 0.0, long: [0.02, 0.02, 0.2], short: [0.02, 0.02, 0.2] },
        "t3" => K::Tillson { period: 5, vfactor: 0.7 },
        "mass_index" => K::MassIndex { period: 5 },
        "trix" => K::Trix { period: 5 },
        "tsi" => K::Tsi { long: 6, short: 3 },
        _ => panic!("unmapped test kernel {name}"),
    };
    IndicatorCodec::new(kernel, options()).unwrap()
}

fn workspace() -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("indicator test", N);
    let slot = plan.push_workspace(0, 1 << 23);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    workspace
}

fn words(codec: &IndicatorCodec, state: &IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
}

fn advance(codec: &IndicatorCodec, state: &mut IndicatorState, row: usize, inputs: &[&[f64]], workspace: &AdmittedWorkspace) -> Option<f64> {
    let values = inputs.iter().map(|input| (!input[row].is_nan()).then_some(input[row])).collect::<Vec<_>>();
    super::unwrap_step(codec.advance_row(state, row, &values, Clock::Observations, workspace).unwrap())
}

fn state(name: &str, x: &[&[f64]]) {
    let kept = kept(x);
    let codec = codec(name);
    let reordered;
    let x = if name.starts_with("keltner_band") { reordered = [x[1], x[2], x[0]]; &reordered[..] } else { x };
    let input = columns(x);
    let input = input.iter().collect::<Vec<_>>();
    let workspace = workspace();
    let mut sequential = codec.start(0, &workspace).unwrap();
    for row in 0..N { advance(&codec, &mut sequential, row, x, &workspace); }
    let captured = codec.capture(&input, 0, 0..N, &workspace).unwrap();
    let endpoint = kept.last().copied();
    assert_eq!(captured.cursor().last_observation, endpoint, "{name}");
    assert_eq!(words(&codec, &captured), words(&codec, &sequential), "{name}");
    let encoded = words(&codec, &captured).into_iter().map(f64::from_bits).collect::<Vec<_>>();
    let restored = codec.restore(&encoded, &workspace).unwrap();
    assert_eq!(words(&codec, &restored), words(&codec, &captured), "{name}");
}

type Batch<'a> = &'a dyn Fn(&[Column]) -> Vec<f64>;

fn resume(name: &str, x: &[&[f64]], batch: Batch) {
    let (rows, compact) = reference_observations(x);
    let at = rows.partition_point(|&i| i < FROM);
    let compact_full = batch(&columns(&refs(&compact)));
    let prefix = [(-0.0f64).to_bits(), 0x7ff8_0000_0000_1234];
    let sink = || { prefix.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>() };
    let mut full = vec![f64::NAN; N - FROM];
    for (k, &v) in compact_full[at..].iter().enumerate() { full[rows[at + k] - FROM] = v; }
    let codec = codec(name);
    let workspace = workspace();
    let reordered;
    let x = if name.starts_with("keltner_band") { reordered = [x[1], x[2], x[0]]; &reordered[..] } else { x };
    let input = columns(x);
    let input = input.iter().collect::<Vec<_>>();
    let captured = codec.capture(&input, 0, 0..FROM, &workspace).unwrap();
    let encoded = words(&codec, &captured).into_iter().map(f64::from_bits).collect::<Vec<_>>();
    let mut restored = codec.restore(&encoded, &workspace).unwrap();
    let mut actual = sink();
    actual.extend((FROM..N).map(|row| advance(&codec, &mut restored, row, x, &workspace).unwrap_or(f64::NAN)));
    assert_eq!(actual[..2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), prefix, "{name}");
    assert_eq!(bits(&actual[2..]), bits(&full), "{name}: continuation");
    let after = codec.capture(&input, 0, 0..N, &workspace).unwrap();
    assert_eq!(words(&codec, &restored), words(&codec, &after), "{name}: terminal state");
}

fn step(name: &str, x: &[&[f64]], batch: Batch) {
    let (rows, compact) = reference_observations(x);
    let at = rows.partition_point(|&i| i < ROW);
    assert_eq!(rows[at], ROW, "{name}: the row must be complete");
    let compact_full = batch(&columns(&refs(&compact)));
    let expected = Some(compact_full[at]);
    assert!(expected.is_some_and(|value| !value.is_nan()), "{name}: a value to compare");
    let codec = codec(name);
    let workspace = workspace();
    let reordered;
    let x = if name.starts_with("keltner_band") { reordered = [x[1], x[2], x[0]]; &reordered[..] } else { x };
    let input = columns(x);
    let input = input.iter().collect::<Vec<_>>();
    let mut previous = codec.capture(&input, 0, 0..MISSING_ROW, &workspace).unwrap();
    let observed = previous.cursor().last_observation;
    assert_eq!(advance(&codec, &mut previous, MISSING_ROW, x, &workspace), None, "{name}");
    assert_eq!(previous.cursor().last_observation, observed, "{name}");
    let value = advance(&codec, &mut previous, ROW, x, &workspace);
    assert_eq!(value.map(f64::to_bits), expected.map(f64::to_bits), "{name}");
    let after = codec.capture(&input, 0, 0..ROW + 1, &workspace).unwrap();
    assert_eq!(words(&codec, &previous), words(&codec, &after), "{name}");
    if x.iter().any(|column| column[MISSING_CLOSE].is_nan()) {
        let mut previous = codec.capture(&input, 0, 0..MISSING_CLOSE, &workspace).unwrap();
        let expected = codec.capture_pass(&input, 0, 0..MISSING_CLOSE + 1, &[], &workspace).unwrap();
        let value = advance(&codec, &mut previous, MISSING_CLOSE, x, &workspace);
        assert_eq!(value.map(f64::to_bits), expected.values.is_valid(MISSING_CLOSE)
            .then(|| expected.values.get_f64(MISSING_CLOSE).to_bits()), "{name}");
        assert_eq!(words(&codec, &previous), expected.after.into_iter().map(f64::to_bits).collect::<Vec<_>>(), "{name}");
    }
}

#[test]
fn a_full_computation_is_the_raw_one_over_the_complete_rows() {
    let d = data();
    series("ad", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| {
            ind::ad(&x[0], &x[1], &x[2], &x[3], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("adosc", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| {
            ind::adosc(&x[0], &x[1], &x[2], &x[3], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("adx", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::adx(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("adxr", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::adxr(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("asi", &[&d.open[..], &d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::asi(&x[0], &x[1], &x[2], &x[3], 300.0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("atr", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::atr(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("cmo", &[&d.close[..]], &|x| {
            ind::cmo(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("crsi", &[&d.close[..]], &|x| {
            ind::crsi(&x[0], 3, 2, 20, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("dema", &[&d.close[..]], &|x| {
            ind::dema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("dx", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::dx(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("efi", &[&d.close[..], &d.volume[..]], &|x| {
            ind::efi(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ema", &[&d.close[..]], &|x| {
            crate::kernels::ema_seeded(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_dcperiod", &[&d.close[..]], &|x| {
            ind::ht_dcperiod(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_dcphase", &[&d.close[..]], &|x| {
            ind::ht_dcphase(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_phasor", &[&d.close[..]], &|x| {
            ind::ht_phasor(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_phasor_line", &[&d.close[..]], &|x| {
            ind::ht_phasor_line(&x[0], true, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_sine", &[&d.close[..]], &|x| {
            ind::ht_sine(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_trendline", &[&d.close[..]], &|x| {
            ind::ht_trendline(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ht_trendmode", &[&d.close[..]], &|x| {
            ind::ht_trendmode(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("kama", &[&d.close[..]], &|x| {
            ind::kama(&x[0], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("kcw", &[&d.close[..], &d.high[..], &d.low[..]], &|x| {
            ind::kcw(&x[0], &x[1], &x[2], 5, 5, 2.0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("kdj_d", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::kdj_d(&x[0], &x[1], &x[2], 5, 3, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("kdj_j", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::kdj_j(&x[0], &x[1], &x[2], 5, 3, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("kdj_k", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::kdj_k(&x[0], &x[1], &x[2], 5, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("keltner_band", &[&d.close[..], &d.high[..], &d.low[..]], &|x| {
            ind::keltner_band(&x[0], &x[1], &x[2], 5, 5, 2.0, true, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("macd", &[&d.close[..]], &|x| {
            ind::macd(&x[0], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("macd_histogram", &[&d.close[..]], &|x| {
            ind::macd_histogram(&x[0], 3, 6, 4, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("macd_signal", &[&d.close[..]], &|x| {
            ind::macd_signal(&x[0], 3, 6, 4, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("mama", &[&d.close[..]], &|x| {
            ind::mama(&x[0], 0.5, 0.05, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("mama_line", &[&d.close[..]], &|x| {
            ind::mama_line(&x[0], 0.5, 0.05, true, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("mass_index", &[&d.high[..], &d.low[..]], &|x| {
            ind::mass_index(&x[0], &x[1], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("minus_di", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::minus_di(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("minus_dm", &[&d.high[..], &d.low[..]], &|x| {
            ind::minus_dm(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("natr", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::natr(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("obv", &[&d.close[..], &d.volume[..]], &|x| {
            ind::obv(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("plus_di", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::plus_di(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("plus_dm", &[&d.high[..], &d.low[..]], &|x| {
            ind::plus_dm(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("pvt", &[&d.close[..], &d.volume[..]], &|x| {
            ind::pvt(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("rsi", &[&d.close[..]], &|x| {
            ind::rsi(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("sar", &[&d.high[..], &d.low[..]], &|x| {
            ind::sar(&x[0], &x[1], 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("sarext", &[&d.high[..], &d.low[..]], &|x| {
            ind::sarext(&x[0], &x[1], 0.0, 0.0,
        0.02, 0.02, 0.2, 0.02, 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("smma", &[&d.close[..]], &|x| {
            crate::kernels::wilder(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("stoch_momentum", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::stoch_momentum(&x[0], &x[1], &x[2], 5, 3, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("stoch_momentum_signal", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::stoch_momentum_signal(&x[0], &x[1], &x[2], 5, 3, 4, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("stochrsi_d_default_sma", &[&d.close[..]], &|x| {
            ind::stochrsi_d_default_sma(&x[0], 0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("stochrsi_fastk", &[&d.close[..]], &|x| {
            ind::stochrsi_fastk(&x[0], 5, 3, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("supertrend", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::supertrend(&x[0], &x[1], &x[2], 5, 2.0, false, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("t3", &[&d.close[..]], &|x| {
            ind::t3(&x[0], 5, 0.7, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("tema", &[&d.close[..]], &|x| {
            ind::tema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("trix", &[&d.close[..]], &|x| {
            ind::trix(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("tsi", &[&d.close[..]], &|x| {
            ind::tsi(&x[0], 6, 3, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("wad", &[&d.high[..], &d.low[..], &d.close[..]], &|x| {
            ind::wad(&x[0], &x[1], &x[2], options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
}

#[test]
fn a_state_describes_the_last_complete_row() {
    let d = data();
    state("ad_final_state", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]]);
    state("adosc_final_state", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]]);
    state("asi_final_state", &[&d.open[..], &d.high[..], &d.low[..], &d.close[..]]);
    state("atr_final_state", &[&d.high[..], &d.low[..], &d.close[..]]);
    state("cmo_final_state", &[&d.close[..]]);
    state("dema_final_state", &[&d.close[..]]);
    state("efi_final_state", &[&d.close[..], &d.volume[..]]);
    state("ema_final_state", &[&d.close[..]]);
    state("ht_core_state", &[&d.close[..]]);
    state("ht_dcphase_state", &[&d.close[..]]);
    state("ht_sine_state", &[&d.close[..]]);
    state("ht_trendline_state", &[&d.close[..]]);
    state("ht_trendmode_state", &[&d.close[..]]);
    state("kama_final_state", &[&d.close[..]]);
    state("kdj_final_state", &[&d.high[..], &d.low[..], &d.close[..]]);
    state("keltner_band_final_state", &[&d.close[..], &d.high[..], &d.low[..]]);
    state("macd_final_state", &[&d.close[..]]);
    state("macd_signal_final_state", &[&d.close[..]]);
    state("mama_state", &[&d.close[..]]);
    state("mass_index_final_state", &[&d.high[..], &d.low[..]]);
    state("obv_final_state", &[&d.close[..], &d.volume[..]]);
    state("rsi_final_state", &[&d.close[..]]);
    state("sar_final_state", &[&d.high[..], &d.low[..]]);
    state("sarext_final_state", &[&d.high[..], &d.low[..]]);
    state("smma_final_state", &[&d.close[..]]);
    state("stochrsi_final_state", &[&d.close[..]]);
    state("supertrend_final_state", &[&d.high[..], &d.low[..], &d.close[..]]);
    state("t3_final_state", &[&d.close[..]]);
    state("tema_final_state", &[&d.close[..]]);
    state("trix_final_state", &[&d.close[..]]);
    state("tsi_final_state", &[&d.close[..]]);
    state("wad_final_state", &[&d.high[..], &d.low[..], &d.close[..]]);
}

fn one(col: Column) -> Vec<f64> { col.flat().pop().unwrap() }

#[test]
fn a_resume_continues_over_the_complete_rows() {
    let d = data();
    resume("ad_resume", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| one(ind::ad(&x[0], &x[1], &x[2], &x[3], options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("adosc_resume", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| one(ind::adosc(&x[0], &x[1], &x[2], &x[3], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("asi_resume", &[&d.open[..], &d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::asi(&x[0], &x[1], &x[2], &x[3], 300.0, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("atr_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::atr(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("cmo_resume", &[&d.close[..]], &|x| one(ind::cmo(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("dema_resume", &[&d.close[..]], &|x| one(ind::dema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("efi_resume", &[&d.close[..], &d.volume[..]], &|x| one(ind::efi(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("ema_resume", &[&d.close[..]], &|x| one(crate::kernels::ema_seeded(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("ht_dcperiod_resume", &[&d.close[..]], &|x| one(ind::ht_dcperiod(&x[0], options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("ht_dcphase_resume", &[&d.close[..]], &|x| one(ind::ht_dcphase(&x[0], options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("ht_phasor_resume", &[&d.close[..]], &|x| one(ind::ht_phasor_line(&x[0], true, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("ht_sine_resume", &[&d.close[..]], &|x| one(ind::ht_sine(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().1));
    resume("ht_trendline_resume", &[&d.close[..]], &|x| one(ind::ht_trendline(&x[0], options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("ht_trendmode_resume", &[&d.close[..]], &|x| one(ind::ht_trendmode(&x[0], options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("kama_resume", &[&d.close[..]], &|x| one(ind::kama(&x[0], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("kdj_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::kdj_j(&x[0], &x[1], &x[2], 5, 3, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("keltner_band_resume", &[&d.close[..], &d.high[..], &d.low[..]], &|x| one(ind::keltner_band(&x[0], &x[1], &x[2], 5, 5, 2.0, true, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("macd_resume", &[&d.close[..]], &|x| one(ind::macd(&x[0], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("macd_signal_resume", &[&d.close[..]], &|x| one(ind::macd_histogram(&x[0], 3, 6, 4, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("mama_resume", &[&d.close[..]], &|x| one(ind::mama_line(&x[0], 0.5, 0.05, true, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("mass_index_resume", &[&d.high[..], &d.low[..]], &|x| one(ind::mass_index(&x[0], &x[1], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("natr_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::natr(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("obv_resume", &[&d.close[..], &d.volume[..]], &|x| one(ind::obv(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("rsi_resume", &[&d.close[..]], &|x| one(ind::rsi(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("sar_resume", &[&d.high[..], &d.low[..]], &|x| one(ind::sar(&x[0], &x[1], 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("sarext_resume", &[&d.high[..], &d.low[..]], &|x| one(ind::sarext(&x[0], &x[1], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("smma_resume", &[&d.close[..]], &|x| one(crate::kernels::wilder(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("stochrsi_resume", &[&d.close[..]], &|x| one(ind::stochrsi_d_sma(&x[0], 5, 3, 3, 0, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("supertrend_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::supertrend(&x[0], &x[1], &x[2], 5, 2.0, false, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("t3_resume", &[&d.close[..]], &|x| one(ind::t3(&x[0], 5, 0.7, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("tema_resume", &[&d.close[..]], &|x| one(ind::tema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("trix_resume", &[&d.close[..]], &|x| one(ind::trix(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("tsi_resume", &[&d.close[..]], &|x| one(ind::tsi(&x[0], 6, 3, options(), &mut MemoryBudget::host_default()).unwrap()));
    resume("wad_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::wad(&x[0], &x[1], &x[2], options(), &mut MemoryBudget::host_default()).unwrap()));
}

#[test]
fn a_single_row_resume_skips_a_missing_row() {
    let d = data();
    step("ad_resume_one", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| one(ind::ad(&x[0], &x[1], &x[2], &x[3], options(), &mut MemoryBudget::host_default()).unwrap()));
    step("atr_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::atr(&x[0], &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("cmo_resume_one", &[&d.close[..]], &|x| one(ind::cmo(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("dema_resume_one", &[&d.close[..]], &|x| one(ind::dema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("efi_resume_one", &[&d.close[..], &d.volume[..]], &|x| one(ind::efi(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("ema_resume_one", &[&d.close[..]], &|x| one(crate::kernels::ema_seeded(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("kama_resume_one", &[&d.close[..]], &|x| one(ind::kama(&x[0], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("keltner_band_resume_one", &[&d.close[..], &d.high[..], &d.low[..]], &|x| one(ind::keltner_band(&x[0], &x[1], &x[2], 5, 5, 2.0, true, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("macd_resume_one", &[&d.close[..]], &|x| one(ind::macd(&x[0], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("macd_signal_resume_one", &[&d.close[..]], &|x| one(ind::macd_histogram(&x[0], 3, 6, 4, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("mass_index_resume_one", &[&d.high[..], &d.low[..]], &|x| one(ind::mass_index(&x[0], &x[1], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("obv_resume_one", &[&d.close[..], &d.volume[..]], &|x| one(ind::obv(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap()));
    step("rsi_resume_one", &[&d.close[..]], &|x| one(ind::rsi(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("sar_resume_one", &[&d.high[..], &d.low[..]], &|x| one(ind::sar(&x[0], &x[1], 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("sarext_resume_one", &[&d.high[..], &d.low[..]], &|x| one(ind::sarext(&x[0], &x[1], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("smma_resume_one", &[&d.close[..]], &|x| one(crate::kernels::wilder(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("supertrend_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::supertrend(&x[0], &x[1], &x[2], 5, 2.0, false, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("t3_resume_one", &[&d.close[..]], &|x| one(ind::t3(&x[0], 5, 0.7, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("tema_resume_one", &[&d.close[..]], &|x| one(ind::tema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("trix_resume_one", &[&d.close[..]], &|x| one(ind::trix(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("tsi_resume_one", &[&d.close[..]], &|x| one(ind::tsi(&x[0], 6, 3, options(), &mut MemoryBudget::host_default()).unwrap()));
    step("wad_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x| one(ind::wad(&x[0], &x[1], &x[2], options(), &mut MemoryBudget::host_default()).unwrap()));
}


#[test]
fn the_recursive_kernels_run_on_the_complete_rows() {
    let d = data();
    let x = [&d.close[..]];
    series("wilder", &x, &|x| {
            kern::wilder(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ema_seeded", &x, &|x| {
            kern::ema_seeded(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ema_diff_seeded", &x, &|x| {
            kern::ema_diff_seeded(&x[0], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ewma_with_init", &x, &|x| {
            kern::ewma_with_init(&x[0], 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    series("ema_cascade", &x, &|x| {
            kern::ema_cascade::<3>(&x[0], 4, options(), &mut MemoryBudget::host_default()).unwrap().flat()
        });
    assert!(raw_kern::ema_cascade_final::<3>(&deleted(&x, &kept(&x))[0], 4).is_some());
    let both: Vec<f64> = d.close.iter().flat_map(|&v| [v, 0.0]).collect();
    let gathered: Vec<_> = both.iter().step_by(2).copied().collect();
    let evaluate = |values| {
        kern::wilder(&columns(&[values])[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat()
    };
    assert_eq!(bits(&evaluate(&gathered)[0]), bits(&evaluate(x[0])[0]));

    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(raw::MaStage::new(3, 3).unwrap()), options()).unwrap();
    let workspace = workspace();
    let mut before = codec.capture(&[&Column::f64(vec![1.0; 5])], 0, 0..5, &workspace).unwrap();
    let observed = before.cursor().last_observation;
    assert_eq!(codec.advance_row(&mut before, 5, &[None], Clock::Observations, &workspace).unwrap(), crate::resume::StepOutcome::Value(None));
    assert_eq!(before.cursor().last_observation, observed);
    let mut compact = codec.capture(&[&Column::f64(vec![1.0; 5])], 0, 0..5, &workspace).unwrap();
    assert_eq!(codec.advance_row(&mut before, 6, &[Some(3.0)], Clock::Observations, &workspace).unwrap(),
        codec.advance_row(&mut compact, 5, &[Some(3.0)], Clock::Observations, &workspace).unwrap());
    let three = std::num::NonZeroUsize::new(3).unwrap();
    let mut e = [1.0, 2.0];
    let mut r = [1.0, 2.0];
    for stage in &mut e {
        let input = if *stage == 1.0 { 3.0 } else { 2.0 };
        *stage = (input - *stage) * 0.5 + *stage;
    }
    raw_kern::ema_cascade_step(&mut r, 3.0, three);
    assert_eq!(e, r);
}
