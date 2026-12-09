//! Bit-level checks for NA observation, capture and continuation.
use volas_compute::indicators as ind;
use volas_compute::raw::indicators::KdjLine;
use volas_compute::kernels as kern;
use volas_compute::raw::{indicators as raw, kernels as raw_kern};
use volas_compute::{IndicatorCodec, IndicatorKernel, IndicatorState};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Clock, Column, IndicatorOptions, MaterializationPlan, MemoryBudget, Validity};

const N: usize = 400;
const FROM: usize = 300;
/// A complete row right after a row missing every input.
const ROW: usize = 304;
const MISSING_ROW: usize = 303;
/// A new row missing one input (`close`).
const MISSING_CLOSE: usize = 310;

struct Data {
    open: Vec<f64>,
    high: Vec<f64>,
    low: Vec<f64>,
    close: Vec<f64>,
    volume: Vec<f64>,
}

fn data() -> Data {
    let t = |i: usize| i as f64;
    let close: Vec<f64> = (0..N)
        .map(|i| 100.0 + 0.05 * t(i) + 6.0 * (t(i) * 0.3).sin() + 2.0 * (t(i) * 0.11).cos())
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
fn kept(x: &[&[f64]]) -> Vec<usize> {
    (0..x[0].len()).filter(|&i| x.iter().all(|c| !c[i].is_nan())).collect()
}

fn deleted(x: &[&[f64]], rows: &[usize]) -> Vec<Vec<f64>> {
    x.iter().map(|c| rows.iter().map(|&i| c[i]).collect()).collect()
}

fn reference_observations(x: &[&[f64]]) -> (Vec<usize>, Vec<Vec<f64>>) {
    let rows = kept(x);
    let compact = deleted(x, &rows);
    (rows, compact)
}

fn directional_reference(name: &str, x: &[&[f64]]) -> Option<Vec<f64>> {
    let line = name.split_once("_resume").map_or(name, |(line, _)| line);
    if !matches!(line, "adx" | "adxr" | "dx" | "plus_di" | "minus_di") { return None; }
    const PERIOD: usize = 5;
    let p = PERIOD as f64;
    let [high, low, close] = <[&[f64]; 3]>::try_from(x).unwrap();
    let mut sums = [0.0; 3];
    let mut dx = 0.0;
    let mut adx = 0.0;
    let mut ratings = Vec::new();
    let mut output = vec![f64::NAN; high.len()];

    // Wilder advances once for each pair of consecutive complete HLC bars.
    let bars = kept(x);
    for (i, pair) in bars.windows(2).enumerate() {
        let seen = i + 1;
        let [prior, row] = [pair[0], pair[1]];
        let up = high[row] - high[prior];
        let down = low[prior] - low[row];
        let range = (high[row] - low[row]).max((close[prior] - high[row]).abs()).max((close[prior] - low[row]).abs());
        let terms = [if up > 0.0 && up > down { up } else { 0.0 },
            if down > 0.0 && down > up { down } else { 0.0 }, range];
        for (sum, term) in sums.iter_mut().zip(terms) {
            *sum = if seen < PERIOD { *sum + term } else { *sum - *sum / p + term };
        }
        if seen < PERIOD { continue; }
        let [plus, minus, range] = sums;
        let [plus_di, minus_di] = [plus, minus].map(|movement| 100.0 * (movement / range));
        let total = plus_di + minus_di;
        let current_dx = (total >= 1e-14).then(|| 100.0 * ((minus_di - plus_di).abs() / total));
        dx = current_dx.unwrap_or(dx);
        let first_adx = 2 * PERIOD - 1;
        if seen <= first_adx {
            adx += current_dx.unwrap_or(0.0);
            if seen == first_adx { adx /= p; }
        } else if let Some(current_dx) = current_dx {
            adx = (adx * (p - 1.0) + current_dx) / p;
        }
        if seen >= first_adx { ratings.push(adx); }
        output[row] = match line {
            "plus_di" => plus_di,
            "minus_di" => minus_di,
            "dx" => dx,
            "adx" if seen >= first_adx => adx,
            "adxr" if ratings.len() >= PERIOD => (adx + ratings[ratings.len() - PERIOD]) / 2.0,
            _ => f64::NAN,
        };
    }
    Some(output)
}

fn channel_reference(name: &str, x: &[&[f64]]) -> Option<Vec<f64>> {
    let width = name == "kcw";
    if !width && !name.starts_with("keltner_band") { return None; }
    let [close, high, low] = <[&[f64]; 3]>::try_from(x).unwrap();
    let rows = kept(x);
    let compact = deleted(&[high, low, close], &rows);
    let atr = raw::atr(&compact[0], &compact[1], &compact[2], 5);
    let ema = raw::ema(&compact[2], 5);
    let mut values = vec![f64::NAN; close.len()];
    for ((row, atr), mid) in rows.into_iter().zip(atr).zip(ema) {
        values[row] = if width { raw::kcw_value(mid, atr, 2.0) } else { mid + 2.0 * atr };
    }
    Some(values)
}

fn swing_reference(name: &str, x: &[&[f64]]) -> Option<Vec<f64>> {
    if name != "asi" && !name.starts_with("asi_") { return None; }
    let [open, high, low, close] = <[&[f64]; 4]>::try_from(x).unwrap();
    let endpoints = kept(x);
    let mut values = vec![f64::NAN; close.len()];
    if let Some(&first) = endpoints.first() { values[first] = 0.0; }
    let mut total = 0.0;
    for pair in endpoints.windows(2) {
        let [prior, row] = [pair[0], pair[1]];
        let swing = raw::asi(
            &[open[prior], open[row]], &[0.0, high[row]], &[0.0, low[row]],
            &[close[prior], close[row]], 300.0,
        );
        total += swing[1];
        values[row] = total;
    }
    Some(values)
}

fn kdj_reference(name: &str, x: &[&[f64]]) -> Option<Vec<f64>> {
    if !name.starts_with("kdj_") { return None; }
    let [high, low, close] = <[&[f64]; 3]>::try_from(x).unwrap();
    let extremes = kept(x);
    let mut rows = Vec::new();
    let mut inputs = [Vec::new(), Vec::new(), Vec::new()];
    for (i, &row) in extremes.iter().enumerate() {
        let window = &extremes[(i + 1).saturating_sub(5)..=i];
        rows.push(row);
        inputs[0].push(window.iter().map(|&j| high[j]).fold(f64::NEG_INFINITY, f64::max));
        inputs[1].push(window.iter().map(|&j| low[j]).fold(f64::INFINITY, f64::min));
        inputs[2].push(close[row]);
    }
    let [high, low, prices] = inputs.each_ref().map(Vec::as_slice);
    let output = match name {
        "kdj_k" => raw::kdj_k(high, low, prices, 1, 3, 50.0),
        "kdj_d" => raw::kdj_d(high, low, prices, 1, 3, 3, 50.0),
        _ => raw::kdj_j(high, low, prices, 1, 3, 3, 50.0),
    };
    let mut values = vec![f64::NAN; close.len()];
    for (row, value) in rows.into_iter().zip(output) { values[row] = value; }
    Some(values)
}

fn momentum_reference(name: &str, x: &[&[f64]]) -> Option<Vec<f64>> {
    if !matches!(name, "stoch_momentum" | "stoch_momentum_signal") { return None; }
    let observed = kept(x);
    let extrema = deleted(&x[..2], &observed);
    let high = raw::hhv(&extrema[0], 5);
    let low = raw::llv(&extrema[1], 5);
    let mut rows = Vec::new();
    let mut values = [Vec::new(), Vec::new(), Vec::new()];
    for (i, row) in observed.into_iter().enumerate().skip(4) {
        rows.push(row);
        values[0].push(high[i]);
        values[1].push(low[i]);
        values[2].push(x[2][row]);
    }
    let result = if name == "stoch_momentum_signal" {
        raw::stoch_momentum_signal(&values[0], &values[1], &values[2], 1, 3, 4)
    } else {
        raw::stoch_momentum(&values[0], &values[1], &values[2], 1, 3)
    };
    let mut full = vec![f64::NAN; x[0].len()];
    for (row, value) in rows.into_iter().zip(result) { full[row] = value; }
    Some(full)
}

fn refs(x: &[Vec<f64>]) -> Vec<&[f64]> {
    x.iter().map(|c| c.as_slice()).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() }).collect()
}

trait Flat {
    fn flat(self) -> Vec<Vec<f64>>;
}

impl Flat for Vec<f64> {
    fn flat(self) -> Vec<Vec<f64>> { vec![self] }
}
impl Flat for (Vec<f64>, Vec<f64>) {
    fn flat(self) -> Vec<Vec<f64>> { vec![self.0, self.1] }
}
impl Flat for Option<Vec<f64>> {
    fn flat(self) -> Vec<Vec<f64>> { self.into_iter().collect() }
}
impl Flat for Column {
    fn flat(self) -> Vec<Vec<f64>> {
        vec![(0..self.len()).map(|row| if self.is_valid(row) { self.get_f64(row) } else { f64::NAN }).collect()]
    }
}
impl Flat for (Column, Column) {
    fn flat(self) -> Vec<Vec<f64>> { [self.0, self.1].into_iter().flat_map(Flat::flat).collect() }
}
impl Flat for Option<Column> {
    fn flat(self) -> Vec<Vec<f64>> { self.into_iter().flat_map(Flat::flat).collect() }
}

fn options() -> IndicatorOptions {
    IndicatorOptions { window_clock: Clock::Observations, ..IndicatorOptions::default() }
}

fn columns(data: &[&[f64]]) -> Vec<Column> {
    data.iter().map(|values| {
        Column::f64_with(values.to_vec(), Validity::from_valid_iter(values.len(), values.iter().map(|v| !v.is_nan())).unwrap()).unwrap()
    }).collect()
}

type Series<'a, T> = &'a dyn Fn(&[T]) -> Vec<Vec<f64>>;

type RawSeries<'a> = &'a dyn for<'b> Fn(&[&'b [f64]]) -> Vec<Vec<f64>>;

fn series(name: &str, x: &[&[f64]], typed: Series<'_, Column>, raw: RawSeries<'_>) {
    let (rows, compact) = reference_observations(x);
    let input = columns(x);
    let got = typed(&input);
    let want = raw(&refs(&compact));
    assert_eq!(got.len(), want.len(), "{name}");
    let compact_got = typed(&columns(&refs(&compact)));
    for ((g, w), c) in got.iter().zip(want).zip(compact_got) {
        assert_eq!(bits(&c), bits(&w), "{name}: contiguous arithmetic");
        let mut full = vec![f64::NAN; x[0].len()];
        for (&i, v) in rows.iter().zip(w) { full[i] = v; }
        if let Some(reference) = directional_reference(name, x).or_else(|| channel_reference(name, x))
            .or_else(|| swing_reference(name, x))
            .or_else(|| kdj_reference(name, x))
            .or_else(|| momentum_reference(name, x)) {
            full = reference;
        }
        assert_eq!(bits(g), bits(&full), "{name}: observation clock");
    }
}

fn codec(name: &str) -> Option<IndicatorCodec> {
    use raw::{CumulativeVolume as Volume, DirectionalLine as Direction, GainLossCodec as GainLoss,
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
        "mass_index" | "trix" | "tsi" | "ema_cascade" => return None,
        _ => panic!("unmapped test kernel {name}"),
    };
    Some(IndicatorCodec::new(kernel, options()).unwrap())
}

fn workspace() -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("indicator test", N);
    let slot = plan.push_workspace(0, 1 << 23);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

fn words(codec: &IndicatorCodec, state: &IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
}

fn advance(codec: &IndicatorCodec, state: &mut IndicatorState, row: usize, inputs: &[&[f64]], workspace: &AdmittedWorkspace) -> Option<f64> {
    let values = inputs.iter().map(|input| (!input[row].is_nan()).then_some(input[row])).collect::<Vec<_>>();
    codec.advance_row(state, row, &values, Clock::Observations, workspace).unwrap()
}

fn state(name: &str, x: &[&[f64]], raw: &dyn Fn(&[&[f64]]) -> String) {
    let kept = kept(x);
    let compact = deleted(x, &kept);
    let want = raw(&refs(&compact));
    assert!(!want.contains("None"), "{name}: no state to compare");
    let Some(codec) = codec(name) else { return; };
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

trait IntoOption {
    fn into_option(self) -> Option<Vec<f64>>;
}
impl IntoOption for Vec<f64> {
    fn into_option(self) -> Option<Vec<f64>> { Some(self) }
}
impl IntoOption for Option<Vec<f64>> {
    fn into_option(self) -> Option<Vec<f64>> { self }
}

type StateOf<'a> = &'a dyn Fn(&[&[f64]]) -> Option<Vec<f64>>;
type Resume<'a> = &'a dyn Fn(&[&[f64]], usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>;

fn resume(name: &str, x: &[&[f64]], state_of: StateOf, raw: Resume) {
    let (rows, compact) = reference_observations(x);
    let at = rows.partition_point(|&i| i < FROM);
    let head: Vec<&[f64]> = compact.iter().map(|c| &c[..at]).collect();
    let st = state_of(&head).unwrap_or_else(|| panic!("{name}: no state"));
    let prefix = [(-0.0f64).to_bits(), 0x7ff8_0000_0000_1234];
    let sink = || prefix.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>();
    let mut out = sink();
    let next = raw(&refs(&compact), at, &st, &mut out).unwrap_or_else(|| panic!("{name}: raw declined"));
    assert_eq!(out[..2].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), prefix, "{name}");
    let mut full = vec![f64::NAN; N - FROM];
    for (k, &v) in out[2..].iter().enumerate() { full[rows[at + k] - FROM] = v; }
    if let Some(reference) = directional_reference(name, x).or_else(|| channel_reference(name, x))
        .or_else(|| swing_reference(name, x)).or_else(|| kdj_reference(name, x)) {
        full.copy_from_slice(&reference[FROM..]);
    }
    if let Some(codec) = codec(name) {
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
    } else {
        assert_eq!(bits(&next), bits(&state_of(&refs(&compact)).unwrap()), "{name}: raw terminal state");
    }
    let before = out.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let end = raw(&refs(&compact), rows.len(), &next, &mut out).unwrap();
    assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before, "{name}");
    assert_eq!(bits(&end), bits(&next), "{name}");
}

type Step<'a> = &'a dyn Fn(&[&[f64]], usize, &[f64]) -> (Option<f64>, Vec<f64>);

fn step(name: &str, x: &[&[f64]], state_of: StateOf, raw: Step) {
    let (rows, compact) = reference_observations(x);
    let at = rows.partition_point(|&i| i < ROW);
    let head: Vec<&[f64]> = compact.iter().map(|c| &c[..at]).collect();
    let st = state_of(&head).unwrap_or_else(|| panic!("{name}: no state"));
    let upto: Vec<&[f64]> = compact.iter().map(|c| &c[..=at]).collect();
    assert_eq!(rows[at], ROW, "{name}: the row must be complete");
    let (expected, raw_next) = raw(&upto, at, &st);
    assert!(expected.is_some_and(|value| !value.is_nan()), "{name}: a value to compare");
    let expected = directional_reference(name, x).or_else(|| channel_reference(name, x))
        .map_or(expected, |reference| Some(reference[ROW]));
    let (outside, _) = raw(x, N, &st);
    assert_eq!(outside, None, "{name}: past the end");
    if let Some(codec) = codec(name) {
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
    } else {
        assert_eq!(bits(&raw_next), bits(&state_of(&upto).unwrap()), "{name}");
    }
}

#[test]
fn a_full_computation_is_the_raw_one_over_the_complete_rows() {
    let d = data();
    series("ad", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| ind::ad(&x[0],
        &x[1], &x[2], &x[3], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::ad(x[0], x[1], x[2], x[3]).flat());
    series("adosc", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x|
        ind::adosc(&x[0], &x[1], &x[2], &x[3], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::adosc(x[0], x[1], x[2],
        x[3], 3, 6).flat());
    series("adx", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::adx(&x[0], &x[1], &x[2],
        5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::adx(x[0], x[1], x[2], 5).flat());
    series("adxr", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::adxr(&x[0], &x[1],
        &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::adxr(x[0], x[1], x[2], 5).flat());
    series("asi", &[&d.open[..], &d.high[..], &d.low[..], &d.close[..]], &|x| ind::asi(&x[0],
        &x[1], &x[2], &x[3], 300.0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::asi(x[0], x[1], x[2], x[3],
        300.0).flat());
    series("atr", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::atr(&x[0], &x[1], &x[2],
        5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::atr(x[0], x[1], x[2], 5).flat());
    series("cmo", &[&d.close[..]], &|x| ind::cmo(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::cmo(x[0], 5).flat());
    series("crsi", &[&d.close[..]], &|x| ind::crsi(&x[0], 3, 2, 20, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::crsi(x[0], 3, 2, 20).flat());
    series("dema", &[&d.close[..]], &|x| ind::dema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::dema(x[0], 5).flat());
    series("dx", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::dx(&x[0], &x[1], &x[2],
        5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::dx(x[0], x[1], x[2], 5).flat());
    series("efi", &[&d.close[..], &d.volume[..]], &|x| ind::efi(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::efi(x[0], x[1], 5).flat());
    series("ema", &[&d.close[..]], &|x| ind::ema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::ema(x[0], 5).flat());
    series("ht_dcperiod", &[&d.close[..]], &|x| ind::ht_dcperiod(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::ht_dcperiod(x[0]).flat());
    series("ht_dcphase", &[&d.close[..]], &|x| ind::ht_dcphase(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::ht_dcphase(x[0]).flat());
    series("ht_phasor", &[&d.close[..]], &|x| ind::ht_phasor(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::ht_phasor(x[0]).flat());
    series("ht_phasor_line", &[&d.close[..]], &|x| ind::ht_phasor_line(&x[0], true, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::ht_phasor_line(x[0], true).flat());
    series("ht_sine", &[&d.close[..]], &|x| ind::ht_sine(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::ht_sine(x[0]).flat());
    series("ht_trendline", &[&d.close[..]], &|x| ind::ht_trendline(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::ht_trendline(x[0]).flat());
    series("ht_trendmode", &[&d.close[..]], &|x| ind::ht_trendmode(&x[0], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::ht_trendmode(x[0]).flat());
    series("kama", &[&d.close[..]], &|x| ind::kama(&x[0], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::kama(x[0], 5, 0).flat());
    series("kcw", &[&d.close[..], &d.high[..], &d.low[..]], &|x| ind::kcw(&x[0], &x[1], &x[2],
        5, 5, 2.0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::kcw(x[0], x[1], x[2], 5, 5, 2.0).flat());
    series("kdj_d", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::kdj_d(&x[0], &x[1],
        &x[2], 5, 3, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::kdj_d(x[0], x[1], x[2], 5, 3, 3,
        50.0).flat());
    series("kdj_j", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::kdj_j(&x[0], &x[1],
        &x[2], 5, 3, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::kdj_j(x[0], x[1], x[2], 5, 3, 3,
        50.0).flat());
    series("kdj_k", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::kdj_k(&x[0], &x[1],
        &x[2], 5, 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::kdj_k(x[0], x[1], x[2], 5, 3, 50.0).flat());
    series("keltner_band", &[&d.close[..], &d.high[..], &d.low[..]], &|x|
        ind::keltner_band(&x[0], &x[1], &x[2], 5, 5, 2.0, true, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::keltner_band(x[0], x[1], x[2], 5, 5, 2.0, true).flat());
    series("macd", &[&d.close[..]], &|x| ind::macd(&x[0], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::macd(x[0],
        3, 6).flat());
    series("macd_histogram", &[&d.close[..]], &|x| ind::macd_histogram(&x[0], 3, 6,
        4, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::macd_histogram(x[0], 3, 6, 4).flat());
    series("macd_signal", &[&d.close[..]], &|x| ind::macd_signal(&x[0], 3, 6, 4, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::macd_signal(x[0], 3, 6, 4).flat());
    series("mama", &[&d.close[..]], &|x| ind::mama(&x[0], 0.5, 0.05, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::mama(x[0], 0.5, 0.05).flat());
    series("mama_line", &[&d.close[..]], &|x| ind::mama_line(&x[0], 0.5, 0.05, true, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::mama_line(x[0], 0.5, 0.05, true).flat());
    series("mass_index", &[&d.high[..], &d.low[..]], &|x| ind::mass_index(&x[0], &x[1], 5, 0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::mass_index(x[0], x[1], 5, 0).flat());
    series("minus_di", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::minus_di(&x[0],
        &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::minus_di(x[0], x[1], x[2], 5).flat());
    series("minus_dm", &[&d.high[..], &d.low[..]], &|x| ind::minus_dm(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::minus_dm(x[0], x[1], 5).flat());
    series("natr", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::natr(&x[0], &x[1],
        &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::natr(x[0], x[1], x[2], 5).flat());
    series("nvi", &[&d.close[..], &d.volume[..]], &|x| ind::nvi(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::nvi(x[0], x[1]).flat());
    series("obv", &[&d.close[..], &d.volume[..]], &|x| ind::obv(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::obv(x[0], x[1]).flat());
    series("plus_di", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::plus_di(&x[0],
        &x[1], &x[2], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::plus_di(x[0], x[1], x[2], 5).flat());
    series("plus_dm", &[&d.high[..], &d.low[..]], &|x| ind::plus_dm(&x[0], &x[1], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::plus_dm(x[0], x[1], 5).flat());
    series("pvi", &[&d.close[..], &d.volume[..]], &|x| ind::pvi(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::pvi(x[0], x[1]).flat());
    series("pvt", &[&d.close[..], &d.volume[..]], &|x| ind::pvt(&x[0], &x[1], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::pvt(x[0], x[1]).flat());
    series("rsi", &[&d.close[..]], &|x| ind::rsi(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::rsi(x[0], 5).flat());
    series("sar", &[&d.high[..], &d.low[..]], &|x| ind::sar(&x[0], &x[1], 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::sar(x[0], x[1], 0.02, 0.2).flat());
    series("sarext", &[&d.high[..], &d.low[..]], &|x| ind::sarext(&x[0], &x[1], 0.0, 0.0,
        0.02, 0.02, 0.2, 0.02, 0.02, 0.2, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::sarext(x[0], x[1], 0.0, 0.0,
        0.02, 0.02, 0.2, 0.02, 0.02, 0.2).flat());
    series("smma", &[&d.close[..]], &|x| ind::smma(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::smma(x[0], 5).flat());
    series("stoch_momentum", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        ind::stoch_momentum(&x[0], &x[1], &x[2], 5, 3, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::stoch_momentum(x[0],
        x[1], x[2], 5, 3).flat());
    series("stoch_momentum_signal", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        ind::stoch_momentum_signal(&x[0], &x[1], &x[2], 5, 3, 4, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::stoch_momentum_signal(x[0], x[1], x[2], 5, 3, 4).flat());
    series("stochrsi_d_default_sma", &[&d.close[..]], &|x|
        ind::stochrsi_d_default_sma(&x[0], 0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x|
        raw::stochrsi_d_default_sma(x[0], 0).flat());
    series("stochrsi_fastk", &[&d.close[..]], &|x| ind::stochrsi_fastk(&x[0], 5, 3, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::stochrsi_fastk(x[0], 5, 3).flat());
    series("supertrend", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        ind::supertrend(&x[0], &x[1], &x[2], 5, 2.0, false, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::supertrend(x[0],
        x[1], x[2], 5, 2.0, false).flat());
    series("t3", &[&d.close[..]], &|x| ind::t3(&x[0], 5, 0.7, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::t3(x[0], 5,
        0.7).flat());
    series("tema", &[&d.close[..]], &|x| ind::tema(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::tema(x[0], 5).flat());
    series("trix", &[&d.close[..]], &|x| ind::trix(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::trix(x[0], 5).flat());
    series("tsi", &[&d.close[..]], &|x| ind::tsi(&x[0], 6, 3, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::tsi(x[0], 6,
        3).flat());
    series("wad", &[&d.high[..], &d.low[..], &d.close[..]], &|x| ind::wad(&x[0], &x[1],
        &x[2], options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw::wad(x[0], x[1], x[2]).flat());
}

#[test]
fn a_state_describes_the_last_complete_row() {
    let d = data();
    state("ad_final_state", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x| format!("{:?}",
        raw::ad_final_state(x[0], x[1], x[2], x[3])));
    state("adosc_final_state", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x|
        format!("{:?}", raw::adosc_final_state(x[0], x[1], x[2], x[3], 3, 6)));
    state("adx_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::adx_final_state(x[0], x[1], x[2], 5)));
    state("adxr_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::adxr_final_state(x[0], x[1], x[2], 5)));
    state("asi_final_state", &[&d.open[..], &d.high[..], &d.low[..], &d.close[..]], &|x|
        format!("{:?}", raw::asi_final_state(x[0], x[1], x[2], x[3], 300.0)));
    state("atr_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::atr_final_state(x[0], x[1], x[2], 5)));
    state("cmo_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::cmo_final_state(x[0],
        5)));
    state("dema_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::dema_final_state(x[0],
        5)));
    state("dx_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::dx_final_state(x[0], x[1], x[2], 5)));
    state("efi_final_state", &[&d.close[..], &d.volume[..]], &|x| format!("{:?}",
        raw::efi_final_state(x[0], x[1], 5)));
    state("ema_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::ema_final_state(x[0],
        5)));
    state("ht_core_state", &[&d.close[..]], &|x| format!("{:?}", raw::ht_core_state(x[0])));
    state("ht_dcphase_state", &[&d.close[..]], &|x| format!("{:?}", raw::ht_dcphase_state(x[0])));
    state("ht_sine_state", &[&d.close[..]], &|x| format!("{:?}", raw::ht_sine_state(x[0])));
    state("ht_trendline_state", &[&d.close[..]], &|x| format!("{:?}",
        raw::ht_trendline_state(x[0])));
    state("ht_trendmode_state", &[&d.close[..]], &|x| format!("{:?}",
        raw::ht_trendmode_state(x[0])));
    state("kama_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::kama_final_state(
        x[0],
        5,
        0,
        )));
    state("kdj_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::kdj_final_state(x[0], x[1], x[2], 5, 3, 3, 50.0, true)));
    state("keltner_band_final_state", &[&d.close[..], &d.high[..], &d.low[..]], &|x|
        format!("{:?}", raw::keltner_band_final_state(x[0], x[1], x[2], 5, 5)));
    state("macd_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::macd_final_state(x[0],
        3, 6)));
    state("macd_signal_final_state", &[&d.close[..]], &|x| format!("{:?}",
        raw::macd_signal_final_state(x[0], 3, 6, 4)));
    state("mama_state", &[&d.close[..]], &|x| format!("{:?}", raw::mama_state(x[0], 0.5, 0.05)));
    state("mass_index_final_state", &[&d.high[..], &d.low[..]], &|x| format!("{:?}",
        raw::mass_index_final_state(x[0], x[1], 5, 0)));
    state("minus_di_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        format!("{:?}", raw::minus_di_final_state(x[0], x[1], x[2], 5)));
    state("minus_dm_final_state", &[&d.high[..], &d.low[..]], &|x| format!("{:?}",
        raw::minus_dm_final_state(x[0], x[1], 5)));
    state("nvi_final_state", &[&d.close[..], &d.volume[..]], &|x| format!("{:?}", raw::nvi_final_state(x[0],
        x[1])));
    state("obv_final_state", &[&d.close[..], &d.volume[..]], &|x| format!("{:?}", raw::obv_final_state(x[0],
        x[1])));
    state("plus_di_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::plus_di_final_state(x[0], x[1], x[2], 5)));
    state("plus_dm_final_state", &[&d.high[..], &d.low[..]], &|x| format!("{:?}",
        raw::plus_dm_final_state(x[0], x[1], 5)));
    state("pvi_final_state", &[&d.close[..], &d.volume[..]], &|x| format!("{:?}", raw::pvi_final_state(x[0],
        x[1])));
    state("pvt_final_state", &[&d.close[..], &d.volume[..]], &|x| format!("{:?}", raw::pvt_final_state(x[0],
        x[1])));
    state("rsi_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::rsi_final_state(x[0],
        5)));
    state("sar_final_state", &[&d.high[..], &d.low[..]], &|x| format!("{:?}",
        raw::sar_final_state(x[0], x[1], 0.02, 0.2)));
    state("sarext_final_state", &[&d.high[..], &d.low[..]], &|x| format!("{:?}", raw::sarext_final_state(x[0], x[1], 0.0, 0.0, 0.02, 0.02, 0.2,
        0.02, 0.02, 0.2)));
    state("smma_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::smma_final_state(x[0],
        5)));
    state("stochrsi_final_state", &[&d.close[..]], &|x| format!("{:?}",
        raw::stochrsi_final_state(x[0], 5, 3, true, 3, 0, 0)));
    state("supertrend_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        format!("{:?}", raw::supertrend_final_state(x[0], x[1], x[2], 5, 2.0)));
    state("t3_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::t3_final_state(x[0], 5)));
    state("tema_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::tema_final_state(x[0],
        5)));
    state("trix_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::trix_final_state(x[0],
        5)));
    state("tsi_final_state", &[&d.close[..]], &|x| format!("{:?}", raw::tsi_final_state(x[0],
        6, 3)));
    state("wad_final_state", &[&d.high[..], &d.low[..], &d.close[..]], &|x| format!("{:?}",
        raw::wad_final_state(x[0], x[1], x[2])));
}

#[test]
fn a_resume_continues_over_the_complete_rows() {
    let d = data();
    resume("ad_resume", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x|
        raw::ad_final_state(x[0], x[1], x[2], x[3]), &|x, from, st, out| raw::ad_resume(x[0], x[1],
        x[2], x[3], from, st.try_into().unwrap(), out).into_option());
    resume("adosc_resume", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x|
        raw::adosc_final_state(x[0], x[1], x[2], x[3], 3, 6), &|x, from, st, out| raw::adosc_resume(x[0], x[1], x[2], x[3], 3, 6, from, st, out).into_option());
    resume("adx_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::adx_final_state(x[0], x[1], x[2], 5), &|x, from, st, out| raw::adx_resume(x[0], x[1],
        x[2], 5, from, st, out).into_option());
    resume("adxr_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::adxr_final_state(x[0], x[1], x[2], 5), &|x, from, st, out| raw::adxr_resume(x[0], x[1],
        x[2], 5, from, st, out).into_option());
    resume("asi_resume", &[&d.open[..], &d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::asi_final_state(x[0], x[1], x[2], x[3], 300.0), &|x, from, st, out| raw::asi_resume(x[0], x[1], x[2], x[3], 300.0, from, st.try_into().unwrap(), out).into_option());
    resume("atr_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::atr_final_state(x[0], x[1], x[2], 5), &|x, from, st, out| raw::atr_resume(x[0], x[1],
        x[2], 5, from, st, out).into_option());
    resume("cmo_resume", &[&d.close[..]], &|x| raw::cmo_final_state(x[0], 5), &|x, from, st, out|
        raw::cmo_resume(x[0], 5, from, st, out).into_option());
    resume("dema_resume", &[&d.close[..]], &|x| raw::dema_final_state(x[0], 5), &|x, from, st, out|
        raw::dema_resume(x[0], 5, from, st.try_into().unwrap(), out).into_option());
    resume("dx_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::dx_final_state(x[0], x[1], x[2], 5), &|x, from, st, out| raw::dx_resume(x[0], x[1], x[2], 5,
        from, st, out).into_option());
    resume("efi_resume", &[&d.close[..], &d.volume[..]], &|x| raw::efi_final_state(x[0],
        x[1], 5), &|x, from, st, out| raw::efi_resume(x[0], x[1], 5, from, st.try_into().unwrap(), out).into_option());
    resume("ema_resume", &[&d.close[..]], &|x| raw::ema_final_state(x[0], 5), &|x, from, st, out|
        raw::ema_resume(x[0], 5, from, st, out).into_option());
    resume("ht_dcperiod_resume", &[&d.close[..]], &|x| raw::ht_core_state(x[0]), &|x, from, st, out|
        raw::ht_dcperiod_resume(x[0], from, st, out).into_option());
    resume("ht_dcphase_resume", &[&d.close[..]], &|x| raw::ht_dcphase_state(x[0]), &|x, from, st, out|
        raw::ht_dcphase_resume(x[0], from, st, out).into_option());
    resume("ht_phasor_resume", &[&d.close[..]], &|x| raw::ht_core_state(x[0]), &|x, from, st, out|
        raw::ht_phasor_resume(x[0], true, from, st, out).into_option());
    resume("ht_sine_resume", &[&d.close[..]], &|x| raw::ht_sine_state(x[0]), &|x, from, st, out|
        raw::ht_sine_resume(x[0], true, from, st, out).into_option());
    resume("ht_trendline_resume", &[&d.close[..]], &|x| raw::ht_trendline_state(x[0]), &|x, from, st, out|
        raw::ht_trendline_resume(x[0], from, st, out).into_option());
    resume("ht_trendmode_resume", &[&d.close[..]], &|x| raw::ht_trendmode_state(x[0]), &|x, from, st, out|
        raw::ht_trendmode_resume(x[0], from, st, out).into_option());
    resume("kama_resume", &[&d.close[..]], &|x| raw::kama_final_state(x[0], 5, 0), &|x, from, st, out|
        raw::kama_resume(x[0], 5, from, st, out).into_option());
    resume("kdj_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::kdj_final_state(x[0], x[1], x[2], 5, 3, 3, 50.0, true), &|x, from, st, out| raw::kdj_resume(x[0], x[1], x[2], 5, 3, 3, KdjLine::J, from,
        st, out).into_option());
    resume("keltner_band_resume", &[&d.close[..], &d.high[..], &d.low[..]], &|x|
        raw::keltner_band_final_state(x[0], x[1], x[2], 5, 5), &|x, from, st, out| raw::keltner_band_resume(x[0], x[1], x[2], 5, 5, 2.0, true, from,
        st, out).into_option());
    resume("macd_resume", &[&d.close[..]], &|x| raw::macd_final_state(x[0], 3, 6), &|x, from, st, out|
        raw::macd_resume(x[0], 3, 6, from, st.try_into().unwrap(), out).into_option());
    resume("macd_signal_resume", &[&d.close[..]], &|x| raw::macd_signal_final_state(x[0], 3,
        6, 4), &|x, from, st, out| raw::macd_signal_resume(x[0], 3, 6, 4, true, from,
        st.try_into().unwrap(), out).into_option());
    resume("mama_resume", &[&d.close[..]], &|x| raw::mama_state(x[0], 0.5, 0.05), &|x, from, st, out|
        raw::mama_resume(x[0], 0.5, 0.05, true, from, st, out).into_option());
    resume("mass_index_resume", &[&d.high[..], &d.low[..]], &|x|
        raw::mass_index_final_state(x[0], x[1], 5, 0), &|x, from, st, out|
        raw::mass_index_resume(x[0], x[1], 5, from, st, out).into_option());
    resume("minus_di_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::minus_di_final_state(x[0], x[1], x[2], 5), &|x, from, st, out|
        raw::minus_di_resume(x[0], x[1], x[2], 5, from, st, out).into_option());
    resume("minus_dm_resume", &[&d.high[..], &d.low[..]], &|x|
        raw::minus_dm_final_state(x[0], x[1], 5), &|x, from, st, out| raw::minus_dm_resume(x[0], x[1], 5,
        from, st, out).into_option());
    resume("natr_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::natr_final_state(x[0], x[1], x[2], 5), &|x, from, st, out| raw::natr_resume(x[0], x[1],
        x[2], 5, from, st, out).into_option());
    resume("nvi_resume", &[&d.close[..], &d.volume[..]], &|x| raw::nvi_final_state(x[0],
        x[1]), &|x, from, st, out| raw::nvi_resume(x[0], x[1], from, st.try_into().unwrap(), out).into_option());
    resume("obv_resume", &[&d.close[..], &d.volume[..]], &|x| raw::obv_final_state(x[0],
        x[1]), &|x, from, st, out| raw::obv_resume(x[0], x[1], from, st.try_into().unwrap(), out).into_option());
    resume("plus_di_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::plus_di_final_state(x[0], x[1], x[2], 5), &|x, from, st, out|
        raw::plus_di_resume(x[0], x[1], x[2], 5, from, st, out).into_option());
    resume("plus_dm_resume", &[&d.high[..], &d.low[..]], &|x| raw::plus_dm_final_state(x[0],
        x[1], 5), &|x, from, st, out| raw::plus_dm_resume(x[0], x[1], 5, from, st, out).into_option());
    resume("pvi_resume", &[&d.close[..], &d.volume[..]], &|x| raw::pvi_final_state(x[0],
        x[1]), &|x, from, st, out| raw::pvi_resume(x[0], x[1], from, st.try_into().unwrap(), out).into_option());
    resume("pvt_resume", &[&d.close[..], &d.volume[..]], &|x| raw::pvt_final_state(x[0],
        x[1]), &|x, from, st, out| raw::pvt_resume(x[0], x[1], from, st.try_into().unwrap(), out).into_option());
    resume("rsi_resume", &[&d.close[..]], &|x| raw::rsi_final_state(x[0], 5), &|x, from, st, out|
        raw::rsi_resume(x[0], 5, from, st, out).into_option());
    resume("sar_resume", &[&d.high[..], &d.low[..]], &|x| raw::sar_final_state(x[0], x[1],
        0.02, 0.2), &|x, from, st, out| raw::sar_resume(x[0], x[1], 0.02, 0.2, from,
        st, out).into_option());
    resume("sarext_resume", &[&d.high[..], &d.low[..]], &|x| raw::sarext_final_state(x[0],
        x[1], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2), &|x, from, st, out| raw::sarext_resume(x[0], x[1], 0.0, 0.02, 0.02,
        0.2, 0.02, 0.02, 0.2, from, st, out).into_option());
    resume("smma_resume", &[&d.close[..]], &|x| raw::smma_final_state(x[0], 5), &|x, from, st, out|
        raw::smma_resume(x[0], 5, from, st, out).into_option());
    resume("stochrsi_resume", &[&d.close[..]], &|x| raw::stochrsi_final_state(x[0], 5, 3, true, 3, 0, 0), &|x, from, st, out| raw::stochrsi_resume(x[0], 5, 3, true, 3, 0, from,
        st, out).into_option());
    resume("supertrend_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::supertrend_final_state(x[0], x[1], x[2], 5, 2.0), &|x, from, st, out| raw::supertrend_resume(x[0], x[1], x[2], 5, 2.0, false, from,
        st, out).into_option());
    resume("t3_resume", &[&d.close[..]], &|x| raw::t3_final_state(x[0], 5), &|x, from, st, out|
        raw::t3_resume(x[0], 5, 0.7, from, st.try_into().unwrap(), out).into_option());
    resume("tema_resume", &[&d.close[..]], &|x| raw::tema_final_state(x[0], 5), &|x, from, st, out|
        raw::tema_resume(x[0], 5, from, st.try_into().unwrap(), out).into_option());
    resume("trix_resume", &[&d.close[..]], &|x| raw::trix_final_state(x[0], 5), &|x, from, st, out|
        raw::trix_resume(x[0], 5, from, st.try_into().unwrap(), out).into_option());
    resume("tsi_resume", &[&d.close[..]], &|x| raw::tsi_final_state(x[0], 6, 3), &|x, from, st, out|
        raw::tsi_resume(x[0], 6, 3, from, st.try_into().unwrap(), out).into_option());
    resume("wad_resume", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::wad_final_state(x[0], x[1], x[2]), &|x, from, st, out| raw::wad_resume(x[0], x[1], x[2],
        from, st.try_into().unwrap(), out).into_option());
}

#[test]
fn a_single_row_resume_skips_a_missing_row() {
    let d = data();
    step("ad_resume_one", &[&d.high[..], &d.low[..], &d.close[..], &d.volume[..]], &|x|
        raw::ad_final_state(x[0], x[1], x[2], x[3]), &|x, row, st| one(st, |n| raw::ad_resume_one(x[0], x[1], x[2], x[3], row, st, n)));
    step("adx_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::adx_final_state(x[0], x[1], x[2], 5), &|x, row, st| one(st, |n| raw::adx_resume_one(x[0], x[1], x[2], 5, row, st, n)));
    step("adxr_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::adxr_final_state(x[0], x[1], x[2], 5), &|x, row, st| one(st, |n| raw::adxr_resume_one(x[0], x[1], x[2], 5, row, st, n)));
    step("atr_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::atr_final_state(x[0], x[1], x[2], 5), &|x, row, st| one(st, |n| raw::atr_resume_one(x[0], x[1], x[2], 5, row, st, n)));
    step("cmo_resume_one", &[&d.close[..]], &|x| raw::cmo_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::cmo_resume_one(x[0], 5, row, st, n)));
    step("dema_resume_one", &[&d.close[..]], &|x| raw::dema_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::dema_resume_one(x[0], 5, row, st, n)));
    step("dx_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::dx_final_state(x[0], x[1], x[2], 5), &|x, row, st| one(st, |n| raw::dx_resume_one(x[0], x[1], x[2], 5, row, st, n)));
    step("efi_resume_one", &[&d.close[..], &d.volume[..]], &|x| raw::efi_final_state(x[0],
        x[1], 5), &|x, row, st| one(st, |n| raw::efi_resume_one(x[0], x[1], 5, row, st, n)));
    step("ema_resume_one", &[&d.close[..]], &|x| raw::ema_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::ema_resume_one(x[0], 5, row, st, n)));
    step("kama_resume_one", &[&d.close[..]], &|x| raw::kama_final_state(x[0], 5, 0), &|x, row, st|
        one(st, |n| raw::kama_resume_one(x[0], 5, row, st, n)));
    step("keltner_band_resume_one", &[&d.close[..], &d.high[..], &d.low[..]], &|x|
        raw::keltner_band_final_state(x[0], x[1], x[2], 5, 5), &|x, row,
        st| one(st, |n| raw::keltner_band_resume_one(x[0], x[1], x[2], 5, 5, 2.0, true,
        row, st, n)));
    step("macd_resume_one", &[&d.close[..]], &|x| raw::macd_final_state(x[0], 3, 6), &|x, row, st|
        one(st, |n| raw::macd_resume_one(x[0], 3, 6, row, st, n)));
    step("macd_signal_resume_one", &[&d.close[..]], &|x| raw::macd_signal_final_state(x[0],
        3, 6, 4), &|x, row, st| one(st, |n| raw::macd_signal_resume_one(x[0], 3,
        6, 4, true, row, st, n)));
    step("mass_index_resume_one", &[&d.high[..], &d.low[..]], &|x|
        raw::mass_index_final_state(x[0], x[1], 5, 0), &|x, row, st| one(st, |n| raw::mass_index_resume_one(x[0], x[1], 5, row, st, n)));
    step("minus_di_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::minus_di_final_state(x[0], x[1], x[2], 5), &|x, row, st|
        one(st, |n| raw::minus_di_resume_one(x[0], x[1], x[2], 5, row, st, n)));
    step("minus_dm_resume_one", &[&d.high[..], &d.low[..]], &|x|
        raw::minus_dm_final_state(x[0], x[1], 5), &|x, row, st| one(st, |n| raw::minus_dm_resume_one(x[0], x[1], 5, row, st, n)));
    step("nvi_resume_one", &[&d.close[..], &d.volume[..]], &|x| raw::nvi_final_state(x[0],
        x[1]), &|x,
        row, st| one(st, |n| raw::nvi_resume_one(x[0], x[1], row, st, n)));
    step("obv_resume_one", &[&d.close[..], &d.volume[..]], &|x| raw::obv_final_state(x[0],
        x[1]), &|x,
        row, st| one(st, |n| raw::obv_resume_one(x[0], x[1], row, st, n)));
    step("plus_di_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::plus_di_final_state(x[0], x[1], x[2], 5), &|x, row, st|
        one(st, |n| raw::plus_di_resume_one(x[0], x[1], x[2], 5, row, st, n)));
    step("plus_dm_resume_one", &[&d.high[..], &d.low[..]], &|x|
        raw::plus_dm_final_state(x[0], x[1], 5), &|x, row, st| one(st, |n| raw::plus_dm_resume_one(x[0], x[1], 5, row, st, n)));
    step("pvi_resume_one", &[&d.close[..], &d.volume[..]], &|x| raw::pvi_final_state(x[0],
        x[1]), &|x,
        row, st| one(st, |n| raw::pvi_resume_one(x[0], x[1], row, st, n)));
    step("pvt_resume_one", &[&d.close[..], &d.volume[..]], &|x| raw::pvt_final_state(x[0],
        x[1]), &|x,
        row, st| one(st, |n| raw::pvt_resume_one(x[0], x[1], row, st, n)));
    step("rsi_resume_one", &[&d.close[..]], &|x| raw::rsi_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::rsi_resume_one(x[0], 5, row, st, n)));
    step("sar_resume_one", &[&d.high[..], &d.low[..]], &|x| raw::sar_final_state(x[0], x[1],
        0.02, 0.2), &|x, row, st| one(st, |n| raw::sar_resume_one(x[0], x[1], 0.02, 0.2, row, st, n)));
    step("sarext_resume_one", &[&d.high[..], &d.low[..]], &|x| raw::sarext_final_state(x[0],
        x[1], 0.0, 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2), &|x, row, st| one(st, |n| raw::sarext_resume_one(x[0], x[1], 0.0, 0.02, 0.02, 0.2, 0.02, 0.02, 0.2, row, st, n)));
    step("smma_resume_one", &[&d.close[..]], &|x| raw::smma_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::smma_resume_one(x[0], 5, row, st, n)));
    step("supertrend_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::supertrend_final_state(x[0], x[1], x[2], 5, 2.0), &|x, row, st|
        one(st, |n| raw::supertrend_resume_one(x[0], x[1], x[2], 5, 2.0, false, row,
        st, n)));
    step("t3_resume_one", &[&d.close[..]], &|x| raw::t3_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::t3_resume_one(x[0], 5, 0.7, row, st, n)));
    step("tema_resume_one", &[&d.close[..]], &|x| raw::tema_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::tema_resume_one(x[0], 5, row, st, n)));
    step("trix_resume_one", &[&d.close[..]], &|x| raw::trix_final_state(x[0], 5), &|x, row, st|
        one(st, |n| raw::trix_resume_one(x[0], 5, row, st, n)));
    step("tsi_resume_one", &[&d.close[..]], &|x| raw::tsi_final_state(x[0], 6, 3), &|x, row, st|
        one(st, |n| raw::tsi_resume_one(x[0], 6, 3, row, st, n)));
    step("wad_resume_one", &[&d.high[..], &d.low[..], &d.close[..]], &|x|
        raw::wad_final_state(x[0], x[1], x[2]), &|x, row, st| one(st, |n| raw::wad_resume_one(x[0], x[1], x[2], row, st, n)));
}

fn one(st: &[f64], f: impl FnOnce(&mut [f64]) -> Option<f64>) -> (Option<f64>, Vec<f64>) {
    let mut next = vec![0.0; st.len()];
    let v = f(&mut next);
    (v, next)
}


#[test]
fn the_recursive_kernels_run_on_the_complete_rows() {
    let d = data();
    let x = [&d.close[..]];
    series("wilder", &x, &|x| kern::wilder(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| raw_kern::wilder(x[0], 5).flat());
    series("ema_seeded", &x, &|x| kern::ema_seeded(&x[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| {
        raw_kern::ema_seeded(x[0], 5).flat()
    });
    series("ema_diff_seeded", &x, &|x| kern::ema_diff_seeded(&x[0], 3, 6, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| {
        raw_kern::ema_diff_seeded(x[0], 3, 6).flat()
    });
    series("ewma_with_init", &x, &|x| kern::ewma_with_init(&x[0], 3, 50.0, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| {
        raw_kern::ewma_with_init(x[0], 3, 50.0).flat()
    });
    series("ema_cascade", &x, &|x| kern::ema_cascade::<3>(&x[0], 4, options(), &mut MemoryBudget::host_default()).unwrap().flat(), &|x| {
        raw_kern::ema_cascade::<3>(x[0], 4).flat()
    });
    state("ema_cascade_final", &x, &|x| format!("{:?}", raw_kern::ema_cascade_final::<3>(x[0], 4)));
    let both: Vec<f64> = d.close.iter().flat_map(|&v| [v, 0.0]).collect();
    let gathered: Vec<_> = both.iter().step_by(2).copied().collect();
    let evaluate = |values| kern::wilder(&columns(&[values])[0], 5, options(), &mut MemoryBudget::host_default()).unwrap().flat();
    assert_eq!(bits(&evaluate(&gathered)[0]), bits(&evaluate(x[0])[0]));

    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(raw::MaStage::new(3, 3).unwrap()), options()).unwrap();
    let workspace = workspace();
    let mut before = codec.capture(&[&Column::f64(vec![1.0; 5])], 0, 0..5, &workspace).unwrap();
    let observed = before.cursor().last_observation;
    assert_eq!(before.advance(5, None, Clock::Observations).unwrap(), None);
    assert_eq!(before.cursor().last_observation, observed);
    let mut compact = codec.capture(&[&Column::f64(vec![1.0; 5])], 0, 0..5, &workspace).unwrap();
    assert_eq!(before.advance(6, Some(3.0), Clock::Observations).unwrap(),
        compact.advance(5, Some(3.0), Clock::Observations).unwrap());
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
