use super::*;
use crate::column_kernel::batch::evaluate;

macro_rules! priced_peak {
    ($rows:expr) => { crate::raw::KernelWorkset::values($rows).peak_bytes };
    ($rows:expr, $workset:expr) => { $workset.peak_bytes };
}

fn raw_lines(rows: usize, simultaneous: u128) -> crate::raw::KernelWorkset {
    let mut workset = crate::raw::KernelWorkset::values(rows);
    workset.peak_bytes *= simultaneous;
    workset
}

fn finite_composition(
    composition: Option<raw::FiniteComposition>, inputs: &[&Column], origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let composition = composition.ok_or_else(|| VolasError::Value("invalid finite average periods".into()))?;
    IndicatorCodec::new(IndicatorKernel::FiniteComposition(composition), options)?.column(inputs, origin, budget)
}

macro_rules! indicator {
    (
        $name:ident($($input:ident),+; $($param:ident: $kind:ty),*)
        -> $result:ty, $reach:expr;
        periods [$($period:ident),*], finite [$($number:ident),*]
        $(, workspace $estimate:expr)?
    ) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            $($input: &Column,)+ $($param: $kind,)*
            options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> $result {
            $(validate_period($period)?;)*
            require_finite(&[$($number),*])?;
            evaluate([$($input),+], $reach, options, budget, |[$($input),+], workspace| {
                let rows = [$($input.len()),+][0];
                let peak = priced_peak!(rows $(, $estimate)?);
                workspace.check(rows, peak)?;
                Ok(raw::$name($($input,)+ $($param),*))
            })
        }
    };
}

indicator!(accbands_lower(high, low; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [], workspace raw::accbands_workset(high.len()));
indicator!(accbands_upper(high, low; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [], workspace raw::accbands_workset(high.len()));
indicator!(alma(close; period: usize, offset: f64, sigma: f64) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [offset, sigma], workspace crate::raw::KernelWorkset::with_scratch::<f64>(close.len(), period.min(close.len())));
indicator!(aroon_down(high, low; period: usize) -> Result<Column>,
    Footprint::Trailing(period); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<(f64, usize)>(low.len(), period.saturating_add(2).min(low.len())));
indicator!(aroon_up(high, low; period: usize) -> Result<Column>,
    Footprint::Trailing(period); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<(f64, usize)>(high.len(), period.saturating_add(2).min(high.len())));
indicator!(aroonosc(high, low; period: usize) -> Result<Column>,
    Footprint::Trailing(period); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<(f64, usize)>(high.len(), high.len().min(period.saturating_add(2))));
pub fn asi(
    open: &Column, high: &Column, low: &Column, close: &Column, t: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::AccumulativeSwing { limit: t }, options)?
        .column(&[open, high, low, close], 0, budget)
}
pub fn atr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::atr(period), options, budget)
}
pub fn bbi(
    close: &Column, a: usize, b: usize, c: usize, d: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::bbi([a, b, c, d]), &[close], origin, options, budget)
}
indicator!(beta(x, y; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(period); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<(f64, f64)>(x.len(), period.min(x.len())));
indicator!(brar_ar(open, high, low; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(n)); periods [n], finite [], workspace raw_lines(open.len(), 3));
indicator!(brar_br(high, low, close; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite [], workspace raw_lines(high.len(), 3));
indicator!(cci(high, low, close; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [], workspace raw::cci_workset(high.len(), period));
indicator!(chop(high, low, close; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite [], workspace raw_lines(close.len(), 6));
indicator!(cmf(high, low, close, volume; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(n)); periods [n], finite [], workspace raw::cmf_workset(high.len()));
pub fn cog(
    close: &Column, period: usize, _origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::CenterOfGravity { period }, options)?.column(&[close], _origin, budget)
}
indicator!(coppock(close; w: usize, roc_long: usize, roc_short: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(roc_long.max(roc_short).saturating_add(warmup(w))); periods [w, roc_long, roc_short], finite [], workspace raw_lines(close.len(), 4));
pub fn correl(
    x: &Column, y: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Correlation { period }, options)?.column(&[x, y], origin, budget)
}
pub fn crsi(
    close: &Column, rsi_len: usize, streak_len: usize, rank_len: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::ConnorsRsi { rsi_len, streak_len, rank_len };
    IndicatorCodec::new(kernel, options)?.column(&[close], 0, budget)
}
pub fn dema(
    data: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 3, 0, options, budget)
}
pub fn dkx(
    open: &Column, high: &Column, low: &Column, close: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::dkx(None), &[close, low, open, high], origin, options, budget)
}
pub fn dkx_ma(
    open: &Column, high: &Column, low: &Column, close: &Column, m: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::dkx(Some(m)), &[close, low, open, high], origin, options, budget)
}
pub fn dpo(
    close: &Column, n: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: n }, options)?.column(&[close], origin, budget)
}
pub fn efi(
    close: &Column, volume: &Column, n: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ElderForce { period: n }, options)?.column(&[close, volume], 0, budget)
}
indicator!(emv(high, low, volume; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite [], workspace raw::emv_workset(high.len()));
pub fn hma(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::hma(period), &[close], origin, options, budget)
}
pub fn hv(
    close: &Column, period: usize, annualization: f64, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::HistoricalVolatility { period, annualization }, options)?
        .column(&[close], origin, budget)
}
indicator!(iii(high, low, close, volume; ) -> Result<Column>,
    Footprint::Trailing(0); periods [], finite []);
indicator!(imi(open, close; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [], workspace raw_lines(close.len(), 3));
indicator!(kst(close; origin: usize) -> Result<Column>,
    Footprint::Trailing(44); periods [], finite [], workspace raw_lines(close.len(), 6));

macro_rules! regression {
    ($name:ident, $line:ident) => {
        pub fn $name(
            data: &Column, period: usize, origin: usize,
            options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            let kernel = IndicatorKernel::LinearRegression { period, line: LinregLine::$line };
            IndicatorCodec::new(kernel, options)?.column(&[data], origin, budget)
        }
    };
}

regression!(linearreg, Value);
regression!(linearreg_angle, Angle);
regression!(linearreg_intercept, Intercept);
regression!(linearreg_slope, Slope);
regression!(tsf, Forecast);

pub fn macd_histogram(
    close: &Column, fast: usize, slow: usize, signal: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_with_signal(close, fast, slow, signal, true, options, budget)
}

pub fn macd_signal(
    close: &Column, fast: usize, slow: usize, signal: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_with_signal(close, fast, slow, signal, false, options, budget)
}

fn macd_with_signal(
    close: &Column, fast: usize, slow: usize, signal: usize, histogram: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_column(close, fast, slow, Some(signal), histogram, options, budget)
}

indicator!(mass_index(high, low; n: usize, origin: usize) -> Result<Column>,
    Footprint::Recursive(n.saturating_add(15)); periods [n], finite [], workspace raw_lines(high.len(), 3));
pub fn maxindex(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ExtremeIndex { period, maximum: true }, options)?.column(&[data], origin, budget)
}
indicator!(mfi(high, low, close, volume; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(period); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<[f64; 2]>(close.len(), period.min(close.len())));
indicator!(mfi_complete(high, low, close, volume; period: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(period); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<[f64; 2]>(close.len(), period.min(close.len())));
indicator!(mike(high, low, close; n: usize, line: MikeLine) -> Result<Column>,
    Footprint::Trailing(warmup(n)); periods [n], finite []);
pub fn minindex(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ExtremeIndex { period, maximum: false }, options)?.column(&[data], origin, budget)
}
pub fn natr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::natr(period), options, budget)
}
indicator!(psy(close; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite []);
indicator!(rci(close; period: usize) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [], workspace crate::raw::KernelWorkset::with_scratch::<(usize, f64, usize)>(close.len(), period.min(close.len())));
indicator!(relative_vigor(open, high, low, close; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n.saturating_add(2)); periods [n], finite [], workspace raw_lines(close.len(), 7));
indicator!(relative_vigor_signal(open, high, low, close; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n.saturating_add(5)); periods [n], finite [], workspace raw_lines(close.len(), 8));
indicator!(rsv(high, low, close; period: usize) -> Result<Column>,
    Footprint::Trailing(warmup(period)); periods [period], finite [], workspace raw_lines(close.len(), 4));
pub fn sar(
    high: &Column, low: &Column, acceleration: f64, maximum: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Sar { acceleration, maximum }, options)?
        .column(&[high, low], 0, budget)
}
pub fn sarext(
    high: &Column, low: &Column, start_value: f64, offset_on_reverse: f64,
    accel_init_long: f64, accel_long: f64, accel_max_long: f64,
    accel_init_short: f64, accel_short: f64, accel_max_short: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::SarExt {
        start_value, offset_on_reverse,
        long: [accel_init_long, accel_long, accel_max_long],
        short: [accel_init_short, accel_short, accel_max_short],
    };
    IndicatorCodec::new(kernel, options)?.column(&[high, low], 0, budget)
}
pub fn stddev(
    data: &Column, period: usize, nbdev: f64, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::StandardDeviation { period, multiplier: nbdev }, options)?.column(&[data], origin, budget)
}
pub fn supertrend(
    high: &Column, low: &Column, close: &Column, period: usize, mult: f64, want_direction: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::supertrend(period, mult, want_direction), options, budget)
}
indicator!(swma(close; ) -> Result<Column>,
    Footprint::Trailing(3); periods [], finite []);
pub fn tema(
    data: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 4, 0, options, budget)
}
pub fn trima(
    data: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 5, origin, options, budget)
}
indicator!(trix(close; period: usize) -> Result<Column>,
    Footprint::Recursive(warmup(period).saturating_mul(3).saturating_add(1)); periods [period], finite [], workspace raw_lines(close.len(), 2));

indicator!(tsi(close; long: usize, short: usize) -> Result<Column>,
    Footprint::Recursive(long.saturating_add(warmup(short))); periods [long, short], finite [], workspace raw_lines(close.len(), 3));
indicator!(ttm_squeeze_momentum(high, low, close; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(n).saturating_mul(2)); periods [n], finite [], workspace raw_lines(close.len(), 8));
indicator!(ttm_squeeze_on(high, low, close; n: usize, bb_mult: f64, kc_mult: f64, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite [bb_mult, kc_mult], workspace raw_lines(close.len(), 9));
indicator!(ultosc(high, low, close; p1: usize, p2: usize, p3: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(p1.max(p2).max(p3)); periods [p1, p2, p3], finite [], workspace raw::ultosc_workset(high.len(), [p1, p2, p3]));
indicator!(vortex(high, low, close; n: usize, plus: bool, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite [], workspace raw_lines(close.len(), 8));
indicator!(vr(close, volume; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(n); periods [n], finite []);
pub fn vwma(
    close: &Column, volume: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::VolumeWeightedAverage { period }, options)?.column(&[close, volume], origin, budget)
}
pub fn willr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::WilliamsR { period }, options)?.column(&[high, low, close], 0, budget)
}
pub fn wma(
    data: &Column, period: usize, _origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 2, _origin, options, budget)
}
indicator!(wvad(open, high, low, close, volume; n: usize, origin: usize) -> Result<Column>,
    Footprint::Trailing(warmup(n)); periods [n], finite [], workspace raw_lines(close.len(), 3));

fn volatility(
    inputs: [&Column; 3], codec: raw::VolatilityCodec, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    IndicatorCodec::new(IndicatorKernel::Volatility(codec), options)?.column(&inputs, 0, budget)
}
