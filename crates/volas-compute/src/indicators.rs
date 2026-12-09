//! Technical indicators over checked columns.

use volas_core::{Column, IndicatorOptions, MemoryBudget, Result, VolasError};

use crate::column_kernel::{batch::{self, Footprint}, period as validate_period, pointwise, technical};
use crate::raw::indicators as raw;
use crate::resume::{IndicatorCodec, IndicatorKernel};
use crate::window::WindowMetric;

pub use raw::candle_columns::*;
pub use raw::{BollLine, CdpLine, IchimokuLine, KdjLine, LinregLine, MikeLine, Momentum, PivotLine, Style};

pub fn ema(
    close: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::ema_seeded(close, period, options, budget)
}

pub fn ma(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::sma(close, period, origin, options, budget)
}

pub fn smma(
    close: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::wilder(close, period, options, budget)
}

pub fn accbands_middle(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::sma(close, period, origin, options, budget)
}

pub fn boll(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::sma(close, period, origin, options, budget)
}

pub fn boll_upper(
    close: &Column, period: usize, times: f64, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    boll_band(close, period, times, BollLine::Upper, origin, options, budget)
}

pub fn boll_lower(
    close: &Column, period: usize, times: f64, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    boll_band(close, period, times, BollLine::Lower, origin, options, budget)
}

pub fn bbw(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    boll_band(close, period, 0.0, BollLine::Width, origin, options, budget)
}

fn boll_band(
    close: &Column, period: usize, times: f64, line: BollLine, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    IndicatorCodec::new(IndicatorKernel::Bollinger { period, times, line }, options)?
        .column(&[close], origin, budget)
}

pub fn hhv(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::rolling_max(data, period, options, budget)
}

pub fn hhv_with(
    data: &Column, period: usize, finite: bool, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    data.require_numeric()?;
    if finite && period == 10 {
        if let Some(values) = crate::column_kernel::dense_f64(data) {
            let scratch = values.len() as u128 * size_of::<f64>() as u128;
            return crate::column_kernel::dense_output(values.len(), period - 1, scratch, budget, |_| {
                Ok(raw::hhv_with(values, period, true))
            });
        }
    }
    crate::kernels::rolling_max(data, period, options, budget)
}

pub fn llv(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::kernels::rolling_min(data, period, options, budget)
}

pub fn midprice(
    high: &Column, low: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::project_pair([high, low], period, 1, [WindowMetric::Max, WindowMetric::Min],
        options, budget, volas_numeric::algebra::midpoint)
}

pub fn midpoint(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::project_pair([data], period, 0, [WindowMetric::Max, WindowMetric::Min],
        options, budget, volas_numeric::algebra::midpoint)
}

pub fn donchian(
    high: &Column, low: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::project_pair([high, low], period, 1, [WindowMetric::Max, WindowMetric::Min],
        options, budget, volas_numeric::algebra::midpoint)
}

pub fn sum(
    data: &Column, period: usize, _origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::statistic(data, period, WindowMetric::Sum, options, budget)
}

pub fn var(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::validate_origin(origin, data.len())?;
    technical::statistic(data, period, WindowMetric::Var(0), options, budget)
}

pub fn macd(
    close: &Column, fast: usize, slow: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_column(close, fast, slow, None, false, options, budget)
}

fn macd_column(
    close: &Column, fast: usize, slow: usize, signal: Option<usize>, histogram: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let (fast, slow) = (fast.min(slow), fast.max(slow));
    IndicatorCodec::new(IndicatorKernel::Macd { fast, slow, signal, histogram }, options)?
        .column(&[close], 0, budget)
}

fn moving_average(period: usize, matype: usize) -> Result<raw::MaStage> {
    validate_period(period)?;
    raw::MaStage::new(period, matype).ok_or_else(|| VolasError::Value("unknown moving average type".into()))
}

pub fn rsi(close: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::GainLossCodec::rsi(period).column(close, options, budget)
}

pub fn cmo(close: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::GainLossCodec::cmo(period).column(close, options, budget)
}

pub fn t3(
    data: &Column, period: usize, vfactor: f64, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    require_finite(&[vfactor])?;
    raw::t3_column(data, period, vfactor, options, budget)
}

pub fn kama(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 6, origin, options, budget)
}

pub fn mama(
    price: &Column, fast_limit: f64, slow_limit: f64, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<(Column, Column)> {
    raw::HilbertLine::Mama { fast_limit, slow_limit }.pair(price, options, budget)
}

pub fn mama_line(
    price: &Column, fast_limit: f64, slow_limit: f64, want_fama: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::HilbertLine::Mama { fast_limit, slow_limit }.column(price, want_fama, options, budget)
}

pub fn ht_dcperiod(price: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::HilbertLine::DcPeriod.column(price, false, options, budget)
}

pub fn ht_dcphase(price: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::HilbertLine::DcPhase.column(price, false, options, budget)
}

pub fn ht_phasor(price: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<(Column, Column)> {
    raw::HilbertLine::Phasor.pair(price, options, budget)
}

pub fn ht_phasor_line(
    price: &Column, quadrature: bool, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::HilbertLine::Phasor.column(price, quadrature, options, budget)
}

pub fn ht_sine(price: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<(Column, Column)> {
    raw::HilbertLine::Sine.pair(price, options, budget)
}

pub fn ht_trendline(price: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::HilbertLine::TrendLine.column(price, false, options, budget)
}

pub fn ht_trendmode(price: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::HilbertLine::TrendMode.column(price, false, options, budget)
}

pub fn ad(
    high: &Column, low: &Column, close: &Column, volume: &Column,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::CumulativeVolume::Ad.column(&[high, low, close, volume], options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn adosc(
    high: &Column, low: &Column, close: &Column, volume: &Column, fast: usize, slow: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::CumulativeVolume::AdOsc { fast, slow }.column(&[high, low, close, volume], options, budget)
}

pub fn obv(real: &Column, volume: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::CumulativeVolume::Obv.column(&[real, volume], options, budget)
}

macro_rules! directional_entry {
    ($name:ident, $line:ident, $($input:ident),+) => {
        pub fn $name(
            $($input: &Column,)+ period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            raw::DirectionalLine::$line.column(&[$($input),+], period, options, budget)
        }
    };
}

directional_entry!(plus_dm, PlusMovement, high, low);
directional_entry!(minus_dm, MinusMovement, high, low);
directional_entry!(plus_di, PlusIndicator, high, low, close);
directional_entry!(minus_di, MinusIndicator, high, low, close);
directional_entry!(dx, Dx, high, low, close);
directional_entry!(adx, Adx, high, low, close);
directional_entry!(adxr, Adxr, high, low, close);

pub fn stoch_fastk(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::stochastic_column([high, low, close], period, &[], 0, options, budget)
}

pub fn stoch_momentum(
    high: &Column, low: &Column, close: &Column, k: usize, d: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    stochastic_momentum([high, low, close], k, d, None, options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn stoch_momentum_signal(
    high: &Column, low: &Column, close: &Column, k: usize, d: usize, signal: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    stochastic_momentum([high, low, close], k, d, Some(signal), options, budget)
}

fn stochastic_momentum(
    inputs: [&Column; 3], k: usize, d: usize, signal: Option<usize>,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::StochasticMomentum { period: k, smoothing: d, signal };
    IndicatorCodec::new(kernel, options)?.column(&inputs, 0, budget)
}

pub fn stochrsi_from_rsi(
    rsi: &Column, fastk_period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    stochrsi_column(rsi, 0, fastk_period, None, 0, options, budget)
}

pub fn stochrsi_fastk(
    close: &Column, rsi_period: usize, fastk_period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    stochrsi(close, rsi_period, fastk_period, None, 0, options, budget)
}

pub fn stochrsi_d_sma(
    close: &Column, rsi_period: usize, fastk_period: usize, fastd_period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let stage = moving_average(fastd_period, 0)?;
    stochrsi(close, rsi_period, fastk_period, Some(stage), origin, options, budget)
}

pub fn stochrsi_d_default_sma(
    close: &Column, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Option<Column>> {
    stochrsi_d_sma(close, 14, 5, 3, origin, options, budget).map(Some)
}

pub fn stochrsi_d_default_from_rsi(
    rsi: &Column, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Option<Column>> {
    let stage = moving_average(3, 0)?;
    stochrsi_column(rsi, 0, 5, Some(stage), 0, options, budget).map(Some)
}

fn stochrsi(
    close: &Column, rsi_period: usize, fastk_period: usize, signal: Option<raw::MaStage>, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(rsi_period)?;
    stochrsi_column(close, rsi_period, fastk_period, signal, origin, options, budget)
}

fn stochrsi_column(
    input: &Column, rsi_period: usize, fastk_period: usize, signal: Option<raw::MaStage>, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::Stochastic { period: fastk_period, stages: [signal, None], rsi_period: Some(rsi_period) };
    IndicatorCodec::new(kernel, options)?.column(&[input], origin, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn keltner_band(
    close: &Column, high: &Column, low: &Column, ema_period: usize, atr_period: usize, mult: f64, upper: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::VolatilityCodec::keltner(ema_period, atr_period, mult, upper).channel_column([high, low, close], options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn kcw(
    close: &Column, high: &Column, low: &Column, ema_period: usize, atr_period: usize, mult: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    raw::VolatilityCodec::width(ema_period, atr_period, mult).channel_column([high, low, close], options, budget)
}

pub fn avgprice(
    open: &Column, high: &Column, low: &Column, close: &Column,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::AveragePrice, options)?.column(&[open, high, low, close], 0, budget)
}

pub fn bop(
    open: &Column, high: &Column, low: &Column, close: &Column,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::BalanceOfPower, options)?.column(&[open, high, low, close], 0, budget)
}

pub fn medprice(
    high: &Column, low: &Column, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::MedianPrice, options)?.column(&[high, low], 0, budget)
}

pub fn typprice(
    high: &Column, low: &Column, close: &Column, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::TypicalPrice, options)?.column(&[high, low, close], 0, budget)
}

pub fn wclprice(
    high: &Column, low: &Column, close: &Column, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::WeightedClosePrice, options)?.column(&[high, low, close], 0, budget)
}

fn require_finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(VolasError::Value("indicator parameters must be finite".into()));
    }
    Ok(())
}

fn warmup(period: usize) -> usize {
    period.saturating_sub(1)
}

mod batch_entries;
pub fn pvt(close: &Column, volume: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::CumulativeVolume::Pvt.column(&[close, volume], options, budget)
}

pub fn nvi(close: &Column, volume: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::CumulativeVolume::Nvi.column(&[close, volume], options, budget)
}

pub fn pvi(close: &Column, volume: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::CumulativeVolume::Pvi.column(&[close, volume], options, budget)
}

pub fn wad(high: &Column, low: &Column, close: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    raw::CumulativeVolume::Wad.column(&[high, low, close], options, budget)
}

pub use batch_entries::*;

mod row_entries;
pub use row_entries::*;
