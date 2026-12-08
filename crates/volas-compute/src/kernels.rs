//! Moving averages, extrema and differences over checked columns.

use volas_core::{Column, IndicatorOptions, MemoryBudget, Result};

use crate::column_kernel::{average::{self, Average}, output, run, technical};
use crate::missing::{KernelClock, KernelRow};
use crate::raw::smoothing::SmoothingCodec;
use crate::resume::{IndicatorCodec, IndicatorKernel};
use crate::window::WindowMetric;

pub fn sma(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::indicators::generic_ma(data, period, 0, origin, options, budget)
}

pub fn wilder(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::wilder(period)), options)?.column(&[data], 0, budget)
}

pub fn ema_seeded(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(period)), options)?.column(&[data], 0, budget)
}

pub fn ema_diff_seeded(
    data: &Column, fast: usize, slow: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    average::difference(data, fast, slow, options, budget)
}

pub fn ewma_with_init(
    data: &Column, period: usize, init: f64, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    average::smooth::<1>(data, period, Average::Initialized(init), options, budget)
}

pub fn ema_cascade<const S: usize>(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    average::smooth::<S>(data, period, Average::Ema, options, budget)
}

pub fn rolling_max_min(
    high: &Column, low: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<(Column, Column)> {
    technical::two_statistics([high, low], period, 1, [WindowMetric::Max, WindowMetric::Min], options, budget)
}

pub fn rolling_min(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::statistic(data, period, WindowMetric::Min, options, budget)
}

pub fn rolling_max(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::statistic(data, period, WindowMetric::Max, options, budget)
}

pub fn rolling_std(
    data: &Column, period: usize, ddof: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    technical::validate_origin(origin, data.len())?;
    technical::statistic(data, period, WindowMetric::Std(ddof), options, budget)
}

pub fn rolling_mean_std(
    data: &Column, period: usize, ddof: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<(Column, Column)> {
    technical::validate_origin(origin, data.len())?;
    technical::two_statistics([data], period, 0, [WindowMetric::Mean, WindowMetric::Std(ddof)], options, budget)
}

pub fn diff(data: &Column, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    let len = data.len();
    run(&[data], KernelClock::Window { span: 2 }, options, 1, budget, |rows, _, admitted, slot| {
        let mut previous = None;
        output(admitted, slot, len, (0..len).map(|row| {
            if rows.row(row) == KernelRow::Gap {
                if options.window_clock == volas_core::Clock::Positions {
                    previous = None;
                }
                return None;
            }
            let value = data.get_f64(row);
            previous.replace(value).map(|previous| value - previous)
        }))
    })
}
