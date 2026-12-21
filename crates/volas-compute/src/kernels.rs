//! Moving averages, extrema and differences over checked columns.

use volas_core::budget::BudgetArg;
use volas_core::{Column, Result};
use crate::IndicatorOptions;

use crate::column_kernel::{average::{self, Average}, technical};
use crate::raw::smoothing::SmoothingCodec;
use crate::resume::{IndicatorCodec, IndicatorKernel};
use crate::window::WindowMetric;

pub fn sma(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    crate::params::validate_period(period)?;
    let stage = crate::raw::indicators::MaStage::new(period, 0)
        .ok_or_else(|| volas_core::VolasError::Value("unknown moving average type".into()))?;
    IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), options)?.column(&[data], volas_core::PhysicalRow(origin), budget)
}

pub fn wilder(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::wilder(period)), options)?.column(&[data], volas_core::PhysicalRow(0), budget)
}

pub fn ema_seeded(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(period)), options)?.column(&[data], volas_core::PhysicalRow(0), budget)
}

pub fn ema_diff_seeded(
    data: &Column, fast: usize, slow: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Macd { fast, slow, signal: None, histogram: false }, options)?
        .column(&[data], volas_core::PhysicalRow(0), budget)
}

pub fn ewma_with_init(
    data: &Column, period: usize, init: f64, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    average::smooth::<1>(data, period, Average::Initialized(init), options, &budget.ar7_budget())
}

pub fn ema_cascade<const S: usize>(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    average::smooth::<S>(data, period, Average::Ema, options, &budget.ar7_budget())
}

pub fn rolling_max_min(
    high: &Column, low: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<(Column, Column)> {
    technical::two_statistics([high, low], period, 1, [WindowMetric::Max, WindowMetric::Min], 0, options, &budget.ar7_budget())
}

pub fn rolling_min(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::statistic(data, period, WindowMetric::Min, 0, options, &budget.ar7_budget())
}

pub fn rolling_max(
    data: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::statistic(data, period, WindowMetric::Max, 0, options, &budget.ar7_budget())
}

pub fn rolling_std(
    data: &Column, period: usize, ddof: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::validate_origin(origin, data.len())?;
    technical::statistic(data, period, WindowMetric::Std(ddof), origin, options, &budget.ar7_budget())
}

pub fn rolling_mean_std(
    data: &Column, period: usize, ddof: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<(Column, Column)> {
    technical::validate_origin(origin, data.len())?;
    technical::two_statistics([data], period, 0, [WindowMetric::Mean, WindowMetric::Std(ddof)], origin, options, &budget.ar7_budget())
}

pub fn diff(data: &Column, options: IndicatorOptions, budget: &mut impl BudgetArg) -> Result<Column> {
    crate::indicators::row_entries::lagged([data], 1, true, 0, options, budget, |[current], [previous]| current - previous)
}
