use volas_core::{Column, IndicatorOptions, MemoryBudget, Result, VolasError};

use super::MaStage;
use crate::resume::{IndicatorCodec, IndicatorKernel};

/// Evaluate raw %K followed by each supplied moving average in order.
pub(crate) fn stochastic_column(
    inputs: [&Column; 3], span: usize, stages: &[MaStage], origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let stages = match stages {
        [] => [None, None],
        [first] => [Some(*first), None],
        [first, second] => [Some(*first), Some(*second)],
        _ => return Err(VolasError::Value("too many stochastic smoothing stages".into())),
    };
    let kernel = IndicatorKernel::Stochastic { period: span, stages, rsi_period: None };
    IndicatorCodec::new(kernel, options)?.column(&inputs, origin, budget)
}

pub(crate) fn stochastic_value(price: f64, high: f64, low: f64) -> f64 {
    if [price, high, low].iter().any(|price| price.is_nan()) {
        f64::NAN
    } else {
        super::fastk::<false>(price, high, low)
    }
}
