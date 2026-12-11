//! Non-recurrence command dispatch — statistical windows, clock checks,
//! candlestick patterns, and `repeat`/`style`.

use super::*;
use volas_core::{Result, VolasError};
use crate::types::ArgValue;
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::{Clock, Column, QuantileInterpolation, RankMethod};

/// Bind the same metric for both the working plan and the rolling kernel.
fn window_metric(name: &str, args: &[ArgValue]) -> Option<(WindowMetric, usize)> {
    use WindowMetric::*;
    let metric = match name {
        "median" => Median,
        "quantile" => Quantile { q: arg_f64(args, 1), interpolation: QuantileInterpolation::Linear },
        "rank" => Rank { method: RankMethod::Max, ascending: true, pct: true },
        "skew" => Skew,
        "kurt" => Kurt,
        "sem" => Sem(1),
        "dev" => Dev,
        "mode" => Mode,
        _ => return None,
    };
    Some((metric, arg_usize(args, 0)))
}

/// Generic statistical windows are trailing position windows.
pub(crate) fn window_request(name: &str, args: &[ArgValue], options: IndicatorOptions) -> Option<WindowRequest> {
    let (metric, period) = window_metric(name, args)?;
    Some(WindowRequest::Trailing {
        window: period, min_periods: period, center: false, metric,
        options: volas_core::ReductionOptions {
            skipna: true, min_count: period, nan_policy: options.nan_policy,
        },
    })
}

pub(crate) fn validate_clocks(cmd: &crate::exec_resume::BoundCommand<'_>, options: IndicatorOptions) -> Result<()> {
    if options.recursive_clock == Clock::Positions
        && crate::exec_resume::recurrence::kernel(cmd)?
            .is_some_and(|kernel| !kernel.supports_recursive_position_clock())
    {
        return Err(VolasError::Directive(format!("'{}' does not support recursive_clock=positions", cmd.name)));
    }
    Ok(())
}

pub(super) fn window(ops: &Operands<'_>, request: WindowRequest) -> Result<Column> {
    let close = ops.column(0, "close")?;
    let frame = ops.frame().with_resident(owned_bytes(&close));
    request.run_from(&close, None, ops.origin(), &mut frame.budget())
}

#[expect(clippy::ptr_arg, reason = "budgeting depends on whether the operand owns its column")]
pub(super) fn owned_bytes(input: &std::borrow::Cow<'_, Column>) -> u128 {
    match input {
        std::borrow::Cow::Owned(column) => column.storage_bytes(),
        std::borrow::Cow::Borrowed(_) => 0,
    }
}

pub(super) fn style(ops: &Operands<'_>, bullish: bool) -> Result<Column> {
    let open = ops.column(0, "open")?;
    let close = ops.column_in(1, "close", owned_bytes(&open))?;
    let op = if bullish { crate::types::Op::Gt } else { crate::types::Op::Lt };
    let frame = ops.frame().with_resident(owned_bytes(&open) + owned_bytes(&close));
    crate::element::binary_column(op, &close, &open, ops.origin(), frame.storage())
}

pub(super) fn repeat(ops: &Operands<'_>, period: usize) -> Result<Column> {
    let column = ops.column(0, "")?;
    let frame = ops.frame().with_resident(owned_bytes(&column));
    volas_compute::indicators::repeat(&column, period, &mut frame.budget())
}

pub(super) fn candle(ops: &Operands<'_>, pattern: &str, args: &[ArgValue]) -> Result<Column> {
    use volas_compute::indicators::{CandleColumnPattern, candle_column_pattern};

    let (pattern, _) = candle_column_pattern(pattern).expect("candle pattern validated by command binding");

    let open = ops.column(0, "open")?;
    let mut owned = owned_bytes(&open);
    let high = ops.column_in(1, "high", owned)?;
    owned += owned_bytes(&high);
    let low = ops.column_in(2, "low", owned)?;
    owned += owned_bytes(&low);
    let close = ops.column_in(3, "close", owned)?;
    owned += owned_bytes(&close);
    let frame = ops.frame().with_resident(owned);
    let mut budget = frame.budget();
    let origin = ops.origin();
    let options = frame.options();
    match pattern {
        CandleColumnPattern::Plain(kernel) => kernel(&open, &high, &low, &close, origin, options, &mut budget),
        CandleColumnPattern::Penetration { f, .. } => {
            f(&open, &high, &low, &close, arg_f64(args, 0), origin, options, &mut budget)
        }
    }
}
