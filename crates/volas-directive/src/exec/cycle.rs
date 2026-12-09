//! Command dispatch — regression, statistics, volume, and other technical studies.

use super::*;
use volas_core::{Result, VolasError};
use crate::types::ArgValue;
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::{Clock, MemoryBudget};
use volas_core::Column;

/// Bind the same metric for both the working plan and the rolling kernel.
fn window_metric(name: &str, args: &[ArgValue]) -> Option<(WindowMetric<'static>, usize)> {
    use WindowMetric::*;
    let metric = match name {
        "median" => Median,
        "quantile" => Quantile { q: arg_f64(args, 1), interpolation: "linear" },
        "rank" => Rank { method: "max", ascending: true, pct: true },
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
pub(crate) fn window_request(name: &str, args: &[ArgValue], options: IndicatorOptions) -> Option<WindowRequest<'static>> {
    let (metric, period) = window_metric(name, args)?;
    Some(WindowRequest::Trailing {
        window: period, min_periods: period, center: false, metric,
        options: volas_core::ReductionOptions {
            skipna: true, min_count: period, nan_policy: options.nan_policy,
        },
    })
}

pub(crate) fn validate_clocks(cmd: &crate::complete::BoundCommand<'_>, options: IndicatorOptions) -> Result<()> {
    if options.recursive_clock == Clock::Positions {
        let fixed_observations = matches!(cmd.name,
            "asi" | "crsi" | "efi" | "mass_index" | "sar" | "sarext" | "trix" | "tsi"
            | "ht_dcperiod" | "ht_dcphase" | "ht_phasor" | "ht_sine" | "ht_trendline" | "ht_trendmode" | "mama");
        let stochrsi_mama = cmd.name == "stochrsi" && cmd.sub == Some("d")
            && arg_usize(cmd.args, 2) > 1 && arg_usize(cmd.args, 3) == 7;
        if fixed_observations || cmd.spec.uses_mama_stage(cmd.args) || stochrsi_mama {
            return Err(VolasError::Value(format!("'{}' does not support recursive_clock=positions", cmd.name)));
        }
    }
    Ok(())
}

pub(super) fn window(ops: &Operands<'_>, request: WindowRequest<'_>) -> Result<Column> {
    let close = ops.column(0, "close")?;
    let frame = ops.frame().with_resident(owned_bytes(&close));
    request.run(&close, None, &mut budget(frame))
        .map_err(|error| absolute_input_error(error, ops.origin()))
}

pub(super) fn hhv(ops: &Operands<'_>, period: usize) -> Result<Column> {
    let high = ops.column(0, "high")?;
    let frame = ops.frame().with_resident(owned_bytes(&high));
    let options = frame.options();
    if !crate::exec_resume::recurrence::wide_hhv(&high, 0..high.len()) {
        return volas_compute::indicators::hhv(&high, period, options, &mut budget(frame))
            .map_err(|error| absolute_input_error(error, ops.origin()));
    }
    let request = WindowRequest::Trailing {
        window: period, min_periods: period, center: false, metric: WindowMetric::Max,
        options: volas_core::ReductionOptions {
            skipna: false, min_count: period, nan_policy: options.nan_policy,
        },
    };
    if options.window_clock == Clock::Positions || !high.validity().has_nulls() {
        return request.run(&high, None, &mut budget(frame));
    }
    // Keep integer operands native while mapping an observation window back to physical rows.
    let present = high.len() - high.null_count();
    let mut positions = frame.alloc(present, "HHV observation positions", 0)?;
    positions.extend((0..high.len()).filter(|&row| high.is_valid(row)));
    let frame = frame.with_resident(positions.capacity() as u128 * size_of::<usize>() as u128);
    if let Some(workspace) = frame.storage() {
        workspace.check(present, high.gather_bytes(positions.iter().copied()))?;
    }
    let compact = high.take(&positions)?;
    let values = request.run(&compact, None, &mut budget(frame.with_resident(compact.storage_bytes())))?;
    drop(compact);
    let frame = frame.with_resident(values.storage_bytes());
    let mut mapping = frame.alloc(high.len(), "HHV output positions", 0)?;
    mapping.resize(high.len(), None);
    for (at, row) in positions.into_iter().enumerate() { mapping[row] = Some(at); }
    if let Some(workspace) = frame.storage() {
        workspace.check(high.len(), mapping.capacity() as u128 * size_of::<Option<usize>>() as u128
            + values.optional_gather_kind(mapping.iter().copied()).bytes())?;
    }
    values.take_optional(&mapping)
}

#[expect(clippy::ptr_arg, reason = "budgeting depends on whether the operand owns its column")]
pub(super) fn owned_bytes(input: &std::borrow::Cow<'_, Column>) -> u128 {
    match input {
        std::borrow::Cow::Owned(column) => column.storage_bytes(),
        std::borrow::Cow::Borrowed(_) => 0,
    }
}

pub(super) fn budget(frame: Frame<'_>) -> MemoryBudget {
    MemoryBudget::with_cap(frame.storage().map(|workspace| workspace.remaining_bytes().unwrap_or(0)))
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
    let rows = column.len();
    let mut input = frame.alloc(rows, "directive truth values", 0)?;
    input.extend((0..rows).map(|i| crate::element::at(&column, i).and_then(crate::element::Value::truth)));
    let scratch = (input.capacity() + rows) as u128 * size_of::<Option<bool>>() as u128;
    if let Some(workspace) = frame.storage() {
        workspace.check(rows, scratch + rows as u128 + volas_core::ValiditySpec::Bitmap { rows }.bytes())?;
    }
    Ok(Column::bool_from_options(volas_compute::raw::indicators::repeat(&input, period)))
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
    let mut budget = budget(frame);
    let origin = ops.origin();
    let options = frame.options();
    let output = match pattern {
        CandleColumnPattern::Plain(kernel) => kernel(&open, &high, &low, &close, origin, options, &mut budget),
        CandleColumnPattern::Penetration { f, .. } => {
            f(&open, &high, &low, &close, arg_f64(args, 0), origin, options, &mut budget)
        }
    };
    output.map_err(|error| absolute_input_error(error, origin))
}
