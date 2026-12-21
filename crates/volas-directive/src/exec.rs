//! Execute a directive AST against a [`DataFrame`], producing a [`Column`].

use crate::exec_resume::{bound, typed_values};
use crate::live::{DirectiveError, ServiceError};
use crate::operands::Frame;
pub(crate) use crate::operands::{operand, require_numeric};
use crate::types::{ArgValue, Ast, Bound, BoundNode, Command, Node, Number};
use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, BudgetArg, MemoryBudget, MemoryReservation,
};
use volas_core::{Buffer, Column, DataFrame, PhysicalRow, Result, Validity, VolasError};
use volas_compute::IndicatorOptions;
use volas_time::Span;

pub(crate) type ExecResult<T> = std::result::Result<T, ServiceError>;

pub(crate) mod operands;
use operands::Operands;

/// Execute a directive node against `df`.
///
/// Numbers keep their exactness: an integer literal is an int64 column, a
/// comparison orders integers exactly, and an int64 converted to float64 for
/// arithmetic or an indicator must be exactly representable. Booleans carry
/// presence: a comparison with a missing operand is missing, and `~ & | ^` use
/// Kleene logic.
///
/// # Errors
///
/// Returns an error if a referenced column is missing, types or options are invalid,
/// an exact numeric conversion fails, a NaN policy rejects input, or allocation fails.
pub fn execute(
    frame: &DataFrame, directive: &Ast, options: IndicatorOptions,
) -> std::result::Result<Column, ServiceError> {
    execute_in(frame, directive, options, &mut MemoryBudget::tracked())
}

pub fn execute_in(
    frame: &DataFrame, directive: &Ast, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> std::result::Result<Column, ServiceError> {
    let budget = budget.ar7_budget(); // M26 compat
    let node = crate::bind::bind_for_execution(frame, directive)?;
    let mut values = execute_frame_in(Frame::new(frame).with_options(options), &node, &budget)
        .map_err(ServiceError::map_missing_input)?;
    values.admit_on(&budget, "directive output")?;
    Ok(values)
}

/// Admit visible indicator operands before narrowing the execution range.
/// Each instruction resolves its static operands before checking row precision.
pub(crate) fn validate_visible_indicator_inputs(
    df: &DataFrame, node: &BoundNode, rows: std::ops::Range<usize>, origin: usize,
) -> ExecResult<()> {
    match node {
        Node::Unary { operand, .. } => validate_visible_indicator_inputs(df, operand, rows, origin),
        Node::Binary { left, right, .. } => {
            validate_visible_indicator_inputs(df, left, rows.clone(), origin)?;
            validate_visible_indicator_inputs(df, right, rows, origin)
        }
        _ => {
            let Some(cmd) = crate::bind::as_command(node) else { return Ok(()); };
            let spec = &cmd.args.spec;
            let mut inputs = [None; crate::operands::SLOTS];
            for (slot, default) in spec.series.iter().enumerate() {
                let column = match operand(&cmd.series, slot) {
                    Some(Node::Data(name)) => crate::operands::input_column(df, name)?,
                    Some(input) => {
                        validate_visible_indicator_inputs(df, input, rows.clone(), origin)?;
                        continue;
                    }
                    None if default.is_empty() => {
                        return Err(DirectiveError::Directive(format!("series argument #{slot} is required")).into());
                    }
                    None => crate::operands::input_column(df, default)?,
                };
                require_numeric(column)?;
                inputs[slot] = Some(column);
            }
            let mut columns = inputs[spec.precision_slots()].iter().copied().flatten();
            if let Some(first) = columns.next() {
                let mut scan = [first; crate::operands::SLOTS];
                let mut count = 1;
                for column in columns {
                    scan[count] = column;
                    count += 1;
                }
                volas_compute::validate_f64_inputs_in_range(&scan[..count], rows, origin)?;
            }
            Ok(())
        }
    }
}

/// Check clock capabilities for the normalized commands before admission.
pub(crate) fn validate_clocks(
    df: &DataFrame, options: IndicatorOptions, node: &BoundNode,
) -> ExecResult<()> {
    match node {
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            special::validate_clocks(&bound(cmd), options)?;
            cmd.series.iter().try_for_each(|operand| validate_clocks(df, options, operand))
        }
        Node::Name(name) if !name.is_empty() && !df.has_column(name) => {
            match crate::bind::bind_bare(name) {
                Ok(cmd) => special::validate_clocks(&bound(&cmd), options),
                Err(_) => Ok(()),
            }
        }
        Node::Unary { operand, .. } => validate_clocks(df, options, operand),
        Node::Binary { left, right, .. } => {
            validate_clocks(df, options, left)?;
            validate_clocks(df, options, right)
        }
        _ => Ok(()),
    }
}

/// Whether evaluating `node` materializes at least one scalar literal column.
pub(crate) fn has_scalar_operand(node: &BoundNode) -> bool {
    match node {
        Node::Scalar(_) => true,
        Node::Command(cmd) => cmd.series.iter().any(has_scalar_operand),
        Node::Unary { operand, .. } => has_scalar_operand(operand),
        Node::Binary { left, right, .. } => {
            has_scalar_operand(left) || has_scalar_operand(right)
        }
        Node::Data(_) | Node::Name(_) => false,
    }
}

fn checked_buffer_bytes<T>(rows: usize) -> Result<u128> {
    (rows as u128)
        .checked_mul(std::mem::size_of::<T>() as u128)
        .ok_or_else(|| capacity_overflow("directive output"))
}

/// Lower-bound working-set byte estimate required to evaluate `node` over `rows` rows.
pub(crate) fn working_set_bytes(
    data: &DataFrame,
    node: &BoundNode,
    rows: usize,
) -> Result<u128> {
    if rows == 0 {
        return Ok(0);
    }
    match node {
        Node::Data(_) => return Ok(0),
        Node::Name(name) if data.has_column(name) => return Ok(0),
        Node::Scalar(Number::Int(_)) => return checked_buffer_bytes::<i64>(rows),
        Node::Scalar(Number::Float(_)) => return checked_buffer_bytes::<f64>(rows),
        _ => {}
    }
    let mut total = match crate::element::node_output_dtype(node, data) {
        Some(volas_core::DType::Bool) => checked_buffer_bytes::<bool>(rows)?,
        Some(volas_core::DType::F32) => checked_buffer_bytes::<f32>(rows)?,
        Some(volas_core::DType::I32) => checked_buffer_bytes::<i32>(rows)?,
        _ => checked_buffer_bytes::<f64>(rows)?,
    };
    if has_scalar_operand(node) {
        total = total
            .checked_add(checked_buffer_bytes::<f64>(rows)?)
            .ok_or_else(|| capacity_overflow("directive output"))?;
    }
    Ok(total)
}

/// Preflight directive output + literal working-set bytes on `budget` before allocating
/// anchor schedules or operand columns.
pub(crate) fn preflight_directive_output(
    data: &DataFrame,
    node: &BoundNode,
    rows: usize,
    role: &'static str,
    budget: &MemoryBudget,
) -> Result<()> {
    let bytes = working_set_bytes(data, node, rows)?;
    if bytes > 0 {
        let _res = budget.try_reserve(bytes, role)?;
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn execute_frame_in(frame: Frame<'_>, node: &Ast, budget: &MemoryBudget) -> ExecResult<Column> {
    validate_clocks(frame.data(), frame.options(), node.node())?;
    if let Some(result) = execute_borrowed_batch(frame, node.node(), budget) {
        return result.map_err(ServiceError::from);
    }
    match node.node() {
        Node::Scalar(Number::Int(v)) => {
            return repeat_literal(*v, frame.height(), budget, Column::from_i64_buffer)
                .map_err(ServiceError::from);
        }
        Node::Scalar(Number::Float(v)) => {
            return repeat_literal(*v, frame.height(), budget, Column::from_f64_buffer)
                .map_err(ServiceError::from);
        }
        _ => {}
    }
    let role = if has_scalar_operand(node.node()) {
        "literal values"
    } else {
        "directive output"
    };
    preflight_directive_output(frame.data(), node.node(), frame.height(), role, budget)?;
    evaluate_node(frame, node.node(), budget)
}

/// A full borrowed input needs only the column kernel's own admission.
fn execute_borrowed_batch(
    frame: Frame<'_>, node: &BoundNode, budget: &MemoryBudget,
) -> Option<Result<Column>> {
    use volas_compute::{
        kernels,
        metadata::SmoothingCodec,
        resume::{IndicatorCodec, IndicatorKernel},
    };

    let Node::Command(cmd) = node else { return None; };
    if cmd.args.slot.is_some() || cmd.sub.is_some() || cmd.series.len() > 1 {
        return None;
    }
    match cmd.name.as_str() {
        "ma" if arg_usize(&cmd.args.values, 1) == 0 => (),
        "ema" | "sum" => (),
        _ => return None,
    }
    let name = match operand(&cmd.series, 0) {
        None => cmd.args.spec.series[0],
        Some(Node::Data(name) | Node::Name(name)) => name,
        _ => return None,
    };
    let pos = frame.column_pos(name)?;
    let data = &frame.columns()[pos];
    if frame.is_computed_at(pos) || data.len() != frame.height() || data.as_f64().is_none()
        || data.validity().has_nulls() || !data.input_fact().is_bounded()
    {
        return None;
    }

    let period = arg_usize(&cmd.args.values, 0);
    let options = frame.options();
    let origin = frame.origin();
    let mut b = budget.clone();
    Some(match cmd.name.as_str() {
        "ma" => kernels::sma(data, period, origin, options, &mut b),
        "ema" => IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(period)), options)
            .and_then(|codec| codec.column(&[data], PhysicalRow(origin), &mut b)),
        "sum" => IndicatorCodec::new(crate::exec_resume::recurrence::sum_kernel(period), options)
            .and_then(|codec| codec.column(&[data], PhysicalRow(origin), &mut b)),
        _ => unreachable!("borrowed batch command"),
    })
}

pub(crate) fn repeat_literal_funded<T: volas_core::Element>(
    value: T,
    count: usize,
    res: &mut MemoryReservation,
    column: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let mut out = try_alloc_exact_vec::<T>(count, res, "literal values")?;
    out.resize(count, value);
    let bytes = (out.capacity() as u128)
        .saturating_mul(std::mem::size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64;
    let carved = res.carve_retained(bytes, "literal values")?;
    let buf = Buffer::try_from_vec_with_reservation(out, carved)?;
    column(buf, Validity::dense())
}

fn repeat_literal<T: volas_core::Element>(
    value: T,
    count: usize,
    budget: &MemoryBudget,
    column: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
) -> Result<Column> {
    let mut res = budget.try_reserve(0, "literal values")?;
    repeat_literal_funded(value, count, &mut res, column)
}

pub(crate) fn evaluate_node(df: Frame<'_>, node: &BoundNode, budget: &MemoryBudget) -> ExecResult<Column> {
    match node {
        Node::Scalar(Number::Int(v)) => repeat_literal(*v, df.height(), budget, Column::from_i64_buffer).map_err(ServiceError::from),
        Node::Scalar(Number::Float(v)) => repeat_literal(*v, df.height(), budget, Column::from_f64_buffer).map_err(ServiceError::from),
        Node::Data(name) => Ok(crate::operands::input_column(&df, name)?.clone()),
        Node::Name(name) => {
            if name.is_empty() {
                return Err(DirectiveError::Directive("empty column / command name".into()).into());
            }
            if df.has_column(name) {
                Ok(crate::operands::input_column(&df, name)?.clone())
            } else {
                // not bound against a frame (`crate::bind::bind_frame`): a bare name that
                // is no column is the command it names — or names nothing
                dispatch(df, &crate::bind::bind_unowned(name)?, budget)
            }
        }
        Node::Command(cmd) => match cmd.args.slot {
            Some(slot) => {
                let (column, start) = df.slot(slot);
                let end = start + df.height();
                if start == 0 && end == column.len() {
                    return Ok(column.clone());
                }
                slice_operand(column, start, end, budget).map_err(ServiceError::from)
            }
            None => dispatch(df, cmd, budget),
        },
        Node::Unary { op, operand } => {
            let c = evaluate_node(df, operand, budget)?;
            require_numeric(&c)?; // a str/datetime operand can't go through the f64 funnel
            crate::element::unary_column(*op, &c, df.origin(), budget).map_err(ServiceError::from)
        }
        Node::Binary { left, op, right } => {
            let l = evaluate_node(df, left, budget)?;
            let r = evaluate_node(df, right, budget)?;
            require_numeric(&l)?; // both operands must be numeric (or bool); no
            require_numeric(&r)?; // silent str -> NaN arithmetic / comparison
            crate::element::binary_column(*op, &l, &r, df.origin(), budget).map_err(ServiceError::from)
        }
    }
}

/// Materialize an operand range within `budget`.
pub(crate) fn slice_operand(
    column: &Column,
    start: usize,
    end: usize,
    budget: &MemoryBudget,
) -> Result<Column> {
    if start > end || end > column.len() {
        return Err(VolasError::Index(format!("column slice {start}..{end} is outside {} rows", column.len())));
    }
    column.slice_in_ar7_budget(start, end, budget)
}

// --- argument accessors -----------------------------------------------------

pub(crate) fn arg_usize(args: &[ArgValue], i: usize) -> usize {
    args[i].as_usize()
}

pub(crate) fn arg_f64(args: &[ArgValue], i: usize) -> f64 {
    args[i].as_f64()
}

// --- series resolution ------------------------------------------------------

/// Execute a generic moving average with admitted typed inputs.
pub(crate) fn ma_complete(
    frame: Frame<'_>, data: &Column, period: usize, matype: usize, origin: usize, budget: &MemoryBudget,
) -> Result<Column> {
    let mut b = budget.clone();
    volas_compute::indicators::generic_ma(data, period, matype, origin, frame.options(), &mut b)
}

// --- command dispatch -------------------------------------------------------

pub(crate) mod special;

#[cfg(test)]
mod borrowed_batch_tests;

mod batch;
use batch::dispatch;

/// `hv`'s annualization factor √(bars per year), from its bound arguments
/// `[period, time_frame, trading_days, session_minutes]` — the one owner of the rule,
/// shared by the full and the resumed computation.
pub(crate) fn hv_annualization(args: &[ArgValue]) -> f64 {
    let trading_days = args[2].as_i64() as f64;
    let bars_per_year = match args[1].as_time_frame().span() {
        Span::Seconds(s) => trading_days * (args[3].as_usize() * 60) as f64 / s as f64,
        Span::Days(k) => trading_days / k as f64,
        Span::Weeks(k) => 52.0 / k as f64,
        Span::Months(k) => 12.0 / k as f64,
        Span::Years(k) => 1.0 / k as f64,
    };
    bars_per_year.sqrt()
}

#[cfg(test)]
mod workspace_tests {
    use super::*;

    #[test]
    fn complete_average_checks_the_output_budget_and_rejects_unknown_types() {
        let values = [1.0, 2.0, 4.0];
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(values.to_vec())], None).unwrap();
        let frame = Frame::new(&df);
        let column = df.column("close").unwrap();
        let short = MemoryBudget::with_cap(16);
        assert!(matches!(ma_complete(frame, column, 2, 0, 0, &short), Err(VolasError::Memory(_))));

        let host = MemoryBudget::tracked();
        assert!(matches!(ma_complete(frame, column, 2, 99, 0, &host), Err(VolasError::Value(_))));
        let expected = [None, Some(1.5_f64.to_bits()), Some(3.0_f64.to_bits())];
        let plain = ma_complete(frame, column, 2, 0, 0, &host).unwrap();
        let capped = MemoryBudget::with_cap(1024 * 1024);
        let admitted = ma_complete(frame, column, 2, 0, 0, &capped).unwrap();
        assert_eq!(plain.len(), expected.len());
        assert_eq!(admitted.len(), expected.len());
        for (row, expected) in expected.into_iter().enumerate() {
            assert_eq!(plain.is_valid(row).then(|| plain.get_f64(row).to_bits()), expected);
            assert_eq!(admitted.is_valid(row).then(|| admitted.get_f64(row).to_bits()), expected);
        }
    }

    #[test]
    fn directive_operators_refuse_output_when_the_root_has_no_room() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, f64::NAN])], None).unwrap();
        let frame = Frame::new(&df);
        for text in ["-close", "~close", "close + close", "close == close"] {
            let node = crate::parse(text).unwrap();
            let empty = MemoryBudget::with_cap(0);
            assert!(matches!(evaluate_node(frame, node.node(), &empty), Err(ServiceError::Core(VolasError::Memory(_)))), "{text}");
        }
        assert!(df.column("close").unwrap().as_f64().unwrap()[1].is_nan());
    }
}
