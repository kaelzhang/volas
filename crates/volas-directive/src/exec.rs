//! Execute a directive AST against a [`DataFrame`], producing a [`Column`].

use crate::exec_resume::{bound, typed_values};
use crate::operands::Frame;
pub(crate) use crate::operands::{operand, require_numeric};
use crate::types::{ArgValue, Ast, Bound, BoundNode, Command, Node, Number};
use volas_core::Column;
use volas_core::DataFrame;
use volas_core::{MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;
use volas_time::Span;

pub(crate) mod operands;
use operands::Operands;

pub use crate::exec_resume::plan::DirectiveExecPlan;
#[doc(hidden)]
pub use crate::exec_resume::{uses_resume_cache, CacheResume};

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
pub fn execute(df: &DataFrame, node: &Ast, options: IndicatorOptions) -> Result<Column> {
    execute_with_resident_in(df, node, options, 0, &mut MemoryBudget::host_default())
}

/// Execute a directive node against `df` within the caller's `budget`.
#[cfg(test)]
pub(crate) fn execute_in(df: &DataFrame, node: &Ast, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    execute_with_resident_in(df, node, options, 0, budget)
}

/// Execute while the caller's scratch input remains live (unit tests only).
#[cfg(test)]
pub(crate) fn execute_with_resident(df: &DataFrame, node: &Ast, options: IndicatorOptions, resident: u128) -> Result<Column> {
    execute_with_resident_in(df, node, options, resident, &mut MemoryBudget::host_default())
}

#[doc(hidden)]
pub fn execute_with_resident_in(
    df: &DataFrame,
    node: &Ast,
    options: IndicatorOptions,
    resident: u128,
    budget: &mut MemoryBudget,
) -> Result<Column> {
    let node = crate::bind::bind_for_execution(df, node)?;
    let ws = budget.workspace("directive execution");
    execute_frame_in(Frame::new(df, &ws).with_options(options), &node, resident, budget)
}

/// Admit visible indicator operands before narrowing the execution range.
/// Each instruction resolves its static operands before checking row precision.
pub(crate) fn validate_visible_indicator_inputs(
    df: &DataFrame, node: &BoundNode, rows: std::ops::Range<usize>, origin: usize,
) -> Result<()> {
    match node {
        Node::Unary { operand, .. } => validate_visible_indicator_inputs(df, operand, rows, origin),
        Node::Binary { left, right, .. } => {
            validate_visible_indicator_inputs(df, left, rows.clone(), origin)?;
            validate_visible_indicator_inputs(df, right, rows, origin)
        }
        _ => {
            let Some(cmd) = crate::exec_resume::as_command(node) else { return Ok(()); };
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
                        return Err(VolasError::Directive(format!("series argument #{slot} is required")));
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
) -> Result<()> {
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

#[inline(never)]
pub(crate) fn execute_frame_in(frame: Frame<'_>, node: &Ast, resident: u128, budget: &mut MemoryBudget) -> Result<Column> {
    validate_clocks(frame.data(), frame.options(), node.node())?;
    let resident = resident.saturating_add(frame.resident());
    if resident == 0 {
        if let Some(result) = execute_borrowed_batch(frame, node.node(), budget) {
            return result;
        }
    }
    let storage = budget.workspace("directive execution").with_resident(resident);
    let frame = frame.with_storage(&storage);
    if frame.columns().is_empty() {
        crate::exec_resume::plan::DirectiveExecPlan::check_unbacked_values(frame, node)?;
    }
    let out = evaluate_node(frame, node.node())?;
    let mut scope = budget.scope();
    scope.charge_persistent(out.len(), evaluated_bytes(frame, node.node(), &out), "directive output")?;
    scope.commit();
    Ok(out)
}

/// A full borrowed input needs only the column kernel's own admission.
fn execute_borrowed_batch(
    frame: Frame<'_>, node: &BoundNode, budget: &mut MemoryBudget,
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
    Some(match cmd.name.as_str() {
        "ma" => kernels::sma(data, period, origin, options, budget),
        "ema" => IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(period)), options)
            .and_then(|codec| codec.column(&[data], origin, budget)),
        "sum" => IndicatorCodec::rolling_sum_column(data, period, origin, options, budget),
        _ => unreachable!("borrowed batch command"),
    })
}

pub(crate) fn evaluate_node(df: Frame<'_>, node: &BoundNode) -> Result<Column> {
    match node {
        Node::Scalar(Number::Int(v)) => Ok(Column::i64(df.repeat(*v, df.height(), "literal values", 0)?)),
        Node::Scalar(Number::Float(v)) => Ok(Column::f64(df.repeat(*v, df.height(), "literal values", 0)?)),
        Node::Data(name) => Ok(crate::operands::input_column(&df, name)?.clone()),
        Node::Name(name) => {
            if name.is_empty() {
                return Err(VolasError::Directive("empty column / command name".into()));
            }
            if df.has_column(name) {
                Ok(crate::operands::input_column(&df, name)?.clone())
            } else {
                // not bound against a frame (`crate::bind::bind_frame`): a bare name that
                // is no column is the command it names — or names nothing
                dispatch(df, &crate::bind::bind_unowned(name)?)
            }
        }
        Node::Command(cmd) => match cmd.args.slot {
            Some(slot) => {
                let (column, start) = df.slot(slot);
                let end = start + df.height();
                if start == 0 && end == column.len() {
                    return Ok(column.clone());
                }
                let workspace = df.storage();
                slice_operand(column, start, end, &workspace)
            }
            None => dispatch(df, cmd),
        },
        Node::Unary { op, operand } => {
            let c = evaluate_node(df, operand)?;
            require_numeric(&c)?; // a str/datetime operand can't go through the f64 funnel
            let workspace = df.with_resident(evaluated_bytes(df, operand, &c)).storage();
            crate::element::unary_column(*op, &c, df.origin(), &workspace)
        }
        Node::Binary { left, op, right } => {
            let l = evaluate_node(df, left)?;
            let df = df.with_resident(evaluated_bytes(df, left, &l));
            let r = evaluate_node(df, right)?;
            require_numeric(&l)?; // both operands must be numeric (or bool); no
            require_numeric(&r)?; // silent str -> NaN arithmetic / comparison
            let workspace = df.with_resident(evaluated_bytes(df, right, &r)).storage();
            crate::element::binary_column(*op, &l, &r, df.origin(), &workspace)
        }
    }
}

/// Materialize an operand range with the execution workspace's remaining allowance.
pub(crate) fn slice_operand(
    column: &Column,
    start: usize,
    end: usize,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> Result<Column> {
    if start > end || end > column.len() {
        return Err(VolasError::Index(format!("column slice {start}..{end} is outside {} rows", column.len())));
    }
    let rows = end - start;
    let mut budget = workspace.sub_budget(rows, 0)?;
    let mut plan = volas_core::MaterializationPlan::new("directive operand slice", rows);
    let slot = plan.push(
        column.slice_buffer_kind(start, end, 0),
        volas_core::SharingMode::Owned,
        volas_core::Lifetime::Persistent,
    );
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let output = column.slice_admitted(start, end, &mut admitted, slot)?;
    admitted.finish();
    Ok(output)
}

// Data references and chain slots borrow their backing storage. Expression
// results own new buffers that remain live while the next item is evaluated.
fn evaluated_bytes(df: Frame<'_>, node: &BoundNode, result: &Column) -> u128 {
    match node {
        Node::Data(_) => 0,
        Node::Name(name) if df.has_column(name) => 0,
        Node::Command(cmd) if cmd.args.slot.is_some_and(|slot| {
            let (column, start) = df.slot(slot);
            start == 0 && column.len() == df.height()
        }) =>
        {
            0
        }
        _ => result.allocated_bytes(),
    }
}

// --- argument accessors -----------------------------------------------------
// Arguments are bound once (parsed, defaulted, type-checked against the spec) by
// `bind`, so every position is present and its variant is fixed — dispatch reads
// the typed value directly, with no re-parsing, defaulting, or fallibility.

pub(crate) fn arg_usize(args: &[ArgValue], i: usize) -> usize {
    args[i].as_usize()
}

pub(crate) fn arg_f64(args: &[ArgValue], i: usize) -> f64 {
    args[i].as_f64()
}

// --- series resolution ------------------------------------------------------

/// Execute a generic moving average with admitted typed inputs.
pub(crate) fn ma_complete(frame: Frame<'_>, data: &Column, period: usize, matype: usize, origin: usize) -> Result<Column> {
    let mut budget = frame.sub_budget(data.len())?;
    volas_compute::indicators::generic_ma(data, period, matype, origin, frame.options(), &mut budget)
}

// --- command dispatch -------------------------------------------------------


pub(crate) mod special;

#[cfg(test)]
mod borrowed_batch_tests;

mod batch;
use batch::dispatch;
pub(crate) use batch::execute_inputs;

pub use crate::exec_resume::{
    checkpoint_cached, checkpoint_history_start_is_valid, checkpoint_history_start_matches,
    checkpoint_key, checkpoint_raw_columns,
    WithCheckpoints, WithStates,
};
#[doc(hidden)]
pub use crate::exec_resume::history::same_binding_lineage;
pub use crate::exec_resume::{validate_checkpoint_record, validate_state_record_by};
#[doc(hidden)]
pub use crate::exec_resume::window_history::checkpoint_stage_lookbacks;
#[doc(hidden)]
pub use crate::exec_resume::history::checkpoint_raw_row_limit;

/// `hv`'s annualization factor √(bars per year), from its bound arguments
/// `[period, time_frame, trading_days, session_minutes]` — the one owner of the rule,
/// shared by the full and the resumed computation. Bars per year follow the time
/// frame's unit:
///
/// * a sub-day bar of `s` seconds: `trading_days × session_minutes × 60 / s` (bars per
///   trading session times sessions per year, exact for second bars);
/// * `k` days: `trading_days / k`;
/// * `k` weeks: `52 / k`; `k` months: `12 / k`; `k` years: `1 / k`.
///
/// `session_minutes` applies to sub-day bars only and `trading_days` to sub-day and
/// day bars only.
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
        let host_ws = MemoryBudget::host_default().workspace("test");
        let frame = Frame::new(&df, &host_ws);
        let column = df.column("close").unwrap();
        let short = crate::exec_resume::plan::test_workspace(16);
        assert!(matches!(ma_complete(frame.with_storage(&short), column, 2, 0, 0), Err(VolasError::Memory(_))));

        assert!(matches!(ma_complete(frame, column, 2, 99, 0), Err(VolasError::Value(_))));
        let expected = [None, Some(1.5_f64.to_bits()), Some(3.0_f64.to_bits())];
        let plain = ma_complete(frame, column, 2, 0, 0).unwrap();
        let planned = crate::exec_resume::plan::test_workspace(1024 * 1024);
        let admitted = ma_complete(frame.with_storage(&planned), column, 2, 0, 0).unwrap();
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
        let storage = crate::exec_resume::plan::test_workspace(0);
        let frame = Frame::new(&df, &storage);
        for text in ["-close", "~close", "close + close", "close == close"] {
            let node = crate::parse(text).unwrap();
            assert!(matches!(evaluate_node(frame, node.node()), Err(VolasError::Memory(_))), "{text}");
        }
        assert!(df.column("close").unwrap().as_f64().unwrap()[1].is_nan());
    }
}
