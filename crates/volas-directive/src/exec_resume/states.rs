//! A full computation together with the states a cached column carries — the state as
//! of the last row and the one before — in one pass over the rows.
//!
//! Sliding accumulators publish both terminal states from their batch kernel's own
//! pass. The continuation owner frames those words and the bounded input tails;
//! it never reconstructs the accumulator by stepping through the history again.
//!
//! Recursive compositions publish their terminal states from their batch kernels too.
//! Recurrences with direct vector resumes run once through
//! the command's own paths: the full computation over a short head (its warm-up and some
//! rows past it), the state as of the head's last row, then the resume from it over the
//! rest — which yields those rows' values and the state before the last row — and the
//! last row's step. Each path is bit-identical to the full computation (the
//! resume-versus-full matrices), so the values are too.

use volas_core::{Column, DataFrame, Result};

use crate::complete::into_f64;
use crate::lookback::lookback;
use crate::operands::Frame;
use crate::types::{Ast, Bound, BoundNode, Command, Continuation, Node, UnaryOp};

/// A column's values and its carried states `(state, state_before_last)`.
pub type WithStates = (Column, Option<Vec<f64>>, Option<Vec<f64>>);
/// Values, terminal states, and same-pass framed continuation snapshots.
pub(super) type WithAnchors = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Vec<(usize, volas_core::StateWords)>);
/// Public result with checkpoints owned by the continuation representation.
pub type WithCheckpoints = (Column, Option<Vec<f64>>, Option<Vec<f64>>, Vec<volas_core::Checkpoint>);

pub(crate) fn max_row_bytes(root: &BoundNode, continuation: &Continuation) -> usize {
    usize::try_from(continuation_row_bytes(None, root, continuation)).unwrap_or(usize::MAX)
}

fn continuation_row_bytes(df: Option<Frame<'_>>, root: &BoundNode, continuation: &Continuation) -> u128 {
    match continuation {
        Continuation::Chain(plan) => {
            let mut peak = 0u128;
            for (k, own) in plan.nodes.iter().enumerate() {
                peak = peak.max((k as u128).saturating_mul(8).saturating_add(node_bytes(df, own.node()).0));
            }
            peak.max((plan.nodes.len() as u128).saturating_mul(8).saturating_add(node_bytes(df, &plan.top).0))
        }
        Continuation::Own(_) | Continuation::None => node_bytes(df, root).0,
    }
}

fn node_bytes(df: Option<Frame<'_>>, node: &BoundNode) -> (u128, u128) {
    match node {
        Node::Data(_) => (0, 0),
        Node::Name(name) if df.is_some_and(|frame| frame.has_column(name)) => (0, 0),
        Node::Name(_) => super::as_command(node).map_or((0, 0), |cmd| command_bytes(df, &cmd)),
        Node::Scalar(_) => (8, 8),
        Node::Command(cmd) if cmd.args.slot.is_some() => (0, 0),
        Node::Command(cmd) => command_bytes(df, cmd),
        Node::Unary { op, operand } => {
            let (op_peak, op_res) = node_bytes(df, operand);
            let out = if *op == UnaryOp::Not { 1 } else { 8 };
            (op_peak.max(op_res.saturating_add(out)), out)
        }
        Node::Binary { left, op, right } => {
            let (l_peak, l_res) = node_bytes(df, left);
            let (r_peak, r_res) = node_bytes(df, right);
            let out = if op.is_arithmetic() { 8 } else { 1 };
            let peak = l_peak
                .max(l_res.saturating_add(r_peak))
                .max(l_res.saturating_add(r_res).saturating_add(out));
            (peak, out)
        }
    }
}

fn command_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>) -> (u128, u128) {
    let mut kept = 0u128;
    let mut peak = 0u128;
    for (slot, default) in cmd.args.spec.series.iter().enumerate() {
        let (eval_peak, retained) = match crate::exec::operand(&cmd.series, slot) {
            Some(op) => operand_bytes(df, op),
            None => {
                let copy = column_copy_bytes(df, default);
                (copy, copy)
            }
        };
        peak = peak.max(kept.saturating_add(eval_peak));
        kept = kept.saturating_add(retained);
    }
    let out = command_output_bytes(cmd);
    (peak.max(kept.saturating_add(out)), out)
}

fn operand_bytes(df: Option<Frame<'_>>, op: &BoundNode) -> (u128, u128) {
    match op {
        Node::Data(name) => {
            let copy = column_copy_bytes(df, name);
            (copy, copy)
        }
        Node::Command(cmd) if cmd.args.slot.is_some() => (0, 0),
        _ => {
            let (eval_peak, res) = node_bytes(df, op);
            (eval_peak.max(res.saturating_add(8)), 8)
        }
    }
}

fn column_copy_bytes(df: Option<Frame<'_>>, name: &str) -> u128 {
    match df {
        None => 8,
        Some(frame) => match frame.column(name) {
            Ok(col) if col.as_f64().is_none() => 8,
            _ => 0,
        },
    }
}

fn command_output_bytes(cmd: &Command<Bound>) -> u128 {
    match (cmd.name.as_str(), cmd.sub.as_deref()) {
        ("increase" | "repeat", _) | ("style", Some("bullish" | "bearish")) => 1,
        ("style", _) => 4,
        _ => 8,
    }
}

/// Admit the bytes a directive execution over `df` (plus `mark_count` anchors) will
/// materialize before reserving anchor vectors, operand buffers, or outputs.
#[inline]
pub(crate) fn admit_execution(df: Frame<'_>, node: &Ast, mark_count: usize) -> Result<()> {
    admit_rows(df, node, df.height(), mark_count)
}

#[inline]
pub(super) fn admit_rows(df: Frame<'_>, node: &Ast, rows: usize, mark_count: usize) -> Result<()> {
    let max_bytes = (rows as u128)
        .saturating_mul(node.max_row_bytes() as u128)
        .saturating_add((mark_count as u128).saturating_mul(node.max_anchor_bytes() as u128));
    if max_bytes <= u128::from(volas_core::host_memory()) {
        return Ok(());
    }
    admit_rows_slow(df, node, rows, mark_count)
}

#[cold]
#[inline(never)]
fn admit_rows_slow(df: Frame<'_>, node: &Ast, rows: usize, mark_count: usize) -> Result<()> {
    let row_bytes = continuation_row_bytes(Some(df), node.node(), node.continuation());
    let exec_bytes = (rows as u128).saturating_mul(row_bytes);
    let explicit_prefix = mark_count > 0 && super::prefix::requires_prefix_checkpoint(node);
    let plan = super::anchor_plan::AnchorPlan::for_regular_marks(node, df.origin(), mark_count, explicit_prefix);
    let total = exec_bytes.saturating_add(plan.peak_bytes);
    volas_core::admit_bytes(rows.max(mark_count), total, "directive output values")
}

#[inline]
pub(super) fn admit_marked(df: Frame<'_>, node: &Ast, marks: &[usize]) -> Result<()> {
    let rows = df.height();
    let max_bytes = (rows as u128)
        .saturating_mul(node.max_row_bytes() as u128)
        .saturating_add((marks.len() as u128).saturating_mul(node.max_anchor_bytes() as u128));
    if max_bytes <= u128::from(volas_core::host_memory()) {
        return Ok(());
    }
    admit_marked_slow(df, node, marks)
}

#[cold]
#[inline(never)]
fn admit_marked_slow(df: Frame<'_>, node: &Ast, marks: &[usize]) -> Result<()> {
    let rows = df.height();
    let row_bytes = continuation_row_bytes(Some(df), node.node(), node.continuation());
    let exec_bytes = (rows as u128).saturating_mul(row_bytes);
    let plan = super::anchor_plan::AnchorPlan::for_marks(node, marks);
    let total = exec_bytes.saturating_add(plan.peak_bytes);
    volas_core::admit_bytes(rows.max(marks.len()), total, "directive output values")
}

pub(super) fn mark_count(origin: usize, height: usize) -> usize {
    let spacing = volas_core::dataframe::ANCHOR_SPACING;
    (spacing - origin % spacing..height).step_by(spacing).len()
}

pub(super) fn marks(df: &DataFrame) -> Result<Vec<usize>> {
    let spacing = volas_core::dataframe::ANCHOR_SPACING;
    let iter = (spacing - df.origin() % spacing..df.height()).step_by(spacing);
    let mut out = volas_core::reserve_rows(iter.len(), "checkpoint marks")?;
    out.extend(iter);
    Ok(out)
}

pub(super) fn admit_and_marks(df: &DataFrame, node: &Ast, want_anchors: bool) -> Result<Vec<usize>> {
    let count = if want_anchors { mark_count(df.origin(), df.height()) } else { 0 };
    volas_core::admit_bytes(df.height(), super::working_bytes(node, df.height()), "directive working values")?;
    admit_execution(df.into(), node, count)?;
    if want_anchors { marks(df) } else { Ok(Vec::new()) }
}

/// The full computation of `node` over `df` and its carried states: the state as of the
/// last row and the one before (`None` for a directive with no resume).
pub fn execute_with_states(df: &DataFrame, node: &Ast) -> Result<WithStates> {
    let (column, state, before, _) = execute_marked(df.into(), node, &[])?;
    Ok((column, state, before))
}

/// Compute values and capture anchor checkpoints that can replace earlier history.
pub fn execute_with_states_and_anchors(df: &DataFrame, node: &Ast) -> Result<WithCheckpoints> {
    if super::prefix::requires_prefix_checkpoint(node) {
        let requested = admit_and_marks(df, node, true)?;
        let (column, state, before, _) = execute_marked(df.into(), node, &[])?;
        let anchors = super::prefix::anchors(df, node, &requested)?;
        return Ok((column, state, before, anchors));
    }
    let (column, state, before, points) = execute_anchored(df, node)?;
    Ok((column, state, before, super::history::checkpoints(df, node, points)))
}

/// Cache execution requests anchors only for carried recursions. Every node in a
/// chain shares that root request and the same continuation encoder.
pub fn execute_for_cache(df: &DataFrame, node: &Ast) -> Result<WithCheckpoints> {
    df.check_computed_positions()?;
    let want_anchors = crate::lookback::history(node).recursive()
        && !super::prefix::requires_prefix_checkpoint(node);
    let requested = admit_and_marks(df, node, want_anchors)?;
    let (column, state, before, points) = execute_marked(df.into(), node, &requested)?;
    Ok((column, state, before, super::history::checkpoints(df, node, points)))
}

pub(super) fn execute_anchored(df: &DataFrame, node: &Ast) -> Result<WithAnchors> {
    let requested = admit_and_marks(df, node, true)?;
    execute_marked(df.into(), node, &requested)
}

pub(super) fn execute_marked(df: Frame<'_>, node: &Ast, requested: &[usize]) -> Result<WithAnchors> {
    volas_core::admit_bytes(df.height(), super::working_bytes(node, df.height()), "directive working values")?;
    admit_marked(df, node, requested)?;
    if super::chain::chained(node) {
        return super::chain::with_marked(df.data(), node, requested);
    }
    if let Some(done) = one_pass(df, node, requested)? {
        return Ok(done);
    }
    let col = crate::exec::execute_node(df, node.node())?;
    let (state, before) = capture_in(df, node);
    Ok((col, state, before, Vec::new()))
}

/// The carried states of `node` over `df`'s rows: the state as of the row before the
/// last (one capture pass, read in place), then the last row's continuation from it.
pub fn capture(df: &DataFrame, node: &Ast) -> (Option<Vec<f64>>, Option<Vec<f64>>) {
    capture_in(df.into(), node)
}

fn capture_in(df: Frame<'_>, node: &Ast) -> (Option<Vec<f64>>, Option<Vec<f64>>) {
    let h = df.height();
    if h == 0 {
        return (None, None);
    }
    let before = super::initial_state::initial_state_in(df, node, h - 1);
    let after = before
        .as_deref()
        .and_then(|b| super::resume::resume_carried(df, node, b, h - 1..h, df.origin(), super::prefix::Use::Preserve).map(|(_, state)| state))
        .or_else(|| super::initial_state::initial_state_in(df, node, h));
    match after {
        Some(after) => (Some(after), before),
        None => (None, None),
    }
}

/// The one-pass computation of a carried line: `Ok(None)` when it has no batch/resume path,
/// the frame is too short for a head past the warm-up, or a path declines. Operand or
/// allocation errors propagate unchanged.
fn one_pass(df: Frame<'_>, node: &Ast, marks: &[usize]) -> Result<Option<WithAnchors>> {
    let Continuation::Own(cmd) = node.continuation() else { return Ok(None); };
    let h = df.height();
    let head = crate::lookback::warm_span(lookback(node));
    let short = h < head.saturating_add(2);
    if short && !super::prefix::requires_prefix_checkpoint(node) { return Ok(None); }
    let bc = super::bound(cmd);
    let recursive = bc.spec.history(bc.args) == crate::spec::History::Recursive;
    if recursive {
        if let Some(pass) = super::batch::recursive_pass(df, &bc, marks)? { return Ok(Some(pass)); }
    } else {
        let plan = super::anchor_plan::AnchorPlan::for_command_rows(&bc, false, marks, None);
        plan.admit(super::working_bytes(node, h), h)?;
        let ops = crate::operands::Operands::new(df, bc.series);
        if let Some(pass) = super::batch::compute(&ops, &bc, marks, plan.kernel_reserve(&bc))? {
            let encoder = super::state::FrameEncoder::new(&ops, &bc, false, None).with_kernel(&pass.after);
            let (Some(after), Some(before)) = (encoder.try_capture(h, &pass.after)?, encoder.try_capture(h - 1, &pass.before)?) else { return Ok(None); };
            let mut points = super::state::FramedPoints::try_with_capacity(marks.len(), plan.framed_reserve(), after.len())?;
            for (end, kernel) in pass.points.iter() { points.capture(&encoder, end, kernel)?; }
            if marks.contains(&(h - 1)) { points.push(h - 1, &before)?; }
            let points = points.finish()?;
            return Ok(Some((Column::f64(pass.values), Some(after), Some(before), points)));
        }
    }
    if short { return Ok(None); }
    let plan = super::anchor_plan::AnchorPlan::for_command_rows(&bc, recursive, marks, None);
    plan.admit(super::working_bytes(node, h), h)?;
    let head = marks.first().copied().filter(|&mark| mark < head).unwrap_or(head);
    let Some(mut state) = super::initial_state::initial_state_in(df, node, head) else { return Ok(None); };
    use super::prefix::Use::Preserve;
    // the head's values in front of the resumed rows, the last row after them
    let head_frame = df.slice_data(0, head)?;
    let head_values = crate::exec::execute_node(df.sliced(&head_frame), node.node())?;
    let mut values = volas_core::reserve_rows(h, "directive output values")?;
    values.extend(into_f64(head_values)?);
    let mut from = head;
    let mut points = super::state::FramedPoints::try_with_capacity(marks.len(), plan.framed_reserve(), state.len())?;
    if marks.contains(&head) { points.push(head, &state)?; }
    for end in marks.iter().copied().filter(|&end| end > head && end < h - 1) {
        let Some(next) = super::resume::resume_into(df, node, &state, from..end, df.origin(), Preserve, &mut values) else { return Ok(None); };
        state = next;
        points.push(end, &state)?;
        from = end;
    }
    let Some(before) = super::resume::resume_into(df, node, &state, from..h - 1, df.origin(), Preserve, &mut values) else { return Ok(None); };
    if marks.contains(&(h - 1)) { points.push(h - 1, &before)?; }
    let Some(after) = super::resume::resume_into(df, node, &before, h - 1..h, df.origin(), Preserve, &mut values) else { return Ok(None); };
    Ok(Some((Column::f64(values), Some(after), Some(before), points.finish()?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::VolasError;

    #[test]
    fn admission_accounts_for_borrowed_columns_conversions_and_ast_shapes() {
        let df = DataFrame::new(
            vec!["close".into(), "i".into()],
            vec![Column::f64(vec![1.0]), Column::i64(vec![2])],
            None,
        )
        .unwrap();
        let bind = |expr: &str| {
            let parsed = crate::parse(expr).unwrap();
            crate::bind_frame_resolved(&parsed, &|n| df.has_column(n).then(|| n.to_string()), expr).unwrap()
        };
        let half_host = usize::try_from(volas_core::host_memory() / 16).unwrap() + 2;

        // Borrowed f64 operand drops from 16 B/row worst case to 8 B/row in the slow check.
        let ema_f64 = bind("ema:5@close");
        assert_eq!(ema_f64.max_row_bytes(), 16);
        assert_eq!(continuation_row_bytes(Some((&df).into()), ema_f64.node(), ema_f64.continuation()), 8);
        assert!(admit_rows((&df).into(), &ema_f64, half_host, 0).is_ok());

        // Non-f64 operand needs an 8 B/row f64 copy plus 8 B/row output -> refused past half host RAM.
        let ema_i64 = bind("ema:5@i");
        assert_eq!(continuation_row_bytes(Some((&df).into()), ema_i64.node(), ema_i64.continuation()), 16);
        assert!(matches!(admit_rows((&df).into(), &ema_i64, half_host, 0), Err(VolasError::Memory(_))));

        // Passthrough Data / Name, bare command, bool/i32 commands, unary, binary, and chain shapes.
        assert_eq!(continuation_row_bytes(Some((&df).into()), bind("close").node(), bind("close").continuation()), 0);
        let bare_col = crate::parse("close").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), bare_col.node(), bare_col.continuation()), 0);
        let bare_cmd = crate::parse("tr").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), bare_cmd.node(), bare_cmd.continuation()), 8);
        let style_bool = crate::parse("style.bullish@(1),(1)").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), style_bool.node(), style_bool.continuation()), 24);
        let style_i32 = crate::parse("style.doji@(1),(1),(1),(1)").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), style_i32.node(), style_i32.continuation()), 40);
        let unary_not = crate::parse("~(1 == 1)").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), unary_not.node(), unary_not.continuation()), 17);
        let unary_neg = crate::parse("-(1)").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), unary_neg.node(), unary_neg.continuation()), 16);
        let chain = crate::parse("ma:5@(ema:5@(1))").unwrap();
        assert_eq!(continuation_row_bytes(Some((&df).into()), chain.node(), chain.continuation()), 16);
    }

    #[test]
    fn marks_and_one_pass_refuse_huge_zero_column_frames_directly() {
        let huge = DataFrame::from_columns(Vec::new(), Vec::new(), (1usize << 53) - 10).unwrap();
        assert!(matches!(marks(&huge), Err(VolasError::Memory(_))));
        for expr in ["ema:5@(1)", "ma:5@(1)", "avgprice@(1),(1),(1),(1)"] {
            let node = crate::parse(expr).unwrap();
            assert!(matches!(one_pass((&huge).into(), &node, &[]), Err(VolasError::Memory(_))), "{expr}");
        }
    }
}
