//! Buffer and prefix requirements for the selected directive execution.

use super::*;
use super::super::{as_command, bound, recurrence, state, workset};

pub(super) fn resume_prefix(node: &Ast, options: volas_compute::IndicatorOptions, state: &[f64], new_rows: usize) -> usize {
    match node.continuation() {
        Continuation::Own(cmd) => {
            let Ok(Some((codec, _))) = recurrence::typed_codec(&bound(cmd), options) else { return new_rows; };
            let Some(words) = state::typed_words(state) else { return new_rows; };
            codec.inspect_words(words.len(), |i| words[i]).map_or(new_rows, |cursor| {
                (cursor.next_row - cursor.history_start).saturating_add(new_rows)
            })
        }
        Continuation::Chain(chain) => {
            let mut cursor = 1;
            let span = state::chain_span(state).unwrap_or(0);
            chain.nodes.iter().filter_map(|own| {
                    state::chain_node(state, &mut cursor, span)
                .map(|(saved, _)| resume_prefix(own, options, saved, new_rows))
                }).max().unwrap_or(new_rows)
        }
        _ => new_rows,
    }
}

pub(super) fn nullable_operators(node: &BoundNode) -> u128 {
    match node {
        Node::Unary { operand, .. } => 1 + nullable_operators(operand),
        Node::Binary { left, right, .. } => {
            1 + nullable_operators(left) + nullable_operators(right)
        }
        Node::Command(cmd) => cmd.series.iter().map(nullable_operators).sum(),
        _ => 0,
    }
}

pub(super) fn indicator_scratch(df: Option<Frame<'_>>, node: &BoundNode, rows: usize) -> u128 {
    let recurse = |node: &BoundNode| indicator_scratch(df, node, rows);
    let own = |cmd: &Command<Bound>| {
        let options = df.map_or_else(volas_compute::IndicatorOptions::default, Frame::options);
        if crate::exec::special::window_request(&cmd.name, &cmd.args.values, options).is_some() {
            return workset::window_scratch(df, cmd, rows).unwrap_or(0);
        }
        if cmd.name == "repeat" {
            return 0;
        }
        let bound_cmd = bound(cmd);
        let codec = recurrence::typed_codec(&bound_cmd, options);
        let math = codec.and_then(|codec| {
                codec.map(|(codec, _)| codec.planning_scratch_bytes(rows, rows)).transpose()
            })
            .map(|bytes| bytes.unwrap_or(0)).unwrap_or(u128::MAX);
        let kernel_scratch = recurrence::kernel(&bound_cmd)
            .ok()
            .flatten()
            .map(|k| volas_compute::metadata::indicator_scratch_bytes(&k, rows))
            .unwrap_or(0);
        math.saturating_add(kernel_scratch)
    };
    match node {
        Node::Unary { op, operand } => {
            let casts = if *op == crate::types::UnaryOp::Neg {
                rows as u128 * 8 + rows.div_ceil(64) as u128 * 8
            } else { 0 };
            recurse(operand).max(casts)
        }
        Node::Binary { left, right, .. } => recurse(left).max(recurse(right)),
        Node::Command(cmd) if cmd.args.slot.is_none() => {
            own(cmd).max(cmd.series.iter().map(recurse).max().unwrap_or(0))
        }
        Node::Name(name) if df.is_none_or(|frame| !frame.has_column(name)) => {
            as_command(node)
            .as_deref().map_or(0, own)
        }
        _ => 0,
    }
}

pub(super) fn typed_working_bytes(
    continuation: &Continuation, options: volas_compute::IndicatorOptions, rows: usize, prefix: usize,
) -> u128 {
    match continuation {
        Continuation::None => 0,
        Continuation::Own(cmd) => {
            let bound = bound(cmd);
            recurrence::typed_work_bytes(&bound, options, rows, prefix)
                .map(|work| work.unwrap_or(0))
                .unwrap_or(u128::MAX)
        }
        Continuation::Chain(chain) => chain.nodes.iter().fold(0u128, |bytes, node| {
            bytes.saturating_add(typed_working_bytes(node.continuation(), options, rows, prefix))
        }),
    }
}

pub(super) fn row_storage(df: Option<Frame<'_>>, root: &BoundNode, continuation: &Continuation) -> (u128, u128) {
    match continuation {
        Continuation::Chain(plan) => {
            let mut peak = 0u128;
            for (k, own) in plan.nodes.iter().enumerate() {
                peak = peak.max((k as u128).saturating_mul(8).saturating_add(node_bytes(df, own.node()).0));
            }
            let (top, output) = node_bytes(df, &plan.top);
            (peak.max((plan.nodes.len() as u128).saturating_mul(8).saturating_add(top)), output)
        }
        Continuation::Own(_) | Continuation::None => node_bytes(df, root),
    }
}

pub(super) fn node_bytes(df: Option<Frame<'_>>, node: &BoundNode) -> (u128, u128) {
    match node {
        Node::Data(_) => (0, 0),
        Node::Name(name) if df.is_some_and(|frame| frame.has_column(name)) => (0, 0),
        Node::Name(_) => as_command(node).map_or((0, 0), |cmd| command_bytes(df, &cmd)),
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

pub(super) fn command_input_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>, typed: bool) -> (u128, u128) {
    // A typed pass borrows physical columns. Compute prices any conversion
    // its selected value kernel needs after resolving the operands.
    let native_comparison = cmd.name == "style" && matches!(cmd.sub.as_deref(), Some("bullish" | "bearish"));
    let mut kept = 0u128;
    let mut peak = 0u128;
    for (slot, default) in cmd.args.spec.series.iter().enumerate() {
        if typed && crate::operands::repeated_literal(&cmd.series, slot).is_some() {
            continue;
        }
        let (eval_peak, retained) = match crate::exec::operand(&cmd.series, slot) {
            Some(op) if native_comparison => node_bytes(df, op),
            None if native_comparison => (0, 0),
            Some(op) => operand_bytes(df, op, typed),
            None if typed => (0, 0),
            None => {
                let copy = column_copy_bytes(df, default);
                (copy, copy)
            }
        };
        peak = peak.max(kept.saturating_add(eval_peak));
        kept = kept.saturating_add(retained);
    }
    (peak, kept)
}

fn command_bytes(df: Option<Frame<'_>>, cmd: &Command<Bound>) -> (u128, u128) {
    let options = df.map_or_else(volas_compute::IndicatorOptions::default, Frame::options);
    let typed = recurrence::typed_codec(&bound(cmd), options)
        .is_ok_and(|codec| codec.is_some());
    let (peak, kept) = command_input_bytes(df, cmd, typed);
    let out = command_output_bytes(cmd);
    if typed {
        return (peak.max(kept.saturating_add(out)), out);
    }
    let recursive = cmd.args.spec.history(&cmd.args) == crate::spec::History::Recursive;
    let extra = if recursive { 8 } else { 0 };
    (peak.max(kept.saturating_add(out).saturating_add(extra)), out)
}

fn operand_bytes(df: Option<Frame<'_>>, op: &BoundNode, typed: bool) -> (u128, u128) {
    match op {
        Node::Scalar(_) => (8, 8),
        Node::Data(name) => {
            let copy = if typed { 0 } else { column_copy_bytes(df, name) };
            (copy, copy)
        }
        Node::Name(name) if df.is_some_and(|frame| frame.has_column(name)) => {
            let copy = if typed { 0 } else { column_copy_bytes(df, name) };
            (copy, copy)
        }
        Node::Command(cmd) if let Some(slot) = cmd.args.slot => {
            let copy = df.filter(|_| !typed).and_then(|frame| frame.try_slot(slot))
                .map_or(0, |(column, _)| {
                    if column.dtype() == volas_core::DType::F64 { 0 } else { 8
                    }
                });
            (copy, copy)
        }
        Node::Command(_) | Node::Unary { .. } | Node::Binary { .. } => {
            let (eval_peak, res) = node_bytes(df, op);
            let peak = if res == 8 { eval_peak } else { eval_peak.max(res.saturating_add(8)) };
            (peak, 8)
        }
        _ => {
            let (eval_peak, res) = node_bytes(df, op);
            (eval_peak.max(res.saturating_add(8)), 8)
        }
    }
}

pub(super) fn column_copy_bytes(df: Option<Frame<'_>>, name: &str) -> u128 {
    match df {
        None => 8,
        Some(frame) => match frame.column(name) {
            Ok(col) if col.dtype() != volas_core::DType::F64 => 8,
            _ => 0,
        },
    }
}

fn command_output_bytes(cmd: &Command<Bound>) -> u128 {
    match (cmd.name.as_str(), cmd.sub.as_deref()) {
        ("increase" | "repeat", _) | ("style", Some("bullish" | "bearish")) => 1,
        _ => 8,
    }
}
