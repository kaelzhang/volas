//! The bound continuation plan: commands run in post-order, followed by a scalar
//! stateless remainder. Recursive and resumable window nodes retain their kernel and
//! input tails; consumers read their output rings. A scalar step reads the plan directly
//! into reused scratch, without constructing frames, columns or temporary vectors.
//! Vector resume evaluates a bounded frame window. Both paths use `state` as their
//! sole serialization owner and produce the same carried representation.

use volas_core::{Column, Result, Validity, VolasError};

use super::{as_command, resume_of};
use crate::lookback::lookback_node;
use crate::operands::Frame;
use crate::spec::Resume;
use crate::types::{Ast, Bound, BoundNode, ChainPlan, Command, Continuation, Node, UnaryOp};

/// The only integer result of a stepped chain is a negated truth. An unknown
/// truth still belongs to that integer column, even when its scalar value is NA.
fn integer_result(node: &BoundNode) -> bool {
    let Node::Unary {
        op: UnaryOp::Neg,
        operand,
    } = node
    else {
        return false;
    };
    let mut operand = operand.as_ref();
    while let Node::Unary {
        op: UnaryOp::Neg,
        operand: inner,
    } = operand
    {
        operand = inner;
    }
    match operand {
        Node::Unary {
            op: UnaryOp::Not, ..
        } => true,
        Node::Binary { op, .. } => !op.is_arithmetic(),
        _ => false,
    }
}

/// A command with a published continuation kernel.
fn keeps_state(node: &BoundNode) -> bool {
    if !matches!(node, Node::Command(_) | Node::Name(_)) {
        return false;
    }
    as_command(node).is_some_and(|c| resume_of(&c) != Resume::Recompute)
}

/// The nodes of `node` that keep a state, children first.
fn stateful<'a>(node: &'a BoundNode, out: &mut Vec<&'a BoundNode>) {
    match node {
        Node::Command(c) => c.series.iter().for_each(|s| stateful(s, out)),
        Node::Unary { operand, .. } => stateful(operand, out),
        Node::Binary { left, right, .. } => {
            stateful(left, out);
            stateful(right, out);
        }
        Node::Data(_) | Node::Name(_) | Node::Scalar(_) => {}
    }
    if keeps_state(node) {
        out.push(node);
    }
}

/// Whether `node` continues through a state chain: some node below its top keeps a
/// state (a command whose operands keep none continues by its own resume), and every node
/// that keeps one resumes.
pub(crate) fn plan(node: &BoundNode) -> Continuation {
    let mut nodes = Vec::new();
    stateful(node, &mut nodes);
    let own_only = nodes.len() == 1 && std::ptr::eq(nodes[0], node);
    if !nodes.is_empty() && !own_only {
        let top = substitute(node, &nodes);
        // Outputs of stateful children come from their rings. Each remaining operand
        // needs its warm-up before the oldest row its consumer's kernel still reads;
        // `input_span` is the minimum when finite-window nodes read their carried tails.
        let top_lookback = lookback_node(&top);
        let mut frame_span = top_lookback;
        let mut input_span = top_lookback;
        let prepared = (0..nodes.len())
            .map(|k| {
                let own = crate::bind::seal_bound(own_node(&nodes, k));
                frame_span = frame_span.max(own.resume_rows());
                input_span = input_span.max(own.resume_inputs());
                own
            })
            .collect();
        return Continuation::Chain(ChainPlan {
            nodes: prepared,
            top: Box::new(top),
            span: crate::lookback::warm_span(lookback_node(node)),
            integer_result: integer_result(node),
            frame_span,
            input_span,
        });
    }
    if let Some(c) = as_command(node).filter(|c| resume_of(c) != Resume::Recompute) {
        Continuation::Own(Box::new(c.into_owned()))
    } else {
        Continuation::None
    }
}

/// The decision is stored at binding time; this hot-path check never walks the tree.
pub(super) fn chained(node: &Ast) -> bool {
    matches!(node.continuation(), Continuation::Chain(_))
}

fn chain_plan(node: &Ast) -> &ChainPlan {
    let Continuation::Chain(plan) = node.continuation() else {
        unreachable!("a chained directive")
    };
    plan
}

/// `node` with each of its completed subtrees (by identity) read from its slot.
fn substitute(node: &BoundNode, done: &[&BoundNode]) -> BoundNode {
    if let Some(k) = done.iter().position(|d| std::ptr::eq(*d, node)) {
        let command = match node {
            Node::Command(command) => std::borrow::Cow::Borrowed(command),
            _ => as_command(node).expect("a stateful command"),
        };
        let mut args = command.args.clone();
        args.slot = Some(k);
        return Node::Command(Command {
            name: command.name.clone(),
            sub: command.sub.clone(),
            args,
            series: Vec::new(),
        });
    }
    match node {
        Node::Command(c) => Node::Command(Command {
            name: c.name.clone(),
            sub: c.sub.clone(),
            args: c.args.clone(),
            series: c.series.iter().map(|s| substitute(s, done)).collect(),
        }),
        Node::Unary { op, operand } => Node::Unary {
            op: *op,
            operand: Box::new(substitute(operand, done)),
        },
        Node::Binary { left, op, right } => Node::Binary {
            left: Box::new(substitute(left, done)),
            op: *op,
            right: Box::new(substitute(right, done)),
        },
        Node::Data(_) | Node::Name(_) | Node::Scalar(_) => node.clone(),
    }
}

/// The `k`-th stateful node with its children read from their slots.
fn own_node(nodes: &[&BoundNode], k: usize) -> BoundNode {
    match nodes[k] {
        Node::Command(c) => Node::Command(Command {
            name: c.name.clone(),
            sub: c.sub.clone(),
            args: c.args.clone(),
            series: c
                .series
                .iter()
                .map(|s| substitute(s, &nodes[..k]))
                .collect(),
        }),
        other => Node::Command(as_command(other).expect("a stateful command").into_owned()),
    }
}

fn keep(
    df: Frame<'_>,
    chain: &mut Vec<f64>,
    state: &[f64],
    math_nodes: usize,
    col: &Column,
    end: usize,
    span: usize,
) -> Result<()> {
    assert!(
        matches!(col.dtype(), volas_core::DType::F64 | volas_core::DType::Bool),
        "chain stages have float or bool outputs, got {}",
        col.dtype()
    );
    let extra = super::state::chain_output_words(span)
        .and_then(|width| width.checked_add(state.len())?.checked_add(2))
        .ok_or_else(|| VolasError::Memory("chain state capacity overflows".into()))?;
    df.reserve(
        chain,
        extra,
        "chain continuation",
        size_of_val(state) as u128 + col.storage_bytes(),
    )?;
    chain.push(state.len() as f64);
    chain.push(math_nodes as f64);
    chain.extend_from_slice(state);
    let start = end - span;
    let origin = df.origin();
    super::state::extend_chain_output(
        chain,
        span,
        |i| (origin + start + i) as f64,
        |i| col.is_valid(start + i).then(|| col.get_f64(start + i)),
    );
    Ok(())
}

pub(super) fn evaluate(
    df: Frame<'_>,
    node: &Ast,
    marks: &[usize],
) -> volas_core::Result<super::states::WithAnchors> {
    df.check_computed_positions()?;
    let plan = chain_plan(node);
    let h = df.height();
    let l = h.min(plan.span);
    let prior_l = h.saturating_sub(1).min(plan.span);
    let mut slots = df.alloc(plan.nodes.len(), "chain slots", 0)?;
    let df = df.with_resident(slots.capacity() as u128 * size_of::<Column>() as u128);
    let mut after = if l == 0 {
        None
    } else {
        Some(df.repeat(l as f64, 1, "continuation state", 0)?)
    };
    let mut before = if prior_l != 0 {
        Some(df.repeat(prior_l as f64, 1, "continuation state", 8)?)
    } else {
        None
    };
    let mut points =
        super::state::FramedPoints::try_with_plan(marks.len(), marks.len(), df.storage())?;
    for &end in marks {
        points.push(end, &[end.min(plan.span) as f64])?;
    }
    let carried_bytes = |after: &Option<Vec<f64>>, before: &Option<Vec<f64>>| {
        (after.as_ref().map_or(0, Vec::capacity) + before.as_ref().map_or(0, Vec::capacity)) as u128
            * 8
    };
    let mut slot_bytes = 0;
    for own in &plan.nodes {
        let carried = carried_bytes(&after, &before);
        let live = df.with_resident(slot_bytes + carried + points.allocated_bytes());
        let frame = Frame::with_slots(df.data(), &slots, df.storage_ref())
            .with_origin(df.origin())
            .with_proof_opt(df.proof())
            .inherit_storage(live)
            .in_chain();
        let Continuation::Own(command) = own.continuation() else {
            unreachable!("chain stage");
        };
        let math_nodes = super::recurrence::typed_codec(&super::bound(command), df.options())?
            .filter(|(codec, _)| codec.retention_policy() == volas_compute::resume::RetentionPolicy::Fixed)
            .map(|(codec, _)| codec.ring_node_count())
            .transpose()?
            .unwrap_or(0);
        let (col, a, b, snapshots) = super::states::execute_planned(frame, own, marks, false)?;
        after = match after.zip(a.as_deref()) {
            Some((mut chain, a)) => {
                keep(df, &mut chain, a, math_nodes, &col, h, l)?;
                Some(chain)
            }
            None => None,
        };
        drop(a);
        before = match before.zip(b.as_deref()) {
            Some((mut chain, b)) => {
                keep(
                    df,
                    &mut chain,
                    b,
                    math_nodes,
                    &col,
                    h.saturating_sub(1),
                    prior_l,
                )?;
                Some(chain)
            }
            None => None,
        };
        let mut widths = df.alloc(
            marks.len(),
            "checkpoint snapshots",
            size_of_val(marks) as u128,
        )?;
        let state_at = |end, snapshots: &mut std::iter::Peekable<_>| {
            if end == h - 1 {
                b.as_deref()
            } else {
                while snapshots.peek().is_some_and(|&(row, _)| row < end) {
                    snapshots.next();
                }
                snapshots
                    .next_if(|&(row, _)| row == end)
                    .map(|(_, state): (_, &volas_compute::StateWords)| &**state)
            }
        };
        let mut captured = snapshots.iter().peekable();
        for (end, chain) in points.iter() {
            widths.push(state_at(end, &mut captured).map_or(0, |state| {
                chain
                    .len()
                    .saturating_add(2)
                    .saturating_add(state.len())
                    .saturating_add(
                        super::state::chain_output_words(end.min(plan.span)).unwrap_or(usize::MAX),
                    )
            }));
        }
        let carried = carried_bytes(&after, &before);
        let transform_live = df.with_resident(
            slot_bytes
                + col.allocated_bytes()
                + carried
                + b.as_ref().map_or(0, Vec::capacity) as u128 * 8
                + snapshots.allocated_bytes(),
        );
        let mut captured = snapshots.iter().peekable();
        points.try_transform(widths, transform_live.storage(), |end, chain, words| {
            // The transform visits only the nonzero widths planned by state_at.
            let state = state_at(end, &mut captured).expect("planned checkpoint state");
            let span = end.min(plan.span);
            words.extend_from_slice(chain)?;
            words.push(state.len() as f64)?;
            words.push(math_nodes as f64)?;
            words.extend_from_slice(state)?;
            words.extend(super::state::column_chain_output(&col, df.origin(), end, span))?;
            Ok(true)
        })?;
        slot_bytes += col.allocated_bytes();
        slots.push(col);
    }
    let carried = carried_bytes(&after, &before);
    let live = df.with_resident(slot_bytes + points.allocated_bytes() + carried);
    let top = crate::exec::evaluate_node(
        Frame::with_slots(df.data(), &slots, df.storage_ref())
            .with_origin(df.origin())
            .with_proof_opt(df.proof())
            .inherit_storage(live),
        &plan.top,
    )?;
    let finish_live = df.with_resident(slot_bytes + carried + top.allocated_bytes());
    Ok((top, after, before, points.finish_in(finish_live.storage())?))
}

/// The chain of `node` as of `df`'s row `end - 1`.
pub(super) fn capture(
    df: Frame<'_>,
    node: &Ast,
    end: usize,
) -> volas_core::Result<Option<Vec<f64>>> {
    let head = if end == df.height() {
        None
    } else {
        Some(continued!(super::propagate_memory(df.slice_data(0, end))?))
    };
    let frame = head.as_ref().map_or(df, |head| df.sliced(head, 0));
    Ok(continued!(super::propagate_memory(evaluate(frame, node, &[]))?).1)
}

pub(super) fn live(df: Frame<'_>, node: &Ast, words: &[f64]) -> Result<Option<Vec<f64>>> {
    if !super::state::configured(node, words, df.options()) {
        return Ok(None);
    }
    let mut live = df.alloc(words.len(), "live chain words", size_of_val(words) as u128)?;
    live.extend_from_slice(words);
    Ok(Some(live))
}

/// Continue the chained `node` from `chain` (as of row `from - 1`) over rows `[from,
/// end)`: those rows' values and the chain as of row `end - 1`. `None` when the chain
/// does not fit the directive or a node's resume declines (the caller recomputes).
pub(super) fn resume(
    df: Frame<'_>,
    node: &Ast,
    chain: &[f64],
    rows: std::ops::Range<usize>,
    since: usize,
) -> volas_core::Result<Option<(Column, Vec<f64>)>> {
    let (from, end) = (rows.start, rows.end);
    let plan = chain_plan(node);
    let l = continued!(super::state::chain_span(chain));
    if l == 0 || l > plan.span {
        return Ok(None);
    }
    let end = end.min(df.height());
    if from > end {
        return Ok(None);
    }
    let (new, held) = (end - from, from.min(l));
    let total = continued!(held.checked_add(new));
    let needed = plan
        .input_span
        .min((df.origin() + from).saturating_sub(since));
    if held < needed {
        return Ok(None);
    }
    let workspace = df.storage();
    let chain_bytes = size_of_val(chain) as u128;
    let (win, window_bytes) =
        df.slice_data_for_execution(from - held, end, &workspace, chain_bytes)?;
    let df = df.with_resident(window_bytes);
    let mut slots = df.alloc(plan.nodes.len(), "chain slots", chain_bytes)?;
    let mut df = df.with_resident(slots.capacity() as u128 * size_of::<Column>() as u128);
    let next_l = l
        .checked_add(new)
        .map(|span| span.min(plan.span))
        .ok_or_else(|| VolasError::Memory("chain range overflows".into()))?;
    let mut next = df.repeat(next_l as f64, 1, "continuation state", chain_bytes)?;
    let mut at = 1;
    for own in &plan.nodes {
        let (state, ring) = continued!(super::state::chain_node(chain, &mut at, l));
        let resident = chain_bytes - size_of_val(state) as u128 + next.capacity() as u128 * 8;
        let frame = Frame::with_slots(&win, &slots, df.storage_ref())
            .with_origin(df.origin() + from - held)
            .with_proof_opt(df.proof())
            .inherit_storage(df.with_resident(resident))
            .in_chain();
        let Some((col, state)) = super::resume::resume_for(frame, own, state, held..total, since)?
        else {
            return Ok(None);
        };
        let resident = chain_bytes
            + next.capacity() as u128 * 8
            + col.storage_bytes()
            + state.capacity() as u128 * 8;
        let stored = l - held..l;
        let expect = df
            .origin()
            .checked_add(from - held)
            .ok_or_else(|| VolasError::Value("invalid chain range".into()))?;
        if !ring.positions[stored.clone()]
            .iter()
            .zip(expect..)
            .all(|(&saved, row)| super::state::matches_state_index(saved, row))
        {
            return Ok(None);
        }
        let valid = Validity::from_valid_iter(
            total,
            stored
                .clone()
                .map(|row| ring.tail.get(row).flatten().is_some())
                .chain((0..col.len()).map(|row| col.is_valid(row))),
        )?;
        let values = match col.dtype() {
            volas_core::DType::F64 => {
                let mut values = df.alloc(total, "chain resume values", resident)?;
                values.extend(
                    stored
                        .clone()
                        .map(|row| ring.tail.get(row).flatten().unwrap_or(0.0)),
                );
                values.extend((0..col.len()).map(|row| {
                    if col.is_valid(row) {
                        col.get_f64(row)
                    } else {
                        0.0
                    }
                }));
                let frame = df.with_resident(resident + values.capacity() as u128 * 8);
                frame.storage().check(total, total.div_ceil(64) as u128 * 8)?;
                Column::f64_with(values, valid)?
            }
            volas_core::DType::Bool => {
                let mut values = df.alloc(total, "chain resume values", resident)?;
                values.extend(
                    stored
                        .clone()
                        .map(|row| ring.tail.get(row).flatten().is_some_and(|v| v != 0.0)),
                );
                values.extend((0..col.len()).map(|row| col.is_valid(row) && col.get_f64(row) != 0.0));
                let frame = df.with_resident(resident + values.capacity() as u128);
                frame.storage().check(total, total.div_ceil(64) as u128 * 8)?;
                Column::bool_with(values, valid)?
            }
            _ => {
                return Err(VolasError::DType(
                    "chain stage did not return float or bool values".into(),
                ));
            }
        };
        let retained = next_l.saturating_sub(new);
        let recent = l - retained..l;
        let next_width = super::state::chain_output_words(next_l)
            .and_then(|width| width.checked_add(state.len())?.checked_add(2))
            .ok_or_else(|| VolasError::Memory("chain state capacity overflows".into()))?;
        df.with_resident(resident + values.storage_bytes())
            .reserve(&mut next, next_width, "chain continuation", 0)?;
        next.push(state.len() as f64);
        next.push(ring.layout[1]);
        next.extend_from_slice(&state);
        let start = df
            .origin()
            .checked_add(end)
            .and_then(|end| end.checked_sub(next_l))
            .ok_or_else(|| VolasError::Value("invalid chain output range".into()))?;
        let appended_start = (held + new).saturating_sub(next_l.min(new));
        super::state::extend_chain_output(
            &mut next,
            next_l,
            |i| (start + i) as f64,
            |i| {
                if i < retained {
                    ring.tail.get(recent.start + i).flatten()
                } else {
                    let row = appended_start + (i - retained);
                    values.is_valid(row).then(|| values.get_f64(row))
                }
            },
        );
        df = df.with_resident(values.storage_bytes());
        slots.push(values);
    }
    if at != chain.len() {
        return Ok(None);
    }
    let frame = Frame::with_slots(&win, &slots, df.storage_ref())
        .with_origin(df.origin() + from - held)
        .with_proof_opt(df.proof())
        .inherit_storage(df.with_resident(chain_bytes + next.capacity() as u128 * 8));
    let top = continued!(super::propagate_memory(crate::exec::evaluate_node(
        frame, &plan.top
    ))?);
    drop(slots);
    drop(win);
    let output = if held == 0 {
        top
    } else {
        let live = chain_bytes + next.capacity() as u128 * 8 + top.storage_bytes();
        workspace.check(new, live + top.slice_bytes(held, held + new))?;
        top.slice(held, held + new)?
    };
    Ok(Some((output, next)))
}

/// Visit the carried nodes in dependency order and publish the expression only
/// after all its node outputs exist in the staged representation.
pub(super) fn advance_row<C>(
    df: &crate::live::LiveFrame,
    plan: &ChainPlan,
    row: usize,
    stages: &mut C,
    mut advance: impl FnMut(&mut C, usize, &Command<Bound>) -> volas_core::Result<Option<()>>,
    output: impl Fn(&C, usize, usize) -> Option<Option<f64>>,
) -> volas_core::Result<Option<volas_core::Scalar>> {
    if plan.integer_result || row >= df.height() {
        return Ok(None);
    }
    for (slot, own) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = own.continuation() else {
            return Ok(None);
        };
        continued!(advance(stages, slot, cmd)?);
    }
    Ok(
        super::row::evaluate(df.frame(), df.origin(), &plan.top, row, &|slot, wanted| {
            output(stages, slot, wanted)
        })?
        .map(|value| value.scalar()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{Column, DataFrame};
    use volas_compute::IndicatorOptions;

    #[test]
    fn resume_rejects_negative_zero_chain_position() {
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0])],
            None,
        )
        .unwrap();
        let node = crate::bind_frame(
            &crate::parse("ma:2@(ema:1)").unwrap(),
            &|n| df.has_column(n),
        )
        .unwrap();
        let options = IndicatorOptions::default();
        let df1 = df.slice_data(0, 1).unwrap();
        let (_, after1, _, _) = crate::exec_resume::execute_for_cache(&df1, &node, options).unwrap();
        let mut words = after1.expect("1-row chain state").to_vec();
        let span = super::super::state::chain_span(&words).unwrap();
        let mut at = 1;
        let (state, _) = super::super::state::chain_node(&words, &mut at, span).unwrap();
        let pos_idx = 3 + state.len();
        assert_eq!(words[pos_idx], 0.0);
        words[pos_idx] = -0.0;

        let ws = volas_core::MemoryBudget::host_default().workspace("test");
        let frame = Frame::new(&df, &ws).with_options(options);
        let resumed = resume(frame, &node, &words, 1..3, 0).unwrap();
        assert!(resumed.is_none(), "chain resume must reject -0.0 position word");
    }
}
