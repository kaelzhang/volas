//! The bound continuation plan: commands run in post-order, followed by a scalar
//! stateless remainder. Recursive and resumable window nodes retain their kernel and
//! input tails; consumers read their output rings. A scalar step reads the plan directly
//! into reused scratch, without constructing frames, columns or temporary vectors.
//! Vector resume evaluates a bounded frame window. Both paths use `state` as their
//! sole serialization owner and produce the same carried representation.

use volas_core::{Column, DataFrame};

use super::{as_command, resume_of};
use crate::complete::into_f64;
use crate::operands::Frame;
use crate::lookback::lookback_node;
use crate::spec::Resume;
use crate::types::{Ast, Bound, BoundNode, ChainPlan, Command, Continuation, Node, UnaryOp};

/// The only integer result of a stepped chain is a negated truth. An unknown
/// truth still belongs to that integer column, even when its scalar value is NA.
fn integer_result(node: &BoundNode) -> bool {
    let Node::Unary { op: UnaryOp::Neg, operand } = node else { return false; };
    let mut operand = operand.as_ref();
    while let Node::Unary { op: UnaryOp::Neg, operand: inner } = operand {
        operand = inner;
    }
    match operand {
        Node::Unary { op: UnaryOp::Not, .. } => true,
        Node::Binary { op, .. } => !op.is_arithmetic(),
        _ => false,
    }
}

/// A command with a published continuation kernel.
fn keeps_state(node: &BoundNode) -> bool {
    if !matches!(node, Node::Command(_) | Node::Name(_)) {
        return false;
    }
    as_command(node).is_some_and(|c| {
        // A Willr operand is evaluated over its consumer's retained input window.
        // The standalone command still uses its own row step.
        c.name != "willr" && resume_of(&c) != Resume::Recompute
    })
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
        let prepared = (0..nodes.len()).map(|k| {
            let own = Ast::bound(own_node(&nodes, k));
            frame_span = frame_span.max(own.resume_rows());
            input_span = input_span.max(own.resume_inputs());
            own
        }).collect();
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
    let Continuation::Chain(plan) = node.continuation() else { unreachable!("a chained directive") };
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
        Node::Unary { op, operand } => Node::Unary { op: *op, operand: Box::new(substitute(operand, done)) },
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
            series: c.series.iter().map(|s| substitute(s, &nodes[..k])).collect(),
        }),
        other => Node::Command(as_command(other).expect("a stateful command").into_owned()),
    }
}

/// `values` (of rows `[0, len)`) on the `l` rows before `end`, missing before row 0.
fn tail(values: &[f64], end: usize, l: usize) -> impl Iterator<Item = f64> + '_ {
    (end as isize - l as isize..end as isize).map(move |i| if i < 0 { f64::NAN } else { values[i as usize] })
}

/// Append one node's state and its last `l` values (of rows before `end`) to `chain`.
fn keep(df: Frame<'_>, chain: &mut Vec<f64>, state: &[f64], values: &[f64], end: usize, l: usize) -> volas_core::Result<()> {
    super::state::try_push_chain(chain, state, l, tail(values, end, l), df.storage())
}

pub(super) fn evaluate(df: Frame<'_>, node: &Ast, marks: &[usize], seal: bool, periodic: bool) -> volas_core::Result<super::states::WithAnchors> {
    let plan = chain_plan(node);
    let h = df.height();
    let l = h.min(plan.span);
    let prior_l = h.saturating_sub(1).min(plan.span);
    let mut slots = df.alloc(plan.nodes.len(), "chain slots", 0)?;
    let df = df.with_resident(slots.capacity() as u128 * size_of::<Column>() as u128);
    let mut after = Some(df.repeat(l as f64, 1, "continuation state", 0)?);
    let mut before = if prior_l != 0 {
        Some(df.repeat(prior_l as f64, 1, "continuation state", 8)?)
    } else { None };
    let mut points = super::state::FramedPoints::try_with_plan(marks.len(), marks.len(), df.storage())?;
    for &end in marks { points.push(end, &[end.min(plan.span) as f64])?; }
    for own in &plan.nodes {
        let frame = Frame::with_slots(df.data(), &slots).inherit_storage(df);
        let child = if periodic {
            super::anchor_plan::AnchorPlan::for_periodic(own, marks.len())
        } else {
            super::anchor_plan::AnchorPlan::for_marks(own, marks)
        };
        let (col, mut a, b, snapshots) = super::states::execute_planned(frame, own, marks, child, periodic)?;
        if seal && super::prefix::requires_prefix_checkpoint(own) {
            a = super::prefix::seal(frame, own, h)?;
        }
        let values = into_f64(col)?;
        after = match after.zip(a.as_deref()) {
            Some((mut chain, a)) => { keep(df, &mut chain, a, &values, h, l)?; Some(chain) }
            None => None,
        };
        drop(a);
        before = match before.zip(b.as_deref()) {
            Some((mut chain, b)) => { keep(df, &mut chain, b, &values, h.saturating_sub(1), prior_l)?; Some(chain) }
            None => None,
        };
        let mut widths = df.alloc(marks.len(), "checkpoint snapshots", size_of_val(marks) as u128)?;
        let state_at = |end, at: &mut usize| {
            if end == h - 1 { b.as_deref() }
            else {
                while snapshots.get(*at).is_some_and(|(row, _)| *row < end) { *at += 1; }
                snapshots.get(*at).filter(|(row, _)| *row == end).map(|(_, state)| &**state)
            }
        };
        let mut snapshot_at = 0;
        for (end, chain) in points.iter() {
            widths.push(state_at(end, &mut snapshot_at).map_or(0, |state| {
                chain.len().saturating_add(1).saturating_add(state.len()).saturating_add(end.min(plan.span))
            }));
        }
        let mut snapshot_at = 0;
        points.try_transform(widths, |end, chain, words| {
            // The transform visits only the nonzero widths planned by state_at.
            let state = state_at(end, &mut snapshot_at).expect("planned checkpoint state");
            let span = end.min(plan.span);
            words.extend_from_slice(chain)?;
            words.push(state.len() as f64)?;
            words.extend_from_slice(state)?;
            words.extend(tail(&values, end, span))?;
            Ok(true)
        })?;
        slots.push(Column::f64(values));
    }
    let top = crate::exec::evaluate_node(Frame::with_slots(df.data(), &slots).inherit_storage(df), &plan.top)?;
    Ok((top, after, before, points.finish()?))
}

/// The chain of `node` as of `df`'s row `end - 1`.
pub(super) fn capture(df: Frame<'_>, node: &Ast, end: usize, seal: bool) -> volas_core::Result<Option<Vec<f64>>> {
    let head = if end == df.height() { None } else { Some(continued!(super::propagate_memory(df.slice_data(0, end))?)) };
    let frame = head.as_ref().map_or(df, |head| df.sliced(head));
    Ok(continued!(super::propagate_memory(evaluate(frame, node, &[], seal, false))?).1)
}

pub(super) fn live(df: Frame<'_>, node: &Ast, words: &[f64]) -> volas_core::Result<Option<Vec<f64>>> {
    let plan = chain_plan(node);
    let span = continued!(super::state::chain_span(words).filter(|span| (1..=plan.span).contains(span)));
    let resident = size_of_val(words) as u128;
    let mut live = df.repeat(words[0], 1, "live chain words", resident)?;
    let mut at = 1;
    for own in &plan.nodes {
        let (state, ring) = continued!(super::state::chain_node(words, &mut at, span));
        if super::prefix::requires_prefix_checkpoint(own) {
            let frame = df.with_resident(resident - size_of_val(state) as u128 + live.capacity() as u128 * 8);
            let state = continued!(super::prefix::live(frame, own, state)?);
            let frame = df.with_resident(resident + (state.capacity() - state.len()) as u128 * 8);
            super::state::try_push_chain(&mut live, &state, ring.len(), ring.iter().copied(), frame.storage())?;
        } else {
            let frame = df.with_resident(resident - size_of_val(state) as u128);
            super::state::try_push_chain(&mut live, state, ring.len(), ring.iter().copied(), frame.storage())?;
        }
    }
    Ok((at == words.len()).then_some(live))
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
    prefix: super::prefix::Use,
    rebuild: bool,
) -> volas_core::Result<Option<(Column, Vec<f64>)>> {
    let (from, end) = (rows.start, rows.end);
    let plan = chain_plan(node);
    let l = continued!(super::state::chain_span(chain));
    if l == 0 || l > plan.span { return Ok(None); }
    let end = end.min(df.height());
    if from > end {
        return Ok(None);
    }
    let (new, held) = (end - from, from.min(l));
    let total = continued!(held.checked_add(new));
    let needed = plan.input_span.min((df.origin() + from).saturating_sub(since));
    if held < needed { return Ok(None); }
    let prefix_frame = df;
    let storage = df.storage().is_none().then(|| {
        super::plan::DirectiveExecPlan::resume_chain_in(df, node, chain, from..end, &mut volas_core::MemoryBudget::host_default())
    }).transpose()?;
    let df = df.with_fallback_storage(storage.as_ref());
    let workspace = df.storage();
    let chain_bytes = size_of_val(chain) as u128;
    let (win, window_bytes) = df.slice_data_for_execution(from - held, end, df.storage(), chain_bytes)?;
    let df = df.with_resident(window_bytes);
    let mut slots = df.alloc(plan.nodes.len(), "chain slots", chain_bytes)?;
    let mut df = df.with_resident(slots.capacity() as u128 * size_of::<Column>() as u128);
    let next_l = (l + new).min(plan.span);
    let mut next = df.repeat(next_l as f64, 1, "continuation state", chain_bytes)?;
    let mut at = 1;
    for own in &plan.nodes {
        let (state, ring) = continued!(super::state::chain_node(chain, &mut at, l));
        let resident = chain_bytes - size_of_val(state) as u128 + next.capacity() as u128 * 8;
        let frame = Frame::with_slots(&win, &slots).inherit_storage(df.with_resident(resident));
        let Some((col, state)) = super::resume::resume_for(frame, own, state, held..total, since, prefix)? else {
            if rebuild && df.origin() == since && super::state::admits(node, chain)
                && super::prefix::needs_stage(frame, own, state, held..total)?
            {
                drop(next);
                drop(slots);
                drop(win);
                return super::resume::restart_deferred(prefix_frame, node, from..end, prefix, chain.len());
            }
            return Ok(None);
        };
        // the node's values over the window: those remembered, then the new rows'
        let appended = continued!(super::propagate_memory(into_f64(col))?);
        let resident = chain_bytes + (next.capacity() as u128 + appended.capacity() as u128 + state.capacity() as u128) * 8;
        let mut values = df.alloc(total, "chain resume values", resident)?;
        values.extend_from_slice(&ring[l - held..]);
        values.extend(appended);
        let ring = ring.iter().copied().chain(values[held..].iter().copied()).skip(l + new - next_l);
        let frame = df.with_resident(chain_bytes + values.capacity() as u128 * 8);
        super::state::try_push_chain(&mut next, &state, next_l, ring, frame.storage())?;
        df = df.with_resident(values.capacity() as u128 * 8);
        slots.push(Column::f64(values));
    }
    if at != chain.len() {
        return Ok(None);
    }
    let frame = Frame::with_slots(&win, &slots).inherit_storage(df.with_resident(chain_bytes + next.capacity() as u128 * 8));
    let top = continued!(super::propagate_memory(crate::exec::evaluate_node(frame, &plan.top))?);
    drop(slots);
    drop(win);
    let output = if held == 0 {
        top
    } else {
        if let Some(workspace) = workspace {
            let live = chain_bytes + next.capacity() as u128 * 8 + top.storage_bytes();
            workspace.check(new, live + top.slice_bytes(held, held + new))?;
        }
        top.slice(held, held + new)?
    };
    Ok(Some((output, next)))
}

/// Visit the carried nodes in dependency order and publish the expression only
/// after all its node outputs exist in the staged representation.
pub(super) fn advance_row<C>(
    df: &DataFrame, plan: &ChainPlan, row: usize, stages: &mut C,
    mut advance: impl FnMut(&mut C, usize, &Command<Bound>) -> volas_core::Result<Option<()>>,
    output: impl Fn(&C, usize, usize) -> Option<f64>,
) -> volas_core::Result<Option<f64>> {
    if plan.integer_result || row >= df.height() { return Ok(None); }
    for (slot, own) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = own.continuation() else { return Ok(None); };
        if resume_of(cmd) != Resume::Step { return Ok(None); }
        continued!(advance(stages, slot, cmd)?);
    }
    Ok(super::row::evaluate(df, &plan.top, row, &|slot, wanted| output(stages, slot, wanted))
        .and_then(|value| value.float()))
}

/// Step with canonical checkpoints while borrowing each node and its output tail.
pub(super) fn step(
    df: &DataFrame, node: &Ast, chain: &[f64], row: usize, next: &mut [f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>, resident: u128,
) -> volas_core::Result<Option<f64>> {
    let plan = chain_plan(node);
    if chain.len() != next.len() || super::state::chain_span(chain) != Some(plan.span) {
        return Ok(None);
    }
    next[0] = chain[0];
    let mut stages = (1, next);
    let value = advance_row(df, plan, row, &mut stages, |(at, next), _, cmd| {
        let begin = *at;
        let (state, prior_ring) = continued!(super::state::chain_node(chain, at, plan.span));
        let (done, pending) = next.split_at_mut(begin);
        let slots = |slot, wanted| ring_value(plan.span, done, slot, wanted, row);
        pending[0] = chain[begin];
        let (next_state, ring) = continued!(super::state::chain_part_mut(pending, state.len(), plan.span));
        let value = continued!(super::state::planned_step(df, &super::bound(cmd), state, row, next_state, workspace, resident, |slot, default, wanted| {
            super::row::operand(df, cmd, slot, default, wanted, &slots)
        })?);
        let (newest, prior) = continued!(ring.split_last_mut());
        prior.copy_from_slice(&prior_ring[1..]);
        *newest = value;
        Ok(Some(()))
    }, |(_, next), slot, wanted| ring_value(plan.span, next, slot, wanted, row))?;
    if stages.0 != chain.len() { return Ok(None); }
    Ok(value)
}

/// A value of the chain `words` — of [`step`]'s, which retains `plan.span` output rows.
fn ring_value(l: usize, words: &[f64], slot: usize, wanted: usize, row: usize) -> Option<f64> {
    let mut at = 1;
    for _ in 0..slot {
        super::state::chain_node(words, &mut at, l)?;
    }
    let (_, ring) = super::state::chain_node(words, &mut at, l)?;
    ring.get(l.checked_sub(row.checked_sub(wanted)?.checked_add(1)?)?).copied()
}
