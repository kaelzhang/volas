//! Bind admitted circular storage to the directive's canonical node and chain codec.

use std::cell::Cell;
use volas_core::{DataFrame, Result, VolasError, materialization::AdmittedWorkspace, dataframe::{CacheSession, RingLayout, RingNode, RingSeed, RingSnapshot, RingStep}};
use crate::spec::Resume;
use crate::types::{Ast, Bound, ChainPlan, Command, Continuation};

use super::{BoundCommand, Node, RowAction, chain_node, chain_span, kept_from, row_action, row_values, transition};
use crate::exec_resume::scalar::StepOutcome;
use crate::exec_resume::{bound, holds_operands, recursive, resume_of, row};

/// The codec's reach and kernel bound also price the cache's live layout.
pub(in crate::exec_resume) fn layout(cmd: &BoundCommand) -> Option<RingLayout> {
    let recursive = cmd.spec.history(cmd.args) == crate::spec::History::Recursive;
    Some(RingLayout {
        reach: kept_from(cmd, recursive),
        slots: u8::try_from(cmd.spec.series.len()).ok()?,
        // The canonical origin precedes the kernel words in its seed view.
        kernel_words: crate::exec_resume::anchor_plan::kernel_max_len(cmd)?.checked_add(1)?,
    })
}

pub(in crate::exec_resume) fn output_layout(span: usize) -> RingLayout {
    RingLayout { reach: span, slots: 1, kernel_words: 0 }
}

pub(crate) fn advance(
    session: &mut CacheSession<'_>, df: &DataFrame, ast: &Ast, (at, since): (usize, usize),
) -> Result<StepOutcome> {
    if at >= df.height() || !holds_operands(df, ast, at, since) {
        return Ok(StepOutcome::Declined);
    }
    let snapshot_words = session.snapshot_words();
    match ast.continuation() {
        Continuation::Own(cmd) if resume_of(cmd) == Resume::Step => {
            let Some(layout) = super::ring_layout(&bound(cmd)) else { return Ok(StepOutcome::NotApplicable); };
            let handled = Cell::new(false);
            let value = session.step_ring_words_in(
                df, &[layout], snapshot_words,
                |words, seeds| {
                    seeds[0] = decode_node(cmd, words, &handled)?;
                    Some(())
                },
                encode_own,
                |df, ring, workspace, resident| {
                    handled.set(true);
                    planned_step(df, cmd, at, ring, 0, workspace, resident, |_, _, _| None)
                },
            )?;
            Ok(outcome(handled.get(), value))
        }
        Continuation::Chain(plan) if !plan.integer_result => {
            advance_chain(session, df, plan, at, snapshot_words)
        }
        _ => Ok(StepOutcome::NotApplicable),
    }
}

fn advance_chain(
    session: &mut CacheSession<'_>, df: &DataFrame, plan: &ChainPlan, at: usize, snapshot_words: usize,
) -> Result<StepOutcome> {
    let count = plan.nodes.len().checked_mul(2)
        .ok_or_else(|| VolasError::Memory("rolling state capacity overflows".into()))?;
    let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
    let mut owned;
    let layouts = if count <= inline.len() {
        &mut inline[..count]
    } else {
        // Large plans admit their transient descriptors before opening state.
        session.admit_ring_layouts(count)?;
        owned = Vec::new();
        volas_core::reserve_row_storage(count, "rolling state layouts", |n| owned.try_reserve_exact(n))?;
        owned.resize(count, RingLayout::default());
        &mut owned[..]
    };
    for (own, layouts) in plan.nodes.iter().zip(layouts.chunks_exact_mut(2)) {
        let Continuation::Own(cmd) = own.continuation() else { return Ok(StepOutcome::NotApplicable); };
        if resume_of(cmd) != Resume::Step {
            return Ok(StepOutcome::NotApplicable);
        }
        let Some(layout) = super::ring_layout(&bound(cmd)) else { return Ok(StepOutcome::NotApplicable); };
        layouts[0] = layout;
        layouts[1] = super::ring_output_layout(plan.span);
    }
    let handled = Cell::new(false);
    let value = session.step_ring_words_in(
        df, layouts, snapshot_words,
        |words, seeds| decode_chain(plan, words, seeds, &handled),
        encode_chain,
        |df, ring, workspace, resident| {
            handled.set(true);
            super::super::chain::advance_row(df, plan, at, ring, |ring, slot, cmd| {
                let value = continued!(planned_step(df, cmd, at, ring, slot * 2, workspace, resident, |ring, slot, wanted| {
                    output_at(ring, slot, wanted, at)
                })?);
                let mut output = [0.0; 8];
                output[0] = value;
                ring.push_row(slot * 2 + 1, output)?;
                Ok(Some(()))
            }, |ring, slot, wanted| output_at(ring, slot, wanted, at))
        },
    )?;
    Ok(outcome(handled.get(), value))
}

fn outcome(handled: bool, value: Option<f64>) -> StepOutcome {
    if handled {
        StepOutcome::stepped(value)
    } else {
        StepOutcome::NotApplicable
    }
}

fn output_at(ring: &RingStep<'_>, slot: usize, wanted: usize, at: usize) -> Option<f64> {
    ring.tail_value(slot.checked_mul(2)?.checked_add(1)?, 0, at.checked_sub(wanted)?)
}

fn decode_node<'a>(cmd: &Command<Bound>, words: &'a [f64], handled: &Cell<bool>) -> Option<RingSeed<'a>> {
    let bound = bound(cmd);
    let Some(node) = Node::read(words).filter(|node| node.admits(&bound, recursive(cmd))) else {
        handled.set(true);
        return None;
    };
    if super::super::window::is_legacy_projection(&bound, node.kernel) {
        return None;
    }
    if node.reach != super::ring_layout(&bound)?.reach {
        return None;
    }
    Some(RingSeed {
        tails: std::array::from_fn(|slot| node.tail(slot)),
        kernel: &words[5..6 + node.kernel.len()],
    })
}

fn decode_chain<'a>(plan: &ChainPlan, words: &'a [f64], seeds: &mut [RingSeed<'a>], handled: &Cell<bool>) -> Option<()> {
    let Some(span) = chain_span(words).filter(|&span| span == plan.span) else {
        handled.set(true);
        return None;
    };
    let mut at = 1;
    for (own, seeds) in plan.nodes.iter().zip(seeds.chunks_exact_mut(2)) {
        let Some((state, output)) = chain_node(words, &mut at, span) else {
            handled.set(true);
            return None;
        };
        let Continuation::Own(cmd) = own.continuation() else { return None; };
        seeds[0] = decode_node(cmd, state, handled)?;
        seeds[1].tails[0] = Some(output);
    }
    if at != words.len() {
        handled.set(true);
        return None;
    }
    Some(())
}

fn encode_own(snapshot: RingSnapshot<'_>, out: &mut [f64]) {
    encode_node(snapshot.node(0).expect("a rolling command"), out);
}

fn encode_chain(snapshot: RingSnapshot<'_>, out: &mut [f64]) {
    let span = snapshot.node(1).expect("a chain output").layout.reach;
    out[0] = span as f64;
    let mut at = 1;
    for index in (0..snapshot.len()).step_by(2) {
        let node = snapshot.node(index).expect("a rolling chain command");
        let output = snapshot.node(index + 1).expect("a rolling chain output");
        let len = super::framed_words(node.layout.reach, node.layout.slots.into(), node.kernel.len() - 1);
        out[at] = len as f64;
        at += 1;
        encode_node(node, &mut out[at..at + len]);
        at += len;
        out[at..at + span].copy_from_slice(output.tails[0].expect("a chain output tail"));
        at += span;
    }
    assert_eq!(at, out.len());
}

fn encode_node(node: RingNode<'_>, out: &mut [f64]) {
    let (&origin, kernel) = node.kernel.split_first().expect("a rolling command origin");
    let reach = node.layout.reach;
    let slots = usize::from(node.layout.slots);
    assert!(node.tails.iter().enumerate().all(|(slot, tail)| {
        if slot < slots { tail.is_some_and(|tail| tail.len() == node.count && tail.len() <= reach) }
        else { tail.is_none() }
    }), "framed operands must match the rolling layout");
    out[..6].copy_from_slice(&[
        kernel.len() as f64, reach as f64, ((1 << slots) - 1) as f64,
        node.count as f64, (reach + 1) as f64, origin,
    ]);
    let end = 6 + kernel.len();
    out[6..end].copy_from_slice(kernel);
    let (tails, scratch) = out[end..].split_at_mut(reach * slots);
    for (slot, tail) in node.tails.into_iter().enumerate() {
        if slot >= slots { break; }
        let tail = tail.expect("each framed operand has a validated tail");
        let start = slot * reach;
        let pad = reach - tail.len();
        tails[start..start + pad].fill(f64::NAN);
        tails[start + pad..start + reach].copy_from_slice(tail);
    }
    scratch.fill(0.0);
}

/// Stage a ring row using the same transition as a canonical snapshot.
#[allow(clippy::too_many_arguments)]
fn planned_step(
    df: &DataFrame, cmd: &Command<Bound>, at: usize, ring: &mut RingStep<'_>, index: usize,
    workspace: Option<&AdmittedWorkspace>, resident: u128,
    slots: impl Fn(&RingStep<'_>, usize, usize) -> Option<f64>,
) -> Result<Option<f64>> {
    let command = bound(cmd);
    let count = continued!(ring.prior_count(index));
    let origin = continued!(df.origin().checked_add(at).and_then(|row| row.checked_sub(count)));
    let values = continued!(row_values(&command, at, |slot, default, wanted| {
        row::operand(df, cmd, slot, default, wanted, &|slot, wanted| slots(ring, slot, wanted))
    }));
    let kernel_len = continued!(ring.kernel_len(index).and_then(|len| len.checked_sub(1)));
    let action = continued!(row_action(&command, kernel_len, &values));
    if matches!(action, RowAction::Hold) {
        ring.hold_row(index)?;
        return Ok(Some(f64::NAN));
    }
    let hold = matches!(action, RowAction::ValidateHold);
    let entering = if hold { std::array::from_fn(|slot| ring.prior_value(index, slot).unwrap_or(0.0)) } else { values };
    ring.push_row(index, entering)?;
    let ops = continued!(ring.operands(index));
    let result = transition(df, &command, ops.tails, (origin, count), &ops.prev_kernel[1..], &mut ops.next_kernel[1..], values, workspace, resident)?;
    let value = continued!(result);
    if hold {
        ring.hold_row(index)?;
        return Ok(Some(f64::NAN));
    }
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sparse_tail_cannot_be_encoded_as_an_adjacent_slot() {
        let layout = RingLayout { reach: 1, slots: 3, kernel_words: 1 };
        let tails = [Some(&[1.0][..]), None, Some(&[3.0][..]), None, None, None, None, None];
        let mut words = [-0.0; 15];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            encode_node(RingNode { layout, tails, kernel: &[0.0], count: 1, cursor: 0 }, &mut words);
        }));
        assert!(result.is_err());
        assert!(words.iter().all(|word| word.to_bits() == (-0.0f64).to_bits()));
    }
}
