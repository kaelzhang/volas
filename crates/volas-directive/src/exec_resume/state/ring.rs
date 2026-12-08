//! Bind admitted circular storage to the directive's canonical node and chain codec.

use volas_core::{DataFrame, Result, VolasError, dataframe::{CacheSession, RingLayout, RingNode, RingSeed, RingSnapshot, RingStep}};
use crate::spec::Resume;
use crate::types::{Ast, Bound, ChainPlan, Command, Continuation};

use super::{BoundCommand, Node, chain_node, chain_span, kept_from};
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
) -> Result<Option<f64>> {
    if at >= df.height() || !holds_operands(df, ast, at, since) {
        return Ok(None);
    }
    let snapshot_words = session.snapshot_words();
    match ast.continuation() {
        Continuation::Own(cmd) if resume_of(cmd) == Resume::Step => {
            let Some(layout) = super::ring_layout(&bound(cmd)) else { return Ok(None); };
            session.step_ring_words(
                df, &[layout], snapshot_words,
                |words, seeds| {
                    seeds[0] = decode_node(cmd, words)?;
                    Some(())
                },
                encode_own,
                |df, ring| planned_step(df, cmd, at, ring, 0, |_, _, _| None),
            )
        }
        Continuation::Chain(plan) if !plan.integer_result => {
            advance_chain(session, df, plan, at, snapshot_words)
        }
        _ => Ok(None),
    }
}

fn advance_chain(
    session: &mut CacheSession<'_>, df: &DataFrame, plan: &ChainPlan, at: usize, snapshot_words: usize,
) -> Result<Option<f64>> {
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
        let Continuation::Own(cmd) = own.continuation() else { return Ok(None); };
        if resume_of(cmd) != Resume::Step {
            return Ok(None);
        }
        let Some(layout) = super::ring_layout(&bound(cmd)) else { return Ok(None); };
        layouts[0] = layout;
        layouts[1] = super::ring_output_layout(plan.span);
    }
    session.step_ring_words(
        df, layouts, snapshot_words,
        |words, seeds| decode_chain(plan, words, seeds),
        encode_chain,
        |df, ring| {
            for (slot, own) in plan.nodes.iter().enumerate() {
                let Continuation::Own(cmd) = own.continuation() else { return Ok(None); };
                let Some(value) = planned_step(df, cmd, at, ring, slot * 2, |ring, slot, wanted| {
                    output_at(ring, slot, wanted, at)
                })? else { return Ok(None); };
                let mut output = [0.0; 8];
                output[0] = value;
                ring.push_row(slot * 2 + 1, output)?;
            }
            Ok(row::evaluate(df, &plan.top, at, &|slot, wanted| output_at(ring, slot, wanted, at))
                .and_then(|value| value.float()))
        },
    )
}

fn output_at(ring: &RingStep<'_>, slot: usize, wanted: usize, at: usize) -> Option<f64> {
    ring.tail_value(slot.checked_mul(2)?.checked_add(1)?, 0, at.checked_sub(wanted)?)
}

fn decode_node<'a>(cmd: &Command<Bound>, words: &'a [f64]) -> Option<RingSeed<'a>> {
    let node = Node::read(words)?;
    let bound = bound(cmd);
    if !node.admits(&bound, recursive(cmd)) || node.reach != super::ring_layout(&bound)?.reach {
        return None;
    }
    Some(RingSeed {
        tails: std::array::from_fn(|slot| node.tail(slot)),
        kernel: &words[5..6 + node.kernel.len()],
    })
}

fn decode_chain<'a>(plan: &ChainPlan, words: &'a [f64], seeds: &mut [RingSeed<'a>]) -> Option<()> {
    let span = chain_span(words).filter(|&span| span == plan.span)?;
    let mut at = 1;
    for (own, seeds) in plan.nodes.iter().zip(seeds.chunks_exact_mut(2)) {
        let (state, output) = chain_node(words, &mut at, span)?;
        let Continuation::Own(cmd) = own.continuation() else { return None; };
        seeds[0] = decode_node(cmd, state)?;
        seeds[1].tails[0] = Some(output);
    }
    (at == words.len()).then_some(())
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
    out[..6].copy_from_slice(&[
        kernel.len() as f64, reach as f64, ((1 << slots) - 1) as f64,
        node.count as f64, (reach + 1) as f64, origin,
    ]);
    let end = 6 + kernel.len();
    out[6..end].copy_from_slice(kernel);
    let (tails, scratch) = out[end..].split_at_mut(reach * slots);
    for (slot, tail) in node.tails.into_iter().flatten().enumerate() {
        let start = slot * reach;
        let pad = reach - tail.len();
        tails[start..start + pad].fill(f64::NAN);
        tails[start + pad..start + reach].copy_from_slice(tail);
    }
    scratch.fill(0.0);
}

/// Step shared kernel arithmetic over the mirrored logical span.
fn planned_step(
    df: &DataFrame, cmd: &Command<Bound>, at: usize, ring: &mut RingStep<'_>, index: usize,
    slots: impl Fn(&RingStep<'_>, usize, usize) -> Option<f64>,
) -> Result<Option<f64>> {
    let command = bound(cmd);
    let recursive = recursive(cmd);
    let count = continued!(ring.prior_count(index));
    let origin = continued!(df.origin().checked_add(at).and_then(|row| row.checked_sub(count)));
    let mut values = [0.0; 8];
    for (slot, &default) in command.spec.series.iter().enumerate() {
        values[slot] = continued!(row::operand(df, cmd, slot, default, at, &|slot, wanted| {
            slots(ring, slot, wanted)
        }));
    }
    let codec = super::super::recurrence::codec(command.name, command.sub, command.args);
    let unseeded = ring.kernel_len(index) == Some(1);
    if recursive && (codec.is_none() || unseeded)
        && volas_compute::missing::any_missing(&values[..command.spec.series.len()])
    {
        if !unseeded {
            let repeated = std::array::from_fn(|slot| ring.prior_value(index, slot).unwrap_or(0.0));
            ring.push_row(index, repeated)?;
            let ops = continued!(ring.operands(index));
            continued!(super::super::scalar::step_of(
                &ops.tails, command.name, command.sub, command.args,
                &ops.prev_kernel[1..], ops.count, &mut ops.next_kernel[1..],
            ));
        }
        ring.hold_row(index)?;
        return Ok(Some(f64::NAN));
    }
    if recursive && unseeded {
        return Ok(None);
    }
    ring.push_row(index, values)?;
    let ops = continued!(ring.operands(index));
    let kernel = &ops.prev_kernel[1..];
    let next = &mut ops.next_kernel[1..];
    if let Some(codec) = codec {
        return Ok(codec.step(kernel, next, [values[0], values[1], values[2]]));
    }
    let count = ops.count;
    Ok(if recursive {
        super::super::scalar::step_of(&ops.tails, command.name, command.sub, command.args, kernel, count, next)
    } else {
        super::super::window::step_tail(df, &command, ops.tails, origin, kernel, count, next)
    })
}
