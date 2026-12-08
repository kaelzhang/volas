//! Open and advance the math rings and the physical output rings of bound commands.

use std::cell::Cell;

use volas_compute::resume::{IndicatorCodec, write_ring_state};
use volas_core::dataframe::{CacheSession, RingLayout, RingSeed, RingSnapshot, RingStep};
use volas_core::{DType, DataFrame, IndicatorOptions, Result, Scalar, VolasError};

use crate::exec_resume::scalar::StepOutcome;
use crate::exec_resume::{bound, holds_operands, recurrence, row};
use crate::types::{Ast, Bound, ChainPlan, Command, Continuation};

use super::{TYPED_NODE, chain_node, chain_output_words, chain_span, typed_words};

pub(crate) fn advance(
    session: &mut CacheSession<'_>, df: &DataFrame, ast: &Ast,
    (at, since): (usize, usize), options: IndicatorOptions,
) -> Result<StepOutcome> {
    if at >= df.height() || !holds_operands(df, ast, at, since, options) {
        return Ok(StepOutcome::Declined);
    }
    let absolute = df.origin().checked_add(at).ok_or_else(bad_ring)?;
    match ast.continuation() {
        Continuation::Own(command) => {
            let command_args = bound(command);
            crate::exec::cycle::validate_clocks(&command_args, options)?;
            let Some((codec, clock)) = recurrence::typed_codec(&command_args, options)?
            else { return Ok(StepOutcome::NotApplicable); };
            let count = codec.ring_node_count()?;
            let width = codec.max_state_words()?;
            if width.checked_add(1) != Some(session.snapshot_words()) {
                return Ok(StepOutcome::Declined);
            }
            let workspace = session.recovery_workspace("directive continuation", codec.peak_state_bytes()?)?;
            if count == 0 {
                return session.step_words_in(df, |_, prior, _, next, workspace_in, resident| {
                    let Some(prior) = typed_words(prior) else { return Ok(None); };
                    let storage = workspace_in.unwrap_or(&workspace);
                    let used = if workspace_in.is_some() { resident } else { 0 };
                    let Ok(cursor) = codec.inspect_words(prior.len(), |i| prior[i]) else { return Ok(None); };
                    if cursor.history_start != since || cursor.next_row != absolute { return Ok(None); }
                    let inputs = continued!(observations(df, command, at, |_, _| None)?);
                    let value = codec.advance_scalar_words(
                        prior, &mut next[1..], absolute, inputs.values(), clock, &storage.with_resident(used),
                    ).map_err(|error| recurrence::row_error(error, absolute))?;
                    next[0] = TYPED_NODE;
                    Ok(Some(scalar(value)))
                }).map(StepOutcome::stepped);
            }
            let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
            let mut large = Vec::new();
            let layouts = recurrence::layout_buffer(count, &mut inline, &mut large, |count| {
                session.admit_ring_layouts(count)
            })?;
            codec.ring_layouts(layouts)?;
            let snapshot_words = session.snapshot_words();
            session.step_ring_words_in(
                df, layouts, snapshot_words,
                |words, seeds| {
                    let words = typed_words(words)?;
                    if !cursor_matches(&codec, words, since, absolute) { return None; }
                    codec.seed_ring(words, seeds).ok()
                },
                encode_own,
                |_, ring, workspace_in, resident| {
                    let storage = workspace_in.unwrap_or(&workspace);
                    let used = if workspace_in.is_some() { resident } else { 0 };
                    let inputs = continued!(observations(df, command, at, |_, _| None)?);
                    codec.advance_scalar_ring(ring, 0, absolute, inputs.values(), clock, storage, used)
                        .map_err(|error| recurrence::row_error(error, absolute))
                        .map(|value| Some(scalar(value)))
                },
            ).map(StepOutcome::stepped)
        }
        Continuation::Chain(plan) if !plan.integer_result => advance_chain(session, df, plan, at, absolute, since, options),
        _ => Ok(StepOutcome::NotApplicable),
    }
}

fn bad_ring() -> VolasError {
    VolasError::Value("invalid directive ring".into())
}

fn capacity_error() -> VolasError {
    VolasError::Memory("directive ring capacity overflows".into())
}

fn scalar(value: Option<f64>) -> Scalar {
    value.map_or(Scalar::NA(DType::F64), Scalar::F64)
}

fn cursor_matches(codec: &IndicatorCodec, words: &[f64], since: usize, next: usize) -> bool {
    codec.inspect_words(words.len(), |i| words[i])
        .is_ok_and(|cursor| cursor.history_start == since && cursor.next_row == next)
}

struct Observations {
    cells: [Scalar; crate::operands::SLOTS],
    len: usize,
}

impl Observations {
    fn values(&self) -> &[Scalar] {
        &self.cells[..self.len]
    }
}

fn observations(
    df: &DataFrame, command: &Command<Bound>, at: usize,
    slots: impl Fn(usize, usize) -> Option<Option<f64>>,
) -> Result<Option<Observations>> {
    let names = command.args.spec.series;
    let mut cells = [Scalar::NA(DType::F64); crate::operands::SLOTS];
    for (slot, (cell, name)) in cells.iter_mut().zip(names).enumerate() {
        *cell = continued!(row::operand(df, command, slot, name, at, &slots)?);
    }
    recurrence::order_kernel_inputs(&command.name, &mut cells);
    Ok(Some(Observations { cells, len: names.len() }))
}

fn encode_own(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    words[0] = TYPED_NODE;
    write_ring_state(snapshot, 0..snapshot.len(), &mut words[1..])
        .expect("committed directive math ring");
}

fn advance_chain(
    session: &mut CacheSession<'_>, df: &DataFrame, plan: &ChainPlan, at: usize, absolute: usize,
    since: usize, options: IndicatorOptions,
) -> Result<StepOutcome> {
    if absolute.saturating_sub(since) < plan.span {
        return Ok(StepOutcome::Declined);
    }
    let mut count = 0usize;
    let mut width = 1usize;
    let mut peak = 0;
    let outputs = chain_output_words(plan.span).ok_or_else(capacity_error)?;
    for own in &plan.nodes {
        let Continuation::Own(command) = own.continuation() else { return Ok(StepOutcome::Declined); };
        let Some((codec, _)) = recurrence::typed_codec(&bound(command), options)?
        else { return Ok(StepOutcome::Declined); };
        let rings = codec.ring_node_count()?;
        count = count.checked_add(rings.max(1)).and_then(|n| n.checked_add(1)).ok_or_else(capacity_error)?;
        width = width.checked_add(codec.max_state_words()?)
            .and_then(|n| n.checked_add(outputs)?.checked_add(3)).ok_or_else(capacity_error)?;
        peak = peak.max(codec.peak_state_bytes()?);
    }
    if width != session.snapshot_words() { return Ok(StepOutcome::Declined); }

    let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
    let mut large = Vec::new();
    let layouts = recurrence::layout_buffer(count, &mut inline, &mut large, |count| {
        session.admit_ring_layouts(count)
    })?;
    let mut index = 0;
    for own in &plan.nodes {
        let Continuation::Own(command) = own.continuation() else { unreachable!("checked chain stage"); };
        let (codec, _) = recurrence::typed_codec(&bound(command), options)?.expect("checked math codec");
        let rings = codec.ring_node_count()?;
        if rings == 0 {
            layouts[index] = RingLayout { reach: 0, slots: 0, kernel_words: codec.max_state_words()? };
        } else {
            codec.ring_layouts(&mut layouts[index..index + rings])?;
        }
        index += rings.max(1);
        layouts[index] = RingLayout { reach: plan.span, slots: 1, kernel_words: 2 };
        index += 1;
    }
    let workspace = session.recovery_workspace("directive chain continuation", peak)?;
    let snapshot_words = session.snapshot_words();
    session.step_ring_words_in(
        df, layouts, snapshot_words,
        |words, seeds| decode_chain(plan, words, seeds, since, absolute, options),
        encode_chain,
        |df, ring, workspace_in, resident| {
            let storage = workspace_in.unwrap_or(&workspace);
            let resident = if workspace_in.is_some() { resident } else { 0 };
            let next_index = Cell::new(0);
            let find_output = |ring: &RingStep<'_>, slot: usize, wanted: usize| {
                let mut index = 0;
                let mut stage = 0;
                while index < layouts.len() {
                    if layouts[index].kernel_words == 2 && layouts[index].slots == 1 {
                        if stage == slot {
                            let back = at.checked_sub(wanted)?;
                            let expected = df.origin().checked_add(wanted)?;
                            return (ring.tail_position(index, back)? == expected)
                                .then(|| ring.tail_value(index, 0, back)).flatten();
                        }
                        stage += 1;
                    }
                    index += 1;
                }
                None
            };
            super::super::chain::advance_row(df, plan, at, ring, |ring, _, command| {
                let inputs = continued!(observations(df, command, at, |slot, wanted| find_output(ring, slot, wanted))?);
                let (codec, clock) = recurrence::typed_codec(&bound(command), options)?.expect("checked math codec");
                let rings = codec.ring_node_count()?;
                let index = next_index.get();
                let value = if rings == 0 {
                    ring.hold_row(index)?;
                    let operands = ring.operands(index).ok_or_else(bad_ring)?;
                    let prior = operands.prev_kernel;
                    codec.advance_scalar_words(
                        prior, operands.next_kernel, absolute, inputs.values(), clock, &storage.with_resident(resident),
                    ).map_err(|error| recurrence::row_error(error, absolute))?
                } else {
                    codec.advance_scalar_ring(ring, index, absolute, inputs.values(), clock, storage, resident).map_err(|error| recurrence::row_error(error, absolute))?
                };
                let output = index + rings.max(1);
                let mut row = [None; 8];
                row[0] = value;
                ring.push_row(output, absolute, row)?;
                next_index.set(output + 1);
                Ok(Some(()))
            }, find_output)
        },
    ).map(StepOutcome::stepped)
}

fn decode_chain<'a>(
    plan: &ChainPlan, words: &'a [f64], seeds: &mut [RingSeed<'a>],
    since: usize, absolute: usize, options: IndicatorOptions,
) -> Option<()> {
    let span = chain_span(words).filter(|&span| span == plan.span)?;
    let (mut at, mut index) = (1, 0);
    for own in &plan.nodes {
        let (state, output) = chain_node(words, &mut at, span)?;
        let Continuation::Own(command) = own.continuation() else { return None; };
        let (codec, _) = recurrence::typed_codec(&bound(command), options).ok()??;
        let math = typed_words(state)?;
        if !cursor_matches(&codec, math, since, absolute) { return None; }
        let rings = codec.ring_node_count().ok()?;
        if output.layout[1] != rings as f64 { return None; }
        if rings == 0 {
            seeds[index] = RingSeed { tails: [None; 8], positions: &[], kernel: math };
        } else {
            codec.seed_ring(math, seeds.get_mut(index..index + rings)?).ok()?;
        }
        index += rings.max(1);
        let expected = absolute.checked_sub(span)?;
        if !output.positions.iter().zip(expected..absolute).all(|(&word, row)| word == row as f64) { return None; }
        let mut tails = [None; 8];
        tails[0] = Some(output.tail);
        seeds[index] = RingSeed { tails, positions: output.positions, kernel: output.layout };
        index += 1;
    }
    (at == words.len() && index == seeds.len()).then_some(())
}

fn encode_chain(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    let mut start = 0;
    let mut write = 1;
    for index in 0..snapshot.len() {
        let node = snapshot.node(index).expect("committed chain ring");
        if node.layout.kernel_words != 2 || node.layout.slots != 1 { continue; }
        let span = node.layout.reach;
        words[0] = span as f64;
        words[write..write + 2].copy_from_slice(node.kernel);
        let width = node.kernel[0] as usize;
        let rings = node.kernel[1] as usize;
        write += 2;
        words[write] = TYPED_NODE;
        if rings == 0 {
            words[write + 1..write + width].copy_from_slice(snapshot.node(start).expect("committed word stage").kernel);
        } else {
            write_ring_state(snapshot, start..index, &mut words[write + 1..write + width])
                .expect("committed chain math rings");
        }
        write += width;
        let first = node.count - span;
        words[write..write + span].copy_from_slice(&node.positions[first..]);
        write += span;
        let tail = node.tails[0].expect("committed chain output");
        let (payload, validity) = words[write..write + span + span.div_ceil(32)].split_at_mut(span);
        validity.fill(0.0);
        for (i, dst) in payload.iter_mut().enumerate() {
            let value = tail.get(first + i).expect("retained chain output");
            *dst = value.unwrap_or(0.0);
            if value.is_some() {
                validity[i / 32] = f64::from((validity[i / 32] as u32) | (1 << (i % 32)));
            }
        }
        write += span + span.div_ceil(32);
        start = index + 1;
    }
    debug_assert_eq!(write, words.len());
}
