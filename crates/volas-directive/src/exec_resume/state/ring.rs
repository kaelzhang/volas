//! Open and advance the math rings and the physical output rings of bound commands.

use std::cell::Cell;

use volas_compute::resume::{IndicatorCodec, write_ring_state};
use volas_core::dataframe::{CacheSession, RingLayout, RingSeed, RingSnapshot, RingStep};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{DType, DataFrame, IndicatorOptions, Result, Scalar, VolasError};

use crate::exec_resume::scalar::StepOutcome;
use crate::exec_resume::{bound, holds_operands, recurrence, row};
use crate::types::{Ast, Bound, ChainPlan, Command, Continuation};

use super::{TYPED_NODE, chain_node, chain_output_words, chain_span, typed_words};
use super::inline::InlineRecurrence;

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
            if command_args.name == "mavp" {
                return Ok(StepOutcome::NotApplicable);
            }
            let count = codec.ring_node_count()?;
            let prefix = successor_prefix(absolute, since)?;
            let width = if count == 0 {
                codec.ring_state_words()?
            } else {
                codec.state_words_for_prefix(prefix)?
            };
            let snapshot_words = width.checked_add(1).ok_or_else(capacity_error)?;
            let inline = count == 0 && InlineRecurrence::supports(command_args.name, snapshot_words);
            if count == 0 && !inline && snapshot_words != session.snapshot_words() {
                return Ok(StepOutcome::Declined);
            }
            let workspace = session.recovery_workspace("directive continuation", 0)?;
            if inline {
                return session.step_live(
                    df,
                    |state| state.live().or_else(|| {
                        let words = state.words()?;
                        InlineRecurrence::supports(command_args.name, words.len())
                            .then(|| InlineRecurrence::from_words(words, None))
                    }),
                    |_, state: &mut InlineRecurrence| {
                        let prior = continued!(typed_words(state.current()));
                        if !cursor_matches(&codec, prior, since, absolute) { return Ok(None); }
                        let inputs = continued!(observations(df, command, at, |_, _| None)?);
                        let next_words = if state.current().len() == snapshot_words {
                            snapshot_words
                        } else {
                            words_for_prefix(&codec, prefix)?
                        };
                        state.advance(next_words, |prior, next| {
                            let value = continued!(recurrence::resume_value(codec.advance_scalar_words(
                                &prior[1..], &mut next[1..], absolute, inputs.values(), clock, &workspace,
                            ), absolute)?);
                            Ok(Some(scalar(value)))
                        })
                    },
                ).map(StepOutcome::stepped);
            }
            if count == 0 && matches!(command_args.name, "ema" | "atr") {
                let layout = RingLayout { reach: 0, slots: 0, kernel_words: width };
                return session.step_ring_words_in(
                    df, &[layout], width + 1,
                    |words, seeds| {
                        let words = typed_words(words)?;
                        if !cursor_matches(&codec, words, since, absolute) { return None; }
                        seeds[0] = word_seed(words);
                        Some(())
                    },
                    encode_recurrence,
                    |_, ring, workspace_in, resident| {
                        let storage = recovery_storage(&workspace, workspace_in, resident);
                        let inputs = continued!(observations(df, command, at, |_, _| None)?);
                        let value = continued!(recurrence::resume_value(advance_words(
                            &codec, ring, 0, absolute, inputs.values(), clock, &storage,
                        ), absolute)?);
                        Ok(Some(scalar(value)))
                    },
                ).map(StepOutcome::stepped);
            }
            if count == 0 {
                return session.step_words_in(df, |_, prior, _, next, workspace_in, resident| {
                    let Some(prior) = typed_words(prior) else { return Ok(None); };
                    let storage = recovery_storage(&workspace, workspace_in, resident);
                    let Ok(cursor) = codec.inspect_words(prior.len(), |i| prior[i]) else { return Ok(None); };
                    if cursor.history_start != since || cursor.next_row != absolute { return Ok(None); }
                    let inputs = continued!(observations(df, command, at, |_, _| None)?);
                    let value = continued!(recurrence::resume_value(codec.advance_scalar_words(
                        prior, &mut next[1..], absolute, inputs.values(), clock, &storage,
                    ), absolute)?);
                    next[0] = TYPED_NODE;
                    Ok(Some(scalar(value)))
                }).map(StepOutcome::stepped);
            }
            let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
            let mut large = Vec::new();
            let layouts = recurrence::layout_buffer(count, &mut inline, &mut large, |count| {
                session.admit_ring_layouts(count)
            })?;
            codec.ring_layouts_for_prefix(prefix, layouts)?;
            session.step_ring_words_in(
                df, layouts, snapshot_words,
                |words, seeds| {
                    let words = typed_words(words)?;
                    if !cursor_matches(&codec, words, since, absolute) { return None; }
                    codec.seed_ring(words, seeds).ok()
                },
                encode_own,
                |_, ring, workspace_in, resident| {
                    let storage = recovery_storage(&workspace, workspace_in, resident);
                    let inputs = continued!(observations(df, command, at, |_, _| None)?);
                    if recurrence::wide_hhv_row(&command_args, inputs.values()) { return Ok(None); }
                    let value = continued!(recurrence::resume_value(
                        codec.advance_scalar_ring(ring, 0, absolute, inputs.values(), clock, &storage, 0), absolute)?);
                    Ok(Some(scalar(value)))
                },
            ).map(StepOutcome::stepped)
        }
        Continuation::Chain(_) if super::super::mavp::contains(ast) => Ok(StepOutcome::NotApplicable),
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

fn successor_prefix(absolute: usize, since: usize) -> Result<usize> {
    absolute.checked_sub(since).and_then(|rows| rows.checked_add(1)).ok_or_else(bad_ring)
}

fn words_for_prefix(codec: &IndicatorCodec, prefix: usize) -> Result<usize> {
    codec.state_words_for_prefix(prefix)?.checked_add(1).ok_or_else(capacity_error)
}

fn recovery_storage(
    fallback: &AdmittedWorkspace, caller: Option<&AdmittedWorkspace>, resident: u128,
) -> AdmittedWorkspace {
    if let Some(caller) = caller {
        return caller.with_resident(resident);
    }
    // The host workspace already accounts for the committed session. A cold
    // open or wide trial can add more resident storage during the transaction.
    let baseline = u128::from(volas_core::host_memory().saturating_sub(fallback.remaining_bytes().unwrap_or(0)));
    fallback.with_resident(resident.saturating_sub(baseline))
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

fn word_seed(kernel: &[f64]) -> RingSeed<'_> {
    RingSeed { tails: [None; 8], positions: &[], kernel }
}

pub(in crate::exec_resume) fn encode_recurrence(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    words[0] = TYPED_NODE;
    words[1..].copy_from_slice(snapshot.node(0).expect("committed recurrence").kernel);
}

fn advance_words(
    codec: &IndicatorCodec, ring: &mut RingStep<'_>, index: usize, absolute: usize,
    inputs: &[Scalar], clock: volas_core::Clock, workspace: &AdmittedWorkspace,
) -> Result<Option<f64>> {
    ring.hold_row(index)?;
    let operands = ring.operands(index).ok_or_else(bad_ring)?;
    codec.advance_scalar_words(operands.prev_kernel, operands.next_kernel, absolute, inputs, clock, workspace)
}

fn advance_chain(
    session: &mut CacheSession<'_>, df: &DataFrame, plan: &ChainPlan, at: usize, absolute: usize,
    since: usize, options: IndicatorOptions,
) -> Result<StepOutcome> {
    if absolute.saturating_sub(since) < plan.span {
        return Ok(StepOutcome::Declined);
    }
    let prefix = successor_prefix(absolute, since)?;
    let mut count = 0usize;
    let mut width = 1usize;
    let outputs = chain_output_words(plan.span).ok_or_else(capacity_error)?;
    for own in &plan.nodes {
        let Continuation::Own(command) = own.continuation() else { return Ok(StepOutcome::Declined); };
        let Some((codec, _)) = recurrence::typed_codec(&bound(command), options)?
        else { return Ok(StepOutcome::Declined); };
        let rings = codec.ring_node_count()?;
        count = count.checked_add(rings.max(1)).and_then(|n| n.checked_add(1)).ok_or_else(capacity_error)?;
        width = width.checked_add(words_for_prefix(&codec, prefix)?)
            .and_then(|n| n.checked_add(outputs)?.checked_add(2)).ok_or_else(capacity_error)?;
    }
    if width != session.snapshot_words() { return Ok(StepOutcome::Declined); }

    let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
    let mut large = Vec::new();
    let layouts = recurrence::layout_buffer(count, &mut inline, &mut large, |count| {
        session.admit_ring_layouts(count)
    })?;
    let mut inline_outputs = [0usize; RingLayout::INLINE_NODES];
    let mut large_outputs = Vec::new();
    let stage_outputs: &mut [usize] = if plan.nodes.len() <= RingLayout::INLINE_NODES {
        &mut inline_outputs[..plan.nodes.len()]
    } else {
        large_outputs.resize(plan.nodes.len(), 0);
        &mut large_outputs[..]
    };
    let mut index = 0;
    for (stage, own) in plan.nodes.iter().enumerate() {
        let Continuation::Own(command) = own.continuation() else { unreachable!("checked chain stage"); };
        let (codec, _) = recurrence::typed_codec(&bound(command), options)?.expect("checked math codec");
        let rings = codec.ring_node_count()?;
        stage_outputs[stage] = index;
        layouts[index] = RingLayout { reach: plan.span, slots: 1, kernel_words: 2 };
        index += 1;
        if rings == 0 {
            layouts[index] = RingLayout { reach: 0, slots: 0, kernel_words: codec.ring_state_words()? };
        } else {
            codec.ring_layouts_for_prefix(prefix, &mut layouts[index..index + rings])?;
        }
        index += rings.max(1);
    }
    let stage_outputs: &[usize] = &*stage_outputs;
    let workspace = session.recovery_workspace("directive chain continuation", 0)?;
    let snapshot_words = session.snapshot_words();
    session.step_ring_words_in(
        df, layouts, snapshot_words,
        |words, seeds| decode_chain(plan, words, seeds, since, absolute, options),
        encode_chain,
        |df, ring, workspace_in, resident| {
            let storage = recovery_storage(&workspace, workspace_in, resident);
            let next_index = Cell::new(0);
            let find_output = |ring: &RingStep<'_>, slot: usize, wanted: usize| {
                let index = *stage_outputs.get(slot)?;
                let back = at.checked_sub(wanted)?;
                let expected = df.origin().checked_add(wanted)?;
                (ring.tail_position(index, back)? == expected)
                    .then(|| ring.tail_value(index, 0, back)).flatten()
            };
            super::super::chain::advance_row(df, plan, at, ring, |ring, _, command| {
                let inputs = continued!(observations(df, command, at, |slot, wanted| find_output(ring, slot, wanted))?);
                let command = bound(command);
                if recurrence::wide_hhv_row(&command, inputs.values()) { return Ok(None); }
                let (codec, clock) = recurrence::typed_codec(&command, options)?.expect("checked math codec");
                let rings = codec.ring_node_count()?;
                let output = next_index.get();
                let math = output + 1;
                let value = if rings == 0 {
                    advance_words(&codec, ring, math, absolute, inputs.values(), clock, &storage)
                } else {
                    codec.advance_scalar_ring(ring, math, absolute, inputs.values(), clock, &storage, 0)
                };
                let value = continued!(recurrence::resume_value(value, absolute)?);
                let mut row = [None; 8];
                row[0] = value;
                ring.push_row(output, absolute, row)?;
                next_index.set(math + rings.max(1));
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
        let expected = absolute.checked_sub(span)?;
        if !output.positions.iter().zip(expected..absolute).all(|(&word, row)| word == row as f64) { return None; }
        let mut tails = [None; 8];
        tails[0] = Some(output.tail);
        seeds[index] = RingSeed { tails, positions: output.positions, kernel: output.layout };
        index += 1;
        if rings == 0 {
            seeds[index] = word_seed(math);
        } else {
            codec.seed_ring(math, seeds.get_mut(index..index + rings)?).ok()?;
        }
        index += rings.max(1);
    }
    (at == words.len() && index == seeds.len()).then_some(())
}

fn encode_chain(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    let mut index = 0;
    let mut write = 1;
    while index < snapshot.len() {
        let node = snapshot.node(index).expect("committed chain output ring");
        let span = node.layout.reach;
        words[0] = span as f64;
        words[write..write + 2].copy_from_slice(node.kernel);
        let width = node.kernel[0] as usize;
        let rings = node.kernel[1] as usize;
        let math_start = index + 1;
        let math_end = math_start + rings.max(1);
        write += 2;
        words[write] = TYPED_NODE;
        if rings == 0 {
            words[write + 1..write + width].copy_from_slice(
                snapshot.node(math_start).expect("committed word stage").kernel,
            );
        } else {
            write_ring_state(snapshot, math_start..math_start + rings, &mut words[write + 1..write + width])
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
        index = math_end;
    }
    debug_assert_eq!(write, words.len());
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use volas_core::dataframe::{CachePublication, History, Reach, RingTail, StateBuffer};
    use volas_core::{Column, MaterializationPlan, MemoryBudget};

    use super::*;

    #[test]
    fn encode_chain_does_not_misidentify_two_word_single_slot_math_ring() {
        const SPAN: usize = 2;
        const SNAPSHOT_WORDS: usize = 1 + 2 + 3 + SPAN + SPAN + 1;
        const OUT_KERNEL: [f64; 2] = [3.0, 0.0];
        const OUT_POS: [f64; 2] = [0.0, 1.0];
        const OUT_VALS: [f64; 2] = [10.0, 20.0];
        const MATH_KERNEL: [f64; 2] = [999.0, 777.0];
        const MATH_POS: [f64; 2] = [0.0, 1.0];
        const MATH_VALS: [f64; 2] = [1.0, 2.0];
        const VALID_TWO: [f64; 1] = [3.0];

        let mut data = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0])],
            None,
        ).unwrap();
        let options = IndicatorOptions::default();
        let binding_key: Arc<str> = Arc::from("chain_test");
        let binding = data.checkpoint_binding(binding_key.clone(), options, 0, data.height()).unwrap();
        let mut budget = MemoryBudget::host_default();
        let states = StateBuffer::word_pair_in_budget(
            [Some(vec![0.0; SNAPSHOT_WORDS]), None], 0, &mut budget,
        ).unwrap();
        data.publish_computed("chain", CachePublication::Install {
            values: Column::f64(vec![10.0, 20.0]),
            directive: Arc::new(()),
            reach: Reach { lookback: 1, resume: 0, continuation: 0, history: History::Carried },
            states,
            anchors: Vec::new(),
            options,
            binding_key,
            source_binding: Some(binding),
        }).unwrap();
        data.append(&DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![3.0])],
            None,
        ).unwrap()).unwrap();

        let mut plan = MaterializationPlan::new("chain ring test", 1);
        let slot = plan.push_workspace(0, 1 << 20);
        let mut admitted = plan.admit(&mut budget).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();

        // Both the output ring (node 0) and the math ring (node 1) have slots = 1,
        // kernel_words = 2. encode_chain must step structurally from node 0 rather than
        // matching layouts by magic (kernel_words == 2 && slots == 1).
        let layouts = [
            RingLayout { reach: SPAN, slots: 1, kernel_words: 2 },
            RingLayout { reach: SPAN, slots: 1, kernel_words: 2 },
        ];
        let advanced = data.advance_computed_in("chain", &workspace, |data, session| {
            session.step_ring_words_in(
                data, &layouts, SNAPSHOT_WORDS,
                |_, seeds| {
                    let mut out_tails = [None; 8];
                    out_tails[0] = Some(RingTail::from_snapshot(&OUT_VALS, &VALID_TWO).ok()?);
                    seeds[0] = RingSeed { tails: out_tails, positions: &OUT_POS, kernel: &OUT_KERNEL };
                    let mut math_tails = [None; 8];
                    math_tails[0] = Some(RingTail::from_snapshot(&MATH_VALS, &VALID_TWO).ok()?);
                    seeds[1] = RingSeed { tails: math_tails, positions: &MATH_POS, kernel: &MATH_KERNEL };
                    Some(())
                },
                encode_chain,
                |_, ring, _, _| {
                    ring.hold_row(0)?;
                    ring.hold_row(1)?;
                    Ok(Some(Scalar::F64(20.0)))
                },
            )?;
            Ok(())
        }).unwrap();
        assert_eq!(advanced, Some(Scalar::F64(20.0)));

        let encoded = data.copy_computed_checkpoint_words("chain").unwrap().unwrap();
        assert_eq!(
            encoded,
            vec![2.0, 3.0, 0.0, TYPED_NODE, 999.0, 777.0, 0.0, 1.0, 10.0, 20.0, 3.0],
        );
    }
}
