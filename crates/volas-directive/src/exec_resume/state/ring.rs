//! Open and advance the math rings and the physical output rings of bound commands.

use std::cell::Cell;

use volas_compute::resume::{write_ring_state, IndicatorCodec, StepOutcome as ComputeStepOutcome};
use volas_compute::ring::{RingLayout, RingSeed, RingSnapshot, RingStep};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{DType, Result, Scalar, VolasError};
use volas_compute::IndicatorOptions;

use crate::exec_resume::{bound, holds_operands, recurrence, row};
use crate::live::{CacheSession, LiveFrame};
use crate::types::{Ast, Bound, ChainPlan, Command, Continuation};

use super::inline::InlineRecurrence;
use super::{chain_node, chain_output_words, chain_span, typed_words, TYPED_NODE};

#[derive(Clone, Copy)]
pub(crate) enum StepOutcome {
    NotApplicable,
    Declined,
    Stepped,
}

impl StepOutcome {
    pub(super) fn stepped(value: Option<Scalar>) -> Self {
        value.map_or(Self::Declined, |_| Self::Stepped)
    }
}

pub(crate) fn advance(
    session: &mut CacheSession<'_>,
    df: &LiveFrame,
    ast: &Ast,
    (at, since): (usize, usize),
    options: IndicatorOptions,
) -> Result<StepOutcome> {
    if at >= df.frame().height() || !holds_operands(df.origin(), ast, at, since, options) {
        return Ok(StepOutcome::Declined);
    }
    let absolute = df.origin().checked_add(at).ok_or_else(bad_ring)?;
    match ast.continuation() {
        Continuation::Own(command) => {
            let command_args = bound(command);
            crate::exec::special::validate_clocks(&command_args, options)?;
            let Some((codec, clock)) = recurrence::typed_codec(&command_args, options)? else {
                return Ok(StepOutcome::NotApplicable);
            };
            if codec.retention_policy() == volas_compute::resume::RetentionPolicy::CoveredPrefix {
                return Ok(StepOutcome::NotApplicable);
            }
            let count = codec.ring_node_count()?;
            let prefix = successor_prefix(absolute, since)?;
            let width = if count == 0 {
                codec.ring_state_words()?
            } else {
                codec.state_words_for_prefix(prefix)?
            };
            let snapshot_words = width.checked_add(1).ok_or_else(|| volas_core::materialization::capacity_overflow("directive ring"))?;
            let inline = InlineRecurrence::supports(count, snapshot_words);
            if count == 0 && !inline && snapshot_words != session.snapshot_words() {
                return Ok(StepOutcome::Declined);
            }
            let workspace = session.recovery_workspace("directive continuation", 0)?;
            if inline {
                return session
                    .step_inline(
                        df,
                        |state| {
                            state.inline().or_else(|| {
                                let words = state.words()?;
                                InlineRecurrence::supports(count, words.len())
                                    .then(|| InlineRecurrence::from_words(words, None))
                            })
                        },
                        |_, state: &mut InlineRecurrence| {
                            let prior = continued!(typed_words(state.current()));
                            if !cursor_matches(&codec, prior, since, absolute) {
                                return Ok(None);
                            }
                            let inputs = continued!(observations(df, command, at, |_, _| None)?);
                            let next_words = if state.current().len() == snapshot_words {
                                snapshot_words
                            } else {
                                words_for_prefix(&codec, prefix)?
                            };
                            state.advance(next_words, |prior, next| {
                                let value = continued!(recurrence::resume_value(
                                    codec.advance_scalar_words(
                                        &prior[1..],
                                        &mut next[1..],
                                        absolute,
                                        inputs.values(),
                                        clock,
                                        &workspace,
                                    ),
                                    absolute
                                )?);
                                Ok(Some(scalar(value, codec.output_dtype())))
                            })
                        },
                    )
                    .map(StepOutcome::stepped);
            }
            if count == 0 {
                let layout = RingLayout {
                    reach: 0,
                    slots: 0,
                    kernel_words: width,
                };
                return session
                    .step_ring_words_in(
                        df,
                        &[layout],
                        width + 1,
                        |words, seeds| {
                            let words = typed_words(words)?;
                            if !cursor_matches(&codec, words, since, absolute) {
                                return None;
                            }
                            seeds[0] = word_seed(words);
                            Some(())
                        },
                        encode_recurrence,
                        |_, ring, workspace_in, resident| {
                            let storage = workspace_in.with_resident(resident);
                            let inputs = continued!(observations(df, command, at, |_, _| None)?);
                            let value = continued!(recurrence::resume_value(
                                advance_words(
                                    &codec,
                                    ring,
                                    0,
                                    absolute,
                                    inputs.values(),
                                    clock,
                                    &storage,
                                ),
                                absolute
                            )?);
                            Ok(Some(scalar(value, codec.output_dtype())))
                        },
                    )
                    .map(StepOutcome::stepped);
            }
            let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
            let mut large = Vec::new();
            let layouts = recurrence::layout_buffer(count, &mut inline, &mut large, |count| {
                session.admit_ring_layouts(count)
            })?;
            codec.ring_layouts_for_prefix(prefix, layouts)?;
            session
                .step_ring_words_in(
                    df,
                    layouts,
                    snapshot_words,
                    |words, seeds| {
                        let words = typed_words(words)?;
                        if !cursor_matches(&codec, words, since, absolute) {
                            return None;
                        }
                        codec.seed_ring(words, seeds).ok()
                    },
                    encode_own,
                    |_, ring, workspace_in, resident| {
                        let storage = workspace_in.with_resident(resident);
                        let inputs = continued!(observations(df, command, at, |_, _| None)?);
                        let value = continued!(recurrence::resume_value(
                            codec.advance_scalar_ring(
                                ring,
                                0,
                                absolute,
                                inputs.values(),
                                clock,
                                &storage,
                                0
                            ),
                            absolute
                        )?);
                        Ok(Some(scalar(value, codec.output_dtype())))
                    },
                )
                .map(StepOutcome::stepped)
        }
        Continuation::Chain(_) if super::super::uses_covered_prefix(ast) => {
            Ok(StepOutcome::NotApplicable)
        }
        Continuation::Chain(plan) if !plan.integer_result => {
            advance_chain(session, df, plan, at, absolute, since, options)
        }
        _ => Ok(StepOutcome::NotApplicable),
    }
}

fn bad_ring() -> VolasError {
    VolasError::Value("invalid directive ring".into())
}

fn successor_prefix(absolute: usize, since: usize) -> Result<usize> {
    absolute
        .checked_sub(since)
        .and_then(|rows| rows.checked_add(1))
        .ok_or_else(bad_ring)
}

fn words_for_prefix(codec: &IndicatorCodec, prefix: usize) -> Result<usize> {
    codec
        .state_words_for_prefix(prefix)?
        .checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("directive ring"))
}

fn scalar(value: Option<f64>, dtype: DType) -> Scalar {
    match (dtype, value) {
        (DType::Bool, Some(v)) => Scalar::Bool(v != 0.0),
        (DType::Bool, None) => Scalar::NA(DType::Bool),
        (_, Some(v)) => Scalar::F64(v),
        (_, None) => Scalar::NA(DType::F64),
    }
}

fn cursor_matches(codec: &IndicatorCodec, words: &[f64], since: usize, next: usize) -> bool {
    codec
        .inspect_words(words.len(), |i| words[i])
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
    df: &LiveFrame,
    command: &Command<Bound>,
    at: usize,
    slots: impl Fn(usize, usize) -> Option<Option<f64>>,
) -> Result<Option<Observations>> {
    let names = command.args.spec.series;
    let mut cells = [Scalar::NA(DType::F64); crate::operands::SLOTS];
    for (slot, (cell, name)) in cells.iter_mut().zip(names).enumerate() {
        *cell = continued!(row::operand(
            df.frame(),
            df.origin(),
            command,
            slot,
            name,
            at,
            &slots
        )?);
    }
    Ok(Some(Observations {
        cells,
        len: names.len(),
    }))
}

fn encode_own(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> Result<()> {
    if words.is_empty() {
        return Err(bad_ring());
    }
    words[0] = TYPED_NODE;
    write_ring_state(snapshot, 0..snapshot.len(), &mut words[1..])
}

fn word_seed(kernel: &[f64]) -> RingSeed<'_> {
    RingSeed {
        tails: [None; 8],
        positions: &[],
        kernel,
    }
}

pub(in crate::exec_resume) fn encode_recurrence(
    snapshot: RingSnapshot<'_>,
    words: &mut [f64],
) -> Result<()> {
    let kernel = snapshot.node(0).ok_or_else(bad_ring)?.kernel;
    if words.len() != 1 + kernel.len() {
        return Err(bad_ring());
    }
    words[0] = TYPED_NODE;
    words[1..].copy_from_slice(kernel);
    Ok(())
}

fn advance_words(
    codec: &IndicatorCodec,
    ring: &mut RingStep<'_>,
    index: usize,
    absolute: usize,
    inputs: &[Scalar],
    clock: volas_compute::Clock,
    workspace: &AdmittedWorkspace,
) -> Result<ComputeStepOutcome> {
    ring.hold_row(index)?;
    let operands = ring.operands(index).ok_or_else(bad_ring)?;
    codec.advance_scalar_words(
        operands.prev_kernel,
        operands.next_kernel,
        absolute,
        inputs,
        clock,
        workspace,
    )
}

fn stage_output_buffer<'a>(
    count: usize,
    inline: &'a mut [usize],
    large: &'a mut Vec<usize>,
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> Result<&'a mut [usize]> {
    if count <= inline.len() {
        return Ok(&mut inline[..count]);
    }
    workspace.reserve(large, count, resident)?;
    large.resize(count, 0);
    Ok(large)
}

fn advance_chain(
    session: &mut CacheSession<'_>,
    df: &LiveFrame,
    plan: &ChainPlan,
    at: usize,
    absolute: usize,
    since: usize,
    options: IndicatorOptions,
) -> Result<StepOutcome> {
    if absolute.saturating_sub(since) < plan.span {
        return Ok(StepOutcome::Declined);
    }
    let prefix = successor_prefix(absolute, since)?;
    let mut count = 0usize;
    let mut width = 1usize;
    let outputs = chain_output_words(plan.span).ok_or_else(|| volas_core::materialization::capacity_overflow("directive ring"))?;
    for own in &plan.nodes {
        let Continuation::Own(command) = own.continuation() else {
            return Ok(StepOutcome::Declined);
        };
        let Some((codec, _)) = recurrence::typed_codec(&bound(command), options)? else {
            return Ok(StepOutcome::Declined);
        };
        let rings = codec.ring_node_count()?;
        count = count
            .checked_add(rings.max(1))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| volas_core::materialization::capacity_overflow("directive ring"))?;
        width = width
            .checked_add(words_for_prefix(&codec, prefix)?)
            .and_then(|n| n.checked_add(outputs)?.checked_add(2))
            .ok_or_else(|| volas_core::materialization::capacity_overflow("directive ring"))?;
    }
    if width != session.snapshot_words() {
        return Ok(StepOutcome::Declined);
    }

    let mut inline = [RingLayout::default(); RingLayout::INLINE_NODES];
    let mut large = Vec::new();
    let layouts = recurrence::layout_buffer(count, &mut inline, &mut large, |count| {
        session.admit_ring_layouts(count)
    })?;
    let workspace = session.recovery_workspace("directive chain continuation", 0)?;
    let layout_bytes = if layouts.len() > RingLayout::INLINE_NODES {
        size_of_val(layouts) as u128
    } else {
        0
    };
    let mut inline_outputs = [0usize; RingLayout::INLINE_NODES];
    let mut large_outputs = Vec::new();
    let stage_outputs = stage_output_buffer(
        plan.nodes.len(),
        &mut inline_outputs,
        &mut large_outputs,
        &workspace,
        layout_bytes,
    )?;
    let mut index = 0;
    for (stage, own) in plan.nodes.iter().enumerate() {
        let Continuation::Own(command) = own.continuation() else {
            unreachable!("checked chain stage");
        };
        let (codec, _) =
            recurrence::typed_codec(&bound(command), options)?.expect("checked math codec");
        let rings = codec.ring_node_count()?;
        stage_outputs[stage] = index;
        layouts[index] = RingLayout {
            reach: plan.span,
            slots: 1,
            kernel_words: 2,
        };
        index += 1;
        if rings == 0 {
            layouts[index] = RingLayout {
                reach: 0,
                slots: 0,
                kernel_words: codec.ring_state_words()?,
            };
        } else {
            codec.ring_layouts_for_prefix(prefix, &mut layouts[index..index + rings])?;
        }
        index += rings.max(1);
    }
    let stage_outputs: &[usize] = &*stage_outputs;
    let snapshot_words = session.snapshot_words();
    session
        .step_ring_words_in(
            df,
            layouts,
            snapshot_words,
            |words, seeds| decode_chain(plan, words, seeds, since, absolute, options),
            encode_chain,
            |df, ring, workspace_in, resident| {
                let storage = workspace_in.with_resident(resident);
                let next_index = Cell::new(0);
                let find_output = |ring: &RingStep<'_>, slot: usize, wanted: usize| {
                    let index = *stage_outputs.get(slot)?;
                    let back = at.checked_sub(wanted)?;
                    let expected = df.origin().checked_add(wanted)?;
                    (ring.tail_position(index, back)? == expected)
                        .then(|| ring.tail_value(index, 0, back))
                        .flatten()
                };
                super::super::chain::advance_row(
                    df,
                    plan,
                    at,
                    ring,
                    |ring, _, command| {
                        let inputs =
                            continued!(observations(df, command, at, |slot, wanted| find_output(
                                ring, slot, wanted
                            ))?);
                        let command = bound(command);
                        let (codec, clock) = recurrence::typed_codec(&command, options)?
                            .expect("checked math codec");
                        let rings = codec.ring_node_count()?;
                        let output = next_index.get();
                        let math = output + 1;
                        let value = if rings == 0 {
                            advance_words(
                                &codec,
                                ring,
                                math,
                                absolute,
                                inputs.values(),
                                clock,
                                &storage,
                            )
                        } else {
                            codec.advance_scalar_ring(
                                ring,
                                math,
                                absolute,
                                inputs.values(),
                                clock,
                                &storage,
                                0,
                            )
                        };
                        let value = continued!(recurrence::resume_value(value, absolute)?);
                        let mut row = [None; 8];
                        row[0] = value;
                        ring.push_row(output, absolute, row)?;
                        next_index.set(math + rings.max(1));
                        Ok(Some(()))
                    },
                    find_output,
                )
            },
        )
        .map(StepOutcome::stepped)
}

fn decode_chain<'a>(
    plan: &ChainPlan,
    words: &'a [f64],
    seeds: &mut [RingSeed<'a>],
    since: usize,
    absolute: usize,
    options: IndicatorOptions,
) -> Option<()> {
    let span = chain_span(words).filter(|&span| span == plan.span)?;
    let (mut at, mut index) = (1, 0);
    for own in &plan.nodes {
        let (state, output) = chain_node(words, &mut at, span)?;
        let Continuation::Own(command) = own.continuation() else {
            return None;
        };
        let (codec, _) = recurrence::typed_codec(&bound(command), options).ok()??;
        let math = typed_words(state)?;
        if !cursor_matches(&codec, math, since, absolute) {
            return None;
        }
        let rings = codec.ring_node_count().ok()?;
        if !super::matches_state_index(output.layout[1], rings) {
            return None;
        }
        let expected = absolute.checked_sub(span)?;
        if !output
            .positions
            .iter()
            .zip(expected..absolute)
            .all(|(&word, row)| super::matches_state_index(word, row))
        {
            return None;
        }
        let mut tails = [None; 8];
        tails[0] = Some(output.tail);
        seeds[index] = RingSeed {
            tails,
            positions: output.positions,
            kernel: output.layout,
        };
        index += 1;
        if rings == 0 {
            seeds[index] = word_seed(math);
        } else {
            codec
                .seed_ring(math, seeds.get_mut(index..index + rings)?)
                .ok()?;
        }
        index += rings.max(1);
    }
    (at == words.len() && index == seeds.len()).then_some(())
}

fn encode_chain(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> Result<()> {
    let mut index = 0;
    let mut write = 1;
    while index < snapshot.len() {
        let node = snapshot.node(index).ok_or_else(bad_ring)?;
        let span = node.layout.reach;
        if words.is_empty() || node.kernel.len() < 2 || write + 2 > words.len() {
            return Err(bad_ring());
        }
        words[0] = span as f64;
        words[write..write + 2].copy_from_slice(node.kernel);
        let width = node.kernel[0] as usize;
        let rings = node.kernel[1] as usize;
        let math_start = index + 1;
        let math_end = math_start + rings.max(1);
        write += 2;
        if width == 0 || write + width > words.len() {
            return Err(bad_ring());
        }
        words[write] = TYPED_NODE;
        if rings == 0 {
            let kernel = snapshot.node(math_start).ok_or_else(bad_ring)?.kernel;
            if kernel.len() != width - 1 {
                return Err(bad_ring());
            }
            words[write + 1..write + width].copy_from_slice(kernel);
        } else {
            write_ring_state(
                snapshot,
                math_start..math_start + rings,
                &mut words[write + 1..write + width],
            )?;
        }
        write += width;
        if node.count < span {
            return Err(bad_ring());
        }
        let first = node.count - span;
        let tail = node.tails[0].ok_or_else(bad_ring)?;
        let output_width = 2 * span + span.div_ceil(32);
        if write + output_width > words.len() {
            return Err(bad_ring());
        }
        for i in 0..span {
            if tail.get(first + i).is_none() {
                return Err(bad_ring());
            }
        }
        super::write_chain_output(
            &mut words[write..write + output_width],
            span,
            |i| node.positions[first + i],
            |i| tail.get(first + i).unwrap(),
        );
        write += output_width;
        index = math_end;
    }
    if write != words.len() {
        return Err(bad_ring());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::live::{CachePublication, History, Reach, StateBuffer};
    use volas_compute::ring::RingTail;
    use volas_core::{Column, DataFrame, MaterializationPlan, MemoryBudget};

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

        let mut data = crate::live::LiveFrame::new(
            DataFrame::new(
                vec!["close".into()],
                vec![Column::f64(vec![1.0, 2.0])],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let options = IndicatorOptions::default();
        let binding_key: Arc<str> = Arc::from("chain_test");
        let binding = data
            .checkpoint_binding(binding_key.clone(), options, 0, data.height())
            .unwrap();
        let mut budget = MemoryBudget::host_default();
        let states = StateBuffer::word_pair_in_budget(
            [Some(vec![0.0; SNAPSHOT_WORDS]), None],
            0,
            &mut budget,
        )
        .unwrap();
        data.publish_computed_in(
            "chain",
            CachePublication::Install {
                values: Column::f64(vec![10.0, 20.0]),
                directive: (*crate::parse("close").unwrap()).clone(),
                reach: Reach {
                    lookback: 1,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states,
                anchors: Vec::new(),
                options,
                binding_key,
                source_binding: Some(binding),
            },
            &mut budget,
        )
        .unwrap();
        data.append_rows(
            &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();

        let mut plan = MaterializationPlan::new("chain ring test", 1);
        let slot = plan.push_workspace(0, 1 << 20);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();

        // Both the output ring (node 0) and the math ring (node 1) have slots = 1,
        // kernel_words = 2. encode_chain must step structurally from node 0 rather than
        // matching layouts by magic (kernel_words == 2 && slots == 1).
        let layouts = [
            RingLayout {
                reach: SPAN,
                slots: 1,
                kernel_words: 2,
            },
            RingLayout {
                reach: SPAN,
                slots: 1,
                kernel_words: 2,
            },
        ];
        let advanced = data
            .advance_computed_in("chain", &workspace, |data, session| {
                session.step_ring_words_in(
                    data,
                    &layouts,
                    SNAPSHOT_WORDS,
                    |_, seeds| {
                        let mut out_tails = [None; 8];
                        out_tails[0] = Some(RingTail::from_snapshot(&OUT_VALS, &VALID_TWO).ok()?);
                        seeds[0] = RingSeed {
                            tails: out_tails,
                            positions: &OUT_POS,
                            kernel: &OUT_KERNEL,
                        };
                        let mut math_tails = [None; 8];
                        math_tails[0] = Some(RingTail::from_snapshot(&MATH_VALS, &VALID_TWO).ok()?);
                        seeds[1] = RingSeed {
                            tails: math_tails,
                            positions: &MATH_POS,
                            kernel: &MATH_KERNEL,
                        };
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
            })
            .unwrap();
        assert_eq!(advanced, Some(Scalar::F64(20.0)));

        let encoded = data
            .copy_computed_checkpoint_words_in("chain", &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .unwrap();
        assert_eq!(
            encoded,
            vec![2.0, 3.0, 0.0, TYPED_NODE, 999.0, 777.0, 0.0, 1.0, 10.0, 20.0, 3.0],
        );
    }

    #[test]
    fn stage_output_buffer_admits_large_chains_and_stays_inline_up_to_limit() {
        let admit = |bytes: u128| {
            let mut budget = MemoryBudget::host_default();
            let mut plan = MaterializationPlan::new("stage output buffer test", 1);
            let slot = plan.push_workspace(0, bytes);
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope).unwrap();
            let workspace = admitted.workspace(slot).unwrap();
            admitted.finish();
            scope.commit();
            workspace
        };

        let mut inline = [0usize; RingLayout::INLINE_NODES];
        let mut large = Vec::new();
        let zero = admit(0);
        let fits = stage_output_buffer(RingLayout::INLINE_NODES, &mut inline, &mut large, &zero, 0)
            .unwrap();
        assert_eq!(fits.len(), RingLayout::INLINE_NODES);
        assert_eq!(large.capacity(), 0);

        let count = RingLayout::INLINE_NODES + 1;
        let resident = 64u128;
        let needed = resident + count as u128 * size_of::<usize>() as u128;
        let short = admit(needed - 1);
        let error =
            stage_output_buffer(count, &mut inline, &mut large, &short, resident).unwrap_err();
        assert!(matches!(error, VolasError::Memory(_)), "{error}");
        assert_eq!(large.capacity(), 0);

        let exact = admit(needed);
        let outputs =
            stage_output_buffer(count, &mut inline, &mut large, &exact, resident).unwrap();
        assert_eq!(outputs.len(), count);
        assert!(outputs.iter().all(|&index| index == 0));
    }

    #[test]
    fn decode_chain_rejects_negative_zero_rings_and_position() {
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
            None,
        )
        .unwrap();
        let node = crate::bind_frame(&crate::parse("ma:2@(ema:2)").unwrap(), &|n| df.has_column(n)).unwrap();
        let options = IndicatorOptions::default();
        let Continuation::Chain(plan) = node.continuation() else {
            panic!("expected chain plan");
        };
        let (_, after, _, _) = crate::session_fixtures::execute_for_cache(&df, &node, options).unwrap();
        let valid_words = after.expect("chain state").to_vec();
        let span = chain_span(&valid_words).unwrap();
        assert_eq!(span, plan.span);
        let mut at = 1;
        let (state, _) = chain_node(&valid_words, &mut at, span).unwrap();
        let rings_idx = 2;
        let pos_idx = 3 + state.len();
        assert_eq!(valid_words[rings_idx], 0.0);
        assert_eq!(valid_words[pos_idx], 0.0);

        let mut seeds = [RingSeed::default(); 4];
        assert!(decode_chain(plan, &valid_words, &mut seeds, 0, plan.span, options).is_some());

        let mut neg_rings = valid_words.clone();
        neg_rings[rings_idx] = -0.0;
        let mut seeds = [RingSeed::default(); 4];
        assert!(decode_chain(plan, &neg_rings, &mut seeds, 0, plan.span, options).is_none());

        let mut neg_pos = valid_words;
        neg_pos[pos_idx] = -0.0;
        let mut seeds = [RingSeed::default(); 4];
        assert!(decode_chain(plan, &neg_pos, &mut seeds, 0, plan.span, options).is_none());
    }
}
