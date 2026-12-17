//! Chained directive capture and step execution backed by Compute's `IndicatorCodec`.

use std::ops::Range;

use volas_compute::resume::IndicatorStep;
use volas_core::column::ColumnSegment;
use volas_core::{Buffer, Column, DType, MemoryBudget, Result, Scalar, Validity, VolasError};

use crate::exec::operands::Operands;
use crate::live::state_buffer::{ChainStageState, ChainState};
use crate::operands::Frame;
use crate::types::{Ast, ChainPlan, Continuation};

fn chain_plan(node: &Ast) -> &ChainPlan {
    let Continuation::Chain(plan) = node.continuation() else {
        unreachable!("chained directive expected")
    };
    plan
}

fn slice_tail(col: &Column, end_rel: usize, span: usize, budget: &mut MemoryBudget) -> Result<Column> {
    let keep = end_rel.min(span);
    let start = end_rel - keep;
    if start == 0 && end_rel == col.len() {
        return Ok(col.clone());
    }
    Column::join_segments_in(&[ColumnSegment::Slice(col, start..end_rel)], budget)
}

fn scalar_column(scalar: Scalar, budget: &mut MemoryBudget) -> Result<Column> {
    let scope = budget.scope();
    let workspace = scope.workspace("chain step scalar");
    let col = match scalar {
        Scalar::F64(v) => {
            let mut vec = workspace.vec(1)?;
            vec.try_push(v, &workspace)?;
            Column::from_f64_buffer(Buffer::from_admitted(vec, &workspace)?, Validity::dense())?
        }
        Scalar::Bool(v) => {
            let mut vec = workspace.vec(1)?;
            vec.try_push(v, &workspace)?;
            Column::from_bool_buffer(Buffer::from_admitted(vec, &workspace)?, Validity::dense())?
        }
        Scalar::I64(v) => {
            let mut vec = workspace.vec(1)?;
            vec.try_push(v, &workspace)?;
            Column::from_i64_buffer(Buffer::from_admitted(vec, &workspace)?, Validity::dense())?
        }
        Scalar::NA(DType::Bool) => {
            let mut vec = workspace.vec(1)?;
            vec.try_push(false, &workspace)?;
            let mut words = workspace.vec(1)?;
            words.try_push(0u64, &workspace)?;
            Column::from_bool_buffer(
                Buffer::from_admitted(vec, &workspace)?,
                Validity::from_admitted_words(words, 1, &workspace)?,
            )?
        }
        Scalar::NA(DType::I64) => {
            let mut vec = workspace.vec(1)?;
            vec.try_push(0i64, &workspace)?;
            let mut words = workspace.vec(1)?;
            words.try_push(0u64, &workspace)?;
            Column::from_i64_buffer(
                Buffer::from_admitted(vec, &workspace)?,
                Validity::from_admitted_words(words, 1, &workspace)?,
            )?
        }
        Scalar::NA(_) | Scalar::F32(_) | Scalar::I32(_) => {
            let mut vec = workspace.vec(1)?;
            let mut words = workspace.vec(1)?;
            match scalar {
                Scalar::F32(v) => {
                    vec.try_push(f64::from(v), &workspace)?;
                    Column::from_f64_buffer(Buffer::from_admitted(vec, &workspace)?, Validity::dense())?
                }
                Scalar::I32(v) => {
                    vec.try_push(v as f64, &workspace)?;
                    Column::from_f64_buffer(Buffer::from_admitted(vec, &workspace)?, Validity::dense())?
                }
                _ => {
                    vec.try_push(0.0f64, &workspace)?;
                    words.try_push(0u64, &workspace)?;
                    Column::from_f64_buffer(
                        Buffer::from_admitted(vec, &workspace)?,
                        Validity::from_admitted_words(words, 1, &workspace)?,
                    )?
                }
            }
        }
    };
    scope.commit();
    Ok(col)
}

/// Capture values, end state, and mark states for a chained directive over `rows`.
#[allow(clippy::type_complexity)]
pub(super) fn capture_chain(
    frame: Frame<'_>,
    node: &Ast,
    rows: Range<usize>,
    marks: &[usize],
    initial: Option<&ChainState>,
    budget: &mut MemoryBudget,
) -> Result<(Column, ChainState, Vec<(usize, ChainState)>)> {
    let plan = chain_plan(node);
    let mut scope = budget.scope();
    let workspace = scope.workspace("chain capture");

    let mut slot_columns: Vec<Column> = Vec::with_capacity(plan.nodes.len());
    let mut end_stages = workspace.vec(plan.nodes.len())?;
    let mut mark_stages: Vec<(usize, volas_core::materialization::AdmittedVec<ChainStageState>)> =
        Vec::new();

    let prefix_len = initial
        .and_then(|chain| chain.stages.as_slice().iter().map(|s| s.tail.len()).min())
        .unwrap_or(0);
    let slot_origin = rows.start.saturating_sub(prefix_len);

    let stage_origin = slot_origin.max(frame.origin());
    let stage_end = rows.end;
    let stage_len = stage_end.saturating_sub(stage_origin);
    let stage_sliced;
    let stage_data = if stage_origin == frame.origin() && stage_end == frame.origin() + frame.height()
    {
        frame.data()
    } else {
        let rel_start = stage_origin - frame.origin();
        let rel_end = stage_end - frame.origin();
        stage_sliced = frame.data().slice_rows_in_budget(
            rel_start,
            rel_end,
            volas_core::SliceMode::ReadOnly,
            &mut scope,
        )?;
        &stage_sliced
    };

    for (stage_idx, stage_node) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = stage_node.continuation() else {
            return Err(VolasError::Value("invalid chain stage".into()));
        };
        let stage_initial = initial.map(|chain| &chain.stages.as_slice()[stage_idx]);
        let aligned_slots: Vec<Column> = if stage_origin == slot_origin {
            slot_columns.clone()
        } else {
            let slot_skip = stage_origin - slot_origin;
            slot_columns
                .iter()
                .map(|c| {
                    Column::join_segments_in(
                        &[ColumnSegment::Slice(c, slot_skip..slot_skip + stage_len)],
                        &mut scope,
                    )
                })
                .collect::<Result<_>>()?
        };
        let stage_frame = Frame::with_slots(stage_data, &aligned_slots)
            .with_origin(stage_origin)
            .with_source(frame.source())
            .with_options(frame.options());
        let ops = Operands::new(stage_frame, &cmd.series);
        let mut capture = super::recurrence::capture_command(
            &ops,
            &super::bound(cmd),
            rows.clone(),
            marks,
            stage_initial.map(|s| &s.state),
            &mut scope,
        )?
        .ok_or_else(|| VolasError::Value("chain stage lacks indicator codec".into()))?;

        let (mut mark_vec, _owner) = capture.marks.into_parts();
        if capture.end.is_mavp_covered() {
            super::recurrence::retain_mavp_command(
                &ops,
                &super::bound(cmd),
                &mut capture.end,
                rows.end,
                &mut scope,
            )?;
            for (mark_end, mark_state) in mark_vec.iter_mut() {
                super::recurrence::retain_mavp_command(
                    &ops,
                    &super::bound(cmd),
                    mark_state,
                    *mark_end,
                    &mut scope,
                )?;
            }
        }

        let full_stage_col = match stage_initial {
            Some(prev) if prefix_len > 0 => {
                let tail_start = prev.tail.len() - prefix_len;
                Column::join_segments_in(
                    &[
                        ColumnSegment::Slice(&prev.tail, tail_start..prev.tail.len()),
                        ColumnSegment::Slice(&capture.values, 0..capture.values.len()),
                    ],
                    &mut scope,
                )?
            }
            _ => capture.values,
        };

        let end_tail = slice_tail(&full_stage_col, full_stage_col.len(), plan.span, &mut scope)?;
        end_stages.try_push(
            ChainStageState {
                state: capture.end,
                tail: end_tail,
            },
            &workspace,
        )?;

        if stage_idx == 0 && !marks.is_empty() {
            mark_stages.reserve(marks.len());
            for &mark in marks {
                mark_stages.push((mark, workspace.vec(plan.nodes.len())?));
            }
        }
        for ((mark_end, mark_state), (expected_end, dest_stages)) in
            mark_vec.into_iter().zip(mark_stages.iter_mut())
        {
            debug_assert_eq!(mark_end, *expected_end);
            let rel_end = mark_end - slot_origin;
            let tail = slice_tail(&full_stage_col, rel_end, plan.span, &mut scope)?;
            dest_stages.try_push(
                ChainStageState {
                    state: mark_state,
                    tail,
                },
                &workspace,
            )?;
        }

        slot_columns.push(full_stage_col);
    }

    // Evaluate `plan.top` over `rows` (with lookback context if available).
    let top_lookback = crate::lookback::lookback_node(&plan.top);
    let eval_start = rows.start.saturating_sub(top_lookback).max(stage_origin);
    let eval_len = rows.end - eval_start;
    let rel_start = eval_start - frame.origin();
    let rel_end = rows.end - frame.origin();
    let sliced_data;
    let eval_frame = if rel_start == 0 && rel_end == frame.height() && eval_start == slot_origin {
        Frame::with_slots(frame.data(), &slot_columns)
            .with_origin(frame.origin())
            .with_source(frame.source())
            .with_options(frame.options())
    } else {
        sliced_data = frame.data().slice_rows_in_budget(
            rel_start,
            rel_end,
            volas_core::SliceMode::ReadOnly,
            &mut scope,
        )?;
        let slot_offset = eval_start - slot_origin;
        let trimmed_slots: Vec<Column> = slot_columns
            .iter()
            .map(|c| {
                Column::join_segments_in(
                    &[ColumnSegment::Slice(c, slot_offset..slot_offset + eval_len)],
                    &mut scope,
                )
            })
            .collect::<Result<_>>()?;
        slot_columns = trimmed_slots;
        Frame::with_slots(&sliced_data, &slot_columns)
            .with_origin(eval_start)
            .with_source(frame.source())
            .with_options(frame.options())
    };
    let raw_values = crate::exec::evaluate_node(eval_frame, &plan.top, &mut scope)?;
    let values = if eval_start == rows.start {
        raw_values
    } else {
        let skip = rows.start - eval_start;
        crate::exec::slice_operand(&raw_values, skip, skip + rows.len(), &mut scope)?
    };
    let end_state = ChainState {
        next_row: rows.end,
        stages: end_stages,
    };
    let out_marks = mark_stages
        .into_iter()
        .map(|(mark_end, stages)| {
            (
                mark_end,
                ChainState {
                    next_row: mark_end,
                    stages,
                },
            )
        })
        .collect();
    scope.commit();
    Ok((values, end_state, out_marks))
}

/// Step a chained directive by one absolute `row`. On `ReplayRequired` or error,
/// `state` is left completely unchanged.
pub(super) fn step_chain(
    frame: Frame<'_>,
    node: &Ast,
    state: &mut ChainState,
    row: usize,
    budget: &mut MemoryBudget,
) -> Result<IndicatorStep> {
    if state.next_row != row {
        return Ok(IndicatorStep::ReplayRequired);
    }
    let plan = chain_plan(node);
    let mut scope = budget.scope();
    let workspace = scope.workspace("chain step");

    let mut next_stages = workspace.vec(plan.nodes.len())?;
    let mut slot_columns: Vec<Column> = Vec::with_capacity(plan.nodes.len());

    let rel_row = row
        .checked_sub(frame.origin())
        .ok_or_else(|| VolasError::Index("chain step row precedes frame origin".into()))?;
    for (stage_idx, stage_node) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = stage_node.continuation() else {
            return Err(VolasError::Value("invalid chain stage".into()));
        };
        let prev = &state.stages.as_slice()[stage_idx];
        let mut forked = prev.state.fork(&workspace)?;
        let stage_sliced;
        let aligned_slots;
        let (stage_data, stage_origin, slots_ref): (&volas_core::DataFrame, usize, &[Column]) =
            if let Some(min_slot_len) = slot_columns.iter().map(Column::len).min() {
                let common_len = (rel_row + 1).min(min_slot_len);
                let data_start = rel_row + 1 - common_len;
                let data_end = rel_row + 1;
                let data_ref = if data_start == 0 && data_end == frame.height() {
                    frame.data()
                } else {
                    stage_sliced = frame.data().slice_rows_in_budget(
                        data_start,
                        data_end,
                        volas_core::SliceMode::ReadOnly,
                        &mut scope,
                    )?;
                    &stage_sliced
                };
                aligned_slots = slot_columns
                    .iter()
                    .map(|col| {
                        if col.len() == common_len {
                            Ok(col.clone())
                        } else {
                            let start = col.len() - common_len;
                            Column::join_segments_in(
                                &[ColumnSegment::Slice(col, start..col.len())],
                                &mut scope,
                            )
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                (data_ref, frame.origin() + data_start, &aligned_slots)
            } else {
                (frame.data(), frame.origin(), &slot_columns)
            };
        let stage_frame = Frame::with_slots(stage_data, slots_ref)
            .with_origin(stage_origin)
            .with_source(frame.source())
            .with_options(frame.options());
        let ops = Operands::new(stage_frame, &cmd.series);
        let step = super::recurrence::step_command(
            &ops,
            &super::bound(cmd),
            &mut forked,
            row,
            &mut scope,
        )?
        .ok_or_else(|| VolasError::Value("chain stage lacks indicator codec".into()))?;
        let scalar = match step {
            IndicatorStep::Value(v) => v,
            IndicatorStep::ReplayRequired => return Ok(IndicatorStep::ReplayRequired),
        };
        let one = scalar_column(scalar, &mut scope)?;
        let joined = if prev.tail.is_empty() {
            one
        } else {
            let keep = prev.tail.len().min(plan.span.saturating_sub(1));
            let drop_prefix = prev.tail.len() - keep;
            Column::join_segments_in(
                &[
                    ColumnSegment::Slice(&prev.tail, drop_prefix..prev.tail.len()),
                    ColumnSegment::Slice(&one, 0..1),
                ],
                &mut scope,
            )?
        };
        slot_columns.push(joined.clone());
        next_stages.try_push(
            ChainStageState {
                state: forked,
                tail: joined,
            },
            &workspace,
        )?;
    }

    // Evaluate `plan.top` over the trailing window ending at `row`.
    let rel_row = row
        .checked_sub(frame.origin())
        .ok_or_else(|| VolasError::Index("chain step row precedes frame origin".into()))?;
    let top_lookback = crate::lookback::lookback_node(&plan.top);
    let min_slot_len = slot_columns.iter().map(Column::len).min().unwrap_or(0);
    let available_rows = (rel_row + 1).max(min_slot_len);
    let window_len = top_lookback
        .saturating_add(1)
        .min(plan.span.max(1))
        .min(available_rows);
    let data_take = window_len.min(rel_row + 1);
    let data_pad = window_len - data_take;
    let win_start = rel_row + 1 - data_take;
    let sliced = if data_pad == 0 {
        frame.data().slice_rows_in_budget(
            win_start,
            rel_row + 1,
            volas_core::SliceMode::ReadOnly,
            &mut scope,
        )?
    } else {
        let mut names = workspace.vec::<String>(frame.data().width())?;
        let mut cols = workspace.vec::<Column>(frame.data().width())?;
        for (cname, ccol) in frame.data().names().iter().zip(frame.data().columns()) {
            let joined = Column::join_segments_in(
                &[
                    ColumnSegment::Missing(data_pad),
                    ColumnSegment::Slice(ccol, win_start..rel_row + 1),
                ],
                &mut scope,
            )?;
            names.try_push(cname.clone(), &workspace)?;
            cols.try_push(joined, &workspace)?;
        }
        let idx = volas_core::Index::new_in_budget(
            None,
            volas_core::IndexKind::Range { start: 0, len: window_len },
            &mut scope,
        )?;
        volas_core::DataFrame::from_admitted_parts(names, cols, idx, &mut scope)?
    };
    let aligned_slots: Vec<Column> = slot_columns
        .iter()
        .map(|col| {
            let take = col.len().min(window_len);
            let pad = window_len - take;
            let start = col.len() - take;
            if pad == 0 {
                if start == 0 {
                    Ok(col.clone())
                } else {
                    Column::join_segments_in(
                        &[ColumnSegment::Slice(col, start..col.len())],
                        &mut scope,
                    )
                }
            } else {
                Column::join_segments_in(
                    &[
                        ColumnSegment::Missing(pad),
                        ColumnSegment::Slice(col, start..col.len()),
                    ],
                    &mut scope,
                )
            }
        })
        .collect::<Result<_>>()?;
    let eval_frame = Frame::with_slots(&sliced, &aligned_slots)
        .with_origin((row + 1).saturating_sub(window_len))
        .with_source(frame.source())
        .with_options(frame.options());
    let top_col = crate::exec::evaluate_node(eval_frame, &plan.top, &mut scope)?;
    let result_scalar = top_col.numeric_scalar_at(top_col.len() - 1)?;

    *state = ChainState {
        next_row: row + 1,
        stages: next_stages,
    };
    scope.commit();
    Ok(IndicatorStep::Value(result_scalar))
}
