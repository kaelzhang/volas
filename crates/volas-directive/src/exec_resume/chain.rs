//! Chained directive capture and step execution backed by Compute's `IndicatorCodec`.

use std::ops::Range;

use volas_compute::resume::{HistoryNeed, IndicatorStep};
use volas_core::column::ColumnSegment;
use volas_core::{Column, MemoryBudget, Result, VolasError};

use crate::exec::operands::Operands;
use crate::exec::ExecResult;
use crate::live::state_buffer::{ChainStageState, ChainState};
use crate::operands::Frame;
use crate::types::{Ast, ChainPlan, Continuation};

fn chain_plan(node: &Ast) -> &ChainPlan {
    let Continuation::Chain(plan) = node.continuation() else {
        unreachable!("chained directive expected")
    };
    plan
}

fn join_segments_budget(segments: &[ColumnSegment<'_>], budget: &mut MemoryBudget) -> Result<Column> {
    let mut scope = budget.scope();
    let col = {
        let mut sink = scope.sink("chain segment join");
        volas_core::column::join::join_segments_in(segments, &mut sink)?
    };
    scope.commit();
    Ok(col)
}

fn slice_tail(col: &Column, end_rel: usize, span: usize, budget: &mut MemoryBudget) -> Result<Column> {
    let keep = end_rel.min(span);
    let start = end_rel - keep;
    if start == 0 && end_rel == col.len() {
        return Ok(col.clone());
    }
    join_segments_budget(&[ColumnSegment::Slice(col, start..end_rel)], budget)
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
) -> ExecResult<(Column, ChainState, Vec<(usize, ChainState)>)> {
    let plan = chain_plan(node);

    let mut slot_columns: Vec<Column> = Vec::with_capacity(plan.nodes.len());
    let mut end_stages = {
        let mut scope = budget.scope();
        let v = scope.sink("chain capture").vec(plan.nodes.len())?;
        scope.commit();
        v
    };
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
            budget,
        )?;
        &stage_sliced
    };

    for (stage_idx, stage_node) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = stage_node.continuation() else {
            return Err(VolasError::Value("invalid chain stage".into()).into());
        };
        let stage_initial = initial.map(|chain| &chain.stages.as_slice()[stage_idx]);
        let aligned_slots: Vec<Column> = if stage_origin == slot_origin {
            slot_columns.clone()
        } else {
            let slot_skip = stage_origin - slot_origin;
            slot_columns
                .iter()
                .map(|c| {
                    join_segments_budget(
                        &[ColumnSegment::Slice(c, slot_skip..slot_skip + stage_len)],
                        budget,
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
            budget,
        )?
        .ok_or_else(|| VolasError::Value("chain stage lacks indicator codec".into()))?;

        let (mut mark_vec, _owner) = capture.marks.into_parts();
        if capture.end.is_mavp_covered() {
            super::recurrence::retain_mavp_command(
                &ops,
                &super::bound(cmd),
                &mut capture.end,
                rows.end,
                budget,
            )?;
            for (mark_end, mark_state) in mark_vec.iter_mut() {
                super::recurrence::retain_mavp_command(
                    &ops,
                    &super::bound(cmd),
                    mark_state,
                    *mark_end,
                    budget,
                )?;
            }
        }

        let full_stage_col = match stage_initial {
            Some(prev) if prefix_len > 0 => {
                let tail_start = prev.tail.len() - prefix_len;
                join_segments_budget(
                    &[
                        ColumnSegment::Slice(&prev.tail, tail_start..prev.tail.len()),
                        ColumnSegment::Slice(&capture.values, 0..capture.values.len()),
                    ],
                    budget,
                )?
            }
            _ => capture.values,
        };

        let end_tail = slice_tail(&full_stage_col, full_stage_col.len(), plan.span, budget)?;
        {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("chain capture");
                end_stages.try_push(
                    ChainStageState {
                        state: capture.end,
                        tail: end_tail,
                    },
                    &mut sink,
                )?;
                if stage_idx == 0 && !marks.is_empty() {
                    mark_stages.reserve(marks.len());
                    for &mark in marks {
                        mark_stages.push((mark, sink.vec(plan.nodes.len())?));
                    }
                }
            }
            scope.commit();
        }
        for ((mark_end, mark_state), (expected_end, dest_stages)) in
            mark_vec.into_iter().zip(mark_stages.iter_mut())
        {
            debug_assert_eq!(mark_end, *expected_end);
            let rel_end = mark_end - slot_origin;
            let tail = slice_tail(&full_stage_col, rel_end, plan.span, budget)?;
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("chain capture");
                dest_stages.try_push(
                    ChainStageState {
                        state: mark_state,
                        tail,
                    },
                    &mut sink,
                )?;
            }
            scope.commit();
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
            budget,
        )?;
        let slot_offset = eval_start - slot_origin;
        let trimmed_slots: Vec<Column> = slot_columns
            .iter()
            .map(|c| {
                join_segments_budget(
                    &[ColumnSegment::Slice(c, slot_offset..slot_offset + eval_len)],
                    budget,
                )
            })
            .collect::<Result<_>>()?;
        slot_columns = trimmed_slots;
        Frame::with_slots(&sliced_data, &slot_columns)
            .with_origin(eval_start)
            .with_source(frame.source())
            .with_options(frame.options())
    };
    let raw_values = crate::exec::evaluate_node(eval_frame, &plan.top, budget)?;
    let values = if eval_start == rows.start {
        raw_values
    } else {
        let skip = rows.start - eval_start;
        crate::exec::slice_operand(&raw_values, skip, skip + rows.len(), budget)?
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
) -> ExecResult<IndicatorStep> {
    if state.next_row != row {
        return Ok(IndicatorStep::ReplayRequired);
    }
    let plan = chain_plan(node);

    let mut next_stages = {
        let mut scope = budget.scope();
        let v = scope.sink("chain step").vec(plan.nodes.len())?;
        scope.commit();
        v
    };
    let mut slot_columns: Vec<Column> = Vec::with_capacity(plan.nodes.len());

    let rel_row = row
        .checked_sub(frame.origin())
        .ok_or_else(|| VolasError::Index("chain step row precedes frame origin".into()))?;
    for (stage_idx, stage_node) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = stage_node.continuation() else {
            return Err(VolasError::Value("invalid chain stage".into()).into());
        };
        let prev = &state.stages.as_slice()[stage_idx];
        let mut forked = {
            let mut scope = budget.scope();
            let f = {
                let mut sink = scope.sink("chain step");
                prev.state.fork(&mut sink)?
            };
            scope.commit();
            f
        };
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
                        budget,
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
                            join_segments_budget(
                                &[ColumnSegment::Slice(col, start..col.len())],
                                budget,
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
            budget,
        )?
        .ok_or_else(|| VolasError::Value("chain stage lacks indicator codec".into()))?;
        let scalar = match step {
            IndicatorStep::Value(v) => v,
            IndicatorStep::ReplayRequired => return Ok(IndicatorStep::ReplayRequired),
        };
        let one = super::scalar_to_unit_column(scalar, budget)?;
        let joined = if prev.tail.is_empty() {
            one
        } else {
            let keep = prev.tail.len().min(plan.span.saturating_sub(1));
            let drop_prefix = prev.tail.len() - keep;
            join_segments_budget(
                &[
                    ColumnSegment::Slice(&prev.tail, drop_prefix..prev.tail.len()),
                    ColumnSegment::Slice(&one, 0..1),
                ],
                budget,
            )?
        };
        slot_columns.push(joined.clone());
        {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("chain step");
                next_stages.try_push(
                    ChainStageState {
                        state: forked,
                        tail: joined,
                    },
                    &mut sink,
                )?;
            }
            scope.commit();
        }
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
            budget,
        )?
    } else {
        let idx = volas_core::Index::new_in_budget(
            None,
            volas_core::IndexKind::Range { start: 0, len: window_len },
            budget,
        )?;
        let mut scope = budget.scope();
        let (names, cols) = {
            let mut sink = scope.sink("chain step frame bytes");
            let mut names = sink.vec::<String>(frame.data().width())?;
            let mut cols = sink.vec::<Column>(frame.data().width())?;
            for (cname, ccol) in frame.data().names().iter().zip(frame.data().columns()) {
                let joined = volas_core::column::join::join_segments_in(
                    &[
                        ColumnSegment::Missing(data_pad),
                        ColumnSegment::Slice(ccol, win_start..rel_row + 1),
                    ],
                    &mut sink,
                )?;
                names.try_push(cname.clone(), &mut sink)?;
                cols.try_push(joined, &mut sink)?;
            }
            (names, cols)
        };
        let df = volas_core::DataFrame::from_admitted_parts(names, cols, idx, &mut scope)?;
        scope.commit();
        df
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
                    join_segments_budget(
                        &[ColumnSegment::Slice(col, start..col.len())],
                        budget,
                    )
                }
            } else {
                join_segments_budget(
                    &[
                        ColumnSegment::Missing(pad),
                        ColumnSegment::Slice(col, start..col.len()),
                    ],
                    budget,
                )
            }
        })
        .collect::<Result<_>>()?;
    let eval_frame = Frame::with_slots(&sliced, &aligned_slots)
        .with_origin((row + 1).saturating_sub(window_len))
        .with_source(frame.source())
        .with_options(frame.options());
    let top_col = crate::exec::evaluate_node(eval_frame, &plan.top, budget)?;
    let result_scalar = top_col.numeric_scalar_at(top_col.len() - 1)?;

    *state = ChainState {
        next_row: row + 1,
        stages: next_stages,
    };
    Ok(IndicatorStep::Value(result_scalar))
}

/// Query Compute's required history across every stage of a chained directive,
/// delegating each stage to [`IndicatorCodec::required_history`] and returning
/// the earliest required retention boundary.
pub(super) fn required_history_chain(
    frame: Frame<'_>,
    node: &Ast,
    row: usize,
    state: Option<&ChainState>,
    budget: &mut MemoryBudget,
) -> ExecResult<Option<HistoryNeed>> {
    let plan = chain_plan(node);
    let mut earliest: Option<HistoryNeed> = None;
    let mut slot_columns: Vec<Column> = Vec::with_capacity(plan.nodes.len());
    for (stage_idx, stage_node) in plan.nodes.iter().enumerate() {
        let Continuation::Own(cmd) = stage_node.continuation() else {
            return Err(VolasError::Value("invalid chain stage".into()).into());
        };
        let stage_state = state.and_then(|chain| {
            chain
                .stages
                .as_slice()
                .get(stage_idx)
                .map(|stage| &stage.state)
        });
        let stage_frame = Frame::with_slots(frame.data(), &slot_columns)
            .with_origin(frame.origin())
            .with_source(frame.source())
            .with_options(frame.options());
        let ops = Operands::new(stage_frame, &cmd.series);
        if let Some(need) = super::recurrence::required_history_command(
            &ops,
            &super::bound(cmd),
            row,
            stage_state,
            budget,
        )? {
            earliest = Some(match earliest {
                Some(prev) if prev.retain_from <= need.retain_from => prev,
                _ => need,
            });
        }
        if stage_idx + 1 < plan.nodes.len() {
            let col = crate::exec::execute_frame_in(stage_frame, stage_node, budget)?;
            slot_columns.push(col);
        }
    }
    Ok(earliest)
}
