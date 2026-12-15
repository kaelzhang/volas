//! Checkpoint replay and staged publication for cached recursive columns.

use std::borrow::Cow;

use volas_compute::IndicatorOptions;
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Column, MemoryBudget, Result, VolasError};

use crate::exec_resume::history::{self, anchors_bytes, checkpoint_bytes};
use crate::exec_resume::publication_endpoints;
use crate::live::{
    CachePublication, CacheStates, Checkpoint, CheckpointBinding, LiveFrame, RawCheckpointRebind,
};
use crate::operands::Frame;
use crate::types::Ast;

use super::resume_prep::{
    align_rebound_values, position_error, prepare_raw_rebind, prepare_raw_replay,
    prepare_stateful_replay, publication_binding, PreparedRawRebind,
};
use super::{pending_boundary_in, work, CacheWindow};

#[expect(clippy::too_many_arguments, reason = "checkpoint replay coordinates and caller budget")]
#[inline(never)]
pub(super) fn replay_column_in(
    inner: &mut LiveFrame,
    window: Option<CacheWindow>,
    name: &str,
    node: &Ast,
    (vr, height, since): (usize, usize, usize),
    pending: Option<usize>,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<()> {
    budget.transient(|budget| {
        let lost = || {
            if crate::lookback::reach(node).history.recursive() {
                VolasError::Shape(format!(
                    "cannot recompute '{name}' exactly: each of its values depends on every row \
                     before it, and this frame no longer holds the rows its history started on \
                     (a bounded frame keeps the history of its declared directives). \
                     Recompute it on the frame that holds its whole history."
                ))
            } else {
                crate::exec_resume::window_context::missing_observation_history(name)
            }
        };
        // over the frame's lead too, when it keeps one: an operand of the recursion reads
        // the rows before row 0 (a checkpoint at a selection's boundary replays from row 0)
        let base = &*inner;
        let source_resident = base.uncovered_resident_in(budget)?;
        let origin = base.origin();
        let absolute_end = origin.checked_add(height).ok_or_else(position_error)?;
        let target_key = history::key_for(base, node)?;
        let packed = base.computed_checkpoint(name).filter(|point| {
            point.observation_positions().is_some()
                && point.binding().options == options
                && point.binding().covered.end <= absolute_end
                && point.binding().key == target_key
                && base.proves_checkpoint_record(point)
                && history::checkpoint_history_start_matches(node, point, since)
        });
        let lead = packed.map_or_else(|| base.lead_rows(), |point| {
            origin.saturating_sub(point.binding().covered.end).min(base.lead_rows())
        });
        let mut plan = MaterializationPlan::new("checkpoint replay publication", height.saturating_add(lead));
        let owner = AdmittedWorkspace::owner_bytes();
        let slot = plan.push_workspace(0, owner + source_resident);
        let (plan, workspace) = plan.admit_with_conditional_workspace(budget, slot)?;
        plan.finish();
        let led = (lead > 0).then(|| crate::live::lead_frame_in(base, lead, &workspace, owner + source_resident)).transpose()?;
        let led_bytes = led.as_ref().map_or(0, LiveFrame::materialized_lead_bytes);
        let df = led.as_ref().unwrap_or(base);
        let off = origin.checked_sub(df.origin()).ok_or_else(position_error)?;
        let end = absolute_end.checked_sub(df.origin()).ok_or_else(position_error)?;
        work(end);
        workspace.check(end, owner + source_resident + led_bytes)?;
        let frame = Frame::live(df, &workspace).with_proof(base).with_resident(owner + source_resident + led_bytes).with_options(options);
        // an input the directive cannot read (an int64 past 2^53) is its own error — in the
        // rows the frame holds, or in those dropped without a checkpoint
        let fail = || match inner.computed_history_lost(name) {
            Some(e) => e.clone(),
            None => match crate::exec::evaluate_node(frame, node.node()) {
                Err(e) => e,
                Ok(_) => lost(),
            },
        };
        let vouched = vr.max(window.map_or(0, |w| w.visible_start));
        let target = Frame::live(base, &workspace).with_options(options).with_resident(owner + source_resident + led_bytes);
        let schema_changed = base.computed_binding_key(name) != Some(target_key.as_ref());
        if schema_changed {
            if let Some(old) = base.computed_checkpoint(name).filter(|cp| cp.at < origin + vouched) {
                let input = frame;
                if let Some(boundary) = crate::replay::usable_boundary(input, node, since, old)? {
                    let boundary_bytes = match &boundary {
                        Cow::Borrowed(_) => 0,
                        Cow::Owned(point) => point.rebound_bytes_in(old, &mut input.sub_budget(1)?)?,
                    };
                    let from_off = boundary.binding().covered.end - df.origin();
                    let from = from_off.saturating_sub(off);
                    let pending = pending.or_else(|| pending_boundary_in(base, window, crate::lookback::reach(node), from));
                    if boundary.state.is_none() {
                        let prepared = prepare_raw_rebind(target, input, name, node, old, &boundary, boundary_bytes, since, pending, &fail)?;
                        drop((boundary, led, workspace));
                        return publish_raw_rebind_in(inner, name, prepared, budget);
                    }
                    let source_binding = history::source_binding(target, node, since, height)?;
                    let (tail, points, sealed) = prepare_stateful_replay(
                        input.with_resident(boundary_bytes),
                        node, &boundary, (df.origin(), from_off, end, since), pending, &fail,
                    )?;
                    let resident = boundary_bytes
                        + points.iter().flatten().map(checkpoint_bytes).sum::<u128>()
                        + sealed.as_ref().map_or(0, checkpoint_bytes);
                    let target = target.with_resident(resident);
                    let values = align_rebound_values(target, name, boundary.binding().covered.end, tail)?;
                    let target = target.with_resident(values.allocated_bytes());
                    let previous_boundary = old.binding().clone();
                    let boundary = match history::rebind_boundary(target, node, since, old)?.ok_or_else(fail)? {
                        Cow::Borrowed(point) => history::clone_checkpoint_in(target, point)?,
                        Cow::Owned(point) => point,
                    };
                    let target = target.with_resident(boundary.rebound_bytes_in(old, &mut target.sub_budget(1)?)?);
                    let kept = sealed.as_ref().or(pending.and_then(|at| {
                        points.iter().flatten().find(|point| point.at == at)
                    }));
                    let kept = kept.map(|point| {
                        history::rebind_boundary(target, node, since, point)?.ok_or_else(fail)
                    }).transpose()?;
                    let [_, before, last] = &points;
                    let states = [last, before].map(|p| p.as_ref().and_then(|p| p.state.as_ref()));
                    let states = publication_endpoints(states, height);
                    drop((led, workspace));
                    return inner.publish_computed_in(name,
                        CachePublication::RebindState(RawCheckpointRebind {
                            previous_boundary: &previous_boundary,
                            boundary,
                            source_binding: &source_binding,
                            values,
                            states,
                            pending: kept.as_deref(),
                            anchors: Vec::new(),
                        }),
                        budget,
                    );
                }
            }
        }
        let candidate = base.computed_checkpoint(name).filter(|cp| cp.at < origin + vouched && cp.at + 1 >= origin);
        let checkpoint = candidate
            .map(|point| crate::replay::usable_boundary(frame, node, since, point))
            .transpose()?.flatten();
        let (checkpoint, anchors, boundary_resident) = match checkpoint {
            Some(point) => {
                let resident = match &point {
                    Cow::Borrowed(_) => 0,
                    Cow::Owned(point) => point.rebound_bytes_in(candidate.expect("rebound checkpoint"), &mut frame.sub_budget(1)?)?,
                };
                (point, Vec::new(), resident)
            }
            None => {
                let at = origin.checked_sub(1).ok_or_else(fail)?;
                let (point, anchors) = crate::replay::stage_checkpoint_at_in(base, name, frame, at, budget)?.ok_or_else(fail)?;
                let resident = checkpoint_bytes(&point);
                (Cow::Owned(point), anchors, resident)
            }
        };
        let from = checkpoint.binding().covered.end.checked_sub(origin).ok_or_else(fail)?;
        let source_binding = publication_binding(target, node, since, height, from)?;
        let anchors = history::checkpoints_for_target(target, node, since, anchors)?;
        let anchor_resident = anchors_bytes(&anchors, anchors.capacity());
        let frame = frame.with_resident(anchor_resident + boundary_resident);
        if checkpoint.state.is_none() {
            let (tail, after, before, kept) =
                prepare_raw_replay(frame, node, &checkpoint, (height, end), pending, &fail)?;
            let kept = kept.map(|point| history::checkpoint_for_target(target.with_resident(tail.allocated_bytes()), node, since, point)).transpose()?;
            drop((led, checkpoint, workspace));
            return publish_raw_replay_in(inner, name, from, tail, [after, before], kept, anchors, source_binding, budget);
        }
        let (tail, points, sealed) = prepare_stateful_replay(
            frame,
            node,
            &checkpoint,
            (df.origin(), from + off, end, since),
            pending,
            &fail,
        )?;
        let kept = sealed.as_ref().or(pending.and_then(|at| points.iter().flatten().find(|point| point.at == at)));
        let kept = kept.map(|point| {
            history::rebind_boundary(target.with_resident(tail.allocated_bytes()), node, since, point)?.ok_or_else(fail)
        }).transpose()?;
        drop((led, checkpoint, workspace));
        publish_stateful_replay_in(inner, name, from, height, tail, &points, kept.as_deref(), anchors, source_binding, budget)
    })
}

#[expect(clippy::too_many_arguments, reason = "staged raw replay publication")]
fn publish_raw_replay_in(
    inner: &mut LiveFrame,
    name: &str,
    from: usize,
    tail: Column,
    [after, before]: [Option<volas_compute::StateWords>; 2],
    kept: Option<Checkpoint>,
    anchors: Vec<Checkpoint>,
    source_binding: Option<CheckpointBinding>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    budget.transient(|publication| {
        let raw_resident = match kept.as_ref() {
            Some(point) => volas_core::DataFrame::allocated_storage_bytes_in_budget(
                point.raw.iter().map(|(_, col)| col), None, publication,
            )?.saturating_add(point.observation_allocated_bytes()),
            None => 0,
        };
        publication.charge_persistent(tail.len(), raw_resident, "staged replay checkpoints")?;
        inner.publish_computed_in(name, CachePublication::Rows {
            from, tail: &tail, continues: true,
            states: CacheStates::Replay { states: [after.as_ref(), before.as_ref()], pending: kept.as_ref() },
            anchors, pending: None, source_binding,
        }, publication)
    })
}

#[expect(clippy::too_many_arguments, reason = "staged stateful replay publication")]
fn publish_stateful_replay_in(
    inner: &mut LiveFrame,
    name: &str,
    from: usize,
    height: usize,
    tail: Column,
    points: &[Option<Checkpoint>; 3],
    kept: Option<&Checkpoint>,
    anchors: Vec<Checkpoint>,
    source_binding: Option<CheckpointBinding>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let [_, before, last] = points;
    let states = [last, before].map(|point| point.as_ref().and_then(|point| point.state.as_ref()));
    let states = publication_endpoints(states, height);
    budget.transient(|publication| {
        inner.publish_computed_in(name, CachePublication::Rows {
            from, tail: &tail, continues: true,
            states: CacheStates::Replay { states, pending: kept },
            anchors, pending: None, source_binding,
        }, publication)
    })
}

fn publish_raw_rebind_in(
    inner: &mut LiveFrame,
    name: &str,
    prepared: PreparedRawRebind,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let PreparedRawRebind {
        previous_boundary,
        boundary,
        source_binding,
        values,
        after,
        before,
        kept,
        anchors,
    } = prepared;
    inner.publish_computed_in(name,
        CachePublication::RebindRaw(RawCheckpointRebind {
            previous_boundary: &previous_boundary,
            boundary,
            source_binding: &source_binding,
            values,
            states: [after.as_ref(), before.as_ref()],
            pending: kept.as_ref(),
            anchors,
        }),
        budget,
    )
}
