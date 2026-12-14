//! Checkpoint replay and staged publication for cached recursive columns.

use std::borrow::Cow;

use volas_compute::IndicatorOptions;
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Column, MemoryBudget, Result, VolasError};

use crate::exec_resume::history::{self, anchors_bytes, checkpoint_bytes};
use crate::exec_resume::plan::{DirectiveExecPlan, ExecMode};
use crate::exec_resume::publication_endpoints;
use crate::live::{
    CachePublication, CacheStates, Checkpoint, CheckpointBinding, LiveFrame, RawCheckpointRebind,
};
use crate::operands::Frame;
use crate::types::Ast;

use super::resume_prep::{
    lead_bytes, position_error, prepare_raw_rebind, prepare_raw_replay, prepare_stateful_replay,
    publication_binding, PreparedRawRebind,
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
                VolasError::Shape(format!(
                    "cannot recompute '{name}' exactly: this frame no longer holds enough prior \
                     observations to reconstruct its window without carried state. \
                     Recompute it on a frame that holds the required history."
                ))
            }
        };
        // over the frame's lead too, when it keeps one: an operand of the recursion reads
        // the rows before row 0 (a checkpoint at a selection's boundary replays from row 0)
        let base = &*inner;
        let origin = base.origin();
        let absolute_end = origin.checked_add(height).ok_or_else(position_error)?;
        let lead = base.lead_rows();
        let mut plan = MaterializationPlan::new("checkpoint replay publication", height.saturating_add(lead));
        let owner = AdmittedWorkspace::owner_bytes();
        let slot = plan.push_workspace(0, owner);
        let (plan, workspace) = plan.admit_with_conditional_workspace(budget, slot)?;
        plan.finish();
        let led = (lead > 0).then(|| crate::live::lead_frame_in(base, lead, &workspace, owner)).transpose()?;
        let led_bytes = led.as_ref().map_or(0, lead_bytes);
        let df = led.as_ref().unwrap_or(base);
        let off = origin.checked_sub(df.origin()).ok_or_else(position_error)?;
        let end = absolute_end.checked_sub(df.origin()).ok_or_else(position_error)?;
        work(end);
        workspace.check(end, owner + led_bytes)?;
        let frame = Frame::live(df, &workspace).with_proof(base).with_resident(owner + led_bytes).with_options(options);
        // an input the directive cannot read (an int64 past 2^53) is its own error — in the
        // rows the frame holds, or in those dropped without a checkpoint
        let fail = || match inner.computed_history_lost(name) {
            Some(e) => e.clone(),
            None => match DirectiveExecPlan::prepare(Some(frame), node, df.height(), ExecMode::Stateless, Default::default(), 0)
                .admit_replay(frame, None::<std::iter::Empty<usize>>)
                .and_then(|_| crate::exec::evaluate_node(frame, node.node())) {
                Err(e) => e,
                Ok(_) => lost(),
            },
        };
        let vouched = vr.max(window.map_or(0, |w| w.visible_start));
        if let Some(old) = base.computed_checkpoint(name) {
            let input = frame.with_resident(checkpoint_bytes(old));
            if let Some(boundary) = history::widen_raw_boundary(input, node, since, old)? {
                let pending = pending.or_else(|| pending_boundary_in(base, window, crate::lookback::reach(node), 0));
                let prepared = prepare_raw_rebind(
                    base,
                    input,
                    node,
                    old,
                    boundary,
                    (origin, height, since, end),
                    pending,
                    options,
                    &fail,
                )?;
                drop((led, workspace));
                return publish_raw_rebind_in(inner, name, prepared, budget);
            }
            if let Some(boundary) = history::rebind_state_boundary(input, node, since, old)? {
                let from = (boundary.at + 1).checked_sub(origin).ok_or_else(fail)?;
                let pending = pending.or_else(|| pending_boundary_in(base, window, crate::lookback::reach(node), from));
                let source_binding = publication_binding(frame, node, since, end, from + off)?
                    .ok_or_else(fail)?;
                let (tail, points, sealed) = prepare_stateful_replay(
                    frame.with_resident(checkpoint_bytes(&boundary)),
                    node,
                    &boundary,
                    (df.origin(), from + off, end, since),
                    pending,
                    &fail,
                )?;
                let values = if from == 0 {
                    tail
                } else {
                    let existing = base.frame().column(name).map_err(|_| fail())?;
                    let mut combined = existing.slice(0, from)?;
                    if !tail.is_empty() {
                        combined.append(&tail)?;
                    }
                    combined
                };
                let kept = pending.and_then(|p| points.iter().flatten().find(|cp| cp.at == p));
                let [_, before, last] = &points;
                let states = [last, before].map(|p| p.as_ref().and_then(|p| p.state.as_ref()));
                let states = publication_endpoints(states, height);
                let previous_boundary = old.binding().clone();
                drop((led, workspace));
                return inner.publish_computed_in(
                    name,
                    CachePublication::RebindState(RawCheckpointRebind {
                        previous_boundary: &previous_boundary,
                        boundary,
                        source_binding: &source_binding,
                        values,
                        states,
                        pending: sealed.as_ref().or(kept),
                        anchors: Vec::new(),
                    }),
                    budget,
                );
            }
        }
        let (checkpoint, anchors) = match inner
            .computed_checkpoint(name)
            .filter(|cp| cp.at < origin + vouched)
        {
            Some(cp) if cp.at + 1 >= origin => (Cow::Borrowed(cp), Vec::new()),
            // the nearest point of the history before row 0 a selection keeps (a checkpoint,
            // or the history's start, with the rows after it in its lead): replayed to the
            // row before row 0
            _ => {
                let at = origin.checked_sub(1).ok_or_else(fail)?;
                let (point, anchors) = crate::replay::stage_checkpoint_at_in(base, name, frame, at, budget)?.ok_or_else(fail)?;
                (Cow::Owned(point), anchors)
            }
        };
        // the frame's first row the replay writes (the rows before it keep their values)
        let from = (checkpoint.at + 1).checked_sub(origin).ok_or_else(fail)?;
        let source_binding = publication_binding(frame, node, since, end, from + off)?;
        let anchor_resident = anchors_bytes(&anchors, anchors.capacity());
        let boundary_resident = checkpoint_bytes(checkpoint.as_ref());
        let frame = frame.with_resident(anchor_resident + boundary_resident);
        if checkpoint.state.is_none() {
            let (tail, after, before, kept) =
                prepare_raw_replay(frame, node, &checkpoint, (height, end), pending, &fail)?;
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
        drop((led, checkpoint, workspace));
        publish_stateful_replay_in(inner, name, from, height, tail, points, sealed, pending, anchors, source_binding, budget)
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
        let raw_resident = kept.as_ref().map_or(0, |point| {
            point.raw.iter().map(|(_, col)| col.storage_bytes()).sum()
        });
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
    points: [Option<Checkpoint>; 3],
    sealed: Option<Checkpoint>,
    pending: Option<usize>,
    anchors: Vec<Checkpoint>,
    source_binding: Option<CheckpointBinding>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let kept = pending.and_then(|p| points.iter().flatten().find(|cp| cp.at == p));
    let [_, before, last] = &points;
    let states = [last, before].map(|point| point.as_ref().and_then(|point| point.state.as_ref()));
    let states = publication_endpoints(states, height);
    budget.transient(|publication| {
        inner.publish_computed_in(name, CachePublication::Rows {
            from, tail: &tail, continues: true,
            states: CacheStates::Replay { states, pending: sealed.as_ref().or(kept) },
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
    inner.publish_computed_in(
        name,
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
