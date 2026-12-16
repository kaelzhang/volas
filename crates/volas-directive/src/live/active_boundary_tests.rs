//! Supply active boundaries whose exact positions or outcomes cannot be
//! selected through compaction alone.

use volas_core::{MemoryBudget, Result, VolasError};

use super::{Checkpoint, CheckpointRef, LiveFrame};

pub(crate) fn seed(
    frame: &mut LiveFrame,
    name: &str,
    mut point: Checkpoint,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let Some(meta) = frame.computed.get(name) else { return Ok(()); };
    frame.validate_checkpoint(meta, &point)?;
    let admitted = budget.transient(|scope| {
        frame.admit_current_in(scope)?;
        point.measure_detached_storage_in(scope)?;
        let credit = point.state.as_ref().map_or(0, |words| words.charged_state_bytes(scope));
        let mut storage = scope.workspace("checkpoint fixture").sub_budget(
            1, point.allocated_bytes().saturating_sub(credit),
        )?;
        if let Some(words) = &mut point.state {
            words.own_shared_credit_in(0, &mut storage)?;
        }
        CheckpointRef::admit_staged(point, &mut storage)
    })?;
    let lead = admitted.lead_rows_required(&meta.directive)?;
    publish(frame, name, Ok(admitted), lead, budget)
}

pub(crate) fn transition(
    frame: &mut LiveFrame,
    name: &str,
    lost: Option<VolasError>,
    budget: &mut MemoryBudget,
) -> Result<()> {
    publish(frame, name, Err(lost), 0, budget)
}

fn publish(
    frame: &mut LiveFrame,
    name: &str,
    boundary: std::result::Result<CheckpointRef, Option<VolasError>>,
    lead: usize,
    budget: &mut MemoryBudget,
) -> Result<()> {
    let current = frame.require_computed(name)?;
    let mut candidate = current.clone();
    candidate.land_active_checkpoint(boundary, lead);
    let other = frame.retained_bytes_in(budget)? - current.retained_bytes(budget)?;
    let owned = frame.budget_owned_state_bytes(budget)?;
    let old_checkpoints = current.checkpoint_bytes(budget, true)?;
    let other_credit = owned - (current.credited_endpoints(budget) + old_checkpoints);
    let shared_credit = current.checkpoint_bytes_with(Some(&candidate), budget, true)?;
    let peak = other + current.retained_with(&candidate, budget)? + old_checkpoints - shared_credit;
    let after = other + candidate.retained_bytes(budget)? - other_credit - (candidate.credited_endpoints(budget) + candidate.checkpoint_bytes(budget, true)?);
    frame.with_staged_reservation(
        budget, (frame.height(), peak.max(after + owned), after), "computed checkpoint publication",
        |_, _| Ok(candidate),
        |live, mut candidate| {
            for point in candidate.checkpoint.iter_mut().chain(candidate.pending.iter_mut()) {
                point.settle_boundary_credit(&mut live.reservation);
            }
            let current = live.computed.get_mut(name).expect("validated cached column");
            LiveFrame::publish_active_checkpoint(&mut live.raw_checkpoints, current, |meta| {
                *meta = candidate;
            });
        },
    )
}
