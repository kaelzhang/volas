use super::*;
use volas_core::DataFrame;

impl LiveFrame {
    #[doc(hidden)]
    pub fn led_in(
        &self,
        target: &LiveFrame,
        rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<LiveFrame> {
        let Some(lead) = self.lead.as_ref().filter(|_| rows > 0) else {
            return target.try_clone(budget);
        };
        let take = rows.min(lead.len());
        let origin = target.origin.checked_sub(take).ok_or_else(|| {
            VolasError::Shape(format!("lead of {take} rows exceeds origin {}", target.origin))
        })?;
        let lead_range = (lead.to - take)..lead.to;
        let out_rows = target.frame.height().checked_add(take).ok_or_else(|| volas_core::materialization::capacity_overflow("lead rows"))?;
        WindowState::admit_origin(origin, out_rows, false)?;
        let mut scope = budget.scope();
        let source = self.source_for_selection(&self.computed, origin, out_rows, 0, &mut scope)?;
        let mut mat = MaterializationPlan::new("lead history bytes", out_rows);
        let width = target.frame.width();
        let plan_size = size_of::<(JoinSegmentPlan, PlanSlot)>() as u128;
        scope.check_transient(width, width as u128 * plan_size, "lead join plans")?;
        let mut planned: Vec<(JoinSegmentPlan, PlanSlot)> = volas_core::reserve_rows(width, "lead join plans")?;
        let planning_bytes = planned.capacity() as u128 * plan_size;
        let planning_slot = mat.push(
            BufferKind::Overhead { bytes: planning_bytes }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let metadata_bytes = lead_frame_metadata_bytes(width);
        let metadata_slot = mat.push(
            BufferKind::Overhead { bytes: metadata_bytes }, SharingMode::Owned, Lifetime::Persistent,
        );
        // Keep the execution dtype equal to the target's dtype whenever the held
        // values can be represented exactly. Otherwise the original segments
        // still need a common lossless dtype.
        let mut cast_scope = scope.scope();
        let casts_bytes = width as u128 * size_of::<Option<Column>>() as u128;
        cast_scope.charge_persistent(width, casts_bytes, "lead cast directory")?;
        let mut casts = volas_core::reserve_rows(width, "lead cast directory")?;
        for (name, col) in target.frame.names().iter().zip(target.frame.columns()) {
            let cast = match lead.column(name) {
                Some(held) if held.dtype() != col.dtype() && held.dtype().is_numeric() && col.dtype().is_numeric() => {
                    let workspace = cast_scope.workspace("lead history slice");
                    let held = crate::exec::slice_operand(held, lead_range.start, lead_range.end, &workspace)?;
                    let cast = cast_scope.transient(|cast_budget| held.convert_lossless(col.dtype(), cast_budget));
                    match cast {
                        Ok(cast) if crate::live::computed::same_indicator_f64_prefix(&held, &cast, take) => {
                            let existing = held.allocated_bytes();
                            let both = volas_core::DataFrame::allocated_storage_bytes_in_budget([&held, &cast], None, &mut cast_scope)?;
                            cast_scope.charge_persistent(take, both - existing, "exact lead cast")?;
                            Some(cast)
                        }
                        Ok(_) | Err(VolasError::PrecisionLoss(_) | VolasError::Overflow(_) | VolasError::DType(_) | VolasError::InvalidCastValue(_)) => None,
                        Err(error) => return Err(error),
                    }
                }
                _ => None,
            };
            casts.push(cast);
        }
        let leading = |pos: usize, name: &str| match &casts[pos] {
            Some(cast) => ColumnSegment::Slice(cast, 0..take),
            None => lead.column(name).map_or(ColumnSegment::Missing(take), |column| {
                ColumnSegment::Slice(column, lead_range.clone())
            }),
        };
        for (pos, (name, col)) in target.frame.names().iter().zip(target.frame.columns()).enumerate() {
            let segs = [leading(pos, name), ColumnSegment::Slice(col, 0..col.len())];
            let join_plan = Column::plan_join_segments(&segs, col.dtype())?;
            let slot = mat.push(
                join_plan.buffer_kind(),
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            planned.push((join_plan, slot));
        }
        cast_scope.mark_transient();
        let mut admitted = mat.admit(&mut cast_scope)?;
        admitted.claim_external(planning_slot, planning_bytes);
        let mut columns = volas_core::reserve_rows(width, "lead frame columns")?;
        admitted.claim_external(metadata_slot, metadata_bytes);
        for (pos, ((name, col), (join_plan, slot))) in target.frame.names().iter()
            .zip(target.frame.columns()).zip(planned).enumerate()
        {
            let segs = [leading(pos, name), ColumnSegment::Slice(col, 0..col.len())];
            columns.push(Column::join_segments_admitted(&segs, join_plan, &mut admitted, slot)?);
        }
        admitted.finish();
        let frame = target.frame.same_schema(columns, volas_core::index::SharedIndex::try_new(Index::positional(out_rows)?)?)?;
        drop(casts);
        cast_scope.commit();
        let bytes = DataFrame::allocated_storage_bytes_in_budget(frame.columns(), Some(frame.index()), &mut scope)?;
        let resident = bytes.saturating_add(metadata_bytes).saturating_add(source.allocated_bytes());
        let extra = resident.saturating_sub(scope.added_bytes());
        scope.charge_persistent(out_rows, extra, "lead history bytes")?;
        let reservation = volas_core::MemoryReservation::hold_plan_bytes(
            &mut scope, resident, "lead history bytes",
        )?;
        Ok(LiveFrame {
            frame,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin,
            stale_by: StaleCause::Append,
            lead: None,
            raw_checkpoints: 0,
            source,
            window: None,
            reservation,
        })
    }
}

pub(crate) fn lead_frame_in(
    frame: &LiveFrame, rows: usize, workspace: &AdmittedWorkspace, resident: u128,
) -> Result<LiveFrame> {
    let Some(lead) = frame.lead.as_ref().filter(|_| rows > 0) else {
        let mut budget = workspace.sub_budget(frame.frame.height(), resident)?;
        return frame.try_clone(&mut budget);
    };
    let take = rows.min(lead.len());
    let out_rows = frame.frame.height().checked_add(take).ok_or_else(|| volas_core::materialization::capacity_overflow("lead rows"))?;
    let mut budget = workspace.sub_budget(out_rows, resident)?;
    frame.led_in(frame, rows, &mut budget)
}
