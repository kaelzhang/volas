//! Prepare phase for [`DataFrame`] row appends, last-row replacements, and
//! forming-row folds: every column COW, validity mask, string payload, and index
//! label reservation is admitted in a single [`MaterializationPlan`] and redeemed
//! fallibly through [`AdmittedPlan`] so the commit phase never allocates or fails.

use crate::index::SharedIndex;
use std::borrow::Borrow;

use crate::column::fold::FoldValue;
use crate::column::CombineOp;
use crate::error::Result;
use crate::index::{AppendPlan, PreparedIndex, RowPlan};
use crate::materialization::{
    AdmittedPlan, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, MemoryReservation, PlanSlot, SharingMode,
};

use super::DataFrame;

/// Prepared index state for a frame row transaction: either unchanged, an
/// in-place reservation, or a staged `SharedIndex` copy swapped only at commit.
pub(super) enum PreparedFrameIndex {
    Unchanged,
    Range(Option<SharedIndex>),
    InPlace(PreparedIndex),
    Staged(SharedIndex, PreparedIndex),
}

#[doc(hidden)]
pub struct PreparedRowAppend<'frame, 'rows> {
    frame: &'frame mut DataFrame,
    rows: &'rows DataFrame,
    leads: bool,
    plan: RowPlan<'rows>,
    storage: PreparedRowStorage,
}

struct PreparedRowStorage {
    index: PreparedFrameIndex,
    columns: Vec<(usize, crate::Column)>,
    credit: MemoryReservation,
}

impl PreparedRowAppend<'_, '_> {
    /// Transfer the prepared allocation charge to a surrounding rollback scope.
    #[doc(hidden)]
    pub fn retain_prepared_charge(&mut self) {
        std::mem::take(&mut self.storage.credit).commit_to_plan();
    }

    /// Install the admitted buffers and land the bound rows.
    #[doc(hidden)]
    pub fn land(self) {
        let Self { frame, rows, leads, plan, storage } = self;
        let PreparedRowStorage { index, columns, credit } = storage;
        credit.commit_to_plan();
        frame.install_staged_columns(columns);
        if plan.appended() != 0 || plan.replaces() {
            for column in &mut frame.columns {
                column.mark_growth_prepared();
            }
        }
        frame.land_rows(rows, leads, plan, index);
    }
}

/// Growth slots priced from the actual values a fold will publish.
#[doc(hidden)]
pub struct FoldTargetPlan {
    slots: Vec<(usize, usize, bool, PlanSlot)>,
}

impl FoldTargetPlan {
    #[doc(hidden)]
    pub fn new<'v, O>(
        frame: &DataFrame,
        ops: O,
        values: impl IntoIterator<Item = FoldValue<'v>>,
        mat: &mut MaterializationPlan,
    ) -> Result<Self>
    where
        O: IntoIterator,
        O::Item: Borrow<(usize, usize, CombineOp)>,
    {
        if frame.height == 0 {
            return Err(crate::VolasError::Shape("no last row to replace".into()));
        }
        let mut slots = Vec::new();
        for (op, value) in ops.into_iter().zip(values) {
            let &(dst, _, _) = op.borrow();
            crate::bounds::check_pos(dst, frame.width(), "column position")?;
            if !frame.fold_value_changed(dst, value) {
                continue;
            }
            let text_bytes = value.text_bytes();
            let missing = !value.is_valid();
            let col = &frame.columns[dst];
            if !missing && col.growth_is_prepared(0, true) {
                continue;
            }
            let bytes = col.staged_growth_bytes_with(0, text_bytes, missing, Some(!missing))?;
            if slots.len() == slots.capacity() {
                slots
                    .try_reserve(1)
                    .map_err(|_| crate::materialization::reservation_error(frame.height, "fold target slots"))?;
            }
            let slot = mat.push(BufferKind::Overhead { bytes }, SharingMode::Owned, Lifetime::Persistent);
            slots.push((dst, text_bytes, missing, slot));
        }
        Ok(Self { slots })
    }

    #[doc(hidden)]
    pub fn reserve<'f, O>(
        &self,
        frame: &'f mut DataFrame,
        ops: O,
        admitted: &mut AdmittedPlan,
    ) -> Result<FoldCleanup<'f, O>>
    where
        O: IntoIterator + Clone,
        O::Item: Borrow<(usize, usize, CombineOp)>,
    {
        for &(dst, _, _, _) in &self.slots {
            crate::bounds::check_pos(dst, frame.width(), "column position")?;
        }
        let mut guard = FoldCleanup { frame, ops, staged: Vec::new(), active: !self.slots.is_empty() };
        guard.staged = crate::reserve_rows(self.slots.len(), "staged fold columns")?;
        for &(dst, text_bytes, missing, slot) in &self.slots {
            if let Some(column) = guard.frame.columns[dst]
                .stage_frame_growth_with(0, text_bytes, missing, Some(!missing), admitted, slot)?
            {
                guard.staged.push((dst, column));
            }
        }
        Ok(guard)
    }
}

/// RAII cleanup ensuring prepared fold targets always close their temporary
/// validity flags whether commit succeeds or an earlier reservation fails.
#[doc(hidden)]
pub struct FoldCleanup<'a, O>
where
    O: IntoIterator + Clone,
    O::Item: Borrow<(usize, usize, CombineOp)>,
{
    frame: &'a mut DataFrame,
    ops: O,
    staged: Vec<(usize, crate::Column)>,
    active: bool,
}

impl<O> FoldCleanup<'_, O>
where
    O: IntoIterator + Clone,
    O::Item: Borrow<(usize, usize, CombineOp)>,
{
    #[doc(hidden)]
    pub fn land<'v>(mut self, values: impl IntoIterator<Item = FoldValue<'v>>) {
        self.frame.install_staged_columns(std::mem::take(&mut self.staged));
        self.frame.commit_fold_values(self.ops.clone(), values);
    }
}

impl<O> Drop for FoldCleanup<'_, O>
where
    O: IntoIterator + Clone,
    O::Item: Borrow<(usize, usize, CombineOp)>,
{
    fn drop(&mut self) {
        if self.active {
            for op in self.ops.clone() {
                let &(dst, _, _) = op.borrow();
                self.frame.columns[dst].finish_growth();
            }
        }
    }
}

impl DataFrame {
    /// Prepare column storage and index labels before publication.
    ///
    /// A prepared append can only land on the target it borrowed.
    ///
    /// ```
    /// use volas_core::{Column, DataFrame, MemoryBudget};
    /// let mut target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    /// let rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![2])], None).unwrap();
    /// let mut budget = MemoryBudget::host_default();
    /// let (rows, leads, plan) = target.plan_append_in_window(&rows, 0, 0, &mut budget).unwrap();
    /// let prepared = target.prepare_row_append(&rows, leads, plan, &mut budget).unwrap();
    /// prepared.land();
    /// assert_eq!(target.height(), 2);
    /// ```
    ///
    /// ```compile_fail,E0502
    /// use volas_core::{Column, DataFrame, MemoryBudget};
    /// let mut target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    /// let rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![2])], None).unwrap();
    /// let mut budget = MemoryBudget::host_default();
    /// let (rows, leads, plan) = target.plan_append_in_window(&rows, 0, 0, &mut budget).unwrap();
    /// let prepared = target.prepare_row_append(&rows, leads, plan, &mut budget).unwrap();
    /// assert_eq!(target.height(), 1);
    /// prepared.land();
    /// ```
    #[doc(hidden)]
    pub fn prepare_row_append<'frame, 'rows>(
        &'frame mut self,
        rows: &'rows DataFrame,
        leads: bool,
        plan: RowPlan<'rows>,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedRowAppend<'frame, 'rows>> {
        plan.validate_target(&self.index, &rows.index)?;
        if leads != self.leads_with(rows)
            || rows.names.iter().zip(&rows.columns).enumerate().any(|(pos, (name, column))| {
                let dst = if leads { Some(pos) } else { self.column_pos(name) };
                dst.is_none_or(|dst| self.columns[dst].dtype() != column.dtype())
            })
        {
            return Err(crate::VolasError::Shape("row append plan does not match the frame schema".into()));
        }
        let added = plan.appended();
        let replaces = plan.replaces();
        let append = match &plan {
            RowPlan::Append(tail) => Some(tail.as_plan()),
            _ => None,
        };
        let extends_range = matches!(&plan, RowPlan::Range(_)) && added != 0;
        let storage = self.prepare_row_storage(rows, leads, added, replaces, append, extends_range, budget)?;
        Ok(PreparedRowAppend { frame: self, rows, leads, plan, storage })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_row_storage(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        append: Option<&AppendPlan<'_>>,
        extends_range: bool,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedRowStorage> {
        let writes_columns = added != 0 || replaces;
        let append = append.filter(|plan| self.index.append_mutates(plan));
        let stage_index = append.is_some_and(|plan| {
            !self.index.is_growth_prepared(plan)
        });
        // Once this succeeds the mutable frame borrow excludes new handles.
        // A failed check always uses a separate index, even if observers retire.
        let shared_index = (append.is_some() || extends_range) && self.index.get_mut().is_none();
        let cols_ready = !writes_columns || self.columns.iter().enumerate().all(|(pos, col)| {
            col.growth_is_prepared(added, replaces)
                && Self::source_of(&self.names[pos], pos, rows, leads)
                    .is_some_and(|source| !rows.columns[source].has_missing())
        });
        let finish_index = |index: &SharedIndex| -> Result<_> {
            Ok(match (append, extends_range) {
                (Some(_), _) => PreparedFrameIndex::InPlace(PreparedIndex::InPlace),
                (None, true) => PreparedFrameIndex::Range(
                    shared_index.then(|| SharedIndex::try_new((**index).clone())).transpose()?,
                ),
                (None, false) => PreparedFrameIndex::Unchanged,
            })
        };
        if cols_ready && !stage_index && !(shared_index && append.is_some()) {
            return Ok(PreparedRowStorage {
                index: finish_index(&self.index)?, columns: Vec::new(), credit: MemoryReservation::default(),
            });
        }

        let candidate = append.filter(|_| stage_index || shared_index).map(|_| (*self.index).clone());
        let index_bytes = match (&candidate, append) {
            (Some(candidate), Some(plan)) => candidate.growth_bytes(plan)?,
            _ => 0,
        };
        let role = if index_bytes != 0 && cols_ready { self.index.growth_role() } else { "column growth" };
        let count = self.height.saturating_add(added);
        let mut mat = MaterializationPlan::new(role, count);
        let first_col_slot = mat.next_slot();
        if !cols_ready {
            for (pos, column) in self.columns.iter().enumerate() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads)
                    .map(|index| &rows.columns[index]);
                let bytes = column.staged_growth_bytes(added, source, None, replaces)?;
                mat.push(BufferKind::Overhead { bytes }, SharingMode::Owned, Lifetime::Persistent);
            }
        }
        let index_slot = mat.push(
            BufferKind::Overhead { bytes: index_bytes }, SharingMode::Owned, Lifetime::Persistent,
        );
        budget.check_transient(count, mat.peak_bytes(), role)?;
        let mut workspace = budget.workspace(role).sub_budget(count, 0)?;
        let mut local = workspace.scope();
        let mut admitted = mat.admit(&mut local)?;
        let bytes = local.added_bytes();
        let credit = if bytes == 0 {
            MemoryReservation::default()
        } else {
            MemoryReservation::try_reserve(budget, count, bytes, role)?
        };
        let mut columns = Vec::new();
        if !cols_ready {
            for (pos, column) in self.columns.iter().enumerate() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads)
                    .map(|index| &rows.columns[index]);
                let slot = first_col_slot.offset(pos);
                if let Some(staged) = column.stage_row_growth(added, source, replaces, &mut admitted, slot)? {
                    columns.try_reserve(1).map_err(|_| {
                        crate::materialization::reservation_error(count, "staged frame columns")
                    })?;
                    columns.push((pos, staged));
                }
            }
        }
        let index = if let (Some(mut candidate), Some(plan)) = (candidate, append) {
            let prepared = candidate.prepare_append_admitted(plan, &mut admitted, index_slot)?;
            PreparedFrameIndex::Staged(SharedIndex::try_new(candidate)?, prepared)
        } else {
            finish_index(&self.index)?
        };
        admitted.finish();
        Ok(PreparedRowStorage { index, columns, credit })
    }

    fn install_staged_columns(&mut self, staged: Vec<(usize, crate::Column)>) {
        for (pos, column) in staged {
            self.columns[pos] = column;
        }
    }


}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Column, VolasError};

    #[test]
    fn fold_target_plan_rejects_empty_frame_without_panic() {
        let df = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![])], None).unwrap();
        let mut mat = MaterializationPlan::new("fold", 0);
        let ops = [(0, 0, CombineOp::Replace)];
        let err = FoldTargetPlan::new(
            &df,
            ops,
            [FoldValue::Number(crate::Scalar::I64(1))],
            &mut mat,
        )
        .err()
        .expect("empty frame must be rejected");
        assert!(
            matches!(err, VolasError::Shape(_)),
            "expected Shape error, got {err:?}"
        );
    }
}
