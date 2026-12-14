//! Prepare phase for [`DataFrame`] row appends, last-row replacements, and
//! forming-row folds: every column COW, validity mask, string payload, and index
//! label reservation is admitted in a single [`MaterializationPlan`] and redeemed
//! fallibly through [`AdmittedPlan`] so the commit phase never allocates or fails.

use std::sync::Arc;

use crate::column::capacity::ResidentAllocation;
use crate::column::fold::FoldValue;
use crate::column::CombineOp;
use crate::error::Result;
use crate::index::{AppendPlan, Index, PreparedIndex, RowPlan};
use crate::materialization::{
    AdmittedPlan, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
};

use super::DataFrame;

/// Set of backing allocations held by one frame. Typical widths need no heap
/// storage for the accounting itself.
#[derive(Default)]
pub(super) struct ResidentCapacity {
    pub(super) total: u128,
    inline: [Option<ResidentAllocation>; 32],
    len: usize,
    overflow: Option<crate::SeededHashSet<ResidentAllocation>>,
}

impl ResidentCapacity {
    pub(super) fn add(&mut self, id: ResidentAllocation, bytes: u128) {
        if bytes == 0 {
            return;
        }
        let new = if let Some(overflow) = &mut self.overflow {
            overflow.insert(id)
        } else if self.inline[..self.len].contains(&Some(id)) {
            false
        } else if self.len < self.inline.len() {
            self.inline[self.len] = Some(id);
            self.len += 1;
            true
        } else {
            let mut overflow: crate::SeededHashSet<_> = self.inline.into_iter().flatten().collect();
            let new = overflow.insert(id);
            self.overflow = Some(overflow);
            new
        };
        if new {
            self.total += bytes;
        }
    }
}

/// Prepared index state for a frame row transaction: either unchanged, an
/// in-place reservation, or a staged `Arc<Index>` copy swapped only at commit.
pub(super) enum PreparedFrameIndex {
    Unchanged,
    Range(Option<Arc<Index>>),
    InPlace(PreparedIndex),
    Staged(Arc<Index>, PreparedIndex),
}

#[doc(hidden)]
pub struct PreparedRowAppend {
    pub(super) index: PreparedFrameIndex,
}

/// Growth slots priced from the actual values a fold will publish.
#[doc(hidden)]
pub struct FoldTargetPlan {
    slots: Vec<(usize, usize, bool, PlanSlot)>,
}

impl FoldTargetPlan {
    #[doc(hidden)]
    pub fn new<'v>(
        frame: &DataFrame,
        ops: &[(usize, usize, CombineOp)],
        values: impl IntoIterator<Item = FoldValue<'v>>,
        mat: &mut MaterializationPlan,
    ) -> Result<Self> {
        if frame.height == 0 {
            return Err(crate::VolasError::Shape("no last row to replace".into()));
        }
        let mut slots = Vec::new();
        for (&(dst, _, _), value) in ops.iter().zip(values) {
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
            let bytes = col.staged_growth_bytes_with(0, text_bytes, missing, true)?;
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
    pub fn reserve<'f>(
        &self,
        frame: &'f mut DataFrame,
        ops: &'f [(usize, usize, CombineOp)],
        admitted: &mut AdmittedPlan,
    ) -> Result<FoldCleanup<'f>> {
        for &(dst, _, _, _) in &self.slots {
            crate::bounds::check_pos(dst, frame.width(), "column position")?;
        }
        let mut guard = FoldCleanup { frame, ops, staged: Vec::new(), active: !self.slots.is_empty() };
        guard.staged = crate::reserve_rows(self.slots.len(), "staged fold columns")?;
        for &(dst, text_bytes, missing, slot) in &self.slots {
            if let Some(column) = guard.frame.columns[dst]
                .stage_frame_growth_with(0, text_bytes, missing, true, admitted, slot)?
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
pub struct FoldCleanup<'a> {
    frame: &'a mut DataFrame,
    ops: &'a [(usize, usize, CombineOp)],
    staged: Vec<(usize, crate::Column)>,
    active: bool,
}

impl FoldCleanup<'_> {
    #[doc(hidden)]
    pub fn land<'v>(mut self, values: impl IntoIterator<Item = FoldValue<'v>>) {
        self.frame.install_staged_columns(std::mem::take(&mut self.staged));
        self.frame.commit_fold_values(self.ops, values);
    }
}

impl Drop for FoldCleanup<'_> {
    fn drop(&mut self) {
        if self.active {
            self.frame.finish_fold_targets(self.ops);
        }
    }
}

impl DataFrame {
    /// Prepare column storage and index labels before publication.
    #[doc(hidden)]
    pub fn prepare_row_append(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: &RowPlan<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedRowAppend> {
        match plan {
            RowPlan::Range(_) => {
                let added = plan.appended();
                if added == 0 {
                    return Ok(PreparedRowAppend { index: PreparedFrameIndex::Unchanged });
                }
                let mut scope = budget.scope();
                self.prepare_columns(rows, leads, added, false, None, &mut scope)?;
                let staged = (Arc::strong_count(&self.index) > 1)
                    .then(|| Arc::new((*self.index).clone()));
                scope.commit();
                Ok(PreparedRowAppend { index: PreparedFrameIndex::Range(staged) })
            }
            RowPlan::Replacement(_) => {
                let mut scope = budget.scope();
                self.prepare_columns(rows, leads, 0, true, None, &mut scope)?;
                scope.commit();
                Ok(PreparedRowAppend { index: PreparedFrameIndex::Unchanged })
            }
            RowPlan::Append(tail) => self.prepare_plan_append_with_budget(rows, leads, tail.as_plan(), budget),
        }
    }

    pub(super) fn prepare_plan_append_with_budget(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: &AppendPlan<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedRowAppend> {
        let added = plan.appended();
        let replaces = plan.replaces();
        if !self.index.append_mutates(plan) {
            return Ok(PreparedRowAppend { index: PreparedFrameIndex::Unchanged });
        }
        let cols_ready = (added == 0 && !replaces)
            || self.column_growth_is_prepared(rows, leads, added, replaces, None);
        let index_ready = Arc::strong_count(&self.index) == 1 && self.index.is_growth_prepared(plan);
        let mut scope = budget.scope();
        let index = if cols_ready && index_ready {
            PreparedFrameIndex::InPlace(PreparedIndex::InPlace)
        } else {
            self.prepare_plan_append_slow(rows, leads, plan, cols_ready, &mut scope)?
        };
        scope.commit();
        Ok(PreparedRowAppend { index })
    }

    #[cold]
    #[inline(never)]
    fn prepare_plan_append_slow(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: &AppendPlan<'_>,
        cols_ready: bool,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedFrameIndex> {
        let added = plan.appended();
        let replaces = plan.replaces();
        // Staging shares the label buffers, which can change the growth action.
        // Price the same index that will redeem the slot.
        let stage_index = Arc::strong_count(&self.index) != 1
            || self.index.growth_needs_staging(plan)?;
        let staged_index = stage_index.then(|| (*self.index).clone());
        let index = staged_index.as_ref().unwrap_or(&self.index);
        let index_bytes = index.growth_bytes(plan)?;
        let mut col_bytes = 0u128;
        // A replacement with no tail goes through prepare_columns. The only
        // zero-row general plans materialize an index and have ready columns.
        if !cols_ready {
            for pos in 0..self.columns.len() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
                col_bytes = col_bytes.saturating_add(self.columns[pos].staged_growth_bytes(added, source, None, replaces)?);
            }
        }
        let (count, role) = if col_bytes == 0 {
            (index.growth_count(plan)?, index.growth_role())
        } else {
            (self.height.saturating_add(added), "column growth")
        };
        let mut mat = MaterializationPlan::new(role, count);
        let first_col_slot = mat.next_slot();
        if !cols_ready {
            for pos in 0..self.columns.len() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
                let bytes = self.columns[pos].staged_growth_bytes(added, source, None, replaces)?;
                mat.push(
                    BufferKind::Overhead { bytes },
                    SharingMode::Owned,
                    Lifetime::Persistent,
                );
            }
        }
        let index_slot = mat.push(
            BufferKind::Overhead { bytes: index_bytes },
            SharingMode::Owned,
            Lifetime::Persistent,
        );
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let staged = if cols_ready {
            Vec::new()
        } else {
            self.stage_columns(rows, leads, (added, replaces, None), &mut admitted, first_col_slot)?
        };
        let prepared = if let Some(mut candidate) = staged_index {
            candidate
                .prepare_append_admitted(plan, &mut admitted, index_slot)
                .map(|p| PreparedFrameIndex::Staged(Arc::new(candidate), p))
        } else {
            Arc::get_mut(&mut self.index)
                .expect("sole index owner")
                .prepare_append_admitted(plan, &mut admitted, index_slot)
                .map(PreparedFrameIndex::InPlace)
        };
        match prepared {
            Ok(prepared) => {
                self.install_staged_columns(staged);
                admitted.finish();
                scope.commit();
                Ok(prepared)
            }
            Err(error) => {
                for col in &mut self.columns {
                    col.finish_growth();
                }
                Err(error)
            }
        }
    }

    /// Column owns storage bounds, COW, payload and bitmap reservation. Every
    /// fallible reservation precedes index, replacement values, and height writes.
    pub(super) fn prepare_columns(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        cell: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if added == 0 && !replaces {
            return Ok(());
        }
        if self.column_growth_is_prepared(rows, leads, added, replaces, cell) {
            return Ok(());
        }
        self.prepare_columns_slow(rows, leads, added, replaces, cell, budget)
    }

    fn column_growth_is_prepared(
        &self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        cell: Option<usize>,
    ) -> bool {
        self.columns.iter().enumerate().all(|(pos, col)| {
            col.growth_is_prepared(added, replaces)
                && Self::source_of(&self.names[pos], pos, rows, leads).is_some_and(|source| {
                    let source = &rows.columns[source];
                    cell.map_or_else(|| !source.has_missing(), |row| source.is_valid_in_bounds(row))
                })
        })
    }

    #[cold]
    #[inline(never)]
    fn prepare_columns_slow(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        cell: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let mut mat = MaterializationPlan::new("column growth", self.height.saturating_add(added));
        let first_slot = mat.next_slot();
        for pos in 0..self.columns.len() {
            let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
            let bytes = self.columns[pos].staged_growth_bytes(added, source, cell, replaces)?;
            mat.push(
                BufferKind::Overhead { bytes },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
        }
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let staged = self.stage_columns(rows, leads, (added, replaces, cell), &mut admitted, first_slot)?;
        self.install_staged_columns(staged);
        admitted.finish();
        scope.commit();
        Ok(())
    }

    fn stage_columns(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        (added, replaces, cell): (usize, bool, Option<usize>),
        admitted: &mut AdmittedPlan,
        first_slot: PlanSlot,
    ) -> Result<Vec<(usize, crate::Column)>> {
        let mut staged = Vec::new();
        for pos in 0..self.columns.len() {
            let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
            let next = self.columns[pos]
                .stage_frame_growth(added, source, cell, replaces, admitted, first_slot.offset(pos));
            match next {
                Ok(Some(column)) => {
                    if staged.try_reserve(1).is_err() {
                        for col in &mut self.columns {
                            col.finish_growth();
                        }
                        return Err(crate::materialization::reservation_error(self.height, "staged frame columns"));
                    }
                    staged.push((pos, column));
                }
                Ok(None) => (),
                Err(error) => {
                    for col in &mut self.columns {
                        col.finish_growth();
                    }
                    return Err(error);
                }
            }
        }
        Ok(staged)
    }

    fn install_staged_columns(&mut self, staged: Vec<(usize, crate::Column)>) {
        for (pos, column) in staged {
            self.columns[pos] = column;
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn finish_fold_targets(&mut self, ops: &[(usize, usize, CombineOp)]) {
        for &(dst_col, _, _) in ops {
            self.columns[dst_col].finish_growth();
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
            &ops,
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
