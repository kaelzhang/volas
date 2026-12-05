//! Prepare phase for [`DataFrame`] row appends, last-row replacements, and
//! forming-row folds: every column COW, validity mask, string payload, and index
//! label reservation is admitted in a single [`MaterializationPlan`] and redeemed
//! fallibly through [`AdmittedPlan`] so the commit phase never allocates or fails.

use std::sync::Arc;

use crate::column::{Column, ColumnData, CombineOp};
use crate::error::Result;
use crate::index::{AppendPlan, Index, PreparedIndex, RowPlan};
use crate::materialization::{
    AdmittedPlan, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
};

use super::DataFrame;

/// Prepared index state for a frame row transaction: either unchanged, an
/// in-place reservation, or a staged `Arc<Index>` copy swapped only at commit.
pub(super) enum PreparedFrameIndex {
    Unchanged,
    Range(Option<Arc<Index>>),
    InPlace(PreparedIndex),
    Staged(Arc<Index>, PreparedIndex),
}

/// Distinguishes whether a fold prefix uses the target frame's column layout
/// (`dst_col`, as `before` in `DataFrame::fold_with_checkpoint`) or the incoming
/// source frame's layout (`src_col`, as projected snapshots in `CheckpointFold::refold`).
#[derive(Clone, Copy)]
pub(super) enum FoldPrefix<'a> {
    Target(&'a DataFrame),
    Source(&'a DataFrame),
}

impl<'a> FoldPrefix<'a> {
    #[inline]
    fn column(self, dst_col: usize, src_col: usize) -> &'a Column {
        match self {
            FoldPrefix::Target(df) => &df.columns[dst_col],
            FoldPrefix::Source(df) => &df.columns[src_col],
        }
    }
}

/// Planned growth slots for one target frame in a fold / refold transaction.
pub(super) struct FoldTargetPlan {
    active: bool,
    slots: Vec<Option<(usize, usize, bool, PlanSlot)>>,
}

impl FoldTargetPlan {
    fn empty() -> Self {
        Self {
            active: false,
            slots: Vec::new(),
        }
    }

    fn plan_refold(
        frame: &DataFrame,
        prefix: Option<FoldPrefix<'_>>,
        bar: &DataFrame,
        ops: &[(usize, usize, CombineOp)],
        replace: bool,
        mat: &mut MaterializationPlan,
    ) -> Result<Self> {
        if ops.iter().all(|&(dst, _, _)| frame.columns[dst].growth_is_prepared(0, true)) {
            return Ok(Self::empty());
        }
        let mut slots = Vec::with_capacity(ops.len());
        for &(dst_col, src_col, op) in ops {
            let dst = &frame.columns[dst_col];
            let bar_col = &bar.columns[src_col];
            let pre_col = prefix.map(|p| p.column(dst_col, src_col));
            let (str_bytes, has_missing) = refold_cell_shape(pre_col, bar_col, dst, op, replace);
            let bytes = dst.growth_bytes_with(0, str_bytes, has_missing, true)?;
            let slot = mat.push(
                BufferKind::Overhead { bytes },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            slots.push(Some((dst_col, str_bytes, has_missing, slot)));
        }
        Ok(Self { active: true, slots })
    }

    fn plan_copy_same_layout(
        dst_frame: &DataFrame,
        src_frame: &DataFrame,
        ops: &[(usize, usize, CombineOp)],
        mat: &mut MaterializationPlan,
    ) -> Result<Self> {
        if ops.iter().all(|&(dst, _, _)| dst_frame.columns[dst].growth_is_prepared(0, true)) {
            return Ok(Self::empty());
        }
        let mut slots = Vec::with_capacity(ops.len());
        for &(dst_col, _, _) in ops {
            let src_col = &src_frame.columns[dst_col];
            let (str_bytes, has_missing) =
                fold_source_shape(src_col, Some(0), CombineOp::Replace, false);
            let bytes = dst_frame.columns[dst_col].growth_bytes_with(0, str_bytes, has_missing, true)?;
            let slot = mat.push(
                BufferKind::Overhead { bytes },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            slots.push(Some((dst_col, str_bytes, has_missing, slot)));
        }
        Ok(Self { active: true, slots })
    }

    fn plan_fold(
        frame: &DataFrame,
        src: &DataFrame,
        src_row: Option<usize>,
        ops: &[(usize, usize, CombineOp)],
        respect_keep: bool,
        mat: &mut MaterializationPlan,
    ) -> Result<Self> {
        if ops.iter().all(|&(dst, _, _)| frame.columns[dst].growth_is_prepared(0, true)) {
            return Ok(Self::empty());
        }
        let last = frame.height.saturating_sub(1);
        let mut slots = Vec::with_capacity(ops.len());
        for &(dst_col, src_col, op) in ops {
            if respect_keep
                && fold_writes_nothing(&frame.columns[dst_col], last, &src.columns[src_col], src_row, op)
            {
                slots.push(None);
                continue;
            }
            let (str_bytes, has_missing) =
                fold_source_shape(&src.columns[src_col], src_row, op, respect_keep);
            let bytes = frame.columns[dst_col].growth_bytes_with(0, str_bytes, has_missing, true)?;
            let slot = mat.push(
                BufferKind::Overhead { bytes },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
            slots.push(Some((dst_col, str_bytes, has_missing, slot)));
        }
        Ok(Self { active: true, slots })
    }

    fn reserve(
        &self,
        frame: &mut DataFrame,
        ops: &[(usize, usize, CombineOp)],
        admitted: &mut AdmittedPlan,
    ) -> Result<bool> {
        if !self.active {
            return Ok(false);
        }
        for entry in self.slots.iter().flatten() {
            let &(dst_col, str_bytes, has_missing, slot) = entry;
            if let Err(error) =
                frame.columns[dst_col].prepare_growth_with_admitted(0, str_bytes, has_missing, true, admitted, slot)
            {
                frame.finish_fold_targets(ops);
                return Err(error);
            }
        }
        Ok(true)
    }
}

/// RAII cleanup ensuring prepared fold targets always close their temporary
/// validity flags whether commit succeeds or an earlier reservation fails.
pub(super) struct FoldCleanup<'a> {
    frame: &'a mut DataFrame,
    ops: &'a [(usize, usize, CombineOp)],
    active: bool,
}

impl<'a> FoldCleanup<'a> {
    pub(super) fn new(frame: &'a mut DataFrame, ops: &'a [(usize, usize, CombineOp)], active: bool) -> Self {
        Self { frame, ops, active }
    }

    #[inline]
    pub(super) fn frame(&mut self) -> &mut DataFrame {
        self.frame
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
    /// Prepare both column storage and index labels before any value or index
    /// publication, admitting their combined growth bytes in one [`MaterializationPlan`].
    pub(super) fn prepare_row_append(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: &RowPlan<'_>,
    ) -> Result<PreparedFrameIndex> {
        match plan {
            RowPlan::Range(_) => {
                let added = plan.appended();
                self.prepare_columns(rows, leads, added, false, None)?;
                if added == 0 {
                    return Ok(PreparedFrameIndex::Unchanged);
                }
                let staged = (Arc::strong_count(&self.index) > 1)
                    .then(|| Arc::new((*self.index).clone()));
                Ok(PreparedFrameIndex::Range(staged))
            }
            RowPlan::Replacement(_) => {
                self.prepare_columns(rows, leads, 0, true, None)?;
                Ok(PreparedFrameIndex::Unchanged)
            }
            RowPlan::Append(tail) => self.prepare_plan_append(rows, leads, tail.as_plan()),
        }
    }

    pub(super) fn prepare_plan_append(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: &AppendPlan<'_>,
    ) -> Result<PreparedFrameIndex> {
        self.prepare_plan_append_with_budget(rows, leads, plan, None)
    }

    pub(super) fn prepare_plan_append_with_budget(
        &mut self, rows: &DataFrame, leads: bool, plan: &AppendPlan<'_>, budget: Option<&mut MemoryBudget>,
    ) -> Result<PreparedFrameIndex> {
        let added = plan.appended();
        let replaces = plan.replaces();
        if !self.index.append_mutates(plan) {
            return Ok(PreparedFrameIndex::Unchanged);
        }
        crate::index::admit_origin(self.origin, self.height + added, self.first_computed.is_some())?;
        let cols_ready = (added == 0 && !replaces)
            || self.columns.iter().all(|col| col.growth_is_prepared(added, replaces));
        let index_ready = Arc::strong_count(&self.index) == 1 && self.index.is_growth_prepared(plan);
        if cols_ready && index_ready {
            return Ok(PreparedFrameIndex::InPlace(PreparedIndex::InPlace));
        }
        self.prepare_plan_append_slow(rows, leads, plan, cols_ready, budget)
    }

    #[cold]
    #[inline(never)]
    fn prepare_plan_append_slow(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        plan: &AppendPlan<'_>,
        cols_ready: bool,
        budget: Option<&mut MemoryBudget>,
    ) -> Result<PreparedFrameIndex> {
        let added = plan.appended();
        let replaces = plan.replaces();
        // Staging shares the label buffers, which can change the growth action.
        // Price the same index that will redeem the slot.
        let staged_index = (Arc::strong_count(&self.index) != 1).then(|| (*self.index).clone());
        let index = staged_index.as_ref().unwrap_or(&self.index);
        let index_bytes = index.growth_bytes(plan)?;
        let mut col_bytes = 0u128;
        if !cols_ready {
            for pos in 0..self.columns.len() {
                if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                    continue;
                }
                let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
                col_bytes = col_bytes.saturating_add(self.columns[pos].growth_bytes(added, source, None, replaces)?);
            }
        }
        let (count, role) = if col_bytes == 0 {
            (index.growth_count(plan), index.growth_role())
        } else {
            (self.height.saturating_add(added), "column growth")
        };
        let mut mat = MaterializationPlan::new(role, count);
        let first_col_slot = mat.next_slot();
        if !cols_ready {
            for pos in 0..self.columns.len() {
                if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                    mat.push(
                        BufferKind::Overhead { bytes: 0 },
                        SharingMode::ZeroCopy,
                        Lifetime::Persistent,
                    );
                    continue;
                }
                let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
                let bytes = self.columns[pos].growth_bytes(added, source, None, replaces)?;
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
        let mut default_budget;
        let budget = match budget {
            Some(budget) => budget,
            None => {
                default_budget = MemoryBudget::host_default();
                &mut default_budget
            }
        };
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        if !cols_ready {
            for pos in 0..self.columns.len() {
                if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                    continue;
                }
                let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
                if let Err(error) = self.columns[pos].prepare_growth_admitted(
                    added,
                    source,
                    None,
                    replaces,
                    &mut admitted,
                    first_col_slot.offset(pos),
                ) {
                    for col in &mut self.columns {
                        col.finish_growth();
                    }
                    return Err(error);
                }
            }
        }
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
    /// fallible reservation precedes index, replacement values, height and cache writes.
    pub(super) fn prepare_columns(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        cell: Option<usize>,
    ) -> Result<()> {
        if added == 0 && !replaces {
            return Ok(());
        }
        crate::index::admit_origin(self.origin, self.height + added, self.first_computed.is_some())?;
        if self.columns.iter().all(|col| col.growth_is_prepared(added, replaces)) {
            return Ok(());
        }
        self.prepare_columns_slow(rows, leads, added, replaces, cell)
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
    ) -> Result<()> {
        let mut mat = MaterializationPlan::new("column growth", self.height.saturating_add(added));
        let first_slot = mat.next_slot();
        for pos in 0..self.columns.len() {
            if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                mat.push(
                    BufferKind::Overhead { bytes: 0 },
                    SharingMode::ZeroCopy,
                    Lifetime::Persistent,
                );
                continue;
            }
            let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
            let bytes = self.columns[pos].growth_bytes(added, source, cell, replaces)?;
            mat.push(
                BufferKind::Overhead { bytes },
                SharingMode::Owned,
                Lifetime::Persistent,
            );
        }
        let mut budget = MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        for pos in 0..self.columns.len() {
            if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                continue;
            }
            let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
            if let Err(error) = self.columns[pos].prepare_growth_admitted(
                added,
                source,
                cell,
                replaces,
                &mut admitted,
                first_slot.offset(pos),
            ) {
                for col in &mut self.columns {
                    col.finish_growth();
                }
                return Err(error);
            }
        }
        admitted.finish();
        Ok(())
    }

    #[inline(never)]
    pub(super) fn prepare_fold_targets(
        &mut self,
        src: &DataFrame,
        src_row: Option<usize>,
        ops: &[(usize, usize, CombineOp)],
        respect_keep: bool,
    ) -> Result<bool> {
        if ops.iter().all(|&(dst, _, _)| self.columns[dst].growth_is_prepared(0, true)) {
            return Ok(false);
        }
        self.prepare_fold_targets_slow(src, src_row, ops, respect_keep)?;
        Ok(true)
    }

    #[cold]
    #[inline(never)]
    fn prepare_fold_targets_slow(
        &mut self,
        src: &DataFrame,
        src_row: Option<usize>,
        ops: &[(usize, usize, CombineOp)],
        respect_keep: bool,
    ) -> Result<()> {
        let mut mat = MaterializationPlan::new("column write bytes", self.height);
        let plan = FoldTargetPlan::plan_fold(self, src, src_row, ops, respect_keep, &mut mat)?;
        let mut budget = MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        plan.reserve(self, ops, &mut admitted)?;
        admitted.finish();
        Ok(())
    }

    /// Jointly admit and prepare both `before` (if `!replace`, same layout as
    /// `self`) and `self` for [`DataFrame::fold_with_checkpoint`] in one plan.
    pub(super) fn prepare_checkpoint_pair(
        &mut self,
        before: &mut DataFrame,
        src: &DataFrame,
        ops: &[(usize, usize, CombineOp)],
        replace: bool,
    ) -> Result<(bool, bool)> {
        let before_ready = replace || ops.iter().all(|&(dst, _, _)| before.columns[dst].growth_is_prepared(0, true));
        let self_ready = ops.iter().all(|&(dst, _, _)| self.columns[dst].growth_is_prepared(0, true));
        if before_ready && self_ready {
            return Ok((false, false));
        }
        let mut mat = MaterializationPlan::new("column write bytes", self.height);
        let before_plan = if !replace {
            FoldTargetPlan::plan_copy_same_layout(before, self, ops, &mut mat)?
        } else {
            FoldTargetPlan::empty()
        };
        let self_plan = FoldTargetPlan::plan_refold(
            self,
            replace.then_some(FoldPrefix::Target(&*before)),
            src,
            ops,
            replace,
            &mut mat,
        )?;
        let mut budget = MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        let prep_before = before_plan.reserve(before, ops, &mut admitted)?;
        let prep_self = match self_plan.reserve(self, ops, &mut admitted) {
            Ok(active) => active,
            Err(error) => {
                if prep_before {
                    before.finish_fold_targets(ops);
                }
                return Err(error);
            }
        };
        admitted.finish();
        Ok((prep_before, prep_self))
    }

    /// Reserve the displayed fold and both checkpoint writes in one plan, using
    /// the payload shape of the selected display operation. All three targets
    /// finish reserving before any values or cache state change.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_fold_transaction<const INCREMENTAL: bool>(
        target: &mut DataFrame,
        current: &mut DataFrame,
        before: &mut DataFrame,
        bar: &DataFrame,
        target_ops: &[(usize, usize, CombineOp)],
        current_ops: &[(usize, usize, CombineOp)],
        replace: bool,
        has_before: bool,
    ) -> Result<(bool, bool, bool)> {
        let target_ready = target_ops.iter().all(|&(dst, _, _)| target.columns[dst].growth_is_prepared(0, true));
        let before_ready = replace || current_ops.iter().all(|&(dst, _, _)| before.columns[dst].growth_is_prepared(0, true));
        let current_ready = current_ops.iter().all(|&(dst, _, _)| current.columns[dst].growth_is_prepared(0, true));
        if target_ready && before_ready && current_ready {
            return Ok((false, false, false));
        }
        let mut mat = MaterializationPlan::new("column write bytes", target.height);
        let target_plan = if INCREMENTAL {
            FoldTargetPlan::plan_fold(target, bar, Some(0), target_ops, true, &mut mat)?
        } else {
            let prefix = if !replace {
                Some(FoldPrefix::Source(&*current))
            } else if has_before {
                Some(FoldPrefix::Source(&*before))
            } else {
                None
            };
            FoldTargetPlan::plan_refold(target, prefix, bar, target_ops, true, &mut mat)?
        };
        let before_plan = if !replace {
            FoldTargetPlan::plan_copy_same_layout(before, current, current_ops, &mut mat)?
        } else {
            FoldTargetPlan::empty()
        };
        let current_plan = if replace && !has_before {
            FoldTargetPlan::plan_fold(current, bar, None, current_ops, false, &mut mat)?
        } else {
            FoldTargetPlan::plan_refold(
                current,
                replace.then_some(FoldPrefix::Target(&*before)),
                bar,
                current_ops,
                replace,
                &mut mat,
            )?
        };
        let mut budget = MemoryBudget::host_default();
        let mut admitted = mat.admit(&mut budget)?;
        let prep_target = target_plan.reserve(target, target_ops, &mut admitted)?;
        let prep_before = match before_plan.reserve(before, current_ops, &mut admitted) {
            Ok(active) => active,
            Err(error) => {
                if prep_target {
                    target.finish_fold_targets(target_ops);
                }
                return Err(error);
            }
        };
        let prep_current = match current_plan.reserve(current, current_ops, &mut admitted) {
            Ok(active) => active,
            Err(error) => {
                if prep_before {
                    before.finish_fold_targets(current_ops);
                }
                if prep_target {
                    target.finish_fold_targets(target_ops);
                }
                return Err(error);
            }
        };
        admitted.finish();
        Ok((prep_target, prep_before, prep_current))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn finish_fold_targets(&mut self, ops: &[(usize, usize, CombineOp)]) {
        for &(dst_col, _, _) in ops {
            self.columns[dst_col].finish_growth();
        }
    }
}

#[inline]
fn str_cell_len(col: &Column, row: usize) -> usize {
    match &col.data {
        ColumnData::Str(s, _) if row < s.len() && col.is_valid(row) => s.get(row).len(),
        _ => 0,
    }
}

/// Exact `(str_bytes, has_missing)` that a refold writes into `dst_col` row 0
/// (or target last row) from `prefix` + `bar_col`.
fn refold_cell_shape(
    prefix: Option<&Column>,
    bar_col: &Column,
    dst_col: &Column,
    op: CombineOp,
    replace: bool,
) -> (usize, bool) {
    match prefix {
        Some(pre) => {
            let has_missing = !pre.is_valid(0) || !bar_col.is_valid(0);
            let str_bytes = if has_missing {
                0
            } else if op == CombineOp::Keep {
                str_cell_len(pre, 0)
            } else {
                str_cell_len(bar_col, 0)
            };
            (str_bytes, has_missing)
        }
        None if replace => {
            let has_missing = !bar_col.is_valid(0);
            let str_bytes = if has_missing { 0 } else { str_cell_len(bar_col, 0) };
            (str_bytes, has_missing)
        }
        None => {
            // Continuing in place on `dst_col` itself (`replace == false`).
            let has_missing = !dst_col.is_valid(0) || !bar_col.is_valid(0);
            let str_bytes = if has_missing || op == CombineOp::Keep {
                0
            } else {
                str_cell_len(bar_col, 0)
            };
            (str_bytes, has_missing)
        }
    }
}

fn fold_writes_nothing(
    dst: &Column,
    row: usize,
    from: &Column,
    src_row: Option<usize>,
    op: CombineOp,
) -> bool {
    if row >= dst.len() {
        return false;
    }
    if !dst.is_valid_in_bounds(row) {
        return true;
    }
    op == CombineOp::Keep && src_row.is_some_and(|r| r < from.len() && !from.is_missing_input(r))
}

fn fold_source_shape(from: &Column, src_row: Option<usize>, op: CombineOp, respect_keep: bool) -> (usize, bool) {
    let has_missing = match src_row {
        Some(row) => !from.is_valid(row),
        None => from.has_missing(),
    };
    let str_bytes = if (respect_keep && op == CombineOp::Keep) || has_missing {
        0
    } else {
        match (&from.data, src_row) {
            (ColumnData::Str(s, _), Some(row)) => s.get(row).len(),
            (ColumnData::Str(s, _), None) if !s.is_empty() => {
                s.get(if op == CombineOp::Keep { 0 } else { s.len() - 1 }).len()
            }
            _ => 0,
        }
    };
    (str_bytes, has_missing)
}
