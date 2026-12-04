//! Prepare phase for [`DataFrame`] row appends, last-row replacements, and
//! forming-row folds: every column COW, validity mask, string payload, and index
//! label reservation is admitted against physical memory and reserved fallibly
//! here so the commit phase never allocates or fails.

use std::sync::Arc;

use crate::column::{Column, ColumnData, CombineOp};
use crate::error::Result;
use crate::index::{AppendPlan, Index, PreparedIndex, RowPlan};

use super::DataFrame;

/// Prepared index state for a frame row transaction: either unchanged, an
/// in-place reservation, or a staged `Arc<Index>` copy swapped only at commit.
pub(super) enum PreparedFrameIndex {
    Unchanged,
    Range(Option<Arc<Index>>),
    InPlace(PreparedIndex),
    Staged(Arc<Index>, PreparedIndex),
}

impl DataFrame {
    /// Prepare both column storage and index labels before any value or index
    /// publication, admitting their combined growth bytes against host memory.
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
        let index_bytes = self.index.growth_bytes(plan)?;
        let col_bytes = if cols_ready {
            0
        } else {
            self.columns_growth_bytes(rows, leads, added, replaces, None)?
        };
        let total_bytes = col_bytes.saturating_add(index_bytes);
        if total_bytes > 0 {
            let (count, role) = if col_bytes == 0 {
                (self.index.growth_count(plan), self.index.growth_role())
            } else {
                (self.height.saturating_add(added), "column growth")
            };
            crate::admit_bytes(count, total_bytes, role)?;
        }
        if !cols_ready {
            self.reserve_columns(rows, leads, added, replaces, None)?;
        }
        let prepared = if Arc::strong_count(&self.index) == 1 {
            Arc::get_mut(&mut self.index)
                .expect("sole index owner")
                .prepare_append(plan)
                .map(PreparedFrameIndex::InPlace)
        } else {
            let mut candidate = (*self.index).clone();
            candidate
                .prepare_append(plan)
                .map(|p| PreparedFrameIndex::Staged(Arc::new(candidate), p))
        };
        match prepared {
            Ok(prepared) => Ok(prepared),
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
        // The index plan already proved the new height fits MAX_ROWS.
        crate::index::admit_origin(self.origin, self.height + added, self.first_computed.is_some())?;
        // The live bar: every column already owns the rows it is about to take,
        // so there is no reservation left that could fail.
        if self.columns.iter().all(|col| col.growth_is_prepared(added, replaces)) {
            return Ok(());
        }
        let total_bytes = self.columns_growth_bytes(rows, leads, added, replaces, cell)?;
        if total_bytes > 0 {
            crate::admit_bytes(self.height.saturating_add(added), total_bytes, "column growth")?;
        }
        self.reserve_columns(rows, leads, added, replaces, cell)
    }

    fn columns_growth_bytes(
        &self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        cell: Option<usize>,
    ) -> Result<u128> {
        let mut total = 0u128;
        for pos in 0..self.columns.len() {
            if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                continue;
            }
            let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
            total = total.saturating_add(self.columns[pos].growth_bytes(added, source, cell, replaces)?);
        }
        Ok(total)
    }

    fn reserve_columns(
        &mut self,
        rows: &DataFrame,
        leads: bool,
        added: usize,
        replaces: bool,
        cell: Option<usize>,
    ) -> Result<()> {
        for pos in 0..self.columns.len() {
            if added == 0 && self.computed.contains_key(self.names[pos].as_str()) {
                continue;
            }
            let source = Self::source_of(&self.names[pos], pos, rows, leads).map(|j| &rows.columns[j]);
            if let Err(error) = self.columns[pos].prepare_growth(added, source, cell, replaces) {
                for col in &mut self.columns {
                    col.finish_growth();
                }
                return Err(error);
            }
        }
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
        let last = self.height.saturating_sub(1);
        let mut total = 0u128;
        for &(dst_col, src_col, op) in ops {
            if respect_keep
                && fold_writes_nothing(&self.columns[dst_col], last, &src.columns[src_col], src_row, op)
            {
                continue;
            }
            let (str_bytes, has_missing) = fold_source_shape(&src.columns[src_col], src_row, op, respect_keep);
            total = total.saturating_add(
                self.columns[dst_col].growth_bytes_with(0, str_bytes, has_missing, true)?,
            );
        }
        if total > 0 {
            crate::admit_bytes(self.height, total, "column write bytes")?;
        }
        for &(dst_col, src_col, op) in ops {
            if respect_keep
                && fold_writes_nothing(&self.columns[dst_col], last, &src.columns[src_col], src_row, op)
            {
                continue;
            }
            let (str_bytes, has_missing) = fold_source_shape(&src.columns[src_col], src_row, op, respect_keep);
            if let Err(error) = self.columns[dst_col].prepare_growth_with(0, str_bytes, has_missing, true) {
                self.finish_fold_targets(ops);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Prepare destination columns for [`CheckpointFold::refold`] before
    /// checkpoint snapshots mutate, using the prefix and incoming bar to bound
    /// each string cell and missing bit.
    #[inline(never)]
    pub(super) fn prepare_refold_target(
        &mut self,
        prefix: Option<&DataFrame>,
        bar: &DataFrame,
        ops: &[(usize, usize, CombineOp)],
    ) -> Result<()> {
        if ops.iter().all(|&(dst, _, _)| self.columns[dst].growth_is_prepared(0, true)) {
            return Ok(());
        }
        let shape = |src_col: usize, op: CombineOp| -> (usize, bool) {
            let bar_col = &bar.columns[src_col];
            let pre_col = prefix.map(|p| &p.columns[src_col]);
            let has_missing = !bar_col.is_valid(0) || pre_col.is_some_and(|p| !p.is_valid(0));
            let str_bytes = match (op, pre_col) {
                (CombineOp::Keep, Some(p)) => str_cell_len(p, 0),
                _ => str_cell_len(bar_col, 0),
            };
            (str_bytes, has_missing)
        };
        let mut total = 0u128;
        for &(dst_col, src_col, op) in ops {
            let (str_bytes, has_missing) = shape(src_col, op);
            total = total.saturating_add(
                self.columns[dst_col].growth_bytes_with(0, str_bytes, has_missing, true)?,
            );
        }
        if total > 0 {
            crate::admit_bytes(self.height, total, "column write bytes")?;
        }
        for &(dst_col, src_col, op) in ops {
            let (str_bytes, has_missing) = shape(src_col, op);
            if let Err(error) = self.columns[dst_col].prepare_growth_with(0, str_bytes, has_missing, true) {
                self.finish_fold_targets(ops);
                return Err(error);
            }
        }
        Ok(())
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
        ColumnData::Str(s, _) if row < s.len() => s.get(row).len(),
        _ => 0,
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
    let str_bytes = if respect_keep && op == CombineOp::Keep {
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
