//! Prepare phase for [`DataFrame`] row appends, last-row replacements, and
//! forming-row folds: every column COW, validity mask, string payload, and index
//! label reservation is funded on a [`BudgetScope`] so the commit phase never
//! allocates or fails.

use crate::index::SharedIndex;
use std::borrow::Borrow;

use crate::column::fold::FoldValue;
use crate::column::CombineOp;
use crate::error::Result;
use crate::index::{AppendPlan, PreparedIndex, RowPlan};
use crate::materialization::{AdmittedVec, BudgetScope, MemoryBudget};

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
    columns: Option<AdmittedVec<(usize, crate::Column)>>,
}

impl PreparedRowAppend<'_, '_> {
    /// Install the admitted buffers and land the bound rows.
    #[doc(hidden)]
    pub fn land(self) {
        let Self { frame, rows, leads, plan, storage } = self;
        let PreparedRowStorage { index, columns } = storage;
        if let Some(columns) = columns {
            let (columns, _owner) = columns.into_parts();
            frame.install_staged_columns(columns);
        }
        if plan.appended() != 0 || plan.replaces() {
            for column in &mut frame.columns {
                column.mark_growth_prepared();
            }
        }
        frame.land_rows(rows, leads, plan, index);
    }
}

/// Growth targets derived from the actual values a fold will publish.
#[doc(hidden)]
pub struct FoldTargetPlan {
    slots: Vec<(usize, usize, bool)>,
}

impl FoldTargetPlan {
    #[doc(hidden)]
    pub fn new<'v, O>(
        frame: &DataFrame,
        ops: O,
        values: impl IntoIterator<Item = FoldValue<'v>>,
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
            if slots.len() == slots.capacity() {
                slots
                    .try_reserve(1)
                    .map_err(|_| crate::materialization::reservation_error(frame.height, "fold target slots"))?;
            }
            slots.push((dst, text_bytes, missing));
        }
        Ok(Self { slots })
    }

    #[doc(hidden)]
    pub fn reserve<'f, O>(
        &self,
        frame: &'f mut DataFrame,
        ops: O,
        scope: &mut BudgetScope<'_>,
    ) -> Result<FoldCleanup<'f, O>>
    where
        O: IntoIterator + Clone,
        O::Item: Borrow<(usize, usize, CombineOp)>,
    {
        for &(dst, _, _) in &self.slots {
            crate::bounds::check_pos(dst, frame.width(), "column position")?;
        }
        let mut guard = FoldCleanup {
            frame,
            ops,
            staged: crate::materialization::AdmittedVec::empty(),
            active: !self.slots.is_empty(),
        };
        let mut sink = scope.sink("staged fold columns");
        let mut staged = sink.vec(self.slots.len())?;
        for &(dst, text_bytes, missing) in &self.slots {
            if let Some(column) = guard.frame.columns[dst]
                .stage_fold_growth(0, text_bytes, missing, Some(!missing), sink.scope_mut())?
            {
                staged.try_push((dst, column), &mut sink)?;
            }
        }
        guard.staged = staged;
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
    staged: crate::materialization::AdmittedVec<(usize, crate::Column)>,
    active: bool,
}

impl<O> FoldCleanup<'_, O>
where
    O: IntoIterator + Clone,
    O::Item: Borrow<(usize, usize, CombineOp)>,
{
    #[doc(hidden)]
    pub fn land<'v>(mut self, values: impl IntoIterator<Item = FoldValue<'v>>) {
        let staged = std::mem::replace(&mut self.staged, crate::materialization::AdmittedVec::empty());
        let (vec, _owner) = staged.into_parts();
        self.frame.install_staged_columns(vec);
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
    /// let mut budget = MemoryBudget::tracked();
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
    /// let mut budget = MemoryBudget::tracked();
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
        if cols_ready && !stage_index && !shared_index {
            let index = if append.is_some() {
                PreparedFrameIndex::InPlace(PreparedIndex::InPlace)
            } else if extends_range {
                PreparedFrameIndex::Range(None)
            } else {
                PreparedFrameIndex::Unchanged
            };
            return Ok(PreparedRowStorage { index, columns: None });
        }

        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        let mut scope = budget.scope();
        let mut peak = 0u128;
        let mut staged_count = 0usize;
        if !cols_ready {
            for (pos, column) in self.columns.iter().enumerate() {
                let source = Self::source_of(&self.names[pos], pos, rows, leads)
                    .map(|index| &rows.columns[index]);
                let (needs_stage, bytes) = column.row_growth_plan_bytes(added, source, replaces)?;
                if needs_stage {
                    staged_count += 1;
                    peak = peak.saturating_add(bytes);
                }
            }
            if staged_count > 0 {
                peak = peak.saturating_add(
                    VecLayout::<(usize, crate::Column)>::new(staged_count).exact_bytes()?,
                );
            }
        }
        let needs_new_shared_index = append.is_some_and(|_| stage_index || shared_index)
            || (append.is_none() && extends_range && shared_index);
        if let Some(plan) = append {
            if stage_index || shared_index {
                peak = peak.saturating_add(self.index.append_growth_bytes(plan)?);
            }
        }
        if needs_new_shared_index {
            // V-12: price SharedIndex + name capacity BEFORE cloning `*self.index`.
            peak = peak.saturating_add(
                SharedIndex::BYTES.saturating_add(self.index.plain_name_capacity()),
            );
        }
        let role = if self.columns.is_empty() {
            self.index.growth_role()
        } else {
            "column growth"
        };
        struct RowGrowthLayout<'a> {
            frame: &'a DataFrame,
            rows: &'a DataFrame,
            leads: bool,
            added: usize,
            replaces: bool,
            cols_ready: bool,
            staged_count: usize,
            append: Option<&'a AppendPlan<'a>>,
            stage_index: bool,
            shared_index: bool,
            extends_range: bool,
            peak: u128,
        }
        impl AllocLayout for RowGrowthLayout<'_> {
            type Output = PreparedRowStorage;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.peak)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<PreparedRowStorage> {
                let mut columns = None;
                if !self.cols_ready {
                    let mut staged = None;
                    for (pos, column) in self.frame.columns.iter().enumerate() {
                        let source = DataFrame::source_of(&self.frame.names[pos], pos, self.rows, self.leads)
                            .map(|index| &self.rows.columns[index]);
                        if let Some(candidate) = column.stage_row_growth_in(
                            self.added,
                            source,
                            self.replaces,
                            sink,
                        )? {
                            if staged.is_none() {
                                let mut dir_sink = sink.with_role("staged frame columns");
                                staged = Some(dir_sink.vec(self.staged_count)?);
                            }
                            staged
                                .as_mut()
                                .expect("staged directory")
                                .push_reserved((pos, candidate));
                        }
                    }
                    columns = staged;
                }
                let index = if let Some(plan) = self.append {
                    if self.stage_index || self.shared_index {
                        let mut candidate = (*self.frame.index).clone();
                        let prepared = candidate.prepare_append_in(plan, sink)?;
                        let mut idx_sink = sink.with_role("shared index");
                        PreparedFrameIndex::Staged(SharedIndex::try_new_in(candidate, &mut idx_sink)?, prepared)
                    } else {
                        PreparedFrameIndex::InPlace(PreparedIndex::InPlace)
                    }
                } else if self.extends_range {
                    let candidate = if self.shared_index {
                        let cloned = (*self.frame.index).clone();
                        let mut idx_sink = sink.with_role("shared index");
                        Some(SharedIndex::try_new_in(cloned, &mut idx_sink)?)
                    } else {
                        None
                    };
                    PreparedFrameIndex::Range(candidate)
                } else {
                    PreparedFrameIndex::Unchanged
                };
                Ok(PreparedRowStorage { index, columns })
            }
        }
        let mut alloc_plan = AllocPlan::empty();
        let tok = alloc_plan.output(RowGrowthLayout {
            frame: self,
            rows,
            leads,
            added,
            replaces,
            cols_ready,
            staged_count,
            append,
            stage_index,
            shared_index,
            extends_range,
            peak,
        })?;
        let funded = alloc_plan.fund(&mut scope, role, self.height.saturating_add(added))?;
        let storage = funded.alloc(tok)?;
        drop(funded);
        scope.commit();
        Ok(storage)
    }

    pub(super) fn install_staged_columns(&mut self, staged: Vec<(usize, crate::Column)>) {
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
        let ops = [(0, 0, CombineOp::Replace)];
        let err = FoldTargetPlan::new(
            &df,
            ops,
            [FoldValue::Number(crate::Scalar::I64(1))],
        )
        .err()
        .expect("empty frame must be rejected");
        assert!(
            matches!(err, VolasError::Shape(_)),
            "expected Shape error, got {err:?}"
        );
    }
}
