//! Contiguous row-selection plans for [`DataFrame`].

use crate::column::Column;
use crate::dtype::DType;
use crate::error::Result;
use crate::materialization::MemoryBudget;

use super::{DataFrame, SliceMode};

impl DataFrame {
    /// Materialize rows `[start, end)` as an independent table copy with the
    /// requested [`SliceMode`] layout, admitted against `budget`.
    ///
    /// [`SliceMode::ReadOnly`] may pool all-valid `F64` columns into one shared
    /// contiguous slab with no trailing spare capacity; [`SliceMode::LiveAppend`]
    /// gives every column its own mutable buffer with 1x trailing spare capacity.
    #[doc(hidden)]
    pub fn slice_rows_in_budget(
        &self,
        start: usize,
        end: usize,
        mode: SliceMode,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let kept = crate::bounds::check_range(start, end, self.height, "frame row range")?;
        if mode == SliceMode::ReadOnly && start == 0 && end == self.height {
            return self.try_clone_in_budget(budget);
        }
        let spare = if mode == SliceMode::LiveAppend { kept } else { 0 };

        let use_float_slab = mode == SliceMode::ReadOnly && kept > 0 && self.width() > 1
            && self.columns.iter().all(|c| c.dtype() == DType::F64 && !c.has_missing());
        let mut scope = budget.scope();
        let slab_total = if use_float_slab {
            Some(
                kept.checked_mul(self.width())
                    .ok_or_else(|| crate::materialization::capacity_overflow("float slab values"))?,
            )
        } else {
            None
        };
        use crate::materialization::{AllocLayout, AllocPlan, BufferLayout, VecLayout};
        let columns_payload = if let Some(total) = slab_total {
            BufferLayout::<f64>::new(total).exact_bytes()?
        } else {
            let mut total = 0u128;
            for col in &self.columns {
                total = total.saturating_add(col.gather_slice_with_spare_batch_bytes(start, end, spare)?);
            }
            total
        };
        let slice_bytes = columns_payload
            .saturating_add(VecLayout::<Column>::new(self.width()).exact_bytes()?)
            .saturating_add(self.index.slice_batch_bytes(start, end))
            .saturating_add(crate::index::SharedIndex::BYTES)
            .saturating_add(self.index.name_capacity());
        struct SliceFrameLayout<'a> {
            frame: &'a DataFrame,
            start: usize,
            end: usize,
            kept: usize,
            spare: usize,
            slab_total: Option<usize>,
            slice_bytes: u128,
        }
        impl AllocLayout for SliceFrameLayout<'_> {
            type Output = (crate::AdmittedVec<Column>, crate::index::SharedIndex);
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.slice_bytes)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self::Output> {
                let mut columns = sink.vec::<Column>(self.frame.width())?;
                if let Some(total) = self.slab_total {
                    let mut values = sink.vec::<f64>(total)?;
                    for column in &self.frame.columns {
                        let slice = &column.as_f64().expect("checked floats")[self.start..self.end];
                        let prev = values.len();
                        values.resize_within_capacity(prev + slice.len(), 0.0);
                        values.as_mut_slice()[prev..].copy_from_slice(slice);
                    }
                    let view = crate::Buffer::admitted_slab_in(values, sink)?;
                    for (i, column) in self.frame.columns.iter().enumerate() {
                        let buffer = view(
                            i * self.kept..(i + 1) * self.kept,
                            column.known_has_nan() == Some(false),
                            column.known_input_fact(),
                        )
                        .expect("complete slab range");
                        columns.push_reserved(Column::from_f64_buffer(buffer, crate::Validity::dense())?);
                    }
                } else {
                    for column in &self.frame.columns {
                        let selected = column.gather_with_spare_in(
                            self.start..self.end,
                            self.spare,
                            0,
                            sink,
                        )?;
                        columns.push_reserved(selected);
                    }
                }
                let index = self.frame.index.try_slice_in(self.start, self.end, sink)?;
                let index = crate::index::SharedIndex::try_new_in(index, sink)?;
                Ok((columns, index))
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(SliceFrameLayout {
            frame: self,
            start,
            end,
            kept,
            spare,
            slab_total,
            slice_bytes,
        })?;
        let funded = plan.fund(&mut scope, "frame slice bytes", end - start)?;
        let (columns, index) = funded.alloc(tok)?;
        drop(funded);
        let mut frame = self.same_schema_admitted(columns, index, &mut scope)?;
        frame.serving_leases.merge(scope.commit_leased()?)?;
        #[cfg(debug_assertions)]
        frame.debug_check();
        Ok(frame)
    }

    /// Whether every column can compact `[start, end)` with `spare` in place without allocating.
    #[doc(hidden)]
    pub fn can_compact_in_place(&self, start: usize, end: usize, spare: usize) -> bool {
        self.columns
            .iter()
            .all(|c| c.can_compact_in_place(start, end, spare))
    }

    /// Allocate index and non-reusable replacement columns for compacting `[start, end)`.
    #[doc(hidden)]
    pub fn prepare_compact_tail_in(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        can_reuse: impl Fn(usize) -> bool,
        reserve_live_bitmap: impl Fn(usize) -> bool,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<(crate::Index, CompactReplacements)> {
        let _kept = crate::bounds::check_range(start, end, self.height, "compact slice")?;
        let mut replacement_count = 0usize;
        let mut preflight_bytes = self.index.slice_batch_bytes(start, end);
        for (pos, column) in self.columns.iter().enumerate() {
            if can_reuse(pos) && column.can_compact_in_place(start, end, spare) {
                continue;
            }
            replacement_count += 1;
            let col_bytes = if reserve_live_bitmap(pos) {
                column.slice_live_float_batch_bytes(start, end, spare)?
            } else {
                column.slice_with_spare_batch_bytes(start, end, spare)?
            };
            preflight_bytes = preflight_bytes.saturating_add(col_bytes);
        }
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        if replacement_count > 4 {
            preflight_bytes = preflight_bytes
                .saturating_add(VecLayout::<(usize, Column)>::new(replacement_count).exact_bytes()?);
        }
        struct PrepareCompactLayout<'a, F1, F2> {
            frame: &'a DataFrame,
            start: usize,
            end: usize,
            spare: usize,
            replacement_count: usize,
            preflight_bytes: u128,
            can_reuse: F1,
            reserve_live_bitmap: F2,
        }
        impl<F1: Fn(usize) -> bool, F2: Fn(usize) -> bool> AllocLayout
            for PrepareCompactLayout<'_, F1, F2>
        {
            type Output = (crate::Index, CompactReplacements);
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.preflight_bytes)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self::Output> {
                let index = self.frame.index.try_slice_in(self.start, self.end, sink)?;
                let mut replacements = CompactReplacements::with_capacity_in(self.replacement_count, sink)?;
                for (pos, column) in self.frame.columns.iter().enumerate() {
                    let replacement = if (self.can_reuse)(pos)
                        && column.can_compact_in_place(self.start, self.end, self.spare)
                    {
                        None
                    } else if (self.reserve_live_bitmap)(pos) {
                        Some(column.slice_live_float_in(self.start, self.end, self.spare, sink)?)
                    } else {
                        Some(column.slice_with_spare_in(self.start, self.end, self.spare, sink)?)
                    };
                    if let Some(replacement) = replacement {
                        replacements.push_reserved(pos, replacement);
                    }
                }
                Ok((index, replacements))
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(PrepareCompactLayout {
            frame: self,
            start,
            end,
            spare,
            replacement_count,
            preflight_bytes,
            can_reuse,
            reserve_live_bitmap,
        })?;
        let funded = plan.fund(scope, "compact slice", end - start)?;
        funded.alloc(tok)
    }

    /// Atomically compact this frame to rows `[start, end)` with the validated
    /// replacement `index`, funding any non-reusable columns and index wrapper
    /// on `budget`. Preserves `col.len() == self.height` and `index.len() == self.height`.
    #[doc(hidden)]
    pub fn compact_tail_in_budget(
        &mut self,
        start: usize,
        end: usize,
        index: crate::Index,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let kept = crate::bounds::check_range(start, end, self.height, "compact slice")?;
        index.validate()?;
        if index.len() != kept {
            return Err(crate::VolasError::Shape(format!(
                "index length {} != compacted height {kept}",
                index.len()
            )));
        }
        use crate::materialization::{AllocLayout, AllocPlan, VecLayout};
        let mut scope = budget.scope();
        let mut replacement_count = 0usize;
        let mut preflight_bytes = if self.index.is_exclusive() {
            index.plain_name_capacity()
        } else {
            crate::index::SharedIndex::BYTES.saturating_add(index.plain_name_capacity())
        };
        for column in &self.columns {
            if column.can_compact_in_place(start, end, 0) {
                continue;
            }
            replacement_count += 1;
            preflight_bytes = preflight_bytes
                .saturating_add(column.slice_with_spare_batch_bytes(start, end, 0)?);
        }
        if replacement_count > 4 {
            preflight_bytes = preflight_bytes.saturating_add(
                VecLayout::<(usize, Column)>::new(replacement_count).exact_bytes()?,
            );
        }
        struct CompactLayout<'a> {
            columns: &'a [Column],
            start: usize,
            end: usize,
            replacement_count: usize,
            preflight_bytes: u128,
            index: &'a mut crate::index::SharedIndex,
            new_index: crate::Index,
        }
        impl AllocLayout for CompactLayout<'_> {
            type Output = CompactReplacements;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.preflight_bytes)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<CompactReplacements> {
                let mut replacements =
                    CompactReplacements::with_capacity_in(self.replacement_count, sink)?;
                for (pos, column) in self.columns.iter().enumerate() {
                    if !column.can_compact_in_place(self.start, self.end, 0) {
                        let replacement = column.slice_with_spare_in(self.start, self.end, 0, sink)?;
                        replacements.push_reserved(pos, replacement);
                    }
                }
                self.index.replace_in(self.new_index, sink)?;
                Ok(replacements)
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(CompactLayout {
            columns: &self.columns,
            start,
            end,
            replacement_count,
            preflight_bytes,
            index: &mut self.index,
            new_index: index,
        })?;
        let funded = plan.fund(&mut scope, "compact slice", kept)?;
        let replacements = funded.alloc(tok)?;
        drop(funded);
        self.index.admit_storage_in(&mut scope)?;
        let mut next_replacement = replacements.into_iter().peekable();
        for (pos, column) in self.columns.iter_mut().enumerate() {
            if let Some((_, replacement)) = next_replacement.next_if(|&(idx, _)| idx == pos) {
                *column = replacement;
            } else {
                column.compact_in_place(start, end);
            }
        }
        self.height = kept;
        scope.commit();
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }
}

/// Staged replacement columns for tail compaction, kept inline for up to 4
/// columns to avoid heap churn on small frames.
#[doc(hidden)]
#[allow(clippy::large_enum_variant)]
pub enum CompactReplacements {
    Inline {
        len: usize,
        items: [Option<(usize, Column)>; 4],
    },
    Heap(crate::materialization::AdmittedVec<(usize, Column)>),
}

impl CompactReplacements {
    fn with_capacity_in(
        cap: usize,
        sink: &mut crate::materialization::AllocSink<'_, '_>,
    ) -> Result<Self> {
        if cap <= 4 {
            Ok(Self::Inline {
                len: 0,
                items: [None, None, None, None],
            })
        } else {
            Ok(Self::Heap(sink.vec(cap)?))
        }
    }

    fn push_reserved(&mut self, pos: usize, col: Column) {
        match self {
            Self::Inline { len, items } => {
                items[*len] = Some((pos, col));
                *len += 1;
            }
            Self::Heap(vec) => {
                vec.push_reserved((pos, col));
            }
        }
    }

    fn into_iter(self) -> CompactReplacementsIter {
        match self {
            Self::Inline { len, items } => CompactReplacementsIter::Inline { idx: 0, len, items },
            Self::Heap(vec) => {
                let (vec, owner) = vec.into_parts();
                CompactReplacementsIter::Heap {
                    iter: vec.into_iter(),
                    _owner: owner,
                }
            }
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum CompactReplacementsIter {
    Inline {
        idx: usize,
        len: usize,
        items: [Option<(usize, Column)>; 4],
    },
    Heap {
        iter: std::vec::IntoIter<(usize, Column)>,
        _owner: crate::materialization::AllocationOwner,
    },
}

impl Iterator for CompactReplacementsIter {
    type Item = (usize, Column);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Inline { idx, len, items } => {
                if *idx < *len {
                    let item = items[*idx].take();
                    *idx += 1;
                    item
                } else {
                    None
                }
            }
            Self::Heap { iter, .. } => iter.next(),
        }
    }
}

#[cfg(test)]
mod tests_budget_rollback {
    use super::*;
    use crate::error::VolasError;
    use crate::materialization::fail_next_alloc_vec;

    #[test]
    fn slice_rows_in_budget_rolls_back_budget_on_post_admit_alloc_failure() {
        let df_slab = DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![
                Column::f64(vec![1.0, 2.0, 3.0]),
                Column::f64(vec![4.0, 5.0, 6.0]),
            ],
            None,
        )
        .unwrap();
        let handle = crate::BudgetLedgerHandle::with_cap(1024 * 1024);
        let mut budget = handle.open_budget();
        {
            let _guard = fail_next_alloc_vec(0);
            let err = df_slab
                .slice_rows_in_budget(0, 2, SliceMode::ReadOnly, &mut budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            handle.committed(),
            0,
            "float slab path leaked committed budget"
        );

        let df_general =
            DataFrame::new(vec!["a".into()], vec![Column::i64(vec![1, 2, 3])], None).unwrap();
        {
            // The descriptor is admitted first. Refuse the following values buffer.
            let _guard = fail_next_alloc_vec(1);
            let err = df_general
                .slice_rows_in_budget(0, 2, SliceMode::LiveAppend, &mut budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            handle.committed(),
            0,
            "general slice path leaked committed budget"
        );
    }
}
