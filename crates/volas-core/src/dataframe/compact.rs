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
        let columns_payload = if let Some(total) = slab_total {
            crate::materialization::buffer_bytes::<f64>(total)
        } else {
            let mut total = 0u128;
            for col in &self.columns {
                total = total.saturating_add(col.gather_slice_with_spare_batch_bytes(start, end, spare)?);
            }
            total
        };
        let slice_bytes = columns_payload
            .saturating_add(crate::materialization::vec_bytes::<Column>(self.width()))
            .saturating_add(self.index.slice_batch_bytes(start, end))
            .saturating_add(crate::index::SharedIndex::BYTES)
            .saturating_add(self.index.name_capacity());
        let mut batch = scope.workspace("frame slice bytes").admit_batch(kept, slice_bytes)?;
        let mut columns = batch.take_vec::<Column>(self.width(), "frame slice columns")?;
        if let Some(total) = slab_total {
            let mut values = batch.take_vec::<f64>(total, "float slab values")?;
            for column in &self.columns {
                let slice = &column.as_f64().expect("checked floats")[start..end];
                let prev = values.len();
                values.resize_within_capacity(prev + slice.len(), 0.0);
                values.as_mut_slice()[prev..].copy_from_slice(slice);
            }
            let view = crate::Buffer::admitted_slab_in_batch(values, &mut batch)?;
            for (i, column) in self.columns.iter().enumerate() {
                let buffer = view(
                    i * kept..(i + 1) * kept,
                    column.known_has_nan() == Some(false),
                    column.known_input_fact(),
                )
                .expect("complete slab range");
                columns.push_reserved(Column::from_f64_buffer(buffer, crate::Validity::dense())?);
            }
        } else {
            for column in &self.columns {
                let selected = column.gather_with_spare_in_batch(
                    start..end,
                    spare,
                    "frame slice bytes",
                    &mut batch,
                )?;
                columns.push_reserved(selected);
            }
        }
        let index = self.index.slice_in_batch(start, end, &mut batch)?;
        let index = crate::index::SharedIndex::try_new_in_batch(index, &mut batch)?;
        drop(batch);
        let (columns, owner) = columns.into_parts();
        let mut frame = self.same_schema(columns, index)?;
        frame.columns_charge = crate::buffer::StorageCharge::owned(owner);
        frame.admit_storage_in(&mut scope)?;
        scope.commit();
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
        let kept = crate::bounds::check_range(start, end, self.height, "compact slice")?;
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
        if replacement_count > 4 {
            preflight_bytes = preflight_bytes
                .saturating_add(crate::materialization::vec_bytes::<(usize, Column)>(replacement_count));
        }
        let mut batch = scope.workspace("compact slice").admit_batch(kept, preflight_bytes)?;
        let index = self.index.try_slice_in_batch(start, end, &mut batch)?;
        let mut replacements = CompactReplacements::with_capacity_in_batch(replacement_count, &mut batch)?;
        for (pos, column) in self.columns.iter().enumerate() {
            let replacement = if can_reuse(pos) && column.can_compact_in_place(start, end, spare) {
                None
            } else if reserve_live_bitmap(pos) {
                Some(column.slice_live_float_in_batch(start, end, spare, &mut batch)?)
            } else {
                Some(column.slice_with_spare_in_batch(start, end, spare, &mut batch)?)
            };
            if let Some(replacement) = replacement {
                replacements.push_reserved(pos, replacement);
            }
        }
        Ok((index, replacements))
    }

    /// Prepare a fresh index holder only when an observer shares the current one.
    #[doc(hidden)]
    pub fn prepare_compact_index(&self, index: crate::Index) -> Result<CompactIndex> {
        if self.index.is_exclusive() {
            Ok(CompactIndex::InPlace(index))
        } else {
            crate::index::SharedIndex::try_new(index).map(CompactIndex::Shared)
        }
    }

    /// Commit prepared tail compaction without allocating.
    #[doc(hidden)]
    pub fn commit_compact_tail(
        &mut self,
        start: usize,
        end: usize,
        index: CompactIndex,
        replacements: CompactReplacements,
    ) {
        let mut next_replacement = replacements.into_iter().peekable();
        for (pos, column) in self.columns.iter_mut().enumerate() {
            if let Some((_, replacement)) = next_replacement.next_if(|&(idx, _)| idx == pos) {
                *column = replacement;
            } else {
                column.compact_in_place(start, end);
            }
        }
        match index {
            CompactIndex::InPlace(index) => *self.index.get_mut().expect("prepared exclusive index") = index,
            CompactIndex::Shared(index) => self.index = index,
        }
        self.height = end - start;
        #[cfg(debug_assertions)]
        self.debug_check();
    }
}

/// A prepared index for tail compaction.
#[doc(hidden)]
pub enum CompactIndex {
    InPlace(crate::Index),
    Shared(crate::index::SharedIndex),
}

/// Staged replacement columns for [`DataFrame::commit_compact_tail`], kept inline
/// for up to 4 columns to avoid heap churn on small frames.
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
    fn with_capacity_in_batch(
        cap: usize,
        batch: &mut crate::materialization::AdmittedBatch,
    ) -> Result<Self> {
        if cap <= 4 {
            Ok(Self::Inline {
                len: 0,
                items: [None, None, None, None],
            })
        } else {
            Ok(Self::Heap(batch.take_vec(cap, "compacted columns")?))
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
        let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
        {
            let _guard = fail_next_alloc_vec(0);
            let err = df_slab
                .slice_rows_in_budget(0, 2, SliceMode::ReadOnly, &mut budget)
                .unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)));
        }
        assert_eq!(
            budget.committed(),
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
            budget.committed(),
            0,
            "general slice path leaked committed budget"
        );
    }
}
