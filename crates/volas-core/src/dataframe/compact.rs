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
        let slice_bytes = self
            .columns
            .iter()
            .fold(0u128, |acc, col| acc.saturating_add(col.slice_with_spare_bytes(start, end, spare)))
            .saturating_add(self.index.slice_bytes(start, end));
        if slice_bytes > 0 {
            scope.admit_peak_and_commit(kept, slice_bytes, 0, "frame slice bytes")?;
        }
        let workspace = scope.workspace("frame slice columns");
        let mut columns = workspace.vec(self.width())?;
        if use_float_slab {
            let total = kept.checked_mul(self.width())
                .ok_or_else(|| crate::materialization::capacity_overflow("float slab values"))?;
            let slab_workspace = workspace.with_role("float slab values");
            let mut values = slab_workspace.vec(total)?;
            for column in &self.columns {
                values.try_extend_from_slice(&column.as_f64().expect("checked floats")[start..end], &slab_workspace)?;
            }
            let view = crate::Buffer::admitted_slab(values, &mut scope)?;
            for (i, column) in self.columns.iter().enumerate() {
                let buffer = view(i * kept..(i + 1) * kept, column.known_has_nan() == Some(false), column.known_input_fact())
                    .expect("complete slab range");
                columns.try_push(Column::from_f64_buffer(buffer, crate::Validity::dense())?, &workspace)?;
            }
        } else {
            for column in &self.columns {
                let selected = column.gather_with_spare_funded(start..end, spare, "frame slice bytes", &mut scope)?;
                columns.try_push(selected, &workspace)?;
            }
        }
        let index = self.index.slice_funded(start, end, &mut scope)?;
        let index = crate::index::SharedIndex::try_new_in(index, &mut scope)?;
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
        let preflight_bytes = self
            .columns
            .iter()
            .enumerate()
            .fold(self.index.slice_bytes(start, end), |acc, (pos, column)| {
                if can_reuse(pos) && column.can_compact_in_place(start, end, spare) {
                    acc
                } else {
                    acc.saturating_add(column.slice_with_spare_bytes(start, end, spare))
                }
            });
        if preflight_bytes > 0 {
            scope.admit_peak_and_commit(kept, preflight_bytes, 0, "compact slice")?;
        }
        let index = self.index.try_slice_in(start, end, scope)?;
        let mut replacements = CompactReplacements::new();
        for (pos, column) in self.columns.iter().enumerate() {
            let replacement = if can_reuse(pos) && column.can_compact_in_place(start, end, spare) {
                None
            } else if reserve_live_bitmap(pos) {
                Some(column.slice_live_float_in(start, end, spare, scope)?)
            } else {
                Some(column.slice_with_spare_in(start, end, spare, scope)?)
            };
            if let Some(replacement) = replacement {
                replacements.push(pos, replacement)?;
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
    Heap(Vec<(usize, Column)>),
}

impl CompactReplacements {
    fn new() -> Self {
        Self::Inline {
            len: 0,
            items: [None, None, None, None],
        }
    }

    fn push(&mut self, pos: usize, col: Column) -> Result<()> {
        match self {
            Self::Inline { len, items } if *len < 4 => {
                items[*len] = Some((pos, col));
                *len += 1;
                Ok(())
            }
            Self::Inline { len, items } => {
                let mut vec = Vec::new();
                vec.try_reserve(*len + 1)
                    .map_err(|_| crate::materialization::reservation_error(*len + 1, "compacted columns"))?;
                for slot in items.iter_mut().take(*len) {
                    if let Some(item) = slot.take() {
                        vec.push(item);
                    }
                }
                vec.push((pos, col));
                *self = Self::Heap(vec);
                Ok(())
            }
            Self::Heap(vec) => {
                vec.try_reserve(1)
                    .map_err(|_| crate::materialization::reservation_error(1, "compacted columns"))?;
                vec.push((pos, col));
                Ok(())
            }
        }
    }

    fn into_iter(self) -> CompactReplacementsIter {
        match self {
            Self::Inline { len, items } => CompactReplacementsIter::Inline { idx: 0, len, items },
            Self::Heap(vec) => CompactReplacementsIter::Heap(vec.into_iter()),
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
    Heap(std::vec::IntoIter<(usize, Column)>),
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
            Self::Heap(iter) => iter.next(),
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
