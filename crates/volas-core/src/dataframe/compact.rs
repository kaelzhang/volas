//! Contiguous row-selection plans for [`DataFrame`].

use std::sync::Arc;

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
            let mut plan = crate::MaterializationPlan::new("frame slice bytes", kept);
            let slot = plan.push(
                super::derive::slice_columns_kind(self.width()),
                crate::SharingMode::Owned,
                crate::Lifetime::Persistent,
            );
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope)?;
            let columns = admitted.alloc_vec(slot, self.width())?;
            let frame = self.clone_into_vec(columns);
            admitted.finish();
            scope.commit();
            return Ok(frame);
        }
        let spare = match mode {
            SliceMode::ReadOnly => 0,
            SliceMode::LiveAppend => kept,
        };
        let directory = super::derive::slice_columns_kind(self.width());
        let col_index_bytes = self.slice_footprint(start, end, spare, false);
        budget.check_transient(kept, col_index_bytes.saturating_add(directory.bytes()), "frame slice bytes")?;

        let use_float_slab = mode == SliceMode::ReadOnly
            && kept > 0
            && self.width() > 1
            && self
                .columns
                .iter()
                .all(|c| c.dtype() == DType::F64 && !c.has_missing());

        let mut mat = crate::MaterializationPlan::new("frame slice bytes", kept);
        let index_slot = mat.push(
            self.index.slice_buffer_kind(start, end),
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );

        let vector_slot = mat.push(
            directory,
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        if use_float_slab {
            let total = kept
                .checked_mul(self.width())
                .ok_or_else(|| crate::materialization::capacity_overflow("float slab values"))?;
            let slab_slot = mat.push(
                crate::BufferKind::RawWords {
                    count: total,
                    elem_bytes: std::mem::size_of::<f64>(),
                },
                crate::SharingMode::Owned,
                crate::Lifetime::Persistent,
            );
            let mut scope = budget.scope();
            let mut admitted = mat.admit(&mut scope)?;
            let mut values = admitted.alloc_vec::<f64>(slab_slot, total)?;
            for col in &self.columns {
                values.extend_from_slice(&col.as_f64().expect("checked floats")[start..end]);
            }
            let owner = Arc::new(values);
            let mut columns = admitted.alloc_vec(vector_slot, self.width())?;
            for (i, col) in self.columns.iter().enumerate() {
                let range = i * kept..(i + 1) * kept;
                let buffer = crate::buffer::Buffer::from_shared_known_range(
                    Arc::clone(&owner),
                    range,
                    col.known_has_nan() == Some(false),
                    col.known_input_fact(),
                ).expect("copied slab range");
                columns.push(Column::from_f64_buffer(buffer, crate::Validity::dense())?);
            }
            let index = self.index.try_slice_admitted(start, end, &mut admitted, index_slot)?;
            admitted.finish();
            let df = self.same_schema(columns, crate::index::SharedIndex::try_new(index)?)?;
            scope.commit();
            #[cfg(debug_assertions)]
            df.debug_check();
            return Ok(df);
        }

        let first_col_slot = mat.next_slot();
        for c in &self.columns {
            mat.push(
                c.slice_buffer_kind(start, end, spare),
                crate::SharingMode::Owned,
                crate::Lifetime::Persistent,
            );
        }
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let mut columns = admitted.alloc_vec(vector_slot, self.width())?;
        for (i, column) in self.columns.iter().enumerate() {
            columns.push(column.slice_with_spare_admitted(
                start, end, spare, &mut admitted, first_col_slot.offset(i),
            )?);
        }
        let index = self.index.try_slice_admitted(start, end, &mut admitted, index_slot)?;
        admitted.finish();
        let df = self.same_schema(columns, crate::index::SharedIndex::try_new(index)?)?;
        scope.commit();
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
    }

    /// Whether every column can compact `[start, end)` with `spare` in place without allocating.
    #[doc(hidden)]
    pub fn can_compact_in_place(&self, start: usize, end: usize, spare: usize) -> bool {
        self.columns
            .iter()
            .all(|c| c.can_compact_in_place(start, end, spare))
    }

    /// Plan index and column storage for compacting `[start, end)` with `spare` capacity.
    #[doc(hidden)]
    pub fn plan_compact_tail(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        can_reuse: impl Fn(usize) -> bool,
        reserve_live_bitmap: impl Fn(usize) -> bool,
        mat: &mut crate::MaterializationPlan,
    ) -> (crate::PlanSlot, crate::PlanSlot) {
        let kept = end - start;
        let index_slot = mat.push(
            self.index.slice_buffer_kind(start, end),
            crate::SharingMode::Owned,
            crate::Lifetime::Persistent,
        );
        let first_col_slot = mat.next_slot();
        for (pos, column) in self.columns.iter().enumerate() {
            if can_reuse(pos) && column.can_compact_in_place(start, end, spare) {
                mat.push(
                    crate::BufferKind::Overhead { bytes: 0 },
                    crate::SharingMode::ZeroCopy,
                    crate::Lifetime::Persistent,
                );
            } else if reserve_live_bitmap(pos) {
                let capacity = kept.saturating_add(spare);
                let elem_bytes = if column.dtype() == DType::F64 {
                    size_of::<f64>() as u128
                } else {
                    size_of::<f32>() as u128
                };
                mat.push(
                    crate::BufferKind::Overhead {
                        bytes: capacity as u128 * elem_bytes
                            + crate::Validity::live_slice_bytes(kept, spare),
                    },
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
            } else {
                mat.push(
                    column.slice_buffer_kind(start, end, spare),
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
            }
        }
        (index_slot, first_col_slot)
    }

    /// Allocate index and non-reusable replacement columns for compacting `[start, end)`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_compact_tail(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        can_reuse: impl Fn(usize) -> bool,
        reserve_live_bitmap: impl Fn(usize) -> bool,
        admitted: &mut crate::AdmittedPlan,
        index_slot: crate::PlanSlot,
        first_col_slot: crate::PlanSlot,
    ) -> Result<(crate::Index, CompactReplacements)> {
        crate::bounds::check_range(start, end, self.height, "compact slice")?;
        let index = self
            .index
            .try_slice_admitted(start, end, admitted, index_slot)?;
        let mut replacements = CompactReplacements::new();
        for (pos, column) in self.columns.iter().enumerate() {
            let slot = first_col_slot.offset(pos);
            let replacement = if can_reuse(pos) && column.can_compact_in_place(start, end, spare) {
                None
            } else if reserve_live_bitmap(pos) {
                Some(column.slice_live_float_admitted(start, end, spare, admitted, slot)?)
            } else {
                Some(column.slice_with_spare_admitted(start, end, spare, admitted, slot)?)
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
                crate::reserve_row_storage(*len + 1, "compacted columns", |n| vec.try_reserve(n))?;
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
                crate::reserve_row_storage(1, "compacted columns", |n| vec.try_reserve(n))?;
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
