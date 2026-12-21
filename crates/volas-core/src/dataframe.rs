//! DataFrame: ordered, named columns sharing a single row index.

use crate::budget::{MemoryBudget, StateShare};
use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{Index, SharedIndex};
use crate::series::Series;
use crate::SeededHashMap;

/// Memory layout mode for [`DataFrame::slice_rows_funded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceMode {
    /// Read-only copy: may pack all-valid `F64` columns into a shared contiguous
    /// slab and reserves no trailing spare capacity.
    ReadOnly,
    /// Live append copy: each column owns an independent mutable buffer with 1x
    /// trailing spare capacity reserved.
    LiveAppend,
}

pub use crate::column::DuplicateKeep;

/// A 2-D, column-oriented, time-indexed table. All columns share one index and
/// have equal length (`height`).
#[derive(Debug)]
pub struct DataFrame {
    // A frame clone or same-schema derivation shares the names and lookup.
    // A schema change stages new owners before publishing them.
    names: StateShare<Vec<String>>,
    columns: Vec<Column>,
    // Column names come from user input, so this map uses the randomly seeded
    // hasher while staying fast on short keys.
    name_to_idx: StateShare<SeededHashMap<String, usize>>,
    index: SharedIndex,
    height: usize,
    // Declared AFTER `columns`, `names`, and `name_to_idx` so physical storage
    // frees strictly before AR7 holds and serving leases refund.
    ar7_columns_owner_id: crate::budget::OwnerId,
    ar7_columns_hold: crate::budget::MemoryHold,
    ar7_schema_hold: Option<crate::budget::TrackedHandle<()>>,
    ar7_leases: crate::budget::LeaseBag,
}

impl Clone for DataFrame {
    fn clone(&self) -> Self {
        self.try_clone().expect("copied frame")
    }
}

impl DataFrame {
    /// Copy the frame, sharing schema and copy-on-write column/index buffers.
    #[doc(hidden)]
    pub fn try_clone(&self) -> Result<Self> {
        self.try_clone_funded(&MemoryBudget::tracked())
    }

    /// Overwrite `(col_pos, row)` in place with `scalar` if the column's value
    /// and validity buffers are uniquely owned and require no allocation.
    /// Preserves `col.len() == self.height` by construction.
    #[doc(hidden)]
    #[inline]
    pub fn try_set_scalar_in_place(
        &mut self,
        col_pos: usize,
        row: usize,
        scalar: crate::Scalar,
    ) -> bool {
        if row >= self.height {
            return false;
        }
        self.columns
            .get_mut(col_pos)
            .is_some_and(|col| col.try_set_scalar_in_place(row, scalar))
    }

    /// Copy the frame into pre-reserved column storage without allocating when
    /// `columns.capacity() >= self.width()`.
    #[doc(hidden)]
    pub fn clone_into_vec(&self, mut columns: Vec<Column>) -> Self {
        columns.clear();
        columns.extend_from_slice(&self.columns);
        let mut ar7_leases = crate::budget::LeaseBag::empty();
        if !self.ar7_leases.is_empty() {
            let schema_owner = self
                .ar7_schema_hold
                .as_ref()
                .map(crate::budget::TrackedHandle::owner_id)
                .or_else(|| (self.schema_storage_bytes_ar7() > 0).then(|| self.names.owner_id()));
            if let Some(id) = schema_owner {
                if ar7_leases.attach_for_owner(id, &self.ar7_leases).is_err() {
                    ar7_leases = self.ar7_leases.clone();
                }
            }
        }
        Self {
            names: self.names.clone(),
            columns,
            name_to_idx: self.name_to_idx.clone(),
            index: self.index.clone(),
            height: self.height,
            ar7_columns_owner_id: crate::budget::OwnerId::next(),
            ar7_columns_hold: crate::budget::MemoryHold::empty(),
            ar7_schema_hold: self.ar7_schema_hold.clone(),
            ar7_leases,
        }
    }
}

/// The layout every column a frame admits must hold (its validity covers its values,
/// [`Column::check_layout`]).
fn admit_layout(name: &str, col: &Column) -> Result<()> {
    col.check_layout().map_err(|e| e.with_column(name))
}

impl DataFrame {
    /// Construct a frame from parallel `names` / `columns`, validating shape.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] on mismatched column/index lengths, [`VolasError::Value`]
    /// on duplicate column names, or [`VolasError::Memory`] if allocation fails.
    pub fn new(names: Vec<String>, columns: Vec<Column>, index: Option<Index>) -> Result<Self> {
        Self::try_new_funded(names, columns, index, None, &MemoryBudget::tracked())
    }

    /// Admit columns with an explicit row count and a checked positional index.
    /// The row count also preserves zero-column Arrow tables.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] on mismatched column lengths, [`VolasError::Value`] on
    /// duplicate column names, or [`VolasError::Overflow`] / [`VolasError::Memory`] if the
    /// positional index cannot be represented or allocated.
    pub fn from_columns(names: Vec<String>, columns: Vec<Column>, height: usize) -> Result<Self> {
        Self::try_new_funded(names, columns, None, Some(height), &MemoryBudget::tracked())
    }

    /// Debug-build structural self-check, run at the end of every mutation (compiled
    /// out of release builds): names, columns and the name map agree; every column,
    /// its validity and the index span the frame's height.
    #[cfg(debug_assertions)]
    pub(crate) fn debug_check(&self) {
        assert_eq!(
            self.names.len(),
            self.columns.len(),
            "names and columns differ in count"
        );
        assert_eq!(
            self.name_to_idx.len(),
            self.names.len(),
            "the name map has stale entries"
        );
        for (i, (name, col)) in self.names.iter().zip(&self.columns).enumerate() {
            assert_eq!(
                self.name_to_idx.get().get(name),
                Some(&i),
                "name map entry of {name:?}"
            );
            assert_eq!(
                col.len(),
                self.height,
                "column {name:?} length differs from the height"
            );
            col.debug_check(name);
        }
        assert_eq!(
            self.index.len(),
            self.height,
            "index length differs from the height"
        );
    }

    /// Number of rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of columns.
    pub fn width(&self) -> usize {
        self.columns.len()
    }

    /// Column names in order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Replace column `pos` in place after checking layout and height.
    #[doc(hidden)]
    pub fn replace_column_at(&mut self, pos: usize, col: Column) -> Result<()> {
        crate::bounds::check_pos(pos, self.columns.len(), "column position")?;
        admit_layout(&self.names[pos], &col)?;
        if col.len() != self.height {
            return Err(VolasError::Shape(format!(
                "column \"{}\" has length {} but frame height is {}",
                self.names[pos],
                col.len(),
                self.height
            )));
        }
        self.columns[pos] = col;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// The shared row index.
    pub fn index(&self) -> &SharedIndex {
        &self.index
    }

    /// Physical bytes of this frame's separate column descriptors.
    #[doc(hidden)]
    pub fn column_directory_bytes(&self) -> u128 {
        (self.columns.capacity() as u128).saturating_mul(std::mem::size_of::<Column>() as u128)
    }

    /// Columns in order.
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    /// Position of a column by name.
    #[doc(hidden)]
    pub fn column_pos(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get().get(name).copied()
    }

    /// Position of a column by name, or [`VolasError::ColumnNotFound`].
    #[doc(hidden)]
    pub fn require_column_pos(&self, name: &str) -> Result<usize> {
        self.column_pos(name)
            .ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))
    }

    /// Whether a column exists.
    pub fn has_column(&self, name: &str) -> bool {
        self.name_to_idx.contains_key(name)
    }

    /// Borrow a column by name.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::ColumnNotFound`] if `name` is not in this frame.
    pub fn column(&self, name: &str) -> Result<&Column> {
        self.require_column_pos(name).map(|i| &self.columns[i])
    }

    /// Extract a column as a [`Series`] sharing this frame's index.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::ColumnNotFound`] if `name` is not in this frame.
    pub fn series(&self, name: impl Into<String>) -> Result<Series> {
        let name = name.into();
        let col = self.column(&name)?.clone();
        Ok(Series::from_frame_parts(
            Some(name),
            col,
            self.index.clone(),
        ))
    }

    /// Extract a column by position, carrying the frame's admitted shape.
    /// Panics if `position` is outside the column axis, like indexing `columns()`.
    #[inline]
    pub fn series_at(&self, position: usize) -> Series {
        Series::from_frame_parts(
            Some(self.names[position].clone()),
            self.columns[position].clone(),
            self.index.clone(),
        )
    }

    /// Extract one column's contiguous rows, clamped to the frame's height.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::ColumnNotFound`] if `name` is not in this frame, or
    /// [`VolasError::Memory`] if slicing the index fails.
    pub fn series_rows(&self, name: impl Into<String>, start: usize, end: usize) -> Result<Series> {
        let name = name.into();
        let col = self.column(&name)?;
        let start = start.min(self.height);
        let end = end.max(start).min(self.height);
        let budget = MemoryBudget::tracked();
        Ok(Series::from_frame_parts(
            Some(name),
            col.slice_in_ar7_budget(start, end, &budget)?,
            SharedIndex::try_new_funded(self.index.slice_funded(start, end, &budget)?)?,
        ))
    }

    /// Value equality (pandas `DataFrame.equals`): same column names + order,
    /// same index *labels*, and value-equal columns (`NaN == NaN`). The index
    /// *name* is metadata and is ignored, matching pandas (`.equals` ignores it).
    #[doc(hidden)]
    pub fn equals(&self, other: &DataFrame) -> bool {
        self.height == other.height
            && self.names() == other.names()
            && self.index.label_eq(&other.index)
            && self
                .columns
                .iter()
                .zip(&other.columns)
                .all(|(a, b)| a.equals(b))
    }
}

mod admit;
mod admit_prepare;
mod cells;
pub use cells::{CellWrite, StagedCellWrites};
mod compact;
mod derive;
mod funded;
pub(crate) mod funded_ops;
mod funded_preflight;
#[cfg(test)]
mod record;
mod schema;
#[doc(hidden)]
pub use funded::PreparedRowAppendFunded;
#[doc(hidden)]
pub use funded_ops::StagedCellWritesFunded;
#[doc(hidden)]
pub mod reduce;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_cells;
#[cfg(test)]
mod tests_derive;
#[cfg(test)]
#[path = "../tests/support/replacement_row.rs"]
mod replacement_row;
#[cfg(test)]
mod tests_nan_fact;
#[cfg(test)]
mod tests_reduce;

#[cfg(test)]
mod tests_row_duplicate_admission {
    use super::*;

    #[test]
    fn row_duplicated_rolls_back_budget_on_hash_table_oom() {
        let col = Column::i64((0..20).collect());
        let df = DataFrame::new(vec!["a".into()], vec![col], None).unwrap();
        let budget = MemoryBudget::with_cap_and_quantum(100, 1);
        let err = df
            .row_duplicated_funded(None, DuplicateKeep::First, &budget)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    #[test]
    fn row_duplicated_admits_initial_table_and_rehash_peak_against_budget() {
        let word = std::mem::size_of::<usize>() as u64;
        // 1. Initial 16-slot hash table must be admitted against caller budget.
        let small = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
        let small_out = 2u64;
        let budget = MemoryBudget::with_cap_and_quantum(small_out + 16 * word - 1, 1);
        let err = small
            .row_duplicated_funded(None, DuplicateKeep::First, &budget)
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(budget.report().reserved_bytes, 0);

        // 2. Rehash from 16 -> 32 slots holds old (16) and new (32) tables concurrently.
        let df = DataFrame::new(
            vec!["a".into()],
            vec![Column::i64((0..20).collect())],
            None,
        )
        .unwrap();
        let out_bytes = 20u64;
        let rehash_budget = MemoryBudget::with_cap_and_quantum(out_bytes + 32 * word, 1);
        let err = df
            .row_duplicated_funded(None, DuplicateKeep::First, &rehash_budget)
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(rehash_budget.report().reserved_bytes, 0);
    }

    #[test]
    fn index_try_slice_in_budget_returns_memory_error_without_panicking() {
        let index = Index::new(None, crate::IndexKind::Int64((0..16).collect())).unwrap();
        let tight = MemoryBudget::with_cap_and_quantum(16, 1);
        let err = index.slice_funded(0, 16, &tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(tight.report().reserved_bytes, 0);
    }

    #[test]
    fn scatter_str_admits_validity_cow_without_mutating_shared_clone() {
        let base = Column::str(vec!["a".into(), "b".into(), "c".into()]);
        let mut target = base.clone();
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "str").unwrap();
        let na = Column::str_from_options_funded([None].into_iter(), &mut res).unwrap();
        drop(res);
        target.scatter_funded(&[1], &na, &budget).unwrap();
        assert!(base.is_valid(1));
        assert!(!target.is_valid(1));
        assert_eq!(target.str_at(0), Some("a"));
        assert_eq!(target.str_at(2), Some("c"));
    }

    #[test]
    fn narrow_column_write_seams_validate_bounds_dtype_and_publish() {
        let mut df = DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0])],
            None,
        )
        .unwrap();
        let budget = MemoryBudget::tracked();
        assert!(df
            .stage_cell_writes_funded(
                &[CellWrite { col: 1, rows: vec![0], values: Column::f64(vec![9.0]) }],
                &budget,
            )
            .is_err());
        df.stage_cell_writes_funded(
            &[CellWrite { col: 0, rows: vec![1, 2], values: Column::f64(vec![20.0, 30.0]) }],
            &budget,
        )
        .unwrap()
        .land();
        assert_eq!(df.columns()[0].to_f64_vec().unwrap(), vec![1.0, 20.0, 30.0]);

        assert!(df
            .stage_cell_writes_funded(
                &[CellWrite { col: 0, rows: vec![3], values: Column::f64(vec![7.0]) }],
                &budget,
            )
            .is_err());
        df.stage_cell_writes_funded(
            &[CellWrite { col: 0, rows: vec![2], values: crate::column::nullable_f64([None]) }],
            &budget,
        )
        .unwrap()
        .land();
        assert!(!df.columns()[0].is_valid(2));

        let mut res = budget.try_reserve(0, "prefix f64").unwrap();
        let mut vals = crate::budget::try_alloc_exact_vec::<f64>(3, &mut res, "prefix f64").unwrap();
        vals.extend_from_slice(&[4.5, 4.5, 4.5]);
        let val_buf = crate::Buffer::try_from_vec_with_reservation(
            vals,
            res.carve_retained(24, "prefix f64").unwrap(),
        )
        .unwrap();
        let validity = crate::Validity::try_from_flags_funded([false, true, true].into_iter(), &mut res).unwrap();
        let col = Column::from_f64_buffer(val_buf, validity).unwrap();
        drop(res);
        assert!(!col.is_valid(0));
        assert!(col.is_valid(1) && col.is_valid(2));
        assert_eq!(col.as_f64().unwrap()[1..], [4.5, 4.5]);
    }
}
