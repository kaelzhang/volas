//! DataFrame: ordered, named columns sharing a single row index.

use std::hash::{BuildHasher, Hash, Hasher};

use crate::buffer::StorageCharge;
use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{Index, SharedIndex};
use crate::materialization::state::StateShare;
use crate::materialization::{AllocSink, BudgetScope, MemoryBudget, ServingLeases};
use crate::SeededHashMap;
use std::sync::Arc;
use crate::series::Series;


/// Memory layout mode for [`DataFrame::slice_rows_in_budget`].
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
    columns_charge: StorageCharge,
    // Column names come from user input, so this map uses the randomly seeded
    // hasher while staying fast on short keys.
    name_to_idx: StateShare<SeededHashMap<String, usize>>,
    schema_charge: Arc<schema::SchemaCharges>,
    index: SharedIndex,
    height: usize,
    serving_leases: ServingLeases,
    // Declared AFTER `columns`, `names`, and `name_to_idx` so physical storage
    // frees strictly before AR7 holds and serving leases refund.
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
        self.try_clone_in_budget(&mut MemoryBudget::tracked())
    }

    pub fn try_clone_in_budget(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let columns = {
            let mut sink = scope.sink("frame columns");
            let mut columns = sink.vec(self.width())?;
            for column in &self.columns {
                columns.try_push(column.clone(), &mut sink)?;
            }
            columns
        };
        let mut result = self.same_schema_admitted(columns, self.index.clone(), &mut scope)?;
        result.serving_leases.merge(scope.commit_leased()?)?;
        Ok(result)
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

    pub fn admit_storage_in(&self, scope: &mut BudgetScope<'_>) -> Result<()> {
        let mut res = Ok(());
        self.visit_owners(&mut |visit| {
            if res.is_ok() {
                res = visit.admit_in(scope);
            }
        });
        res
    }

    /// Copy the frame into pre-reserved column storage without allocating when
    /// `columns.capacity() >= self.width()`.
    #[doc(hidden)]
    pub fn clone_into_vec(&self, mut columns: Vec<Column>) -> Self {
        columns.clear();
        columns.extend_from_slice(&self.columns);
        Self {
            names: self.names.clone(),
            columns,
            columns_charge: StorageCharge::default(),
            schema_charge: self.schema_charge.clone(),
            name_to_idx: self.name_to_idx.clone(),
            index: self.index.clone(),
            height: self.height,
            serving_leases: self.serving_leases.clone(),
            ar7_columns_hold: crate::budget::MemoryHold::empty(),
            ar7_schema_hold: self.ar7_schema_hold.clone(),
            ar7_leases: self.ar7_leases.clone(),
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
        Self::admit(names, columns, index, None, &mut MemoryBudget::tracked())
    }

    pub fn new_in_budget(
        names: Vec<String>, columns: Vec<Column>, index: Index, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::admit_parts(schema::FrameNames::owned(names), columns, StorageCharge::default(), Some(index), None, budget)
    }

    /// Assemble a `DataFrame` whose column vector is already funded on `budget`,
    /// funding `names` as a single aggregate owner on `budget` (zero per-name
    /// foreign owners and zero same-ledger serving leases).
    #[doc(hidden)]
    pub fn new_funded_in_budget(
        names: &[String],
        columns: crate::materialization::AdmittedVec<Column>,
        index: Index,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let frame_names = Self::fund_names(names.len(), names.iter().map(String::as_str), &mut scope)?;
        let (columns, columns_owner) = columns.into_parts();
        let frame = Self::admit_parts_in_scope(
            frame_names,
            columns,
            StorageCharge::owned(columns_owner),
            Some(index),
            None,
            &mut scope,
        )?;
        scope.commit();
        Ok(frame)
    }

    /// Assemble a `DataFrame` from already-funded `AdmittedVec` name and column
    /// directories without double-counting their capacities, leasing any foreign
    /// storage admissions to the returned frame's lifetime.
    pub fn from_admitted_parts(
        names: crate::materialization::AdmittedVec<String>,
        columns: crate::materialization::AdmittedVec<Column>,
        index: Index,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let (columns, columns_owner) = columns.into_parts();
        Self::admit_parts_in_scope(
            schema::FrameNames::from_admitted(names),
            columns,
            StorageCharge::owned(columns_owner),
            Some(index),
            None,
            scope,
        )
    }

    /// Assemble a `DataFrame` transferring ownership of already-funded
    /// `AdmittedString` names and `AdmittedVec<Column>` without re-charging
    /// name payload bytes (`V-09`).
    pub fn from_admitted_parts_funded(
        names: crate::materialization::AdmittedVec<crate::materialization::AdmittedString>,
        columns: crate::materialization::AdmittedVec<Column>,
        index: Index,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        let frame_names = schema::FrameNames::from_funded(names, scope)?;
        let (columns, columns_owner) = columns.into_parts();
        Self::admit_parts_in_scope(
            frame_names,
            columns,
            StorageCharge::owned(columns_owner),
            Some(index),
            None,
            scope,
        )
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
        Self::from_columns_in_budget(names, columns, height, &mut MemoryBudget::tracked())
    }

    /// Assemble already-owned inputs on the caller's ledger.
    #[doc(hidden)]
    pub fn from_columns_in_budget(
        names: Vec<String>, columns: Vec<Column>, height: usize, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::admit_parts(schema::FrameNames::owned(names), columns, StorageCharge::default(), None, Some(height), budget)
    }

    fn admit(
        names: Vec<String>,
        columns: Vec<Column>,
        index: Option<Index>,
        height: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::admit_parts(schema::FrameNames::owned(names), columns, StorageCharge::default(), index, height, budget)
    }

    fn admit_parts(
        names: schema::FrameNames,
        columns: Vec<Column>,
        columns_charge: StorageCharge,
        index: Option<Index>,
        height: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        let frame = Self::admit_parts_in_scope(names, columns, columns_charge, index, height, &mut scope)?;
        scope.commit();
        Ok(frame)
    }

    fn admit_parts_in_scope(
        names: schema::FrameNames,
        columns: Vec<Column>,
        columns_charge: StorageCharge,
        index: Option<Index>,
        height: Option<usize>,
        scope: &mut BudgetScope<'_>,
    ) -> Result<Self> {
        if names.values.len() != columns.len() {
            return Err(VolasError::Shape(format!(
                "{} names but {} columns",
                names.values.len(),
                columns.len()
            )));
        }
        // a frame of no columns is as tall as its index (pandas `df[[]]`)
        let extent = columns.first().map(Column::extent);
        let height = height
            .or_else(|| extent.map(|e| e.len()))
            .or_else(|| index.as_ref().map(Index::len))
            .unwrap_or(0);
        let mut last_datetime_layout = None;
        for (pos, (n, c)) in names.values.iter().zip(&columns).enumerate() {
            let len = if pos == 0 {
                extent.unwrap().len()
            } else {
                c.len()
            };
            if len != height {
                return Err(VolasError::Shape(format!(
                    "column \"{}\" has length {} but frame height is {}",
                    n, len, height
                )));
            }
            // Reuse the last verified datetime view when a frame repeats a borrowed column.
            let datetime_layout = c.as_datetime().and_then(|values| {
                let validity = c.validity();
                if !validity.covers(values.len()) {
                    return None;
                }
                Some((values.as_ptr(), values.len(), validity.fact_version()?))
            });
            if datetime_layout.is_some() && datetime_layout == last_datetime_layout {
                continue;
            }
            admit_layout(n, c)?;
            if datetime_layout.is_some() {
                last_datetime_layout = datetime_layout;
            }
        }
        let index = match index {
            Some(ix) => {
                ix.validate()?;
                if ix.len() != height {
                    return Err(VolasError::Shape(format!(
                        "index length {} != frame height {}",
                        ix.len(),
                        height
                    )));
                }
                ix
            }
            None => match extent {
                Some(extent) => Index::for_extent(extent),
                None => Index::positional(height)?,
            },
        };
        Self::validate_schema_names(names.values.iter().map(String::as_str), |_| Ok(()), scope.budget_mut())?;
        let mut inner = scope.nested_scope();
        let index = SharedIndex::try_new_in_budget(index, inner.budget_mut())?;
        let mut frame = Self::assemble_schema(names, columns, index, height, &mut inner)?;
        frame.columns_charge = columns_charge;
        frame.admit_storage_in(&mut inner)?;
        frame.serving_leases = inner.commit_leased()?;
        Ok(frame)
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

    /// Overwrite rows `[from, from + tail.len())` of column `pos` with `tail`,
    /// preserving frame height and layout invariants.
    #[doc(hidden)]
    pub fn write_column_rows(&mut self, pos: usize, from: usize, tail: &Column, budget: &mut MemoryBudget) -> Result<()> {
        crate::bounds::check_pos(pos, self.columns.len(), "column position")?;
        self.columns[pos].write_tail_in_budget(from, tail, budget)?;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Prepare column `pos` for an in-place scatter write starting at `row`,
    /// admitting growth bytes against `sink` (with `resident` bytes
    /// already live), and installing any staged validity bitmap.
    #[doc(hidden)]
    pub fn prepare_column_scatter(
        &mut self,
        pos: usize,
        row: usize,
        has_missing: bool,
        _resident: u128,
        sink: &mut AllocSink<'_, '_>,
        role: &'static str,
    ) -> Result<()> {
        crate::bounds::check_pos(pos, self.columns.len(), "column position")?;
        crate::bounds::check_pos(row, self.height, "row position")?;
        let column = &mut self.columns[pos];
        if matches!(column.dtype(), crate::DType::Datetime | crate::DType::Utf8) {
            return Err(VolasError::DType(format!(
                "cannot scatter a scalar into a {} column",
                column.dtype()
            )));
        }
        let bytes = column.scatter_staging_bytes(row, has_missing)?;
        if bytes == (0, 0) {
            return Ok(());
        }
        let mut sub_sink = sink.with_role(role);
        let staged = column.stage_cell_scatter_in(row, has_missing, &mut sub_sink)?;
        column.install_fixed_scatter(staged);
        Ok(())
    }

    /// Write a single `value` into row `row` of column `pos`, validating column/row
    /// bounds and dtype and funding any copy-on-write storage from `sink` (`V-01`).
    #[doc(hidden)]
    pub fn write_admitted_scalar_at(
        &mut self,
        pos: usize,
        row: usize,
        value: crate::Scalar,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        cells::write_admitted_scalar_at_in(self, pos, row, value, sink)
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
        let mut budget = MemoryBudget::tracked();
        Ok(Series::from_frame_parts(
            Some(name),
            col.slice_in_budget(start, end, &mut budget)?,
            SharedIndex::try_new_in_budget(self.index.try_slice_in_budget(start, end, &mut budget)?, &mut budget)?,
        ))
    }

    #[doc(hidden)]
    pub fn set_column_in_budget(&mut self, name: &str, col: Column, budget: &mut MemoryBudget) -> Result<()> {
        admit_layout(name, &col)?;
        let first_rows = self.columns.is_empty() && self.height == 0;
        let height = if first_rows { col.len() } else { self.height };
        if col.len() != height {
            return Err(VolasError::Shape(format!(
                "new column \"{}\" has length {} but frame height is {}", name, col.len(), height
            )));
        }
        let mut scope = budget.scope();
        col.admit_storage_in(&mut scope)?;
        if let Some(pos) = self.column_pos(name) {
            self.columns[pos] = col;
        } else {
            let width = self.width().checked_add(1)
                .ok_or_else(|| crate::materialization::capacity_overflow("frame columns"))?;
            let columns = {
                let mut sink = scope.sink("frame columns");
                let mut columns = sink.vec(width)?;
                for column in &self.columns {
                    columns.try_push(column.clone(), &mut sink)?;
                }
                columns.try_push(col, &mut sink)?;
                columns
            };
            let index = if height == self.height {
                self.index.clone()
            } else {
                SharedIndex::try_new_in_budget(Index::positional(height)?, scope.budget_mut())?
            };
            let names = Self::fund_names(
                width, self.names.iter().map(String::as_str).chain(std::iter::once(name)), &mut scope,
            )?;
            let (columns, owner) = columns.into_parts();
            let mut next = Self::assemble_schema(names, columns, index, height, &mut scope)?;
            next.columns_charge = StorageCharge::owned(owner);
            next.admit_storage_in(&mut scope)?;
            *self = next;
        }
        scope.commit();
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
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

    /// Dense boolean mask marking duplicate rows across `subset` (or all columns
    /// when `subset` is `None`), honoring [`DuplicateKeep`]. Missing values match
    /// missing values and valid `NaN` floats match valid `NaN` floats.
    #[doc(hidden)]
    pub fn row_duplicated(
        &self,
        subset: Option<&[usize]>,
        keep: DuplicateKeep,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        if let Some(cols) = subset {
            crate::bounds::check_positions(cols.iter().copied(), self.columns.len(), "column position")?;
        }
        let n = self.height;
        if n == 0 {
            return Ok(Column::bool(Vec::new()));
        }
        let mut scope = budget.scope();
        let mut out = {
            let mut sink = scope.sink("row_duplicated result");
            sink.vec::<bool>(n)?
        };
        let empty_key = subset.map_or(self.columns.is_empty(), <[usize]>::is_empty);
        if empty_key {
            match keep {
                DuplicateKeep::First => {
                    out.push_reserved(false);
                    for _ in 1..n {
                        out.push_reserved(true);
                    }
                }
                DuplicateKeep::Last => {
                    for _ in 0..n - 1 {
                        out.push_reserved(true);
                    }
                    out.push_reserved(false);
                }
                DuplicateKeep::None => {
                    let dup = n > 1;
                    for _ in 0..n {
                        out.push_reserved(dup);
                    }
                }
            }
            let buf = {
                let mut sink = scope.sink("row_duplicated result");
                sink.buffer(out)?
            };
            let col = Column::from_bool_buffer(buf, crate::Validity::dense())?;
            scope.commit();
            return Ok(col);
        }
        for _ in 0..n {
            out.push_reserved(false);
        }
        const EMPTY: usize = usize::MAX;
        // Two columns sharing storage_identity() have identical cells at every row;
        // deduplicating avoids rescanning shared wide columns on every hash/equality check.
        let total_cols = subset.map_or(self.columns.len(), <[usize]>::len);
        let key_cols = {
            let mut key_sink = scope.sink("row_duplicated key columns");
            let mut key_cols = key_sink.vec::<&Column>(0)?;
            let mut seen_sink = key_sink.with_role("row_duplicated column set");
            let mut seen = seen_sink.hash_set::<crate::ColumnIdentity, crate::SeededHashBuilder>(0)?;
            for i in 0..total_cols {
                let col = match subset {
                    Some(cols) => &self.columns[cols[i]],
                    None => &self.columns[i],
                };
                if seen.try_insert(col.storage_identity(), &mut seen_sink)? {
                    key_cols.try_push(col, &mut seen_sink)?;
                }
            }
            key_cols
        };
        let hasher = foldhash::fast::RandomState::default();
        let key_slice = key_cols.as_slice();
        let hash_row = |row: usize| -> u64 {
            let mut state = hasher.build_hasher();
            for col in key_slice {
                col.cell_key(row).hash(&mut state);
            }
            state.finish()
        };
        let rows_eq = |a: usize, b: usize| -> bool {
            key_slice
                .iter()
                .all(|col| col.cell_key(a) == col.cell_key(b))
        };
        {
            let mut table_sink = scope.sink("row_duplicated hash table");
            let initial_cap = 16usize;
            let mut table = table_sink.vec::<usize>(initial_cap)?;
            for _ in 0..initial_cap {
                table.push_reserved(EMPTY);
            }
            let mut used = 0usize;
            let mut insert_or_mark = |row: usize, out: &mut [bool], table_sink: &mut AllocSink<'_, '_>| -> Result<()> {
                if used * 10 >= table.len() * 7 {
                    let next_cap = table.len().checked_mul(2).ok_or_else(|| {
                        crate::materialization::capacity_overflow("row_duplicated hash table")
                    })?;
                    let mut next = table_sink.vec::<usize>(next_cap)?;
                    for _ in 0..next_cap {
                        next.push_reserved(EMPTY);
                    }
                    let mask = next_cap - 1;
                    for &existing in table.as_slice() {
                        if existing != EMPTY {
                            let mut slot = (hash_row(existing) as usize) & mask;
                            while next.as_slice()[slot] != EMPTY {
                                slot = (slot + 1) & mask;
                            }
                            next.as_mut_slice()[slot] = existing;
                        }
                    }
                    table = next;
                }
                let mask = table.len() - 1;
                let mut slot = (hash_row(row) as usize) & mask;
                loop {
                    let entry = table.as_slice()[slot];
                    if entry == EMPTY {
                        table.as_mut_slice()[slot] = row;
                        used += 1;
                        return Ok(());
                    }
                    if rows_eq(entry, row) {
                        out[row] = true;
                        if matches!(keep, DuplicateKeep::None) {
                            out[entry] = true;
                        }
                        return Ok(());
                    }
                    slot = (slot + 1) & mask;
                }
            };
            match keep {
                DuplicateKeep::Last => {
                    for row in (0..n).rev() {
                        insert_or_mark(row, out.as_mut_slice(), &mut table_sink)?;
                    }
                }
                DuplicateKeep::First | DuplicateKeep::None => {
                    for row in 0..n {
                        insert_or_mark(row, out.as_mut_slice(), &mut table_sink)?;
                    }
                }
            }
            drop(table);
        }
        drop(key_cols);
        let buf = {
            let mut sink = scope.sink("row_duplicated result");
            sink.buffer(out)?
        };
        let col = Column::from_bool_buffer(buf, crate::Validity::dense())?;
        scope.commit();
        Ok(col)
    }

}

mod admit;
mod admit_prepare;

#[doc(hidden)]
pub use admit_prepare::{FoldCleanup, FoldTargetPlan, PreparedRowAppend};
mod cells;
pub use cells::{CellWrite, StagedCellWrites};
mod compact;
#[doc(hidden)]
pub use compact::CompactReplacements;
mod derive;
mod funded;
mod funded_ops;
mod funded_preflight;
mod record;
mod schema;
pub use derive::{ColumnMapPlan, FrameSlicePlan};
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
        let handle = crate::BudgetLedgerHandle::with_cap(100);
        let mut budget = handle.open_budget();
        let err = df
            .row_duplicated(None, DuplicateKeep::First, &mut budget)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn row_duplicated_admits_initial_table_and_rehash_peak_against_budget() {
        let word = std::mem::size_of::<usize>() as u64;
        // 1. Initial 16-slot hash table must be admitted against caller budget.
        let small = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
        let small_out = 2u64;
        let handle = crate::BudgetLedgerHandle::with_cap(small_out + 16 * word - 1);
        let mut budget = handle.open_budget();
        let err = small
            .row_duplicated(None, DuplicateKeep::First, &mut budget)
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(handle.committed(), 0);

        // 2. Rehash from 16 -> 32 slots holds old (16) and new (32) tables concurrently.
        let df = DataFrame::new(
            vec!["a".into()],
            vec![Column::i64((0..20).collect())],
            None,
        )
        .unwrap();
        let out_bytes = 20u64;
        let rehash_handle = crate::BudgetLedgerHandle::with_cap(out_bytes + 32 * word);
        let mut rehash_budget = rehash_handle.open_budget();
        let err = df
            .row_duplicated(None, DuplicateKeep::First, &mut rehash_budget)
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(rehash_handle.committed(), 0);
    }

    #[test]
    fn index_try_slice_in_budget_returns_memory_error_without_panicking() {
        let index = Index::new(None, crate::IndexKind::Int64((0..16).collect())).unwrap();
        let handle = crate::BudgetLedgerHandle::with_cap(16);
        let mut tight = handle.open_budget();
        let err = index.try_slice_in_budget(0, 16, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(handle.committed(), 0);
    }

    #[test]
    fn scatter_str_admits_validity_cow_without_mutating_shared_clone() {
        let base = Column::str(vec!["a".into(), "b".into(), "c".into()]);
        let mut target = base.clone();
        let mut budget = crate::MemoryBudget::tracked();
        let na = Column::str_from_options_in_budget([None], &mut budget).unwrap();
        target.scatter_in_budget(&[1], &na, &mut budget).unwrap();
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
        assert!(df.write_column_rows(1, 0, &Column::f64(vec![9.0]), &mut crate::MemoryBudget::tracked()).is_err());
        df.write_column_rows(0, 1, &Column::f64(vec![20.0, 30.0]), &mut crate::MemoryBudget::tracked())
            .unwrap();
        assert_eq!(df.columns()[0].to_f64_vec().unwrap(), vec![1.0, 20.0, 30.0]);

        {
            let mut budget = MemoryBudget::tracked();
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("column scatter");
                assert!(df.prepare_column_scatter(1, 0, false, 0, &mut sink, "column scatter").is_err());
                assert!(df.prepare_column_scatter(0, 3, false, 0, &mut sink, "column scatter").is_err());
                df.prepare_column_scatter(0, 2, true, 0, &mut sink, "column scatter").unwrap();
                assert!(df
                    .write_admitted_scalar_at(0, 2, crate::Scalar::I64(7), &mut sink)
                    .is_err());
                assert!(df
                    .write_admitted_scalar_at(0, 3, crate::Scalar::F64(7.0), &mut sink)
                    .is_err());
                df.write_admitted_scalar_at(0, 2, crate::Scalar::NA(crate::DType::F64), &mut sink)
                    .unwrap();
            }
            scope.commit();
        }
        assert!(!df.columns()[0].is_valid(2));

        let mut budget = MemoryBudget::tracked();
        let mut scope = budget.scope();
        let col = {
            let mut sink = scope.sink("prefix f64");
            let mut vals = sink.vec::<f64>(3).unwrap();
            for _ in 0..3 {
                vals.push_reserved(4.5f64);
            }
            let mut words = sink.vec::<u64>(1).unwrap();
            words.push_reserved(0b110);
            Column::from_f64_buffer(
                sink.buffer(vals).unwrap(),
                crate::Validity::from_admitted_words(words, 3, &mut sink).unwrap(),
            )
            .unwrap()
        };
        scope.commit();
        assert!(!col.is_valid(0));
        assert!(col.is_valid(1) && col.is_valid(2));
        assert_eq!(col.as_f64().unwrap()[1..], [4.5, 4.5]);
    }
}
