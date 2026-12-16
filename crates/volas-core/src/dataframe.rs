//! DataFrame: ordered, named columns sharing a single row index.

use std::hash::{BuildHasher, Hash, Hasher};

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::{Index, SharedIndex};
use crate::materialization::state::{share_bytes, StateShare};
use crate::materialization::MemoryBudget;
use std::mem::size_of;
use crate::seeded_hash::SeededHashMap;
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
    // Column names come from user input, so this map uses the randomly seeded
    // hasher (`SeededHashMap`) while staying fast on short keys.
    name_to_idx: StateShare<SeededHashMap<String, usize>>,
    index: SharedIndex,
    height: usize,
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
        let columns = crate::reserve_rows(self.columns.len(), "frame columns")?;
        Ok(self.clone_into_vec(columns))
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
            name_to_idx: self.name_to_idx.clone(),
            index: self.index.clone(),
            height: self.height,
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
        Self::admit(names, columns, index, None, &mut MemoryBudget::host_default())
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
        Self::from_columns_in_budget(names, columns, height, &mut MemoryBudget::host_default())
    }

    /// Assemble already-owned inputs on the caller's ledger.
    #[doc(hidden)]
    pub fn from_columns_in_budget(
        names: Vec<String>, columns: Vec<Column>, height: usize, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::admit(names, columns, None, Some(height), budget)
    }

    /// Additional fixed and directory storage required to assemble owned inputs.
    #[doc(hidden)]
    pub fn quote_schema_storage(names: &[String]) -> Result<u128> {
        let keys = names.iter().try_fold(0u128, |total, name| {
            total.checked_add(name.len() as u128)
                .ok_or_else(|| crate::materialization::capacity_overflow("frame schema bytes"))
        })?;
        Ok(Self::schema_storage_bytes(names.len(), keys) + Self::index_holder_bytes())
    }

    fn schema_storage_bytes(width: usize, key_bytes: u128) -> u128 {
        crate::materialization::hashmap_table_bytes::<String, usize>(width)
            .saturating_add(key_bytes)
            .saturating_add(share_bytes::<Vec<String>>() as u128)
            .saturating_add(share_bytes::<SeededHashMap<String, usize>>() as u128)
    }

    fn index_holder_bytes() -> u128 {
        SharedIndex::BYTES
    }

    fn fund_names<'a>(
        width: usize, names: impl Iterator<Item = &'a str>, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Vec<String>> {
        scope.charge_persistent(width, width as u128 * size_of::<String>() as u128, "frame column names")?;
        let mut copied = crate::reserve_rows(width, "frame column names")?;
        for name in names {
            scope.charge_persistent(1, name.len() as u128, "frame column name bytes")?;
            copied.push(Self::copy_name(name)?);
        }
        Ok(copied)
    }

    fn copy_name(name: &str) -> Result<String> {
        let mut key = String::new();
        crate::reserve_row_storage(name.len(), "frame schema key bytes", |count| key.try_reserve_exact(count))?;
        key.push_str(name);
        Ok(key)
    }

    fn validate_schema_names<'a>(
        names: impl ExactSizeIterator<Item = &'a str>,
        mut check_name: impl FnMut(&str) -> Result<()>,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let count = names.len();
        let mut seen = crate::SeededHashSet::default();
        for name in names {
            check_name(name)?;
            if seen.contains(name) {
                return Err(VolasError::Value(format!("duplicate column name \"{name}\"")));
            }
            if seen.len() == seen.capacity() {
                crate::materialization::grow_hashset_with_base(budget, 0, &mut seen, count, "frame schema names")?;
            }
            seen.insert(name);
        }
        Ok(())
    }

    fn assemble_schema(
        names: Vec<String>, columns: Vec<Column>, index: SharedIndex, height: usize,
        scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Self> {
        let key_bytes = names.iter().map(|name| name.len() as u128).sum();
        scope.charge_persistent(names.len(), Self::schema_storage_bytes(names.len(), key_bytes), "frame schema bytes")?;
        let mut directory = SeededHashMap::default();
        crate::reserve_row_storage(names.len(), "frame schema directory", |count| directory.try_reserve(count))?;
        for (i, name) in names.iter().enumerate() {
            directory.insert(Self::copy_name(name)?, i);
        }
        let names = StateShare::try_new(names, None, "frame shared names")?;
        let name_to_idx = StateShare::try_new(directory, None, "frame shared name directory")?;
        let frame = Self { names, columns, name_to_idx, index, height };
        #[cfg(debug_assertions)]
        frame.debug_check();
        Ok(frame)
    }

    fn admit(
        names: Vec<String>,
        columns: Vec<Column>,
        index: Option<Index>,
        height: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        if names.len() != columns.len() {
            return Err(VolasError::Shape(format!(
                "{} names but {} columns",
                names.len(),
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
        for (pos, (n, c)) in names.iter().zip(&columns).enumerate() {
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
        Self::validate_schema_names(names.iter().map(String::as_str), |_| Ok(()), budget)?;
        let mut scope = budget.scope();
        scope.charge_persistent(height, Self::index_holder_bytes(), "frame shared index")?;
        let frame = Self::assemble_schema(names, columns, SharedIndex::try_new(index)?, height, &mut scope)?;
        scope.commit();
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

    /// Shared name storage, stable across row-only mutations.
    #[doc(hidden)]
    pub fn names_owner(&self) -> &StateShare<Vec<String>> {
        &self.names
    }

    /// Clone the shared column-name lookup.
    #[doc(hidden)]
    pub fn name_directory(&self) -> StateShare<SeededHashMap<String, usize>> {
        self.name_to_idx.clone()
    }

    /// Retire the schema identity when a shared frame changes dtype.
    #[doc(hidden)]
    pub fn bump_schema_identity(&mut self) -> Result<()> {
        if self.names.get_mut().is_none() {
            let mut budget = MemoryBudget::host_default();
            let mut scope = budget.scope();
            self.names = self.copy_names_owner(&mut scope)?;
            scope.commit();
        }
        Ok(())
    }

    fn copy_names_owner(&self, scope: &mut crate::BudgetScope<'_>) -> Result<StateShare<Vec<String>>> {
        scope.charge_persistent(self.width(), share_bytes::<Vec<String>>() as u128, "frame shared names")?;
        let names = Self::fund_names(self.width(), self.names.iter().map(String::as_str), scope)?;
        StateShare::try_new(names, None, "frame shared names")
    }

    /// Replace column `pos` in place after checking layout and height; bumps schema
    /// identity when the column's dtype changes.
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
        if self.columns[pos].dtype() != col.dtype() {
            self.bump_schema_identity()?;
        }
        self.columns[pos] = col;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Overwrite rows `[from, from + tail.len())` of column `pos` with `tail`,
    /// preserving frame height and layout invariants.
    #[doc(hidden)]
    pub fn write_column_rows(&mut self, pos: usize, from: usize, tail: &Column, budget: &MemoryBudget) -> Result<()> {
        crate::bounds::check_pos(pos, self.columns.len(), "column position")?;
        self.columns[pos].write_tail_in_budget(from, tail, budget)?;
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Prepare column `pos` for an in-place scatter write starting at `row`,
    /// admitting growth bytes against `workspace` (with `resident` bytes
    /// already live), and installing any staged validity bitmap.
    #[doc(hidden)]
    pub fn prepare_column_scatter(
        &mut self,
        pos: usize,
        row: usize,
        has_missing: bool,
        resident: u128,
        workspace: &crate::materialization::AdmittedWorkspace,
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
        let (plan, slot) = crate::MaterializationPlan::single(
            role,
            1,
            crate::BufferKind::Overhead { bytes: bytes.0 + bytes.1 },
        );
        let mut admitted = plan.admit_in_workspace(workspace, resident)?;
        let staged = column.stage_fixed_scatter(row, has_missing, bytes, &mut admitted, slot)?;
        admitted.finish();
        column.install_fixed_scatter(staged);
        Ok(())
    }

    /// Stage only the validity buffer when a scalar write can reuse its values.
    #[doc(hidden)]
    pub fn stage_scalar_validity(
        &self,
        pos: usize,
        row: usize,
        missing: bool,
        resident: u128,
        workspace: &crate::materialization::AdmittedWorkspace,
    ) -> Result<Option<(crate::Validity, u128)>> {
        let column = &self.columns[pos];
        if column.scatter_value_growth_bytes(row)? != 0 {
            return Ok(None);
        }
        let bytes = column.validity().scatter_growth_bytes_after_clone(self.height, row, missing)?;
        let (plan, slot) = crate::MaterializationPlan::single(
            "scalar validity scatter", 1, crate::BufferKind::Overhead { bytes },
        );
        let mut admitted = plan.admit_in_workspace(workspace, resident)?;
        let mut validity = column.validity().clone();
        let staged = validity.stage_scatter_admitted(self.height, row, missing, &mut admitted, slot)?;
        validity.install_staged(staged);
        admitted.finish();
        validity.set_in_bounds(row, self.height, !missing);
        validity.finish_growth();
        Ok(Some((validity, bytes)))
    }

    #[doc(hidden)]
    pub fn publish_scalar_validity(&mut self, pos: usize, validity: crate::Validity) {
        self.columns[pos].install_scalar_validity(validity);
    }

    /// Write a single `value` into row `row` of column `pos` after
    /// [`prepare_column_scatter`](Self::prepare_column_scatter) and close its
    /// temporary growth flags, validating column/row bounds and dtype.
    #[doc(hidden)]
    pub fn write_admitted_scalar_at(
        &mut self,
        pos: usize,
        row: usize,
        value: crate::Scalar,
    ) -> Result<()> {
        crate::bounds::check_pos(pos, self.columns.len(), "column position")?;
        crate::bounds::check_pos(row, self.height, "row position")?;
        let actual = value.dtype();
        let expected = self.columns[pos].dtype();
        if actual != expected {
            return Err(VolasError::DType(format!(
                "cannot write a {actual} scalar into a {expected} column"
            )));
        }
        let column = &mut self.columns[pos];
        column.write_admitted_scalar(row, value)?;
        column.finish_growth();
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
        derive::slice_columns_kind(self.columns.capacity()).bytes()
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
        Ok(Series::from_frame_parts(
            Some(name),
            col.slice(start, end)?,
            SharedIndex::try_new(self.index.try_slice(start, end)?)?,
        ))
    }

    /// Add a new column or replace an existing one (must match `height`, unless
    /// the frame has neither columns nor rows: a column-less frame that has rows
    /// keeps them and their labels).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `col.len()` does not match the frame height, or
    /// [`VolasError::Overflow`] / [`VolasError::Memory`] if building the default index fails.
    pub fn set_column(&mut self, name: &str, col: Column) -> Result<()> {
        self.set_column_in_budget(name, col, &mut MemoryBudget::host_default())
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
        if let Some(pos) = self.column_pos(name) {
            if self.columns[pos].dtype() != col.dtype() {
                self.bump_schema_identity()?;
            }
            self.columns[pos] = col;
        } else {
            let mut scope = budget.scope();
            let width = self.width() + 1;
            let names = Self::fund_names(
                width, self.names.iter().map(String::as_str).chain(std::iter::once(name)), &mut scope,
            )?;
            scope.charge_persistent(width, derive::slice_columns_kind(width).bytes(), "frame columns")?;
            let mut columns = crate::reserve_rows(width, "frame columns")?;
            columns.extend(self.columns.iter().cloned());
            columns.push(col);
            let index = if height == self.height {
                self.index.clone()
            } else {
                scope.charge_persistent(height, Self::index_holder_bytes(), "frame shared index")?;
                SharedIndex::try_new(Index::positional(height)?)?
            };
            let next = Self::assemble_schema(names, columns, index, height, &mut scope)?;
            *self = next;
            scope.commit();
        }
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
        let (plan, slot) = crate::MaterializationPlan::single(
            "row_duplicated result",
            n,
            crate::BufferKind::FixedColumn {
                dtype: crate::DType::Bool,
                rows: n,
                spare: 0,
                validity: crate::ValiditySpec::None,
            },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let mut out = admitted.alloc_vec::<bool>(slot, n)?;
        let empty_key = subset.map_or(self.columns.is_empty(), <[usize]>::is_empty);
        if empty_key {
            match keep {
                DuplicateKeep::First => {
                    out.push(false);
                    out.resize(n, true);
                }
                DuplicateKeep::Last => {
                    out.resize(n - 1, true);
                    out.push(false);
                }
                DuplicateKeep::None => {
                    out.resize(n, n > 1);
                }
            }
            admitted.finish();
            scope.commit();
            return Ok(Column::bool(out));
        }
        out.resize(n, false);
        const EMPTY: usize = usize::MAX;
        // Two columns sharing storage_identity() have identical cells at every row;
        // deduplicating avoids rescanning shared wide columns on every hash/equality check.
        let total_cols = subset.map_or(self.columns.len(), <[usize]>::len);
        let mut seen = crate::SeededHashSet::<crate::ColumnIdentity>::default();
        let mut key_cols: Vec<&Column> = Vec::new();
        for i in 0..total_cols {
            let col = match subset {
                Some(cols) => &self.columns[cols[i]],
                None => &self.columns[i],
            };
            if seen.len() == seen.capacity() {
                let key_bytes = (key_cols.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<&Column>() as u128);
                crate::materialization::grow_hashset_with_base(
                    &scope,
                    key_bytes,
                    &mut seen,
                    total_cols,
                    "row_duplicated column set",
                )?;
            }
            if seen.insert(col.storage_identity()) {
                if key_cols.len() == key_cols.capacity() {
                    let seen_bytes = crate::materialization::hashset_table_bytes::<
                        crate::ColumnIdentity,
                    >(seen.capacity());
                    crate::grow_vec_with_base(
                        &scope,
                        seen_bytes,
                        &mut key_cols,
                        total_cols,
                        "row_duplicated key columns",
                    )?;
                }
                key_cols.push(col);
            }
        }
        drop(seen);
        let mut scratch = scope.scope();
        let key_bytes = (key_cols.capacity() as u128)
            .saturating_mul(std::mem::size_of::<&Column>() as u128);
        scratch.charge_persistent(key_cols.len(), key_bytes, "row_duplicated key columns")?;
        let hasher = foldhash::fast::RandomState::default();
        let hash_row = |row: usize| -> u64 {
            let mut state = hasher.build_hasher();
            for col in &key_cols {
                col.cell_key(row).hash(&mut state);
            }
            state.finish()
        };
        let rows_eq = |a: usize, b: usize| -> bool {
            key_cols
                .iter()
                .all(|col| col.cell_key(a) == col.cell_key(b))
        };
        let initial_cap = 16usize;
        let initial_bytes =
            (initial_cap as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
        scratch.check_transient(n, initial_bytes, "row_duplicated hash table")?;
        let mut table = crate::repeat_rows(EMPTY, initial_cap, "row_duplicated hash table")?;
        let mut used = 0usize;
        let mut insert_or_mark = |row: usize, out: &mut [bool]| -> Result<()> {
            if used * 10 >= table.len() * 7 {
                let next_cap = table.len().checked_mul(2).ok_or_else(|| {
                    crate::materialization::capacity_overflow("row_duplicated hash table")
                })?;
                let bytes = (table.len() as u128)
                    .saturating_add(next_cap as u128)
                    .saturating_mul(std::mem::size_of::<usize>() as u128);
                scratch.check_transient(n, bytes, "row_duplicated hash table")?;
                let mut next = crate::repeat_rows(EMPTY, next_cap, "row_duplicated hash table")?;
                let mask = next_cap - 1;
                for &existing in &table {
                    if existing != EMPTY {
                        let mut slot = (hash_row(existing) as usize) & mask;
                        while next[slot] != EMPTY {
                            slot = (slot + 1) & mask;
                        }
                        next[slot] = existing;
                    }
                }
                table = next;
            }
            let mask = table.len() - 1;
            let mut slot = (hash_row(row) as usize) & mask;
            loop {
                let entry = table[slot];
                if entry == EMPTY {
                    table[slot] = row;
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
                    insert_or_mark(row, &mut out)?;
                }
            }
            DuplicateKeep::First | DuplicateKeep::None => {
                for row in 0..n {
                    insert_or_mark(row, &mut out)?;
                }
            }
        }
        drop(scratch);
        admitted.finish();
        scope.commit();
        Ok(Column::bool(out))
    }

}

mod admit;
mod admit_prepare;

#[doc(hidden)]
pub(crate) mod metrics;
pub use metrics::RowGrowthLayout;
#[doc(hidden)]
pub use admit_prepare::{FoldCleanup, FoldTargetPlan, PreparedRowAppend};
mod cells;
pub use cells::{CellWrite, CellWrites, PreparedCellWrites};
mod compact;
#[doc(hidden)]
pub use compact::{CompactIndex, CompactReplacements};
mod derive;
pub use derive::FrameSlicePlan;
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
        let mut budget = MemoryBudget::with_cap(Some(100));
        let err = df
            .row_duplicated(None, DuplicateKeep::First, &mut budget)
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(budget.committed(), 0);
    }

    #[test]
    fn row_duplicated_admits_initial_table_and_rehash_peak_against_budget() {
        let word = std::mem::size_of::<usize>() as u64;
        // 1. Initial 16-slot hash table must be admitted against caller budget.
        let small = DataFrame::new(vec!["a".into()], vec![Column::i64(vec![1, 2])], None).unwrap();
        let small_out = crate::BufferKind::FixedColumn {
            dtype: crate::DType::Bool,
            rows: 2,
            spare: 0,
            validity: crate::ValiditySpec::None,
        }
        .bytes() as u64;
        let mut budget = MemoryBudget::with_cap(Some(small_out + 16 * word - 1));
        let err = small
            .row_duplicated(None, DuplicateKeep::First, &mut budget)
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(budget.committed(), 0);

        // 2. Rehash from 16 -> 32 slots holds old (16) and new (32) tables concurrently.
        let df = DataFrame::new(
            vec!["a".into()],
            vec![Column::i64((0..20).collect())],
            None,
        )
        .unwrap();
        let out_bytes = crate::BufferKind::FixedColumn {
            dtype: crate::DType::Bool,
            rows: 20,
            spare: 0,
            validity: crate::ValiditySpec::None,
        }
        .bytes() as u64;
        let mut rehash_budget = MemoryBudget::with_cap(Some(out_bytes + 32 * word));
        let err = df
            .row_duplicated(None, DuplicateKeep::First, &mut rehash_budget)
            .unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(rehash_budget.committed(), 0);
    }

    #[test]
    fn index_try_slice_in_budget_returns_memory_error_without_panicking() {
        let index = Index::new(None, crate::IndexKind::Int64((0..16).collect())).unwrap();
        let mut tight = MemoryBudget::with_cap(Some(16));
        let err = index.try_slice_in_budget(0, 16, &mut tight).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
        assert_eq!(tight.committed(), 0);
    }

    #[test]
    fn scatter_str_admits_validity_cow_without_mutating_shared_clone() {
        let base = Column::str(vec!["a".into(), "b".into(), "c".into()]);
        let mut target = base.clone();
        let na = Column::str_from_options([None]);
        target.scatter(&[1], &na).unwrap();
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
        assert!(df.write_column_rows(1, 0, &Column::f64(vec![9.0]), &crate::MemoryBudget::host_default()).is_err());
        df.write_column_rows(0, 1, &Column::f64(vec![20.0, 30.0]), &crate::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(df.columns()[0].to_f64_vec().unwrap(), vec![1.0, 20.0, 30.0]);

        let ws = MemoryBudget::host_default().workspace("column scatter");
        assert!(df.prepare_column_scatter(1, 0, false, 0, &ws, "column scatter").is_err());
        assert!(df.prepare_column_scatter(0, 3, false, 0, &ws, "column scatter").is_err());
        df.prepare_column_scatter(0, 2, true, 0, &ws, "column scatter").unwrap();
        assert!(df
            .write_admitted_scalar_at(0, 2, crate::Scalar::I64(7))
            .is_err());
        assert!(df
            .write_admitted_scalar_at(0, 3, crate::Scalar::F64(7.0))
            .is_err());
        df.write_admitted_scalar_at(0, 2, crate::Scalar::NA(crate::DType::F64))
            .unwrap();
        assert!(!df.columns()[0].is_valid(2));

        let (plan, slot) = crate::MaterializationPlan::single(
            "prefix f64",
            3,
            crate::BufferKind::f64_with_missing_prefix(3),
        );
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let vals = admitted.alloc_repeat(slot, 4.5f64, 3).unwrap();
        let col =
            Column::from_admitted_f64_with_missing_prefix(&mut admitted, slot, vals, 1).unwrap();
        admitted.finish();
        scope.commit();
        assert!(!col.is_valid(0));
        assert!(col.is_valid(1) && col.is_valid(2));
        assert_eq!(col.as_f64().unwrap()[1..], [4.5, 4.5]);
    }
}
