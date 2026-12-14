//! DataFrame: ordered, named columns sharing a single row index.

use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::index::Index;
use crate::materialization::MemoryBudget;
use crate::seeded_hash::SeededHashMap;
use crate::series::Series;

use admit_prepare::ResidentCapacity;

/// Memory layout mode for [`DataFrame::slice_rows`] and
/// [`DataFrame::slice_rows_in_budget`].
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
    // Schema (names + lookup) is `Arc`-shared so a frame clone / same-schema
    // derivation (slice / take / mask / astype) is an O(1) refcount bump, not a
    // rebuild of the name strings + hash map (copy-on-write on mutation).
    names: Arc<Vec<String>>,
    columns: Vec<Column>,
    // Column names come from user input, so this map uses the randomly seeded
    // hasher (`SeededHashMap`) while staying fast on short keys.
    name_to_idx: Arc<SeededHashMap<String, usize>>,
    index: Arc<Index>,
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
            names: Arc::clone(&self.names),
            columns,
            name_to_idx: Arc::clone(&self.name_to_idx),
            index: Arc::clone(&self.index),
            height: self.height,
        }
    }

    /// Exact byte footprint of materializing the distinct columns and index of this frame
    /// (logical length only, excluding spare backing capacity).
    #[doc(hidden)]
    pub fn storage_bytes(&self) -> u128 {
        crate::column::capacity::distinct_column_bytes(self.columns.iter(), Column::storage_bytes)
            .saturating_add(self.index.slice_bytes(0, self.index.len()))
    }

    /// Capacity of the distinct backing column and index allocations currently held by this frame.
    #[doc(hidden)]
    pub fn allocated_bytes(&self) -> u128 {
        Self::allocated_storage_bytes(&self.columns, Some(self.index.as_ref()))
    }

    #[doc(hidden)]
    pub fn allocated_storage_bytes<'a>(
        columns: impl IntoIterator<Item = &'a Column>,
        index: Option<&crate::Index>,
    ) -> u128 {
        let mut capacity = ResidentCapacity::default();
        for col in columns {
            col.visit_resident_allocations(|id, bytes| capacity.add(id, bytes));
        }
        if let Some(index) = index {
            index.visit_resident_allocations(|id, bytes| capacity.add(id, bytes));
        }
        capacity.total
    }

    /// Backing capacity after appending validated incoming rows, optionally
    /// replacing the last row with the first incoming row.
    #[doc(hidden)]
    pub fn allocated_bytes_after_growth(&self, incoming: &DataFrame, replaces_last: bool) -> Result<u128> {
        self.row_growth_capacity(incoming, replaces_last, false)
    }

    /// Peak backing capacity while preparing the same row mutation.
    #[doc(hidden)]
    pub fn growth_peak_bytes(&self, incoming: &DataFrame, replaces_last: bool) -> Result<u128> {
        self.row_growth_capacity(incoming, replaces_last, true)
    }

    fn row_growth_capacity(&self, incoming: &DataFrame, replaces_last: bool, peak: bool) -> Result<u128> {
        let added = incoming.height.saturating_sub(usize::from(replaces_last));
        let replaces = replaces_last && incoming.height != 0 && self.height != 0;
        let role = "frame row growth";
        let len = self.height.checked_add(added)
            .ok_or_else(|| crate::materialization::capacity_overflow(role))?;
        crate::index::admit_rows(len)?;
        let mut capacity = ResidentCapacity::default();
        let mut add = |id, current, grown: Option<u128>| {
            if peak || grown.is_none() {
                capacity.add(id, current);
            }
            capacity.total += grown.unwrap_or(0);
        };
        let leads = self.leads_with(incoming);
        for (pos, col) in self.columns.iter().enumerate() {
            if added == 0 && !replaces {
                col.visit_resident_allocations(|id, bytes| add(id, bytes, None));
            } else {
                let source = Self::source_of(&self.names[pos], pos, incoming, leads)
                    .map(|j| &incoming.columns[j]);
                col.visit_frame_growth(added, source, replaces, peak, &mut add)?;
            }
        }
        self.index.visit_frame_growth(
            incoming.index(), added, replaces, Arc::strong_count(&self.index) > 1,
            |id, current, grown| add(id, current, (grown > 0).then_some(grown)),
        )?;
        Ok(capacity.total)
    }
}

/// The layout every column a frame admits must hold (its validity covers its values,
/// [`Column::check_layout`]).
fn admit_layout(name: &str, col: &Column) -> Result<()> {
    col.check_layout().map_err(|e| e.with_column(name))
}

/// Recover the first repeated name only after the successful-path count check failed.
#[cold]
fn duplicate_name(names: &[String]) -> VolasError {
    let mut seen = std::collections::HashSet::with_capacity(names.len());
    let name = names
        .iter()
        .find(|name| !seen.insert(name.as_str()))
        .expect("name count found a duplicate");
    VolasError::Value(format!("duplicate column name \"{name}\""))
}

impl DataFrame {
    /// Construct a frame from parallel `names` / `columns`, validating shape.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] on mismatched column/index lengths, [`VolasError::Value`]
    /// on duplicate column names, or [`VolasError::Memory`] if allocation fails.
    pub fn new(names: Vec<String>, columns: Vec<Column>, index: Option<Index>) -> Result<Self> {
        Self::admit(names, columns, index, None)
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
        Self::admit(names, columns, None, Some(height))
    }

    fn admit(
        names: Vec<String>,
        columns: Vec<Column>,
        index: Option<Index>,
        height: Option<usize>,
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
        let mut name_to_idx =
            SeededHashMap::with_capacity_and_hasher(names.len(), Default::default());
        for (i, n) in names.iter().enumerate() {
            name_to_idx.insert(n.clone(), i);
        }
        if name_to_idx.len() != names.len() {
            return Err(duplicate_name(&names));
        }
        let df = DataFrame {
            names: Arc::new(names),
            columns,
            name_to_idx: Arc::new(name_to_idx),
            index: Arc::new(index),
            height,
        };
        #[cfg(debug_assertions)]
        df.debug_check();
        Ok(df)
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
                self.name_to_idx.get(name),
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

    /// The `Arc`-shared name vector. Pointer-stable across row-only mutations
    /// (`append` / forming-row folds), so a caller can validate "schema unchanged"
    /// with an O(1) [`Arc::ptr_eq`] instead of an element-wise name comparison.
    #[doc(hidden)]
    pub fn names_arc(&self) -> &Arc<Vec<String>> {
        &self.names
    }

    /// Clone the `Arc`-shared column-name lookup map.
    #[doc(hidden)]
    pub fn name_to_idx_arc(&self) -> Arc<SeededHashMap<String, usize>> {
        Arc::clone(&self.name_to_idx)
    }

    /// Advance the schema identity pointer (via `Arc::make_mut(&mut self.names)`),
    /// invalidating cached layouts keyed on `names_arc()`.
    #[doc(hidden)]
    pub fn bump_schema_identity(&mut self) {
        Arc::make_mut(&mut self.names);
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
            Arc::make_mut(&mut self.names);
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
        self.columns[pos].write_rows(from, tail, budget)?;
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
        let bytes = column.scatter_growth_bytes(row, has_missing)?;
        if bytes == 0 {
            return Ok(());
        }
        let (plan, slot) = crate::MaterializationPlan::single(
            role,
            1,
            crate::BufferKind::Overhead { bytes },
        );
        let mut admitted = plan.admit_in_workspace(workspace, resident)?;
        let validity = column.stage_scatter_admitted(row, has_missing, &mut admitted, slot)?;
        admitted.finish();
        column.install_staged_validity(validity);
        Ok(())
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

    /// Clear temporary growth flags on every column after a prepared append or
    /// rollback.
    #[doc(hidden)]
    pub fn finish_growth(&mut self) {
        for col in &mut self.columns {
            col.finish_growth();
        }
    }

    /// The shared row index.
    pub fn index(&self) -> &Arc<Index> {
        &self.index
    }

    /// Columns in order.
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    /// Position of a column by name.
    #[doc(hidden)]
    pub fn column_pos(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get(name).copied()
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
            Arc::clone(&self.index),
        ))
    }

    /// Extract a column by position, carrying the frame's admitted shape.
    /// Panics if `position` is outside the column axis, like indexing `columns()`.
    #[inline]
    pub fn series_at(&self, position: usize) -> Series {
        Series::from_frame_parts(
            Some(self.names[position].clone()),
            self.columns[position].clone(),
            Arc::clone(&self.index),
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
            Arc::new(self.index.try_slice(start, end)?),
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
        admit_layout(name, &col)?;
        let first_rows = self.columns.is_empty() && self.height == 0;
        if first_rows {
            if self.index.len() != col.len() {
                self.index = Arc::new(Index::new(
                    None,
                    crate::IndexKind::Range {
                        start: 0,
                        len: col.len(),
                    },
                )?);
            }
            self.height = col.len();
        } else if col.len() != self.height {
            return Err(VolasError::Shape(format!(
                "new column \"{}\" has length {} but frame height is {}",
                name,
                col.len(),
                self.height
            )));
        }
        if let Some(pos) = self.column_pos(name) {
            if self.columns[pos].dtype() != col.dtype() {
                Arc::make_mut(&mut self.names);
            }
            self.columns[pos] = col;
        } else {
            Arc::make_mut(&mut self.name_to_idx).insert(name.to_string(), self.columns.len());
            Arc::make_mut(&mut self.names).push(name.to_string());
            self.columns.push(col);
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
            && self.names == other.names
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
                    crate::materialization::reservation_error(n, "row_duplicated hash table")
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

    /// Flatten to a row-major (C-order) 2-D `f64` buffer for NumPy export,
    /// returning `(data, height, width)`. Missing cells become NaN. A present
    /// int64 or datetime epoch nanosecond count that float64 cannot hold
    /// exactly raises [`VolasError::PrecisionLoss`] naming the column.
    #[doc(hidden)]
    pub fn to_row_major_f64(&self) -> Result<(Vec<f64>, usize, usize)> {
        let h = self.height;
        let w = self.columns.len();
        let mut out = reserve_matrix(0.0f64, h, w)?;
        for (j, c) in self.columns.iter().enumerate() {
            if let Some(col) = c.as_f64().filter(|_| !c.has_missing()) {
                for (i, &value) in col.iter().enumerate() {
                    out[i * w + j] = value;
                }
            } else {
                c.export_f64(
                    0..h,
                    Some(&self.names[j]),
                    RowMajorF64 {
                        out: &mut out,
                        width: w,
                        column: j,
                    },
                )?;
            }
        }
        Ok((out, h, w))
    }
}

fn reserve_matrix<T: Copy>(value: T, height: usize, width: usize) -> Result<Vec<T>> {
    let cells = height.checked_mul(width).ok_or_else(|| {
        VolasError::Memory(format!(
            "cannot reserve matrix cells for shape ({height}, {width})"
        ))
    })?;
    crate::repeat_rows(value, cells, "matrix cells")
}

struct RowMajorF64<'a> {
    out: &'a mut [f64],
    width: usize,
    column: usize,
}

impl crate::column::F64Export for RowMajorF64<'_> {
    type Output = ();

    #[inline]
    fn write(self, values: impl ExactSizeIterator<Item = f64>) {
        for (i, value) in values.enumerate() {
            self.out[i * self.width + self.column] = value;
        }
    }

    #[inline]
    fn try_write(self, values: impl ExactSizeIterator<Item = Result<f64>>) -> Result<()> {
        for (i, value) in values.enumerate() {
            self.out[i * self.width + self.column] = value?;
        }
        Ok(())
    }
}

mod admit;
mod admit_prepare;
#[doc(hidden)]
pub use admit_prepare::{FoldCleanup, FoldTargetPlan, PreparedRowAppend};
mod cells;
pub use cells::{CellWrite, CellWrites};
mod compact;
#[doc(hidden)]
pub use compact::CompactReplacements;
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
