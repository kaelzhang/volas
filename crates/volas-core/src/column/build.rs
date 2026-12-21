//! Building a `Column`: the dense constructors, the missing-aware ones (checked
//! against the layout invariant, or derived from optional cells so it always holds),
//! and the one boundary for values that arrive with a separate missing mask.

use super::*;

impl Column {
    /// Build an `F64` column.
    pub fn f64(v: Vec<f64>) -> Column {
        Column { data: ColumnValues::F64(Buffer::from_vec(v)), validity: Validity::dense() }
    }

    /// Build an `F32` column.
    pub fn f32(v: Vec<f32>) -> Column {
        Column { data: ColumnValues::F32(Buffer::from_vec(v)), validity: Validity::dense() }
    }

    /// Build an `I32` column (all values present).
    pub fn i32(v: Vec<i32>) -> Column {
        Column { data: ColumnValues::I32(Buffer::from_vec(v)), validity: Validity::dense() }
    }

    /// Build a `Bool` column (all values present).
    pub fn bool(v: Vec<bool>) -> Column {
        Column { data: ColumnValues::Bool(Buffer::from_vec(v)), validity: Validity::dense() }
    }

    /// Build an `I64` column (all values present).
    pub fn i64(v: Vec<i64>) -> Column {
        Column { data: ColumnValues::I64(Buffer::from_vec(v)), validity: Validity::dense() }
    }

    /// Build an `I64` column with an explicit validity (missing-aware).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `v.len()`.
    pub fn i64_with(v: Vec<i64>, validity: Validity) -> Result<Column> {
        Column::i64_masked(v, validity).checked_layout()
    }

    /// Build an `I32` column with an explicit validity.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `v.len()`.
    pub fn i32_with(v: Vec<i32>, validity: Validity) -> Result<Column> {
        Column::i32_masked(v, validity).checked_layout()
    }

    /// Build a `Bool` column with an explicit validity.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `v.len()`.
    pub fn bool_with(v: Vec<bool>, validity: Validity) -> Result<Column> {
        Column::bool_masked(v, validity).checked_layout()
    }

    /// Build a `Str` column (all values present).
    pub fn str(v: Vec<String>) -> Column {
        Column { data: ColumnValues::Str(StrBuffer::from_vec(v)), validity: Validity::dense() }
    }

    /// Build a `Str` column with an explicit validity.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Shape`] if `validity` does not match `v.len()`.
    pub fn str_with(v: Vec<String>, validity: Validity) -> Result<Column> {
        Column::str_masked(v, validity).checked_layout()
    }

    /// Build an `I64` column from optional cells (`None` is `volas.NA`). The validity
    /// is derived from the cells, so the layout always holds.
    pub fn i64_from_options(cells: impl IntoIterator<Item = Option<i64>>) -> Column {
        Self::try_i64_from_options(cells).expect("column values for materialized options")
    }

    /// Build a `Bool` column from optional cells (`None` is `volas.NA`).
    pub fn bool_from_options(cells: impl IntoIterator<Item = Option<bool>>) -> Column {
        Self::try_bool_from_options(cells).expect("column values for materialized options")
    }

    pub(super) fn try_i64_from_options(cells: impl IntoIterator<Item = Option<i64>>) -> Result<Column> {
        let (values, validity) = try_split_options_funded(cells, 0, &MemoryBudget::tracked())?;
        Ok(Column::i64_masked(values, validity))
    }

    pub(super) fn try_bool_from_options(cells: impl IntoIterator<Item = Option<bool>>) -> Result<Column> {
        let (values, validity) = try_split_options_funded(cells, false, &MemoryBudget::tracked())?;
        Ok(Column::bool_masked(values, validity))
    }

    /// This column with every cell where `missing[i]` holds made missing, in the
    /// column's validity bitmap — the one boundary for values that arrive with a separate
    /// missing mask (a NumPy masked array, an interop `(values, mask)` pair). A mask
    /// of another length is a [`VolasError::Shape`] error, never a partial or
    /// out-of-bounds read.
    #[doc(hidden)]
    pub fn with_missing_mask(&self, missing: &[bool]) -> Result<Column> {
        Self::check_missing_mask(self.len(), missing)?;
        self.missing_unless(|i| !missing[i])
    }

    /// The rule [`Column::with_missing_mask`] holds a mask to — one flag a cell — checked
    /// against the `n` cells a column will have before they are read.
    #[doc(hidden)]
    pub fn check_missing_mask(n: usize, missing: &[bool]) -> Result<()> {
        if missing.len() != n {
            return Err(VolasError::Shape(format!(
                "missing mask has {} entries but the column has {n}",
                missing.len()
            )));
        }
        Ok(())
    }

    pub(crate) fn i64_masked(v: Vec<i64>, validity: Validity) -> Column {
        Column { data: ColumnValues::I64(Buffer::from_vec(v)), validity }
    }

    pub(crate) fn i32_masked(v: Vec<i32>, validity: Validity) -> Column {
        Column { data: ColumnValues::I32(Buffer::from_vec(v)), validity }
    }

    pub(crate) fn bool_masked(v: Vec<bool>, validity: Validity) -> Column {
        Column { data: ColumnValues::Bool(Buffer::from_vec(v)), validity }
    }

    pub(crate) fn str_masked(v: Vec<String>, validity: Validity) -> Column {
        Column { data: ColumnValues::Str(StrBuffer::from_vec(v)), validity }
    }

    /// The layout invariant of a nullable column: its validity masks exactly its
    /// values (a dense validity always does). A [`VolasError::Shape`] error names
    /// both lengths — a mask of another length would read past its end or count
    /// missing values the column does not have.
    #[doc(hidden)]
    pub fn check_layout(&self) -> Result<()> {
        let validity = &self.validity;
        if !validity.covers(self.len()) {
            return Err(VolasError::Shape(format!(
                "validity mask covers {} values but the column has {}",
                validity.bitmap().map_or(0, |bitmap| bitmap.len()),
                self.len(),
            )));
        }
        if let ColumnValues::Datetime(values) = &self.data {
            if (0..values.len()).any(|row| validity.is_valid_in_bounds(row) && values[row] == i64::MIN) {
                return Err(VolasError::Overflow("datetime epoch is out of range".into()));
            }
        }
        Ok(())
    }

    /// `self` when its layout holds ([`check_layout`](Self::check_layout)).
    pub(super) fn checked_layout(self) -> Result<Column> {
        self.check_layout().map(|()| self)
    }

    /// Build a `Datetime` column (epoch nanoseconds).
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Overflow`] if any timestamp falls outside the supported datetime range.
    pub fn datetime(values: Vec<i64>) -> Result<Self> {
        Self::datetime_with(values, Validity::dense())
    }
}

/// Split optional cells into values (`placeholder` under a `None`) and the validity
/// they imply — the two always have the same length.
fn try_split_options_funded<T: Clone>(
    cells: impl IntoIterator<Item = Option<T>>,
    placeholder: T,
    budget: &MemoryBudget,
) -> Result<(Vec<T>, Validity)> {
    let cells = cells.into_iter();
    let rows = cells.size_hint().0;
    let mut res = budget.try_reserve(0, "column values")?;
    let mut values = crate::budget::try_alloc_exact_vec::<T>(rows, &mut res, "column values")?;
    let mut valid = crate::budget::try_alloc_exact_vec::<bool>(rows, &mut res, "column validity")?;
    for cell in cells {
        crate::budget::try_push_exact_vec(&mut valid, cell.is_some(), &mut res, "column validity")?;
        crate::budget::try_push_exact_vec(
            &mut values,
            cell.unwrap_or_else(|| placeholder.clone()),
            &mut res,
            "column values",
        )?;
    }
    let validity = Validity::try_from_flags_funded(valid.iter().copied(), &mut res)?;
    drop(valid);
    drop(res);
    Ok((values, validity))
}
