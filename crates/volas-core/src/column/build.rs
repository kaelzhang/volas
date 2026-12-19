//! Building a `Column`: the dense constructors, the missing-aware ones (checked
//! against the layout invariant, or derived from optional cells so it always holds),
//! and the one boundary for values that arrive with a separate missing mask.

use super::*;

impl Column {
    /// Broadcast the first cell, retaining its exact dtype and missingness.
    #[doc(hidden)]
    pub fn repeat_first(&self, count: usize) -> Result<Column> {
        crate::admit_rows(count)?;
        if self.is_empty() {
            return Err(VolasError::Index("cannot repeat a cell from an empty column".into()));
        }
        if !self.is_valid(0) {
            return Column::na_of(self.dtype(), count);
        }
        let mut budget = MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let mut sink = scope.sink("broadcast values");
        macro_rules! values {
            ($buf:ident) => {{
                let mut out = sink.vec(count)?;
                for _ in 0..count {
                    out.try_push($buf[0], &mut sink)?;
                }
                out.into_parts().0
            }};
        }
        let col = match &self.data {
            ColumnValues::F64(v) => Column::f64(values!(v)),
            ColumnValues::F32(v) => Column::f32(values!(v)),
            ColumnValues::Datetime(v) => Column::datetime(values!(v))?,
            ColumnValues::I64(v) => Column::i64(values!(v)),
            ColumnValues::I32(v) => Column::i32(values!(v)),
            ColumnValues::Bool(v) => Column::bool(values!(v)),
            ColumnValues::Str(v) => {
                let values = StrBuffer::repeat(v.get(0), count)?;
                Column { data: ColumnValues::Str(values), validity: Validity::dense() }
            }
        };
        drop(sink);
        scope.commit();
        Ok(col)
    }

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
        let (values, validity) = try_split_options(cells, 0)?;
        Ok(Column::i64_masked(values, validity))
    }

    pub(super) fn try_bool_from_options(cells: impl IntoIterator<Item = Option<bool>>) -> Result<Column> {
        let (values, validity) = try_split_options(cells, false)?;
        Ok(Column::bool_masked(values, validity))
    }

    /// Build a `Str` column from optional cells (`None` is `volas.NA`).
    pub fn str_from_options(cells: impl IntoIterator<Item = Option<String>>) -> Column {
        let cells = cells.into_iter();
        let mut builder = crate::StrBufferBuilder::with_capacity(cells.size_hint().0);
        let mut budget = MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let mut sink = scope.sink("column validity");
        let mut valid = sink.vec::<bool>(cells.size_hint().0)
            .expect("validity buffer for materialized values");
        for cell in cells {
            match cell {
                Some(s) => {
                    valid.try_push(true, &mut sink).expect("validity buffer for materialized values");
                    builder.push(&s);
                }
                None => {
                    valid.try_push(false, &mut sink).expect("validity buffer for materialized values");
                    builder.push("");
                }
            }
        }
        drop(sink);
        scope.commit();
        let valid = valid.into_parts().0;
        let validity = Validity::from_valid_iter(valid.len(), valid).expect("validity bitmap for materialized values");
        Column { data: ColumnValues::Str(builder.finish()), validity }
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

    // The crate's own kernels derive each validity from the values they build (the
    // same length by construction), so they assemble the column directly; every
    // column a frame receives is checked again by `DataFrame::new`.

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

    /// An all-missing column of `dtype` with `len` rows — the dtype-preserving
    /// default `other` for `where` / `mask` (so a kept value stays in its dtype
    /// and a replaced one becomes NA, never an f64-funnel NaN). Admitted against
    /// host physical memory before allocating values or validity.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Overflow`] if the column layout cannot be represented
    /// or [`VolasError::Memory`] if it exceeds host physical memory.
    pub fn na_of(dtype: DType, len: usize) -> Result<Self> {
        Self::na_of_in_budget(dtype, len, &mut crate::MemoryBudget::unbounded())
    }

    pub(crate) fn na_of_in_budget(dtype: DType, len: usize, budget: &mut MemoryBudget) -> Result<Column> {
        use crate::materialization::{buffer_bytes, capacity_overflow, utf8_buffer_bytes};
        let value_bytes = match dtype {
            DType::Utf8 => len.checked_add(1).and_then(|n| n.checked_mul(8)),
            DType::F64 | DType::I64 | DType::Datetime => len.checked_mul(8),
            DType::F32 | DType::I32 => len.checked_mul(4),
            DType::Bool => Some(len),
        }
        .ok_or_else(|| capacity_overflow("missing column values"))?;
        let val_words_bytes = crate::validity::words_for(len)
            .checked_mul(8)
            .ok_or_else(|| capacity_overflow("missing column values"))?;
        value_bytes
            .checked_add(val_words_bytes)
            .ok_or_else(|| capacity_overflow("missing column values"))?;
        let peak = match dtype {
            DType::Utf8 => utf8_buffer_bytes(len, 0),
            DType::F64 => buffer_bytes::<f64>(len),
            DType::F32 => buffer_bytes::<f32>(len),
            DType::I64 | DType::Datetime => buffer_bytes::<i64>(len),
            DType::I32 => buffer_bytes::<i32>(len),
            DType::Bool => buffer_bytes::<bool>(len),
        };
        let mut scope = budget.scope();
        let mut sink = scope.pre_reserve("missing column values", len, peak)?;
        let out = Self::na_of_in(dtype, len, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    pub(crate) fn na_of_in(
        dtype: DType,
        len: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let mut val_sink = sink.with_role("missing column values");
        macro_rules! fill {
            ($value:expr) => {{
                let mut values = val_sink.vec(len)?;
                values.resize_within_capacity(len, $value);
                val_sink.buffer(values)?
            }};
        }
        let data = match dtype {
            DType::F64 => ColumnValues::F64(fill!(0.0f64)),
            DType::F32 => ColumnValues::F32(fill!(0.0f32)),
            DType::I64 => ColumnValues::I64(fill!(0i64)),
            DType::I32 => ColumnValues::I32(fill!(0i32)),
            DType::Bool => ColumnValues::Bool(fill!(false)),
            DType::Datetime => ColumnValues::Datetime(fill!(0i64)),
            DType::Utf8 => {
                let off_cap = len
                    .checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
                let mut off_sink = val_sink.with_role("string offsets");
                let mut offsets = off_sink.vec::<i64>(off_cap)?;
                offsets.resize_within_capacity(off_cap, 0);
                let offsets_buf = off_sink.buffer(offsets)?;
                drop(off_sink);
                let data = val_sink.vec::<u8>(0)?;
                let data_buf = val_sink.buffer(data)?;
                drop(val_sink);
                let validity = Validity::missing_prefix(len, len);
                let strbuf = StrBuffer::try_from_buffers(offsets_buf, data_buf, &validity)?;
                return Ok(Column { data: ColumnValues::Str(strbuf), validity });
            }
        };
        drop(val_sink);
        Ok(Column { data, validity: Validity::missing_prefix(len, len) })
    }

}

/// Split optional cells into values (`placeholder` under a `None`) and the validity
/// they imply — the two always have the same length.
fn try_split_options<T>(cells: impl IntoIterator<Item = Option<T>>, placeholder: T) -> Result<(Vec<T>, Validity)>
where
    T: Clone,
{
    let cells = cells.into_iter();
    let rows = cells.size_hint().0;
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut sink = scope.sink("column values");
    let mut values = sink.vec::<T>(rows)?;
    let mut valid = sink.with_role("column validity").vec::<bool>(rows)?;
    for cell in cells {
        {
            let mut flag_sink = sink.with_role("column validity");
            valid.try_push(cell.is_some(), &mut flag_sink)?;
            drop(flag_sink);
        }
        values.try_push(cell.unwrap_or_else(|| placeholder.clone()), &mut sink)?;
    }
    drop(sink);
    scope.commit();
    let values = values.into_parts().0;
    let valid = valid.into_parts().0;
    let validity = Validity::from_valid_iter(values.len(), valid)?;
    Ok((values, validity))
}
