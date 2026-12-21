//! Building a `Column`: the dense constructors, the missing-aware ones (checked
//! against the layout invariant, or derived from optional cells so it always holds),
//! and the one boundary for values that arrive with a separate missing mask.

use super::*;

impl Column {
    /// Broadcast the first cell, retaining its exact dtype and missingness,
    /// funding all output allocations from `sink`.
    #[doc(hidden)]
    pub fn repeat_first_in(&self, len: usize, sink: &mut crate::AllocSink<'_, '_>) -> Result<Self> {
        crate::admit_rows(len)?;
        if self.is_empty() {
            return Err(VolasError::Index("cannot repeat a cell from an empty column".into()));
        }
        if !self.is_valid(0) {
            return Column::na_of_in(self.dtype(), len, sink);
        }
        let mut val_sink = sink.with_role("broadcast values");
        macro_rules! repeat_buf {
            ($buf:ident, $ctor:expr) => {{
                let mut out = val_sink.vec(len)?;
                out.resize_within_capacity(len, $buf[0]);
                let buf = val_sink.buffer(out)?;
                $ctor(buf)
            }};
        }
        let col = match &self.data {
            ColumnValues::F64(v) => repeat_buf!(v, |b| Ok(Column { data: ColumnValues::F64(b), validity: Validity::dense() })),
            ColumnValues::F32(v) => repeat_buf!(v, |b| Ok(Column { data: ColumnValues::F32(b), validity: Validity::dense() })),
            ColumnValues::Datetime(v) => repeat_buf!(v, |b| Column::from_datetime_buffer(b, Validity::dense())),
            ColumnValues::I64(v) => repeat_buf!(v, |b| Ok(Column { data: ColumnValues::I64(b), validity: Validity::dense() })),
            ColumnValues::I32(v) => repeat_buf!(v, |b| Ok(Column { data: ColumnValues::I32(b), validity: Validity::dense() })),
            ColumnValues::Bool(v) => repeat_buf!(v, |b| Ok(Column { data: ColumnValues::Bool(b), validity: Validity::dense() })),
            ColumnValues::Str(v) => {
                let cell = v.get(0);
                let payload = cell
                    .len()
                    .checked_mul(len)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string bytes"))?;
                let values = StrBuffer::build_in(len, payload, (0..len).map(|_| Ok(cell)), &mut val_sink)?;
                Ok(Column { data: ColumnValues::Str(values), validity: Validity::dense() })
            }
        }?;
        drop(val_sink);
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
        let (values, validity) = try_split_options_in(cells, 0, &mut MemoryBudget::tracked())?;
        Ok(Column::i64_masked(values, validity))
    }

    pub(super) fn try_bool_from_options(cells: impl IntoIterator<Item = Option<bool>>) -> Result<Column> {
        let (values, validity) = try_split_options_in(cells, false, &mut MemoryBudget::tracked())?;
        Ok(Column::bool_masked(values, validity))
    }

    /// Build a `Str` column from optional cells (`None` is `volas.NA`), funded on `budget`.
    #[doc(hidden)]
    pub fn str_from_options_in_budget(
        cells: impl IntoIterator<Item = Option<String>>,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        let out = {
            let mut sink = scope.sink("string column");
            Self::str_from_options_in(cells, &mut sink)?
        };
        scope.commit();
        Ok(out)
    }

    /// Build a `Str` column from optional cells (`None` is `volas.NA`), funded from `sink`.
    #[doc(hidden)]
    pub fn str_from_options_in(
        cells: impl IntoIterator<Item = Option<String>>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let cells = cells.into_iter();
        let hint = cells.size_hint().0;
        let mut offsets = sink.with_role("string offsets").vec::<i64>(hint.saturating_add(1))?;
        offsets.try_push(0, &mut sink.with_role("string offsets"))?;
        let mut data = sink.with_role("string bytes").vec::<u8>(0)?;
        let mut flags = sink.with_role("column validity").vec::<bool>(hint)?;
        for cell in cells {
            match cell {
                Some(s) => {
                    flags.try_push(true, &mut sink.with_role("column validity"))?;
                    data.try_extend_from_slice(s.as_bytes(), &mut sink.with_role("string bytes"))?;
                }
                None => {
                    flags.try_push(false, &mut sink.with_role("column validity"))?;
                }
            }
            let off = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
            offsets.try_push(off, &mut sink.with_role("string offsets"))?;
        }
        let validity = Validity::from_flags_in(flags.as_slice().iter().copied(), false, sink)?;
        drop(flags);
        let strbuf = StrBuffer::from_admitted_parts_in(offsets, data, sink)?;
        Ok(Column { data: ColumnValues::Str(strbuf), validity })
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
    /// An all-missing column of `dtype` with `len` rows, admitted against `budget`.
    #[doc(hidden)]
    pub fn na_of_in_budget(dtype: DType, len: usize, budget: &mut MemoryBudget) -> Result<Column> {
        use crate::materialization::{AllocPlan, BufferLayout, Utf8BufferLayout};
        let mut plan = AllocPlan::empty();
        let mut scope = budget.scope();
        let col = match dtype {
            DType::F64 => {
                let tok = plan.output(BufferLayout::<f64>::new(len))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                b.resize(len, 0.0);
                Column { data: ColumnValues::F64(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
            DType::F32 => {
                let tok = plan.output(BufferLayout::<f32>::new(len))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                b.resize(len, 0.0);
                Column { data: ColumnValues::F32(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
            DType::I64 => {
                let tok = plan.output(BufferLayout::<i64>::new(len))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                b.resize(len, 0);
                Column { data: ColumnValues::I64(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
            DType::I32 => {
                let tok = plan.output(BufferLayout::<i32>::new(len))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                b.resize(len, 0);
                Column { data: ColumnValues::I32(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
            DType::Bool => {
                let tok = plan.output(BufferLayout::<bool>::new(len))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                b.resize(len, false);
                Column { data: ColumnValues::Bool(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
            DType::Datetime => {
                let tok = plan.output(BufferLayout::<i64>::new(len))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                b.resize(len, 0);
                Column { data: ColumnValues::Datetime(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
            DType::Utf8 => {
                let tok = plan.output(Utf8BufferLayout::new(len, 0))?;
                let funded = plan.fund(&mut scope, "missing column values", len)?;
                let mut b = funded.alloc(tok)?;
                for _ in 0..len {
                    b.push_empty()?;
                }
                Column { data: ColumnValues::Str(b.finish()?), validity: Validity::missing_prefix(len, len) }
            }
        };
        scope.commit();
        Ok(col)
    }

    #[doc(hidden)]
    pub fn na_of_in(
        dtype: DType,
        len: usize,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        use crate::materialization::{AllocLayout as _, BufferLayout, Utf8BufferLayout};
        let mut val_sink = sink.with_role("missing column values");
        macro_rules! fill {
            ($ty:ty, $value:expr) => {{
                let mut builder = BufferLayout::<$ty>::new(len).allocate(&mut val_sink)?;
                builder.resize(len, $value);
                builder.finish()?
            }};
        }
        let data = match dtype {
            DType::F64 => ColumnValues::F64(fill!(f64, 0.0f64)),
            DType::F32 => ColumnValues::F32(fill!(f32, 0.0f32)),
            DType::I64 => ColumnValues::I64(fill!(i64, 0i64)),
            DType::I32 => ColumnValues::I32(fill!(i32, 0i32)),
            DType::Bool => ColumnValues::Bool(fill!(bool, false)),
            DType::Datetime => ColumnValues::Datetime(fill!(i64, 0i64)),
            DType::Utf8 => {
                let mut builder = Utf8BufferLayout::new(len, 0).allocate(&mut val_sink)?;
                for _ in 0..len {
                    builder.push_empty()?;
                }
                ColumnValues::Str(builder.finish()?)
            }
        };
        drop(val_sink);
        Ok(Column { data, validity: Validity::missing_prefix(len, len) })
    }

}

/// Split optional cells into values (`placeholder` under a `None`) and the validity
/// they imply — the two always have the same length.
fn try_split_options_in<T>(
    cells: impl IntoIterator<Item = Option<T>>,
    placeholder: T,
    budget: &mut MemoryBudget,
) -> Result<(Vec<T>, Validity)>
where
    T: Clone,
{
    let cells = cells.into_iter();
    let rows = cells.size_hint().0;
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
