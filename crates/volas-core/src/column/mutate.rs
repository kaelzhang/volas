//! In-place `Column` mutation primitives: append, last-row replacement,
//! and fixed-width scatter assignment.

use super::*;

impl Column {
    /// Commit the already admitted suffix without materializing columns or labels.
    pub(crate) fn whole(&self) -> WholeColumn<'_> { WholeColumn(self) }

    pub(crate) fn append_whole(&mut self, source: WholeColumn<'_>) {
        self.append_from::<0>(source.0)
    }

    #[inline]
    pub(crate) fn append_from<const START: usize>(&mut self, other: &Column) {
        let start = START;
        let (av, bv) = (&mut self.validity, &other.validity);
        match (&mut self.data, &other.data) {
            (ColumnValues::F64(a), ColumnValues::F64(b)) => a.append_nullable(av, b, bv, start),
            (ColumnValues::F32(a), ColumnValues::F32(b)) => a.append_nullable(av, b, bv, start),
            (ColumnValues::Bool(a), ColumnValues::Bool(b)) => {
                append_validity(av, a.len(), bv, start..b.len());
                a.extend_from_slice(&b[start..]);
            }
            (ColumnValues::I64(a), ColumnValues::I64(b)) => {
                append_validity(av, a.len(), bv, start..b.len());
                a.extend_from_slice(&b[start..]);
            }
            (ColumnValues::I32(a), ColumnValues::I32(b)) => {
                append_validity(av, a.len(), bv, start..b.len());
                a.extend_from_slice(&b[start..]);
            }
            (ColumnValues::Str(a), ColumnValues::Str(b)) => {
                append_validity(av, a.len(), bv, start..b.len());
                a.extend(b.iter().skip(start));
            }
            (ColumnValues::Datetime(a), ColumnValues::Datetime(b)) => {
                append_validity(av, a.len(), bv, start..b.len());
                a.extend_from_slice(&b[start..]);
            }
            _ => unreachable!("dtypes matched above"), // LCOV_EXCL_LINE
        }
    }

    /// The error of appending `other`'s values that this column's dtype cannot hold
    /// losslessly: the conversion's own kind (`DType` / `PrecisionLoss` / `InvalidCastValue`
    /// / `Overflow`), naming both dtypes while passing `Memory` through unchanged.
    #[cold]
    pub(in crate::column) fn append_error(&self, other: &Column, e: VolasError) -> VolasError {
        if matches!(e, VolasError::Memory(_)) {
            return e;
        }
        let ctx = format!("cannot append a {} column onto a {} column", other.dtype(), self.dtype());
        e.map_message(|why| format!("{ctx}: {why}"))
    }

    /// Commit a last cell whose shape and dtype were admitted by this owner or
    /// the opaque frame write plan. Safe Rust bounds checks and mask writes stay.
    #[inline]
    pub(crate) fn set_last_from_admitted(&mut self, last: usize, src: &Column, src_row: usize) {
        let n = last + 1;
        let valid = src.validity.is_valid_in_bounds(src_row);
        match (&mut self.data, &src.data) {
            (ColumnValues::F64(a), ColumnValues::F64(b)) => {
                a.set(last, if valid { b[src_row] } else { Default::default() });
            }
            (ColumnValues::F32(a), ColumnValues::F32(b)) => {
                a.set(last, if valid { b[src_row] } else { Default::default() });
            }
            (ColumnValues::Datetime(a), ColumnValues::Datetime(b)) => {
                a.put(last, if valid { b[src_row] } else { Default::default() });
            }
            (ColumnValues::Bool(a), ColumnValues::Bool(b)) => a.put(last, b[src_row]),
            (ColumnValues::I64(a), ColumnValues::I64(b)) => a.put(last, b[src_row]),
            (ColumnValues::I32(a), ColumnValues::I32(b)) => a.put(last, b[src_row]),
            (ColumnValues::Str(a), ColumnValues::Str(b)) => {
                a.set_last(if valid { b.get(src_row) } else { "" });
            }
            _ => unreachable!("dtypes matched at admission"), // LCOV_EXCL_LINE
        }
        self.validity.set_in_bounds(last, n, valid);
    }

    /// Mark the last cell missing after admitting the validity change.
    #[doc(hidden)]
    pub fn set_last_na(&mut self) -> Result<()> {
        let n = self.len();
        let Some(last) = n.checked_sub(1) else { return Ok(()) };
        self.prepare_growth_funded(0, None, None, true, &MemoryBudget::tracked())?;
        self.set_last_na_admitted(last);
        self.finish_growth();
        Ok(())
    }

    /// Commit a missing last cell after the frame/column shape admission.
    #[inline]
    pub(crate) fn set_last_na_admitted(&mut self, last: usize) {
        let n = last + 1;
        if let ColumnValues::Str(a) = &mut self.data {
            a.set_last("");
        }
        self.validity.set_in_bounds(last, n, false);
    }

    /// Append `len` missing cells to previously admitted storage.
    pub(crate) fn append_na(&mut self, len: usize) {
        let old = self.len();
        let val = &mut self.validity;
        match &mut self.data {
            ColumnValues::F64(v) => v.append_nulls(val, 0.0, len),
            ColumnValues::F32(v) => v.append_nulls(val, 0.0, len),
            ColumnValues::Datetime(v) => {
                val.extend_missing(old, len);
                v.extend_repeated(0, len);
            }
            ColumnValues::I64(v) => {
                val.extend_missing(old, len);
                v.extend_repeated(0, len);
            }
            ColumnValues::I32(v) => {
                val.extend_missing(old, len);
                v.extend_repeated(0, len);
            }
            ColumnValues::Bool(v) => {
                val.extend_missing(old, len);
                v.extend_repeated(false, len);
            }
            ColumnValues::Str(v) => {
                val.extend_missing(old, len);
                v.extend((0..len).map(|_| ""));
            }
        }
    }

    pub(crate) fn check_write_dtype(&self, from: DType) -> Result<()> {
        let to = self.dtype();
        if to.accepts_write_from(from) {
            return Ok(());
        }
        Err(VolasError::DType(match to {
            DType::Bool => format!("expected a bool column, got {from}"),
            DType::Utf8 => format!("cannot select a {from} column as str"),
            DType::Datetime => format!("cannot select a {from} column as datetime"),
            _ => format!("cannot assign {from} values into a {to} column"),
        }))
    }

    /// [`scatter_funded`](Self::scatter_funded) on a copy, returned (tests compare whole columns).
    #[cfg(test)]
    pub(crate) fn scattered(&self, positions: &[usize], values: &Column) -> Result<Column> {
        let mut out = self.clone();
        out.scatter_funded(positions, values, &MemoryBudget::tracked())?;
        Ok(out)
    }
}
