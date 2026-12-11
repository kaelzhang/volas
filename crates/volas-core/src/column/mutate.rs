//! In-place `Column` mutation primitives: append, last-row replacement,
//! row-range writes, and copy-on-write scatter assignment.

use super::*;

impl Column {
    /// Append another column (grows in place past every other view of the buffer
    /// while it has room). A column of the same dtype appends as-is (the live fast
    /// path); another dtype converts to this one through the lossless owner
    /// ([`convert_lossless`](Self::convert_lossless)) — `2.0` into an
    /// int column appends `2`, `2.5` raises — so a frame append agrees with a dict /
    /// row append. A failed conversion leaves `self` unchanged.
    pub fn append(&mut self, other: &Column) -> Result<()> {
        self.append_in_budget(other, &mut MemoryBudget::host_default())
    }

    #[doc(hidden)]
    pub fn append_in_budget(&mut self, other: &Column, budget: &mut MemoryBudget) -> Result<()> {
        if self.dtype() != other.dtype() {
            let mut scope = budget.scope();
            let converted = other
                .convert_lossless(self.dtype(), &mut scope)
                .map_err(|e| self.append_error(other, e))?;
            self.append_same_dtype_in_budget(&converted, &mut scope)?;
            scope.commit();
            return Ok(());
        }
        self.append_same_dtype_in_budget(other, budget)
    }

    fn append_same_dtype_in_budget(&mut self, other: &Column, budget: &mut MemoryBudget) -> Result<()> {
        self.prepare_growth_in_budget(other.len(), Some(other), None, false, budget)?;
        self.append_whole(other.whole());
        self.finish_growth();
        Ok(())
    }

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
        let ctx = format!("cannot append a {} column onto a {} column", other.dtype(), self.dtype());
        match e {
            VolasError::Overflow(why) => VolasError::Overflow(format!("{ctx}: {why}")),
            VolasError::PrecisionLoss(why) => VolasError::PrecisionLoss(format!("{ctx}: {why}")),
            VolasError::InvalidCastValue(why) => VolasError::InvalidCastValue(format!("{ctx}: {why}")),
            VolasError::DType(why) => VolasError::DType(format!("{ctx}: {why}")),
            VolasError::UnsupportedDType(why) => VolasError::UnsupportedDType(format!("{ctx}: {why}")),
            other => other, // preserves VolasError::Memory unchanged
        }
    }

    /// Overwrite the last cell with `src[src_row]` — value and validity — in place: the
    /// row appended under the last row's label replaces it. Another dtype converts
    /// losslessly first, exactly as for [`append`](Self::append). A float write keeps
    /// the column's NaN fact.
    pub fn set_last_from(&mut self, src: &Column, src_row: usize) -> Result<()> {
        src.check_row(src_row)?;
        let n = self.len();
        let Some(last) = n.checked_sub(1) else {
            return Err(VolasError::Shape("no last row to replace".into()));
        };
        if self.dtype() != src.dtype() {
            let cell = src.slice(src_row, src_row + 1)?;
            let converted = cell
                .convert_lossless(self.dtype(), &mut MemoryBudget::host_default())
                .map_err(|e| self.append_error(src, e))?;
            self.prepare_growth(0, Some(&converted), Some(0), true)?;
            self.set_last_from_admitted(last, &converted, 0);
            self.finish_growth();
            return Ok(());
        }
        self.prepare_growth(0, Some(src), Some(src_row), true)?;
        self.set_last_from_admitted(last, src, src_row);
        self.finish_growth();
        Ok(())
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
    pub fn set_last_na(&mut self) -> Result<()> {
        let n = self.len();
        let Some(last) = n.checked_sub(1) else { return Ok(()) };
        self.prepare_growth(0, None, None, true)?;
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

    /// Overwrite rows `[from, from + src.len())` (those inside the column) with
    /// `src`'s values and presence, in place — every dtype, `src` of this column's
    /// dtype (else a [`VolasError::DType`] error). Backs a cached directive's tail
    /// write after a refresh. A `str` tail is rewritten by rebuilding from `from`.
    pub fn write_rows(&mut self, from: usize, src: &Column) -> Result<()> {
        let n = self.len();
        if from > n { return Err(VolasError::Shape("column write start out of bounds".into())); }
        if self.dtype() != src.dtype() {
            return Err(VolasError::DType(format!(
                "cannot write {} rows into a {} column",
                src.dtype(),
                self.dtype()
            )));
        }
        let k = src.len().min(n - from);
        if k == 0 {
            return Ok(());
        }
        let presence = |val: &mut Validity, sv: &Validity| {
            for i in 0..k {
                val.set_in_bounds(from + i, n, sv.is_valid(i));
            }
        };
        if let (ColumnValues::Str(a), ColumnValues::Str(b)) = (&mut self.data, &src.data) {
            let rebuilt = StrBuffer::try_from_slices((0..n).map(|i| {
                if i >= from && i < from + k {
                    b.get(i - from)
                } else {
                    a.get(i)
                }
            }))?;
            self.validity.prepare_scatter(n, from, src.validity.has_nulls())?;
            *a = rebuilt;
            presence(&mut self.validity, &src.validity);
            self.validity.finish_growth();
            return Ok(());
        }
        self.prepare_scatter(from, src.has_missing())?;
        match (&mut self.data, &src.data) {
            (ColumnValues::F64(a), ColumnValues::F64(b)) => a.tail_mut(from)[..k].copy_from_slice(&b[..k]),
            (ColumnValues::F32(a), ColumnValues::F32(b)) => a.tail_mut(from)[..k].copy_from_slice(&b[..k]),
            (ColumnValues::Datetime(a), ColumnValues::Datetime(b)) => a.tail_mut(from)[..k].copy_from_slice(&b[..k]),
            (ColumnValues::I64(a), ColumnValues::I64(b)) => a.tail_mut(from)[..k].copy_from_slice(&b[..k]),
            (ColumnValues::I32(a), ColumnValues::I32(b)) => a.tail_mut(from)[..k].copy_from_slice(&b[..k]),
            (ColumnValues::Bool(a), ColumnValues::Bool(b)) => a.tail_mut(from)[..k].copy_from_slice(&b[..k]),
            _ => unreachable!("dtypes matched above"), // LCOV_EXCL_LINE
        }
        presence(&mut self.validity, &src.validity);
        self.validity.finish_growth();
        Ok(())
    }

    /// `values` as this column stores them: converted to its dtype — the source rule of
    /// [`scatter`](Self::scatter), every error it raises. A numeric column takes a
    /// numeric / bool source through the lossless owner: an int past
    /// float64's exact range, a non-integral float into an int, or a finite value past
    /// float32's range raises — never a rounded or saturated write; a missing source
    /// cell stays missing (`NA`) in the target validity bitmap. A `Str` or `Datetime`
    /// source into a numeric column is refused. A `Bool` / `Str` / `Datetime` column
    /// takes only its own dtype. Any lossless conversion is admitted against `budget`
    /// before allocating.
    pub fn assignable(&self, values: &Column, budget: &mut MemoryBudget) -> Result<Column> {
        let to = self.dtype();
        if to.is_numeric() && matches!(values.dtype(), DType::Utf8 | DType::Datetime) {
            return Err(VolasError::DType(format!(
                "cannot assign {} values into a {} column",
                values.dtype(),
                to
            )));
        }
        let kind = |want: &str| {
            Err(VolasError::DType(match want {
                "bool" => format!("expected a bool column, got {}", values.dtype()),
                _ => format!("cannot select a {} column as {want}", values.dtype()),
            }))
        };
        match (&self.data, &values.data) {
            (ColumnValues::Bool(_), ColumnValues::Bool(_))
            | (ColumnValues::Str(_), ColumnValues::Str(_))
            | (ColumnValues::Datetime(_), ColumnValues::Datetime(_)) => Ok(values.clone()),
            (ColumnValues::Bool(_), _) => kind("bool"),
            (ColumnValues::Str(_), _) => kind("str"),
            (ColumnValues::Datetime(_), _) => kind("datetime"),
            _ => values.convert_lossless(to, budget),
        }
    }

    /// Scatter `values` into `self` at `positions`, in place — **the single assignment
    /// primitive** behind every surface (`df.loc / iloc / at / iat = `, Series
    /// setitem, and boolean-mask assignment; a scalar write passes a length-1
    /// `values`, which broadcasts). It **keeps `self`'s dtype** and updates its
    /// validity: each written position takes the source's presence, every other
    /// position keeps its own. The dtype rules are [`assignable`](Self::assignable)'s:
    /// - a float target absorbs any numeric source (missing cells stay `NA` in the
    ///   validity bitmap; present `NaN` stays a present float value);
    /// - an int target stays int — a present integral value is stored, a missing
    ///   (`NA`) source marks the cell `NA` in the validity bitmap, a present `NaN`
    ///   raises `InvalidCastValue`, and a present non-integral value raises
    ///   `PrecisionLoss`;
    /// - a `Bool` / `Str` / `Datetime` target requires a matching-kind source (else
    ///   a `DType` error); a missing source marks the cell `NA` (`NaT` for datetime).
    ///
    /// All or nothing: the source is converted before the first write, so an error
    /// leaves the column unchanged. The write costs O(positions) when no other view
    /// can read the written rows (else the buffer is copied once, copy-on-write); a float column keeps its
    /// NaN fact. A `str` column rebuilds its contiguous bytes.
    ///
    /// Positions and source length are checked before conversion or the first write.
    pub fn scatter(&mut self, positions: &[usize], values: &Column) -> Result<()> {
        if positions.iter().any(|&position| position >= self.len()) {
            return Err(VolasError::Shape("Series assignment position out of bounds".into()));
        }
        if values.len() != 1 && values.len() != positions.len() {
            return Err(VolasError::Shape("Series assignment values length != selected rows".into()));
        }
        let src = self.assignable(values, &mut MemoryBudget::host_default())?;
        self.scatter_assignable(positions, &src)
    }

    /// [`scatter`](Self::scatter) on a copy, returned (tests compare whole columns).
    #[cfg(test)]
    pub(crate) fn scattered(&self, positions: &[usize], values: &Column) -> Result<Column> {
        let mut out = self.clone();
        out.scatter(positions, values)?;
        Ok(out)
    }

    /// [`scatter`](Self::scatter) of a source already of this column's dtype (from
    /// [`assignable`](Self::assignable)). A later repeat of a position wins, as a
    /// sequence of single writes would. String scatter admits the rebuilt byte count
    /// before allocating, leaving `self` unchanged on refusal.
    pub(crate) fn scatter_assignable(&mut self, positions: &[usize], src: &Column) -> Result<()> {
        if let (ColumnValues::Str(v), ColumnValues::Str(s)) = (&self.data, &src.data) {
            if positions.is_empty() {
                return Ok(());
            }
            let (rebuilt, next_val) = scatter_str(v, &self.validity, positions, s, &src.validity)?;
            *self = Column { data: ColumnValues::Str(rebuilt), validity: next_val };
            return Ok(());
        }
        if let Some(from) = positions.iter().copied().min() {
            self.prepare_scatter(from, src.has_missing())?;
            self.scatter_fixed(positions, src);
            self.finish_growth();
        }
        Ok(())
    }

    /// In-place scatter for fixed-width columns whose source already matches `self`'s
    /// dtype (infallible once admitted).
    pub(crate) fn scatter_fixed(&mut self, positions: &[usize], src: &Column) {
        let len = self.len();
        let pick = |k: usize| if src.len() == 1 { 0 } else { k };
        let sv = &src.validity;
        match (&mut self.data, &src.data) {
            (ColumnValues::F64(v), ColumnValues::F64(s)) => {
                v.scatter(positions, |k| {
                    let row = pick(k);
                    if sv.is_valid_in_bounds(row) { s[row] } else { Default::default() }
                });
            }
            (ColumnValues::F32(v), ColumnValues::F32(s)) => {
                v.scatter(positions, |k| {
                    let row = pick(k);
                    if sv.is_valid_in_bounds(row) { s[row] } else { Default::default() }
                });
            }
            (ColumnValues::Datetime(v), ColumnValues::Datetime(s)) => {
                v.write_at(positions, |k| {
                    let row = pick(k);
                    if sv.is_valid_in_bounds(row) { s[row] } else { Default::default() }
                });
            }
            (ColumnValues::I64(v), ColumnValues::I64(s)) => v.write_at(positions, |k| s[pick(k)]),
            (ColumnValues::I32(v), ColumnValues::I32(s)) => v.write_at(positions, |k| s[pick(k)]),
            (ColumnValues::Bool(v), ColumnValues::Bool(s)) => v.write_at(positions, |k| s[pick(k)]),
            _ => unreachable!("an assignable fixed-width source has the column's dtype"), // LCOV_EXCL_LINE
        }
        for (k, &p) in positions.iter().enumerate() {
            self.validity.set_in_bounds(p, len, sv.is_valid(pick(k)));
        }
    }
}

fn scatter_str(
    v: &StrBuffer,
    val: &Validity,
    positions: &[usize],
    s: &StrBuffer,
    sv: &Validity,
) -> Result<(StrBuffer, Validity)> {
    let len = v.len();
    let pick = |k: usize| if s.len() == 1 { 0 } else { k };
    let mut cells: Vec<&str> = crate::reserve_rows(len, "string cells")?;
    cells.extend((0..len).map(|row| if val.is_valid_in_bounds(row) { v.get(row) } else { "" }));
    for (k, &p) in positions.iter().enumerate() {
        let src_i = pick(k);
        cells[p] = if sv.is_valid(src_i) { s.get(src_i) } else { "" };
    }
    // A slice iterator: cloning it to size the payload copies nothing (a
    // `Vec` iterator's clone would copy every cell).
    let rebuilt = StrBuffer::try_from_slices(cells.iter().copied())?;
    drop(cells);
    let mut next_val = val.clone();
    if let Some(from) = positions.iter().copied().min() {
        next_val.prepare_scatter(len, from, sv.has_nulls())?;
    }
    for (k, &p) in positions.iter().enumerate() {
        next_val.set_in_bounds(p, len, sv.is_valid(pick(k)));
    }
    next_val.finish_growth();
    Ok((rebuilt, next_val))
}
