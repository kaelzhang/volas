//! In-place `Column` mutation primitives: append, last-row replacement,
//! row-range writes, and copy-on-write scatter assignment.

use super::*;

impl Column {
    /// Append another column (grows in place past every other view of the buffer
    /// while it has room). A column of the same dtype appends as-is (the live fast
    /// path); another dtype converts to this one through lossless conversion —
    /// `2.0` into an int column appends `2`, `2.5` raises — so a frame append agrees with a dict /
    /// row append. A failed conversion leaves `self` unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if `other` cannot be losslessly converted to `self`'s dtype, or if
    /// growing the column exceeds host physical memory.
    pub fn append(&mut self, other: &Column) -> Result<()> {
        self.append_in_budget(other, &mut MemoryBudget::unbounded())
    }

    #[doc(hidden)]
    pub fn append_in_budget(&mut self, other: &Column, budget: &mut MemoryBudget) -> Result<()> {
        if self.dtype() != other.dtype() {
            let mut scope = budget.scope();
            let converted = other
                .convert_lossless(self.dtype(), scope.budget_mut())
                .map_err(|e| self.append_error(other, e))?;
            self.append_same_dtype_in_budget(&converted, scope.budget_mut())?;
            drop(converted);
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
        if matches!(e, VolasError::Memory(_)) {
            return e;
        }
        let ctx = format!("cannot append a {} column onto a {} column", other.dtype(), self.dtype());
        e.map_message(|why| format!("{ctx}: {why}"))
    }

    /// Overwrite the last cell with `src[src_row]` — value and validity — in place: the
    /// row appended under the last row's label replaces it. Another dtype converts
    /// losslessly first, exactly as for [`append`](Self::append). A float write keeps
    /// the column's NaN fact.
    #[doc(hidden)]
    pub fn set_last_from(&mut self, src: &Column, src_row: usize) -> Result<()> {
        src.check_row(src_row)?;
        let n = self.len();
        let Some(last) = n.checked_sub(1) else {
            return Err(VolasError::Shape("no last row to replace".into()));
        };
        if self.dtype() != src.dtype() {
            let cell = src.slice(src_row, src_row + 1)?;
            let converted = cell
                .convert_lossless(self.dtype(), &mut MemoryBudget::unbounded())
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
    #[doc(hidden)]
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
    #[doc(hidden)]
    pub fn write_rows(&mut self, from: usize, src: &Column, budget: &mut crate::MemoryBudget) -> Result<()> {
        self.write_tail_in_budget(from, src, budget)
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
    #[doc(hidden)]
    pub fn assignable(&self, values: &Column, budget: &mut MemoryBudget) -> Result<Column> {
        let to = self.dtype();
        let from = values.dtype();
        self.check_write_dtype(from)?;
        if to == from {
            Ok(values.clone())
        } else {
            values.convert_lossless(to, budget)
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

    /// Scatter `values` into `self` at `positions`, in place — **the single assignment
    /// primitive** behind every surface (`df.loc / iloc / at / iat = `, Series
    /// setitem, and boolean-mask assignment; a scalar write passes a length-1
    /// `values`, which broadcasts). It **keeps `self`'s dtype** and updates its
    /// validity: each written position takes the source's presence, every other
    /// position keeps its own. The dtype rules are:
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
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Index`] if any position is out of bounds, [`VolasError::Shape`]
    /// if `values.len() != 1 && values.len() != positions.len()`, or an error if `values`
    /// cannot be converted to `self`'s dtype or allocation fails.
    pub fn scatter(&mut self, positions: &[usize], values: &Column) -> Result<()> {
        self.scatter_in_budget(positions, values, &mut MemoryBudget::unbounded())
    }

    #[doc(hidden)]
    pub fn scatter_in_budget(
        &mut self, positions: &[usize], values: &Column, budget: &mut MemoryBudget,
    ) -> Result<()> {
        crate::bounds::check_positions(
            positions.iter().copied(), self.len(), "Series assignment position",
        )?;
        if values.len() != 1 && values.len() != positions.len() {
            return Err(VolasError::Shape("Series assignment values length != selected rows".into()));
        }
        let mut scope = budget.scope();
        let source = self.assignable(values, scope.budget_mut())?;
        let res = self.scatter_assignable(positions, &source, scope.budget_mut());
        if res.is_ok() {
            scope.commit();
        }
        res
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
    /// sequence of single writes would. String scatter admits the rebuilt byte count,
    /// transient cell-slot vector, and validity bitmap copy before allocating, leaving
    /// `self` unchanged on refusal.
    pub(crate) fn scatter_assignable(&mut self, positions: &[usize], src: &Column, budget: &mut MemoryBudget) -> Result<()> {
        if self.dtype() == DType::Utf8 {
            if positions.is_empty() {
                return Ok(());
            }
            let mut scope = budget.scope();
            let writes = std::iter::once((positions, src));
            let (out_bytes, scratch_bytes) = self.text_staging_bytes_and_scratch(writes.clone());
            let rebuilt = {
                let mut sink = scope.pre_reserve(
                    "text cell write views",
                    self.len(),
                    out_bytes.saturating_add(scratch_bytes),
                )?;
                self.stage_text_cells_in(writes, out_bytes, &mut sink)?
            };
            scope.commit();
            *self = rebuilt;
            return Ok(());
        }
        if let Some(from) = positions.iter().copied().min() {
            let mut scope = budget.scope();
            let staged = {
                let mut sink = scope.sink("staged cell values");
                self.stage_cell_scatter_in(from, src.has_missing(), &mut sink)?
            };
            scope.commit();
            self.install_fixed_scatter(staged);
            self.scatter_fixed(positions, src);
            self.finish_growth();
        }
        Ok(())
    }

    pub(crate) fn text_staging_bytes_and_scratch<'a>(
        &'a self,
        writes: impl Iterator<Item = (&'a [usize], &'a Column)> + Clone,
    ) -> (u128, u128) {
        let ColumnValues::Str(values) = &self.data else {
            return (0, 0);
        };
        let total_rows = writes
            .clone()
            .map(|(r, _)| r.len())
            .fold(0usize, usize::saturating_add);
        let written_len = |src: &Column, i: usize| -> u128 {
            let ColumnValues::Str(s) = &src.data else {
                return 0;
            };
            let idx = if src.len() == 1 { 0 } else { i };
            if src.is_valid_in_bounds(idx) {
                s.get(idx).len() as u128
            } else {
                0
            }
        };
        let any_missing = self.has_missing() || writes.clone().any(|(_, src)| src.has_missing());
        let payload = if total_rows == 1 && !self.has_missing() {
            let (rows, src) = writes
                .into_iter()
                .find(|(r, _)| !r.is_empty())
                .expect("nonempty write");
            let old = values.get(rows[0]).len() as u128;
            let new = written_len(src, 0);
            values
                .slice_payload_bytes(0, self.len())
                .saturating_sub(old)
                .saturating_add(new)
        } else if (self.len() as u128).saturating_mul(total_rows as u128) <= 4096 {
            let mut sum = 0u128;
            for row in 0..self.len() {
                let mut cell = if self.is_valid_in_bounds(row) {
                    values.get(row).len() as u128
                } else {
                    0
                };
                for (rows, src) in writes.clone() {
                    for (i, &r) in rows.iter().enumerate() {
                        if r == row {
                            cell = written_len(src, i);
                        }
                    }
                }
                sum = sum.saturating_add(cell);
            }
            sum
        } else {
            writes
                .flat_map(|(rows, src)| (0..rows.len()).map(move |i| written_len(src, i)))
                .max()
                .unwrap_or(0)
        };
        let payload_usize = usize::try_from(payload).unwrap_or(usize::MAX);
        let val_bytes = if any_missing {
            crate::materialization::validity_bytes(self.len())
        } else {
            0
        };
        let out_bytes = crate::materialization::utf8_buffer_bytes(self.len(), payload_usize)
            .saturating_add(val_bytes);
        let scratch_bytes = crate::materialization::vec_bytes::<(&str, bool)>(self.len());
        (out_bytes, scratch_bytes)
    }

    pub(crate) fn stage_text_cells_in<'a>(
        &'a self,
        writes: impl Iterator<Item = (&'a [usize], &'a Column)>,
        pre_reserved_out: u128,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let ColumnValues::Str(values) = &self.data else { unreachable!("text scatter") };
        let mut cells = {
            let mut view_sink = sink.with_role("text cell write views");
            let mut v = view_sink.vec::<(&str, bool)>(self.len())?;
            for row in 0..self.len() {
                let valid = self.is_valid_in_bounds(row);
                v.push_reserved((if valid { values.get(row) } else { "" }, valid));
            }
            v
        };
        for (rows, source) in writes {
            let ColumnValues::Str(values) = &source.data else { unreachable!("checked text source") };
            for (i, &row) in rows.iter().enumerate() {
                let i = if source.len() == 1 { 0 } else { i };
                let valid = source.is_valid_in_bounds(i);
                cells.as_mut_slice()[row] = (if valid { values.get(i) } else { "" }, valid);
            }
        }
        let slice = cells.as_slice();
        let bytes = slice
            .iter()
            .try_fold(0usize, |total, (text, _)| total.checked_add(text.len()))
            .ok_or_else(|| crate::materialization::capacity_overflow("string bytes"))?;
        let mut seen_valid = false;
        let mut needs_packed_validity = false;
        for &(_, valid) in slice {
            if valid {
                seen_valid = true;
            } else if seen_valid {
                needs_packed_validity = true;
                break;
            }
        }
        let exact_out = crate::materialization::utf8_buffer_bytes(self.len(), bytes).saturating_add(
            if needs_packed_validity {
                crate::materialization::validity_bytes(self.len())
            } else {
                0
            },
        );
        if exact_out > pre_reserved_out && sink.remaining_credit().is_some() {
            let mut ext_sink = sink.with_role("string bytes");
            ext_sink.extend_credit(self.len(), exact_out - pre_reserved_out)?;
        }
        let off_cap = self
            .len()
            .checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        let mut offsets = {
            let mut off_sink = sink.with_role("string offsets");
            let mut v = off_sink.vec::<i64>(off_cap)?;
            v.push_reserved(0);
            v
        };
        let mut data = {
            let mut data_sink = sink.with_role("string bytes");
            data_sink.vec::<u8>(bytes)?
        };
        for &(text, _) in cells.as_slice() {
            let start = data.len();
            data.resize_within_capacity(start + text.len(), 0);
            data.as_mut_slice()[start..].copy_from_slice(text.as_bytes());
            let end = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
            offsets.push_reserved(end);
        }
        let strings = StrBuffer::from_admitted_parts_in(offsets, data, sink)?;
        let mut vb = sink.validity(self.len())?;
        vb.extend(cells.as_slice().iter().map(|&(_, valid)| valid))?;
        let validity = vb.finish()?;
        sink.reclaim_scratch(cells)?;
        Ok(Column { data: ColumnValues::Str(strings), validity })
    }

    pub(crate) fn stage_cell_scatter_in(
        &self,
        from: usize,
        missing: bool,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<(Option<Column>, Option<Validity>)> {
        fn copy_in<T: crate::Element>(
            values: &Buffer<T>,
            sink: &mut crate::AllocSink<'_, '_>,
        ) -> Result<Buffer<T>> {
            let mut cell_sink = sink.with_role("staged cell values");
            let mut output = cell_sink.vec::<T>(values.len())?;
            output.try_extend_from_slice(values.as_slice(), &mut cell_sink)?;
            cell_sink.buffer(output)
        }
        let (values, validity) = self.scatter_staging_bytes(from, missing)?;
        let data = if values == 0 {
            None
        } else {
            let data = match &self.data {
                ColumnValues::F64(v) => ColumnValues::F64(copy_in(v, sink)?),
                ColumnValues::F32(v) => ColumnValues::F32(copy_in(v, sink)?),
                ColumnValues::I64(v) => ColumnValues::I64(copy_in(v, sink)?),
                ColumnValues::I32(v) => ColumnValues::I32(copy_in(v, sink)?),
                ColumnValues::Bool(v) => ColumnValues::Bool(copy_in(v, sink)?),
                ColumnValues::Datetime(v) => ColumnValues::Datetime(copy_in(v, sink)?),
                ColumnValues::Str(_) => unreachable!("fixed-width scatter"),
            };
            Some(Column { data, validity: Validity::dense() })
        };
        let validity = if validity == 0 {
            None
        } else {
            let mut val_sink = sink.with_role("staged cell values");
            Some(Validity::from_flags_in(
                (0..self.len()).map(|row| self.is_valid_in_bounds(row)),
                true,
                &mut val_sink,
            )?)
        };
        Ok((data, validity))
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
