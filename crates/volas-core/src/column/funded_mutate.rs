//! AR7 quantized-reservation mutation, NaN handling, linear interpolation,
//! membership probing, and cell replacement kernels on [`Column`].

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, FundedStrBuilder, MemoryBudget as Ar7Budget,
    MemoryReservation, ReservationHashSet,
};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::numeric::{exact_into, ExactTarget, ExactValue};
use crate::validity::{words_for, Validity};
use crate::{CellReplacement, MembershipInput, MembershipValue};

use super::funded::{drop_and_shrink_vec, finish_str_vecs, finish_vec_buffer};
use super::membership::{datetime_text, probe_value, Probe};
use super::pair::check_comparable_dtypes;
use super::{CellKey, Column, ColumnValues};

fn set_bit(words: &mut [u64], idx: usize, valid: bool) {
    let word = idx / 64;
    let mask = 1u64 << (idx % 64);
    if valid {
        words[word] |= mask;
    } else {
        words[word] &= !mask;
    }
}

fn finish_words_validity(
    words: Vec<u64>,
    len: usize,
    res: &mut MemoryReservation,
) -> Result<Validity> {
    let bytes = (words.capacity() as u128).saturating_mul(8);
    let carved = match res.carve_retained(bytes.min(u64::MAX as u128) as u64, "validity words") {
        Ok(c) => c,
        Err(err) => {
            drop(words);
            res.shrink(bytes.min(u64::MAX as u128) as u64);
            return Err(err);
        }
    };
    Validity::from_words_funded(words, len, carved)
}

impl Column {
    // ── In-place mutations ───────────────────────────────────────────────────

    #[doc(hidden)]
    pub fn append_funded(&mut self, other: &Column, budget: &Ar7Budget) -> Result<()> {
        if self.dtype() != other.dtype() {
            let converted = other
                .convert_lossless_funded(self.dtype(), budget)
                .map_err(|e| self.append_error(other, e))?;
            return self.append_same_dtype_funded(&converted, budget);
        }
        self.append_same_dtype_funded(other, budget)
    }

    fn append_same_dtype_funded(&mut self, other: &Column, budget: &Ar7Budget) -> Result<()> {
        if other.is_empty() {
            return Ok(());
        }
        self.prepare_growth_funded(other.len(), Some(other), None, false, budget)?;
        self.append_whole(other.whole());
        self.finish_growth();
        Ok(())
    }

    #[doc(hidden)]
    pub fn set_last_from_funded(
        &mut self,
        source: &Column,
        row: usize,
        budget: &Ar7Budget,
    ) -> Result<()> {
        source.check_row(row)?;
        let Some(last) = self.len().checked_sub(1) else {
            return Err(VolasError::Shape("no last row to replace".into()));
        };
        if self.dtype() != source.dtype() {
            let mut res = budget.try_reserve(0, "column slice")?;
            let cell = source.slice_funded(row, row + 1, 0, &mut res)?;
            let converted = cell
                .convert_lossless_funded(self.dtype(), budget)
                .map_err(|e| self.append_error(source, e))?;
            self.prepare_growth_funded(0, Some(&converted), Some(0), true, budget)?;
            self.set_last_from_admitted(last, &converted, 0);
            self.finish_growth();
            return Ok(());
        }
        self.prepare_growth_funded(0, Some(source), Some(row), true, budget)?;
        self.set_last_from_admitted(last, source, row);
        self.finish_growth();
        Ok(())
    }

    #[doc(hidden)]
    pub fn write_rows_funded(
        &mut self,
        rows: &[usize],
        source: &Column,
        budget: &Ar7Budget,
    ) -> Result<()> {
        self.scatter_funded(rows, source, budget)
    }

    /// Whether this column has a fixed-width (non-Str) buffer where rows `[from, len)`
    /// are exclusive to this handle (sole owner or `from >= published`), so cells at or
    /// past `from` can be mutated in place without copying.
    #[inline]
    pub(crate) fn can_scatter_fixed_in_place(&self, from: usize) -> bool {
        match &self.data {
            ColumnValues::F64(b) => b.is_exclusive_from(from),
            ColumnValues::F32(b) => b.is_exclusive_from(from),
            ColumnValues::I64(b) | ColumnValues::Datetime(b) => b.is_exclusive_from(from),
            ColumnValues::I32(b) => b.is_exclusive_from(from),
            ColumnValues::Bool(b) => b.is_exclusive_from(from),
            ColumnValues::Str(_) => false,
        }
    }

    /// Overwrite fixed-width cells at `positions` from same-dtype `src` in place
    /// (caller must ensure `self.can_scatter_fixed_in_place(min_row)`, bounds, and matching dtype).
    pub(crate) fn scatter_data_in_place(&mut self, positions: &[usize], src: &Column) {
        let broadcast = src.len() == 1;
        let pick = |k: usize| if broadcast { 0 } else { k };
        let sv = &src.validity;
        let masked = sv.has_nulls();
        match (&mut self.data, &src.data) {
            (ColumnValues::F64(d), ColumnValues::F64(s)) => {
                d.scatter(positions, |k| {
                    let r = pick(k);
                    if !masked || sv.is_valid_in_bounds(r) { s[r] } else { 0.0 }
                });
            }
            (ColumnValues::F32(d), ColumnValues::F32(s)) => {
                d.scatter(positions, |k| {
                    let r = pick(k);
                    if !masked || sv.is_valid_in_bounds(r) { s[r] } else { 0.0 }
                });
            }
            (ColumnValues::Datetime(d), ColumnValues::Datetime(s)) => {
                d.write_at(positions, |k| {
                    let r = pick(k);
                    if !masked || sv.is_valid_in_bounds(r) { s[r] } else { 0 }
                });
            }
            (ColumnValues::I64(d), ColumnValues::I64(s)) => {
                d.write_at(positions, |k| {
                    let r = pick(k);
                    if !masked || sv.is_valid_in_bounds(r) { s[r] } else { 0 }
                });
            }
            (ColumnValues::I32(d), ColumnValues::I32(s)) => {
                d.write_at(positions, |k| {
                    let r = pick(k);
                    if !masked || sv.is_valid_in_bounds(r) { s[r] } else { 0 }
                });
            }
            (ColumnValues::Bool(d), ColumnValues::Bool(s)) => {
                d.write_at(positions, |k| {
                    let r = pick(k);
                    if !masked || sv.is_valid_in_bounds(r) { s[r] } else { false }
                });
            }
            _ => unreachable!("dtypes matched before in-place scatter"),
        }
    }

    /// Coalesce one or more validated `Utf8` cell writes into a single `views`
    /// table so later overwrites supersede earlier ones BEFORE computing final
    /// payload bytes and allocating one `StrBuffer` + `Validity`.
    pub(crate) fn scatter_str_batch_funded(
        &self,
        batch: &[(&[usize], &Column)],
        budget: &Ar7Budget,
    ) -> Result<Column> {
        let ColumnValues::Str(old) = &self.data else {
            unreachable!("scatter_str_batch_funded requires a Utf8 column");
        };
        let len = self.len();
        let mut res = budget.try_reserve(0, "staged cell values")?;
        let mut views =
            try_alloc_exact_vec::<(&str, bool)>(len, &mut res, "text cell write views")?;
        for row in 0..len {
            let valid = self.is_valid_in_bounds(row);
            views.push((if valid { old.get(row) } else { "" }, valid));
        }
        for &(positions, src) in batch {
            let ColumnValues::Str(new_vals) = &src.data else {
                drop_and_shrink_vec(views, &mut res);
                unreachable!("scatter_str_batch_funded requires Utf8 values");
            };
            let broadcast = src.len() == 1;
            for (k, &row) in positions.iter().enumerate() {
                let i = if broadcast { 0 } else { k };
                let valid = src.is_valid_in_bounds(i);
                views[row] = (if valid { new_vals.get(i) } else { "" }, valid);
            }
        }
        let payload = match views
            .iter()
            .try_fold(0usize, |total, (text, _)| total.checked_add(text.len()))
        {
            Some(p) => p,
            None => {
                drop_and_shrink_vec(views, &mut res);
                return Err(capacity_overflow("string bytes"));
            }
        };
        let off_cap = match len.checked_add(1) {
            Some(c) => c,
            None => {
                drop_and_shrink_vec(views, &mut res);
                return Err(capacity_overflow("string offsets"));
            }
        };
        let mut offsets = match try_alloc_exact_vec::<i64>(off_cap, &mut res, "string offsets") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(views, &mut res);
                return Err(err);
            }
        };
        offsets.push(0);
        let mut data = match try_alloc_exact_vec::<u8>(payload, &mut res, "string bytes") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(offsets, &mut res);
                drop_and_shrink_vec(views, &mut res);
                return Err(err);
            }
        };
        for &(text, _) in &views {
            data.extend_from_slice(text.as_bytes());
            match i64::try_from(data.len()) {
                Ok(end) => offsets.push(end),
                Err(_) => {
                    drop_and_shrink_vec(data, &mut res);
                    drop_and_shrink_vec(offsets, &mut res);
                    drop_and_shrink_vec(views, &mut res);
                    return Err(capacity_overflow("string offsets"));
                }
            }
        }
        let strbuf =
            match finish_str_vecs(offsets, data, &mut res, "string offsets", "string bytes") {
                Ok(sb) => sb,
                Err(err) => {
                    drop_and_shrink_vec(views, &mut res);
                    return Err(err);
                }
            };
        let validity =
            match Validity::try_from_flags_funded(views.iter().map(|&(_, v)| v), &mut res) {
                Ok(v) => v,
                Err(err) => {
                    drop_and_shrink_vec(views, &mut res);
                    return Err(err);
                }
            };
        drop_and_shrink_vec(views, &mut res);
        Ok(Column { data: ColumnValues::Str(strbuf), validity })
    }

    /// Exact minimum output bytes (`offsets + final coalesced UTF-8 payload`)
    /// for rebuilding a `Utf8` column under `batch` without allocating the result.
    pub(crate) fn scatter_str_batch_floor_bytes(
        &self,
        batch: &[(&[usize], &Column)],
        budget: &Ar7Budget,
    ) -> Result<u128> {
        let ColumnValues::Str(old) = &self.data else {
            return Ok(0);
        };
        let len = self.len();
        let offsets_bytes = ((len as u128).saturating_add(1)).saturating_mul(8);
        if batch.len() == 1 && batch[0].0.len() == 1 && !self.has_missing() {
            let (positions, src) = batch[0];
            let row = positions[0];
            let ColumnValues::Str(new_vals) = &src.data else {
                unreachable!("dtypes matched before Str floor estimate");
            };
            let new_len = if src.is_valid_in_bounds(0) { new_vals.get(0).len() } else { 0 };
            let old_total = old.buffers().1.len() as u128;
            let old_cell = old.get(row).len() as u128;
            return Ok(offsets_bytes
                .saturating_add(old_total.saturating_sub(old_cell))
                .saturating_add(new_len as u128));
        }
        let mut res = budget.try_reserve(0, "cell write floor")?;
        let mut cell_lens = try_alloc_exact_vec::<usize>(len, &mut res, "cell write floor")?;
        for row in 0..len {
            cell_lens.push(if self.is_valid_in_bounds(row) { old.get(row).len() } else { 0 });
        }
        for &(positions, src) in batch {
            let ColumnValues::Str(new_vals) = &src.data else {
                drop_and_shrink_vec(cell_lens, &mut res);
                unreachable!("dtypes matched before Str floor estimate");
            };
            let broadcast = src.len() == 1;
            for (k, &row) in positions.iter().enumerate() {
                let i = if broadcast { 0 } else { k };
                cell_lens[row] = if src.is_valid_in_bounds(i) { new_vals.get(i).len() } else { 0 };
            }
        }
        let payload: u128 = cell_lens.iter().map(|&l| l as u128).sum();
        drop_and_shrink_vec(cell_lens, &mut res);
        Ok(offsets_bytes.saturating_add(payload))
    }

    /// Copy-on-write batch scatter for fixed-width columns (allocates one data
    /// buffer and at most one validity bitmap for all writes in `batch`).
    pub(crate) fn scatter_fixed_batch_cow_funded(
        &self,
        batch: &[(&[usize], &Column)],
        budget: &Ar7Budget,
    ) -> Result<Column> {
        let len = self.len();
        let mut res = budget.try_reserve(0, "staged cell values")?;
        macro_rules! scatter_fixed {
            ($dst:expr, $ty:ty, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(len, &mut res, "staged cell values")?;
                out.extend_from_slice($dst.as_slice());
                for &(positions, src) in batch {
                    let ColumnValues::$variant(s) = &src.data else {
                        drop_and_shrink_vec(out, &mut res);
                        unreachable!("dtypes matched before fixed batch scatter");
                    };
                    let sv = &src.validity;
                    let masked = sv.has_nulls();
                    let broadcast = src.len() == 1;
                    for (k, &p) in positions.iter().enumerate() {
                        let row = if broadcast { 0 } else { k };
                        out[p] = if !masked || sv.is_valid_in_bounds(row) {
                            s[row]
                        } else {
                            Default::default()
                        };
                    }
                }
                ColumnValues::$variant(finish_vec_buffer(out, &mut res, "staged cell values")?)
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(d) => scatter_fixed!(d, f64, F64),
            ColumnValues::F32(d) => scatter_fixed!(d, f32, F32),
            ColumnValues::Datetime(d) => scatter_fixed!(d, i64, Datetime),
            ColumnValues::I64(d) => scatter_fixed!(d, i64, I64),
            ColumnValues::I32(d) => scatter_fixed!(d, i32, I32),
            ColumnValues::Bool(d) => scatter_fixed!(d, bool, Bool),
            ColumnValues::Str(_) => unreachable!("Str handled by scatter_str_batch_funded"),
        };
        let needs_validity = self.has_missing() || batch.iter().any(|&(_, s)| s.has_missing());
        let validity = if !needs_validity {
            Validity::dense()
        } else {
            let mut words =
                try_alloc_exact_vec::<u64>(words_for(len), &mut res, "validity words")?;
            words.resize(words_for(len), 0);
            for row in 0..len {
                if self.is_valid_in_bounds(row) {
                    set_bit(&mut words, row, true);
                }
            }
            for &(positions, src) in batch {
                let sv = &src.validity;
                let broadcast = src.len() == 1;
                for (k, &p) in positions.iter().enumerate() {
                    let row = if broadcast { 0 } else { k };
                    set_bit(&mut words, p, sv.is_valid_in_bounds(row));
                }
            }
            finish_words_validity(words, len, &mut res)?
        };
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn scatter_funded(
        &mut self,
        positions: &[usize],
        values: &Column,
        budget: &Ar7Budget,
    ) -> Result<()> {
        let len = self.len();
        crate::bounds::check_positions(positions.iter().copied(), len, "Series assignment position")?;
        if values.len() != 1 && values.len() != positions.len() {
            return Err(VolasError::Shape(
                "Series assignment values length != selected rows".into(),
            ));
        }
        self.check_write_dtype(values.dtype())?;
        let converted = if self.dtype() != values.dtype() {
            Some(values.convert_lossless_funded(self.dtype(), budget)?)
        } else {
            None
        };
        let src = converted.as_ref().unwrap_or(values);
        if positions.is_empty() {
            return Ok(());
        }
        if matches!(self.data, ColumnValues::Str(_)) {
            *self = self.scatter_str_batch_funded(&[(positions, src)], budget)?;
            return Ok(());
        }
        let min_row = positions.iter().copied().min().unwrap_or(len);
        if self.can_scatter_fixed_in_place(min_row) {
            if !self.has_missing() && !src.has_missing() {
                self.scatter_data_in_place(positions, src);
                return Ok(());
            }
            if self.validity.is_sole_packed() {
                let sv = &src.validity;
                let broadcast = src.len() == 1;
                self.scatter_data_in_place(positions, src);
                self.validity.scatter_in_place_packed(positions, |k| {
                    sv.is_valid_in_bounds(if broadcast { 0 } else { k })
                });
                return Ok(());
            }
            // Unique data buffer with dense/prefix/shared validity: allocate the new
            // validity bitmap on `budget` first so failure leaves `self` untouched,
            // then mutate the backing buffer in place (preserving `as_ptr()`).
            let mut res = budget.try_reserve(0, "validity words")?;
            let mut words =
                try_alloc_exact_vec::<u64>(words_for(len), &mut res, "validity words")?;
            words.resize(words_for(len), 0);
            for row in 0..len {
                if self.is_valid_in_bounds(row) {
                    set_bit(&mut words, row, true);
                }
            }
            let sv = &src.validity;
            let broadcast = src.len() == 1;
            for (k, &p) in positions.iter().enumerate() {
                let row = if broadcast { 0 } else { k };
                set_bit(&mut words, p, sv.is_valid_in_bounds(row));
            }
            let validity = finish_words_validity(words, len, &mut res)?;
            self.scatter_data_in_place(positions, src);
            self.validity = validity;
            return Ok(());
        }
        *self = self.scatter_fixed_batch_cow_funded(&[(positions, src)], budget)?;
        Ok(())
    }

    // ── NaN transforms & linear interpolation ────────────────────────────────

    #[doc(hidden)]
    pub fn fill_nan_funded(&self, value: f64, budget: &Ar7Budget) -> Result<Column> {
        if !self.dtype().accepts_write_from(DType::F64) {
            return Err(VolasError::DType(format!(
                "cannot replace a {} column with {} values",
                self.dtype(),
                DType::F64
            )));
        }
        if !self.dtype().is_float() || !self.has_nan() {
            let mut out = self.clone();
            out.admit_on(budget, "fill NaN values")?;
            return Ok(out);
        }
        let n = self.len();
        let val = &self.validity;
        let mut res = budget.try_reserve(0, "fill NaN values")?;
        let mut col = match &self.data {
            ColumnValues::F64(v) => {
                let mut out = try_alloc_exact_vec::<f64>(n, &mut res, "fill NaN values")?;
                for i in 0..n {
                    if val.is_valid_in_bounds(i) {
                        out.push(if v[i].is_nan() { value } else { v[i] });
                    } else {
                        out.push(0.0);
                    }
                }
                Column::from_f64_buffer(
                    finish_vec_buffer(out, &mut res, "fill NaN values")?,
                    val.clone(),
                )?
            }
            ColumnValues::F32(v) => {
                let repl = exact_into(ExactValue::Float(value), ExactTarget::F32)?.as_f32();
                let mut out = try_alloc_exact_vec::<f32>(n, &mut res, "fill NaN values")?;
                for i in 0..n {
                    if val.is_valid_in_bounds(i) {
                        out.push(if v[i].is_nan() { repl } else { v[i] });
                    } else {
                        out.push(0.0);
                    }
                }
                Column::from_f32_buffer(
                    finish_vec_buffer(out, &mut res, "fill NaN values")?,
                    val.clone(),
                )?
            }
            _ => unreachable!("float dtype checked above"),
        };
        col.validity.admit_on(budget, "fill NaN values")?;
        Ok(col)
    }

    #[doc(hidden)]
    pub fn drop_nans_funded(&self, budget: &Ar7Budget) -> Result<Column> {
        const ROLE: &str = "drop NaN values";
        if !self.dtype().is_float() || !self.has_nan() {
            let mut out = self.clone();
            out.admit_on(budget, ROLE)?;
            return Ok(out);
        }
        let is_kept = |row: usize| !self.valid_float_at(row).is_some_and(f64::is_nan);
        let rows = (0..self.len()).filter(|&row| is_kept(row)).count();
        let mut res = budget.try_reserve(0, ROLE)?;
        let mut kept = try_alloc_exact_vec::<usize>(rows, &mut res, ROLE)?;
        for row in 0..self.len() {
            if is_kept(row) {
                kept.push(row);
            }
        }
        let result = self.gather_funded(&kept, &mut res);
        drop_and_shrink_vec(kept, &mut res);
        result
    }

    #[doc(hidden)]
    pub fn interpolate_funded_ar7(
        &self,
        limit: Option<usize>,
        budget: &Ar7Budget,
    ) -> Result<Column> {
        let mut res = budget.try_reserve(0, "interpolated column bytes")?;
        self.interpolate_on_res(limit, &mut res, budget)
    }

    pub(crate) fn interpolate_on_res(
        &self,
        limit: Option<usize>,
        res: &mut MemoryReservation,
        budget: &Ar7Budget,
    ) -> Result<Column> {
        const ROLE: &str = "interpolated column bytes";
        self.require_numeric()?;
        self.check_f64_domain("interpolate")?;
        let len = self.len();
        let mut out = try_alloc_exact_vec::<f64>(len, res, ROLE)?;
        for i in 0..len {
            out.push(if self.is_valid_in_bounds(i) { self.get_f64(i) } else { 0.0 });
        }
        let mut words = if self.has_missing() {
            match try_alloc_exact_vec::<u64>(words_for(len), res, "validity words") {
                Ok(mut w) => {
                    w.resize(words_for(len), 0);
                    Some(w)
                }
                Err(err) => {
                    drop_and_shrink_vec(out, res);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let mut spill: Option<volas_numeric::SpillBudget> = None;
        let mut previous: Option<usize> = None;
        for i in 0..len {
            if self.is_valid_in_bounds(i) {
                if let Some(w) = words.as_mut() {
                    set_bit(w, i, true);
                }
                if let Some(left) = previous {
                    let gap = i - left - 1;
                    let fill = limit.map_or(gap, |lim| gap.min(lim));
                    if fill > 0 {
                        // Lazy spill acquisition strictly on first interior gap with fill > 0.
                        let spill_budget = match spill.as_mut() {
                            Some(existing) => existing,
                            None => match budget.try_spill_budget("linear interpolation recovery") {
                                Ok(created) => spill.insert(created),
                                Err(err) => {
                                    if let Some(w) = words {
                                        drop_and_shrink_vec(w, res);
                                    }
                                    drop_and_shrink_vec(out, res);
                                    return Err(err);
                                }
                            },
                        };
                        let (a, b) = (out[left], out[i]);
                        if volas_numeric::quotient::interpolate_linear_gap(
                            a,
                            b,
                            &mut out[left + 1..i],
                            spill_budget,
                        )
                        .is_err()
                        {
                            drop(spill);
                            if let Some(w) = words {
                                drop_and_shrink_vec(w, res);
                            }
                            drop_and_shrink_vec(out, res);
                            return Err(
                                budget.spill_refusal_error("linear interpolation recovery"),
                            );
                        }
                        if fill < gap {
                            out[left + 1 + fill..i].fill(0.0);
                        }
                        if let Some(w) = words.as_mut() {
                            for row in (left + 1)..(left + 1 + fill) {
                                set_bit(w, row, true);
                            }
                        }
                    }
                }
                previous = Some(i);
            }
        }
        drop(spill);

        let validity = match words {
            Some(w) => match finish_words_validity(w, len, res) {
                Ok(v) => v,
                Err(err) => {
                    drop_and_shrink_vec(out, res);
                    return Err(err);
                }
            },
            None => Validity::dense(),
        };
        Column::from_f64_buffer(finish_vec_buffer(out, res, ROLE)?, validity)
    }

    // ── Membership probing ───────────────────────────────────────────────────

    #[doc(hidden)]
    pub fn isin_many_funded<'a>(
        &self,
        input: MembershipInput<'a>,
        budget: &Ar7Budget,
    ) -> Result<Column> {
        let dtype = self.dtype();
        let mut keys =
            ReservationHashSet::<CellKey<'a>>::try_with_capacity(0, budget, "isin membership set")?;
        let mut has_na = false;
        let mut insert_probe = |probe: Probe<'a>| -> Result<()> {
            match probe {
                Probe::Na => {
                    has_na = true;
                    Ok(())
                }
                Probe::Key(key) => {
                    keys.try_insert(key)?;
                    Ok(())
                }
                Probe::Inexact => Ok(()),
            }
        };
        match input {
            MembershipInput::Column(column) => {
                let parse_text = dtype == DType::Datetime && column.dtype() == DType::Utf8;
                if !parse_text {
                    check_comparable_dtypes(dtype, column.dtype())?;
                }
                for row in 0..column.len() {
                    let probe = match column.cell_key(row) {
                        None => Probe::Na,
                        Some(CellKey::Str(text)) if parse_text => datetime_text(text)?,
                        Some(key) => Probe::Key(key.comparable()),
                    };
                    insert_probe(probe)?;
                }
            }
            MembershipInput::Values(values) => {
                for value in values {
                    insert_probe(probe_value(dtype, value)?)?;
                }
            }
            MembershipInput::U64s { values, has_na: input_has_na } => {
                if input_has_na {
                    insert_probe(Probe::Na)?;
                }
                for &value in values {
                    insert_probe(probe_value(dtype, &MembershipValue::U64(value))?)?;
                }
            }
        }
        let mut res = budget.try_reserve(0, "isin result")?;
        let mut out = try_alloc_exact_vec::<bool>(self.len(), &mut res, "isin result")?;
        for row in 0..self.len() {
            let present = self
                .cell_key(row)
                .map_or(has_na, |key| keys.contains(&key.comparable()));
            out.push(present);
        }
        drop(keys);
        Ok(Column {
            data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "isin result")?),
            validity: Validity::dense(),
        })
    }

    // ── Cell replacement ─────────────────────────────────────────────────────

    #[doc(hidden)]
    pub fn replace_cells_funded<F: Fn(usize) -> bool>(
        &self,
        replacements: &[CellReplacement<'_, F>],
        budget: &Ar7Budget,
    ) -> Result<Column> {
        let mut current = self.clone();
        if replacements.is_empty() {
            current.admit_on(budget, "replacement values")?;
            return Ok(current);
        }
        for rep in replacements {
            current = apply_cell_replacement_funded(
                &current,
                &rep.hit,
                rep.value.as_ref(),
                budget,
            )?;
        }
        Ok(current)
    }
}

impl<F: Fn(usize) -> bool> CellReplacement<'_, F> {
    /// Execute this planned scalar replacement funded on an AR7 [`Ar7Budget`].
    #[doc(hidden)]
    pub fn run_funded(self, budget: &Ar7Budget) -> Result<Column> {
        apply_cell_replacement_funded(self.column, &self.hit, self.value.as_ref(), budget)
    }
}

fn apply_cell_replacement_funded<F: Fn(usize) -> bool>(
    column: &Column,
    hit: &F,
    value: Option<&Column>,
    budget: &Ar7Budget,
) -> Result<Column> {
    let Some(raw_cell) = value else {
        let mut out = column.clone();
        out.admit_on(budget, "replacement values")?;
        return Ok(out);
    };
    column.check_write_dtype(raw_cell.dtype())?;
    let converted = if raw_cell.dtype() != column.dtype() {
        Some(raw_cell.convert_lossless_funded(column.dtype(), budget)?)
    } else {
        None
    };
    let cell = converted.as_ref().unwrap_or(raw_cell);
    let n = column.len();

    if let ColumnValues::Str(src) = &column.data {
        let cell_valid = cell.validity.is_valid(0);
        let cell_text = match &cell.data {
            ColumnValues::Str(s) if cell_valid => s.get(0),
            _ => "",
        };
        let mut payload = 0usize;
        for i in 0..n {
            let text = if hit(i) {
                if cell_valid { cell_text } else { "" }
            } else if column.is_valid_in_bounds(i) {
                src.get(i)
            } else {
                ""
            };
            payload = payload
                .checked_add(text.len())
                .ok_or_else(|| capacity_overflow("replacement string bytes"))?;
        }
        let mut res = budget.try_reserve(0, "replacement values")?;
        let mut builder = FundedStrBuilder::try_with_capacity(n, payload, &mut res)?;
        for i in 0..n {
            let text = if hit(i) {
                if cell_valid { cell_text } else { "" }
            } else if column.is_valid_in_bounds(i) {
                src.get(i)
            } else {
                ""
            };
            builder.try_push(text)?;
        }
        let strbuf = builder.finish()?;
        let validity = Validity::try_from_flags_funded(
            (0..n).map(|i| if hit(i) { cell_valid } else { column.is_valid_in_bounds(i) }),
            &mut res,
        )?;
        return Column::from_str_buffer(strbuf, validity);
    }

    let matched = (0..n).filter(|&i| hit(i)).count();
    if matched == 0 {
        let mut out = column.clone();
        out.admit_on(budget, "replacement values")?;
        return Ok(out);
    }
    let mut res = budget.try_reserve(0, "replacement positions")?;
    let mut positions = try_alloc_exact_vec::<usize>(matched, &mut res, "replacement positions")?;
    for i in 0..n {
        if hit(i) {
            positions.push(i);
        }
    }
    let mut out = column.clone();
    let scatter_res = out.scatter_funded(&positions, cell, budget);
    drop_and_shrink_vec(positions, &mut res);
    scatter_res?;
    Ok(out)
}
