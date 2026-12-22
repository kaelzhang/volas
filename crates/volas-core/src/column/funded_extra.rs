//! AR7 quantized-reservation datetime calendar, order, and uniqueness
//! kernels on [`Column`].

use std::cmp::Ordering;
use std::hash::Hash;

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, try_push_exact_vec, HeldVec, MemoryBudget,
    MemoryReservation, ReservationHashMap, ReservationHashSet,
};
use crate::buffer::{Buffer, Element};
use crate::datetime::{self, Civil, Rounding};
use crate::error::{Result, VolasError};
use crate::strbuf::StrBuffer;
use crate::tz::Tz;
use crate::validity::Validity;
use crate::{DatetimeField, DatetimeName, DatetimePredicate, DuplicateKeep, SortOptions};

use super::funded::{drop_and_shrink_vec, finish_str_vecs, finish_vec_buffer};
use super::{Column, ColumnValues};

impl Column {
    // ── Datetime calendar operations ─────────────────────────────────────────

    fn map_datetime_fixed_funded<T: Default + Element>(
        &self,
        role: &'static str,
        budget: &MemoryBudget,
        f: impl Fn(i64) -> Result<T>,
        build: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
    ) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let mut res = budget.try_reserve(0, role)?;
        let mut out = try_alloc_exact_vec::<T>(n, &mut res, role)?;
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid_in_bounds(row) {
                match f(instant) {
                    Ok(v) => out.push(v),
                    Err(err) => {
                        drop_and_shrink_vec(out, &mut res);
                        return Err(err);
                    }
                }
            } else {
                out.push(T::default());
            }
        }
        let buf = finish_vec_buffer(out, &mut res, role)?;
        let mut col = build(buf, source_validity.clone())?;
        col.validity.admit_on(budget, role)?;
        Ok(col)
    }

    #[doc(hidden)]
    pub fn dt_field_funded(
        &self,
        field: DatetimeField,
        tz: &Tz,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let eval = |ns: i64| -> i64 {
            match field {
                DatetimeField::Microsecond => ns.rem_euclid(datetime::NS_PER_SEC) / 1_000,
                DatetimeField::Nanosecond => ns.rem_euclid(1_000),
                _ => {
                    let civil = tz.civil(ns);
                    match field {
                        DatetimeField::Year => civil.year(),
                        DatetimeField::Month => civil.month(),
                        DatetimeField::Day => civil.day(),
                        DatetimeField::Hour => civil.hour(),
                        DatetimeField::Minute => civil.minute(),
                        DatetimeField::Second => civil.second(),
                        DatetimeField::Weekday => civil.weekday(),
                        DatetimeField::DayOfYear => civil.day_of_year(),
                        DatetimeField::Quarter => civil.quarter(),
                        DatetimeField::DaysInMonth => civil.days_in_month(),
                        DatetimeField::Microsecond | DatetimeField::Nanosecond => unreachable!(),
                    }
                }
            }
        };
        self.map_datetime_fixed_funded(
            "datetime component bytes",
            budget,
            |ns| Ok(eval(ns)),
            |buf, validity| Ok(Column { data: ColumnValues::I64(buf), validity }),
        )
    }

    #[doc(hidden)]
    pub fn dt_predicate_funded(
        &self,
        pred: DatetimePredicate,
        tz: &Tz,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let eval: fn(&Civil) -> bool = match pred {
            DatetimePredicate::IsMonthStart => Civil::is_month_start,
            DatetimePredicate::IsMonthEnd => Civil::is_month_end,
            DatetimePredicate::IsQuarterStart => Civil::is_quarter_start,
            DatetimePredicate::IsQuarterEnd => Civil::is_quarter_end,
            DatetimePredicate::IsYearStart => Civil::is_year_start,
            DatetimePredicate::IsYearEnd => Civil::is_year_end,
            DatetimePredicate::IsLeapYear => Civil::is_leap_year,
        };
        self.map_datetime_fixed_funded(
            "datetime predicate bytes",
            budget,
            |ns| Ok(eval(&tz.civil(ns))),
            |buf, validity| Ok(Column { data: ColumnValues::Bool(buf), validity }),
        )
    }

    #[doc(hidden)]
    pub fn dt_name_funded(
        &self,
        name: DatetimeName,
        tz: &Tz,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let eval: fn(i64, &Tz) -> &'static str = match name {
            DatetimeName::Day => datetime::day_name_ns,
            DatetimeName::Month => datetime::month_name_ns,
        };
        let mut res = budget.try_reserve(0, "datetime name bytes")?;
        let off_count = n
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let mut offsets = try_alloc_exact_vec::<i64>(off_count, &mut res, "string offsets")?;
        offsets.push(0);
        let mut total_bytes = 0usize;
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid_in_bounds(row) {
                match total_bytes.checked_add(eval(instant, tz).len()) {
                    Some(sum) => total_bytes = sum,
                    None => {
                        drop_and_shrink_vec(offsets, &mut res);
                        return Err(capacity_overflow("datetime name bytes"));
                    }
                }
            }
        }
        let mut data = match try_alloc_exact_vec::<u8>(total_bytes, &mut res, "datetime name bytes") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(offsets, &mut res);
                return Err(err);
            }
        };
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid_in_bounds(row) {
                data.extend_from_slice(eval(instant, tz).as_bytes());
            }
            match i64::try_from(data.len()) {
                Ok(off) => offsets.push(off),
                Err(_) => {
                    drop_and_shrink_vec(data, &mut res);
                    drop_and_shrink_vec(offsets, &mut res);
                    return Err(capacity_overflow("string offsets"));
                }
            }
        }
        let strbuf =
            finish_str_vecs(offsets, data, &mut res, "string offsets", "datetime name bytes")?;
        let mut col = Column::from_str_buffer(strbuf, source_validity.clone())?;
        col.validity.admit_on(budget, "datetime name bytes")?;
        Ok(col)
    }

    #[doc(hidden)]
    pub fn dt_round_funded(
        &self,
        rounding: Rounding,
        step_ns: i64,
        tz: &Tz,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        self.datetime_ns()?;
        if step_ns <= 0 {
            return Err(VolasError::Value(
                "a wall-clock rounding step must be positive".into(),
            ));
        }
        self.map_datetime_fixed_funded(
            "rounded datetime values",
            budget,
            |ns| datetime::round_wall(ns, tz, step_ns, rounding),
            Column::from_datetime_buffer,
        )
    }

    #[doc(hidden)]
    pub fn dt_strftime_funded(
        &self,
        fmt: &str,
        tz: &Tz,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let present = self.count();
        let mut res = budget.try_reserve(0, "string bytes")?;
        if present == 0 {
            let strbuf = StrBuffer::try_empty_cells_funded(n, &mut res)?;
            let mut col = Column::from_str_buffer(strbuf, source_validity.clone())?;
            col.validity.admit_on(budget, "string bytes")?;
            return Ok(col);
        }
        // M16(b): reserve offsets floor `(n + 1) * 8` BEFORE compiling format or scanning timestamps.
        let off_count = n
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let mut offsets = try_alloc_exact_vec::<i64>(off_count, &mut res, "string offsets")?;
        offsets.push(0);
        let formatter = match datetime::Strftime::new_funded(fmt, &mut res) {
            Ok(f) => f,
            Err(err) => {
                drop_and_shrink_vec(offsets, &mut res);
                return Err(err);
            }
        };
        let total_bytes: u128 = if formatter.is_fixed_width() {
            let sample = (0..n)
                .find(|&row| source_validity.is_valid_in_bounds(row))
                .expect("present datetime");
            let per_row = match formatter.output_bytes(ns[sample], tz) {
                Ok(b) => b,
                Err(err) => {
                    drop(formatter);
                    drop_and_shrink_vec(offsets, &mut res);
                    return Err(err);
                }
            };
            per_row.saturating_mul(present as u128)
        } else {
            let mut sum = 0u128;
            for (row, &instant) in ns.iter().enumerate() {
                if source_validity.is_valid_in_bounds(row) {
                    let each = match formatter.output_bytes(instant, tz) {
                        Ok(b) => b,
                        Err(err) => {
                            drop(formatter);
                            drop_and_shrink_vec(offsets, &mut res);
                            return Err(err);
                        }
                    };
                    sum = sum.saturating_add(each);
                }
            }
            sum
        };
        let data_len = match usize::try_from(total_bytes) {
            Ok(l) => l,
            Err(_) => {
                drop(formatter);
                drop_and_shrink_vec(offsets, &mut res);
                return Err(capacity_overflow("string bytes"));
            }
        };
        let mut data = match try_alloc_exact_vec::<u8>(data_len, &mut res, "string bytes") {
            Ok(v) => v,
            Err(err) => {
                drop(formatter);
                drop_and_shrink_vec(offsets, &mut res);
                return Err(err);
            }
        };
        struct VecWriter<'a>(&'a mut Vec<u8>);
        impl std::fmt::Write for VecWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                self.0.extend_from_slice(s.as_bytes());
                Ok(())
            }
        }
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid_in_bounds(row) {
                let mut writer = VecWriter(&mut data);
                formatter.write_prepared_to(instant, tz, &mut writer);
            }
            match i64::try_from(data.len()) {
                Ok(end) => offsets.push(end),
                Err(_) => {
                    drop(formatter);
                    drop_and_shrink_vec(data, &mut res);
                    drop_and_shrink_vec(offsets, &mut res);
                    return Err(capacity_overflow("string offsets"));
                }
            }
        }
        drop(formatter);
        let strbuf = finish_str_vecs(offsets, data, &mut res, "string offsets", "string bytes")?;
        let mut col = Column::from_str_buffer(strbuf, source_validity.clone())?;
        col.validity.admit_on(budget, "string bytes")?;
        Ok(col)
    }

    #[doc(hidden)]
    pub fn dt_isocalendar_funded(&self, tz: &Tz, budget: &MemoryBudget) -> Result<[Column; 3]> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let mut res = budget.try_reserve(0, "isocalendar frame bytes")?;
        let mut years = try_alloc_exact_vec::<i64>(n, &mut res, "isocalendar frame bytes")?;
        let mut weeks = match try_alloc_exact_vec::<i64>(n, &mut res, "isocalendar frame bytes") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(years, &mut res);
                return Err(err);
            }
        };
        let mut days = match try_alloc_exact_vec::<i64>(n, &mut res, "isocalendar frame bytes") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(weeks, &mut res);
                drop_and_shrink_vec(years, &mut res);
                return Err(err);
            }
        };
        for (row, &instant) in ns.iter().enumerate() {
            if !source_validity.is_valid_in_bounds(row) {
                years.push(0);
                weeks.push(0);
                days.push(0);
            } else {
                let (y, w, d) = datetime::isocalendar_ns(instant, tz);
                years.push(i64::from(y));
                weeks.push(i64::from(w));
                days.push(i64::from(d));
            }
        }
        let mut val = source_validity.clone();
        if let Err(err) = val.admit_on(budget, "isocalendar frame bytes") {
            drop_and_shrink_vec(days, &mut res);
            drop_and_shrink_vec(weeks, &mut res);
            drop_and_shrink_vec(years, &mut res);
            return Err(err);
        }
        let y_buf = match finish_vec_buffer(years, &mut res, "isocalendar frame bytes") {
            Ok(b) => b,
            Err(err) => {
                drop_and_shrink_vec(days, &mut res);
                drop_and_shrink_vec(weeks, &mut res);
                return Err(err);
            }
        };
        let w_buf = match finish_vec_buffer(weeks, &mut res, "isocalendar frame bytes") {
            Ok(b) => b,
            Err(err) => {
                drop_and_shrink_vec(days, &mut res);
                return Err(err);
            }
        };
        let d_buf = finish_vec_buffer(days, &mut res, "isocalendar frame bytes")?;
        Ok([
            Column { data: ColumnValues::I64(y_buf), validity: val.clone() },
            Column { data: ColumnValues::I64(w_buf), validity: val.clone() },
            Column { data: ColumnValues::I64(d_buf), validity: val },
        ])
    }

    // ── Order & uniqueness ───────────────────────────────────────────────────

    #[doc(hidden)]
    pub fn nunique_funded(&self, dropna: bool, budget: &MemoryBudget) -> Result<usize> {
        fn count_distinct<K: Eq + Hash>(
            len: usize,
            dropna: bool,
            budget: &MemoryBudget,
            key_at: impl Fn(usize) -> Option<K>,
        ) -> Result<usize> {
            let mut seen = ReservationHashSet::<K>::try_with_capacity(
                0,
                budget,
                "distinct value table",
            )?;
            let mut has_na = false;
            for i in 0..len {
                match key_at(i) {
                    None => has_na = true,
                    Some(k) => {
                        seen.try_insert(k)?;
                    }
                }
            }
            Ok(seen.len() + usize::from(!dropna && has_na))
        }
        let n = self.len();
        let val = &self.validity;
        match &self.data {
            ColumnValues::I32(v) => {
                count_distinct(n, dropna, budget, |i| val.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::I64(v) => {
                count_distinct(n, dropna, budget, |i| val.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::Bool(v) => {
                count_distinct(n, dropna, budget, |i| val.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::Datetime(v) => {
                count_distinct(n, dropna, budget, |i| val.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::Str(v) => {
                count_distinct(n, dropna, budget, |i| val.is_valid_in_bounds(i).then(|| v.get(i)))
            }
            _ => count_distinct(n, dropna, budget, |i| self.cell_key(i)),
        }
    }

    #[doc(hidden)]
    pub fn unique_indices_into_held(&self, budget: &MemoryBudget) -> Result<HeldVec<usize>> {
        let mut res = budget.try_reserve(0, "unique value positions")?;
        let records = group_records_funded(self, &mut res, budget)?;
        let mut out =
            match try_alloc_exact_vec::<usize>(records.len(), &mut res, "unique value positions") {
                Ok(v) => v,
                Err(err) => {
                    drop_and_shrink_vec(records, &mut res);
                    return Err(err);
                }
            };
        for &(first, _, _) in &records {
            out.push(first);
        }
        drop_and_shrink_vec(records, &mut res);
        HeldVec::try_from_vec_carved(out, &mut res, "unique value positions")
    }

    #[doc(hidden)]
    pub fn unique_indices_funded(&self, budget: &MemoryBudget) -> Result<Vec<usize>> {
        Ok(self.unique_indices_into_held(budget)?.into_parts().0)
    }

    #[doc(hidden)]
    pub fn value_counts_funded(
        &self,
        dropna: bool,
        sort: bool,
        ascending: bool,
        budget: &MemoryBudget,
    ) -> Result<(Column, Column)> {
        self.value_counts_normalized_funded(dropna, sort, ascending, false, budget)
    }

    /// Count distinct values under an AR7 `budget`, returning `(values, counts)` where
    /// `counts` is `F64` relative frequencies when `normalize` is true, or `I64` raw counts.
    #[doc(hidden)]
    pub fn value_counts_normalized_funded(
        &self,
        dropna: bool,
        sort: bool,
        ascending: bool,
        normalize: bool,
        budget: &MemoryBudget,
    ) -> Result<(Column, Column)> {
        let mut res = budget.try_reserve(0, "value_counts")?;
        let mut records = group_records_funded(self, &mut res, budget)?;
        if dropna {
            records.retain(|&(_, _, is_na)| !is_na);
        }
        if sort {
            records.sort_unstable_by(|a, b| {
                (if ascending {
                    a.1.cmp(&b.1)
                } else {
                    b.1.cmp(&a.1)
                })
                .then_with(|| a.0.cmp(&b.0))
            });
        }
        let n = records.len();
        let mut positions = match try_alloc_exact_vec::<usize>(n, &mut res, "value_counts") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(records, &mut res);
                return Err(err);
            }
        };
        for &(first, _, _) in &records {
            positions.push(first);
        }
        let values = match self.gather_funded(&positions, &mut res) {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(positions, &mut res);
                drop_and_shrink_vec(records, &mut res);
                return Err(err);
            }
        };
        drop_and_shrink_vec(positions, &mut res);
        let counts_col = if normalize {
            let total = if dropna { self.count() } else { self.len() } as f64;
            let mut props =
                match try_alloc_exact_vec::<f64>(n, &mut res, "normalized value counts") {
                    Ok(v) => v,
                    Err(err) => {
                        drop_and_shrink_vec(records, &mut res);
                        return Err(err);
                    }
                };
            for &(_, count, _) in &records {
                props.push(count as f64 / total);
            }
            drop_and_shrink_vec(records, &mut res);
            Column::from_f64_buffer(
                finish_vec_buffer(props, &mut res, "normalized value counts")?,
                Validity::dense(),
            )?
        } else {
            let mut counts = match try_alloc_exact_vec::<i64>(n, &mut res, "top counts") {
                Ok(v) => v,
                Err(err) => {
                    drop_and_shrink_vec(records, &mut res);
                    return Err(err);
                }
            };
            for &(_, count, _) in &records {
                match i64::try_from(count) {
                    Ok(c) => counts.push(c),
                    Err(_) => {
                        drop_and_shrink_vec(counts, &mut res);
                        drop_and_shrink_vec(records, &mut res);
                        return Err(capacity_overflow("top counts"));
                    }
                }
            }
            drop_and_shrink_vec(records, &mut res);
            Column {
                data: ColumnValues::I64(finish_vec_buffer(counts, &mut res, "top counts")?),
                validity: Validity::dense(),
            }
        };
        Ok((values, counts_col))
    }

    #[doc(hidden)]
    pub fn mode_funded(&self, dropna: bool, budget: &MemoryBudget) -> Result<Column> {
        let mut res = budget.try_reserve(0, "mode")?;
        let mut records = group_records_funded(self, &mut res, budget)?;
        if dropna {
            records.retain(|&(_, _, is_na)| !is_na);
        }
        let max_count = records.iter().map(|&(_, c, _)| c).max().unwrap_or(0);
        records.retain(|&(_, c, _)| c == max_count);
        let category = |row: usize, is_na: bool| -> u8 {
            if is_na {
                2
            } else if self.valid_float_at(row).is_some_and(f64::is_nan) {
                1
            } else {
                0
            }
        };
        records.sort_unstable_by(|&(a, _, a_na), &(b, _, b_na)| {
            let ca = category(a, a_na);
            let cb = category(b, b_na);
            ca.cmp(&cb)
                .then_with(|| if ca == 0 { self.cmp_at(a, b) } else { Ordering::Equal })
                .then_with(|| a.cmp(&b))
        });
        let mut positions = match try_alloc_exact_vec::<usize>(records.len(), &mut res, "mode") {
            Ok(v) => v,
            Err(err) => {
                drop_and_shrink_vec(records, &mut res);
                return Err(err);
            }
        };
        for &(first, _, _) in &records {
            positions.push(first);
        }
        let out = self.gather_funded(&positions, &mut res);
        drop_and_shrink_vec(positions, &mut res);
        drop_and_shrink_vec(records, &mut res);
        out
    }

    #[doc(hidden)]
    pub fn duplicated_funded(&self, keep: DuplicateKeep, budget: &MemoryBudget) -> Result<Column> {
        let n = self.len();
        if n == 0 {
            return Ok(Column::bool(Vec::new()));
        }
        let mut res = budget.try_reserve(0, "duplicate flags")?;
        let mut out = try_alloc_exact_vec::<bool>(n, &mut res, "duplicate flags")?;
        out.resize(n, false);
        let mark_res = match &self.data {
            ColumnValues::I32(v) => mark_duplicates_funded(n, keep, &mut out, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::I64(v) => mark_duplicates_funded(n, keep, &mut out, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::Bool(v) => mark_duplicates_funded(n, keep, &mut out, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::Datetime(v) => mark_duplicates_funded(n, keep, &mut out, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v[i])
            }),
            ColumnValues::Str(v) => mark_duplicates_funded(n, keep, &mut out, budget, |i| {
                self.validity.is_valid_in_bounds(i).then(|| v.get(i))
            }),
            _ => mark_duplicates_funded(n, keep, &mut out, budget, |i| self.cell_key(i)),
        };
        if let Err(err) = mark_res {
            drop_and_shrink_vec(out, &mut res);
            return Err(err);
        }
        Ok(Column {
            data: ColumnValues::Bool(finish_vec_buffer(out, &mut res, "duplicate flags")?),
            validity: Validity::dense(),
        })
    }

    #[doc(hidden)]
    pub fn is_unique_funded(&self, budget: &MemoryBudget) -> Result<bool> {
        let n = self.len();
        if n <= 1 {
            return Ok(true);
        }
        fn check<K: Eq + Hash + Copy>(
            n: usize,
            budget: &MemoryBudget,
            key_at: impl Fn(usize) -> K,
        ) -> Result<bool> {
            let mut seen =
                ReservationHashSet::<K>::try_with_capacity(0, budget, "unique value set")?;
            for i in 0..n {
                if !seen.try_insert(key_at(i))? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        match &self.data {
            ColumnValues::I32(v) => {
                check(n, budget, |i| self.validity.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::I64(v) => {
                check(n, budget, |i| self.validity.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::Bool(v) => {
                check(n, budget, |i| self.validity.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::Datetime(v) => {
                check(n, budget, |i| self.validity.is_valid_in_bounds(i).then(|| v[i]))
            }
            ColumnValues::Str(v) => {
                check(n, budget, |i| self.validity.is_valid_in_bounds(i).then(|| v.get(i)))
            }
            _ => check(n, budget, |i| self.cell_key(i)),
        }
    }

    #[doc(hidden)]
    pub fn argsort_into_held(
        &self,
        options: SortOptions,
        budget: &MemoryBudget,
    ) -> Result<HeldVec<usize>> {
        let n = self.len();
        let mut res = budget.try_reserve(0, "sort positions")?;
        let mut idx = try_alloc_exact_vec::<usize>(n, &mut res, "sort positions")?;
        for i in 0..n {
            idx.push(i);
        }
        let category = |row| {
            if !self.is_valid_in_bounds(row) {
                if options.na_position == super::Placement::First { 0 } else { 4 }
            } else if self.valid_float_at(row).is_some_and(f64::is_nan) {
                if options.nan_position == super::Placement::First { 1 } else { 3 }
            } else {
                2
            }
        };
        idx.sort_unstable_by(|&a, &b| {
            let left = category(a);
            let right = category(b);
            left.cmp(&right)
                .then_with(|| {
                    if left != 2 {
                        Ordering::Equal
                    } else if options.ascending {
                        self.cmp_at(a, b)
                    } else {
                        self.cmp_at(b, a)
                    }
                })
                .then_with(|| a.cmp(&b))
        });
        HeldVec::try_from_vec_carved(idx, &mut res, "sort positions")
    }

    #[doc(hidden)]
    pub fn argsort_funded(&self, options: SortOptions, budget: &MemoryBudget) -> Result<Vec<usize>> {
        Ok(self.argsort_into_held(options, budget)?.into_parts().0)
    }
}

fn group_records_funded(
    col: &Column,
    res: &mut MemoryReservation,
    budget: &MemoryBudget,
) -> Result<Vec<(usize, usize, bool)>> {
    fn group_by_funded<K: Eq + Hash>(
        len: usize,
        res: &mut MemoryReservation,
        budget: &MemoryBudget,
        key: impl Fn(usize) -> Option<K>,
    ) -> Result<Vec<(usize, usize, bool)>> {
        let mut order = Vec::<(usize, usize, bool)>::new();
        let mut seen =
            ReservationHashMap::<K, usize>::try_with_capacity(0, budget, "distinct value table")?;
        let mut na: Option<usize> = None;
        for i in 0..len {
            match key(i) {
                None => match na {
                    Some(g) => order[g].1 += 1,
                    None => {
                        na = Some(order.len());
                        if let Err(err) = try_push_exact_vec(
                            &mut order,
                            (i, 1, true),
                            res,
                            "distinct group records",
                        ) {
                            drop_and_shrink_vec(order, res);
                            return Err(err);
                        }
                    }
                },
                Some(k) => match seen.get(&k) {
                    Some(&g) => order[g].1 += 1,
                    None => {
                        let idx = order.len();
                        if let Err(err) = seen.try_insert(k, idx) {
                            drop_and_shrink_vec(order, res);
                            return Err(err);
                        }
                        if let Err(err) = try_push_exact_vec(
                            &mut order,
                            (i, 1, false),
                            res,
                            "distinct group records",
                        ) {
                            drop_and_shrink_vec(order, res);
                            return Err(err);
                        }
                    }
                },
            }
        }
        drop(seen);
        Ok(order)
    }
    match &col.data {
        ColumnValues::I32(values) => {
            let valid = &col.validity;
            group_by_funded(col.len(), res, budget, |i| {
                valid.is_valid_in_bounds(i).then(|| values[i])
            })
        }
        _ => group_by_funded(col.len(), res, budget, |i| col.cell_key(i)),
    }
}

fn mark_duplicates_funded<K: Eq + Hash + Copy>(
    n: usize,
    keep: DuplicateKeep,
    out: &mut [bool],
    budget: &MemoryBudget,
    key_at: impl Fn(usize) -> K,
) -> Result<()> {
    match keep {
        DuplicateKeep::First => {
            let mut seen =
                ReservationHashSet::<K>::try_with_capacity(0, budget, "duplicate value set")?;
            for (i, slot) in out.iter_mut().enumerate().take(n) {
                if !seen.try_insert(key_at(i))? {
                    *slot = true;
                }
            }
        }
        DuplicateKeep::Last => {
            let mut seen =
                ReservationHashSet::<K>::try_with_capacity(0, budget, "duplicate value set")?;
            for i in (0..n).rev() {
                if !seen.try_insert(key_at(i))? {
                    out[i] = true;
                }
            }
        }
        DuplicateKeep::None => {
            let mut first =
                ReservationHashMap::<K, usize>::try_with_capacity(0, budget, "duplicate value set")?;
            for i in 0..n {
                let k = key_at(i);
                if let Some(&prev) = first.get(&k) {
                    out[prev] = true;
                    out[i] = true;
                } else {
                    first.try_insert(k, i)?;
                }
            }
        }
    }
    Ok(())
}
