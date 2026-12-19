//! Column-level datetime calendar components, predicates, formatting, rounding,
//! and ISO calendar decomposition.

use crate::buffer::Buffer;
use crate::datetime::{self, Civil, Rounding};
use crate::error::{Result, VolasError};
use crate::materialization::MemoryBudget;
use crate::strbuf::StrBuffer;
use crate::tz::Tz;
use crate::validity::Validity;

use super::{Column, ColumnValues};

/// Integer calendar component extracted from a `datetime64[ns]` column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatetimeField {
    Year,
    Month,
    Day,
    Hour,
    Minute,
    Second,
    Microsecond,
    Nanosecond,
    Weekday,
    DayOfYear,
    Quarter,
    DaysInMonth,
}

/// Boolean calendar predicate evaluated over a `datetime64[ns]` column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatetimePredicate {
    IsMonthStart,
    IsMonthEnd,
    IsQuarterStart,
    IsQuarterEnd,
    IsYearStart,
    IsYearEnd,
    IsLeapYear,
}

/// English calendar name extracted from a `datetime64[ns]` column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatetimeName {
    Day,
    Month,
}

impl Column {
    fn datetime_ns(&self) -> Result<&[i64]> {
        match &self.data {
            ColumnValues::Datetime(buf) => Ok(buf.as_slice()),
            _ => Err(VolasError::DType(format!("expected a datetime column, got {}", self.dtype()))),
        }
    }

    fn map_datetime_fixed<T: Default + crate::Element>(
        &self,
        role: &'static str,
        budget: &mut MemoryBudget,
        f: impl Fn(i64) -> Result<T>,
        build: impl FnOnce(Buffer<T>, Validity) -> Result<Column>,
    ) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let mut scope = budget.scope();
        let mut sink = scope.sink(role);
        let mut out = sink.vec::<T>(n)?;
        for (row, &instant) in ns.iter().enumerate() {
            let value = if source_validity.is_valid(row) { f(instant)? } else { T::default() };
            out.try_push(value, &mut sink)?;
        }
        let buf = sink.buffer(out)?;
        drop(sink);
        source_validity.admit_storage_in(&mut scope)?;
        let col = build(buf, source_validity.clone())?;
        scope.commit();
        Ok(col)
    }

    /// Extract an `int64` calendar component from a `datetime64[ns]` column,
    /// preserving missing cells as NA.
    #[doc(hidden)]
    pub fn dt_field(&self, field: DatetimeField, budget: &mut MemoryBudget) -> Result<Column> {
        let eval = |ns: i64| -> i64 {
            match field {
                DatetimeField::Microsecond => ns.rem_euclid(datetime::NS_PER_SEC) / 1_000,
                DatetimeField::Nanosecond => ns.rem_euclid(1_000),
                _ => {
                    let civil = Tz::DATETIME_COLUMN.civil(ns);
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
        self.map_datetime_fixed(
            "datetime component bytes",
            budget,
            |ns| Ok(eval(ns)),
            |buf, validity| Ok(Column { data: ColumnValues::I64(buf), validity }),
        )
    }

    /// Evaluate a `bool` calendar predicate over a `datetime64[ns]` column,
    /// preserving missing cells as NA.
    #[doc(hidden)]
    pub fn dt_predicate(&self, predicate: DatetimePredicate, budget: &mut MemoryBudget) -> Result<Column> {
        let eval: fn(&Civil) -> bool = match predicate {
            DatetimePredicate::IsMonthStart => Civil::is_month_start,
            DatetimePredicate::IsMonthEnd => Civil::is_month_end,
            DatetimePredicate::IsQuarterStart => Civil::is_quarter_start,
            DatetimePredicate::IsQuarterEnd => Civil::is_quarter_end,
            DatetimePredicate::IsYearStart => Civil::is_year_start,
            DatetimePredicate::IsYearEnd => Civil::is_year_end,
            DatetimePredicate::IsLeapYear => Civil::is_leap_year,
        };
        self.map_datetime_fixed(
            "datetime predicate bytes",
            budget,
            |ns| Ok(eval(&Tz::DATETIME_COLUMN.civil(ns))),
            |buf, validity| Ok(Column { data: ColumnValues::Bool(buf), validity }),
        )
    }

    /// Extract the English day or month name for each element of a
    /// `datetime64[ns]` column, preserving missing cells as NA.
    #[doc(hidden)]
    pub fn dt_name(&self, name: DatetimeName, budget: &mut MemoryBudget) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let eval: fn(i64, &Tz) -> &'static str = match name {
            DatetimeName::Day => datetime::day_name_ns,
            DatetimeName::Month => datetime::month_name_ns,
        };
        let mut total_bytes = 0u128;
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid(row) {
                total_bytes = total_bytes.saturating_add(eval(instant, &Tz::DATETIME_COLUMN).len() as u128);
            }
        }
        let data_len = usize::try_from(total_bytes)
            .map_err(|_| crate::materialization::capacity_overflow("datetime name bytes"))?;
        let mut scope = budget.scope();
        let mut sink = scope.sink("datetime name bytes");
        let cells = ns.iter().enumerate().map(|(row, &instant)| {
            Ok(if source_validity.is_valid(row) { eval(instant, &Tz::DATETIME_COLUMN) } else { "" })
        });
        let strbuf = StrBuffer::build_in(n, data_len, cells, &mut sink)?;
        drop(sink);
        source_validity.admit_storage_in(&mut scope)?;
        let col = Column::from_str_buffer(strbuf, source_validity.clone())?;
        scope.commit();
        Ok(col)
    }

    /// Round each element of a `datetime64[ns]` column on the UTC grid by
    /// `unit_ns` nanoseconds, preserving missing cells as NA.
    #[doc(hidden)]
    pub fn dt_round(&self, unit_ns: i64, mode: Rounding, budget: &mut MemoryBudget) -> Result<Column> {
        self.datetime_ns()?;
        if unit_ns <= 0 {
            return Err(VolasError::Value(
                "a wall-clock rounding step must be positive".into(),
            ));
        }
        self.map_datetime_fixed(
            "rounded datetime values",
            budget,
            |ns| datetime::round_wall(ns, &Tz::DATETIME_COLUMN, unit_ns, mode),
            Column::from_datetime_buffer,
        )
    }

    /// Round each element of a `datetime64[ns]` column to a frequency spec
    /// (`"D"`, `"h"`, `"15min"`, …), preserving missing cells as NA.
    #[doc(hidden)]
    pub fn dt_round_freq(&self, freq: &str, mode: Rounding, budget: &mut MemoryBudget) -> Result<Column> {
        self.datetime_ns()?;
        let unit_ns = datetime::parse_freq_ns(freq)?;
        self.dt_round(unit_ns, mode, budget)
    }

    /// Format each element of a `datetime64[ns]` column with a `strftime`
    /// pattern, preserving missing cells as NA.
    ///
    /// Format compilation is deferred until there is at least one present value;
    /// an empty or all-missing column returns an empty/all-missing `Utf8` column
    /// without compiling `fmt`.
    #[doc(hidden)]
    pub fn dt_strftime(&self, fmt: &str, budget: &mut MemoryBudget) -> Result<Column> {
        use crate::materialization::{utf8_buffer_bytes, vec_bytes};
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let present = self.count();
        let mut scope = budget.scope();
        let count = n.checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        if present == 0 {
            let mut sink = scope.pre_reserve("string bytes", count, utf8_buffer_bytes(n, 0))?;
            let mut off_sink = sink.with_role("string offsets");
            let mut offsets = off_sink.vec::<i64>(count)?;
            for _ in 0..count {
                offsets.try_push(0, &mut off_sink)?;
            }
            let offsets_buf = off_sink.buffer(offsets)?;
            drop(off_sink);
            let data = sink.vec::<u8>(0)?;
            let data_buf = sink.buffer(data)?;
            drop(sink);
            source_validity.admit_storage_in(&mut scope)?;
            let strbuf = StrBuffer::try_from_buffers(offsets_buf, data_buf, source_validity)?;
            let col = Column::from_str_buffer(strbuf, source_validity.clone())?;
            scope.commit();
            return Ok(col);
        }
        let formatter = datetime::Strftime::new_in_budget(fmt, scope.budget_mut())?;
        let (total_bytes, scratch_bytes) = if formatter.is_fixed_width() {
            let sample = (0..n).find(|&row| source_validity.is_valid(row)).expect("present datetime");
            let per_row = formatter.output_bytes(ns[sample], &Tz::DATETIME_COLUMN)?;
            (per_row * present as u128, per_row)
        } else {
            let mut sum = 0;
            let mut largest = 0;
            for (row, &instant) in ns.iter().enumerate() {
                if source_validity.is_valid(row) {
                    let each = formatter.output_bytes(instant, &Tz::DATETIME_COLUMN)?;
                    sum += each;
                    largest = largest.max(each);
                }
            }
            (sum, largest)
        };
        let data_len = usize::try_from(total_bytes)
            .map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
        let scratch_len = usize::try_from(scratch_bytes)
            .map_err(|_| crate::materialization::capacity_overflow("strftime bytes"))?;
        let peak = vec_bytes::<u8>(scratch_len).saturating_add(utf8_buffer_bytes(n, data_len));
        let mut sink = scope.pre_reserve("string bytes", count, peak)?;
        let scratch_vec = {
            let mut s = sink.with_role("strftime bytes");
            s.vec::<u8>(scratch_len)?
        };
        let (scratch_raw, _scratch_owner) = scratch_vec.into_parts();
        let mut scratch = String::from_utf8(scratch_raw).expect("empty UTF-8 scratch");
        let mut offsets = {
            let mut off_sink = sink.with_role("string offsets");
            let mut v = off_sink.vec::<i64>(count)?;
            v.try_push(0, &mut off_sink)?;
            drop(off_sink);
            v
        };
        let mut data = sink.vec::<u8>(data_len)?;
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid(row) {
                formatter.write_prepared(instant, &Tz::DATETIME_COLUMN, &mut scratch);
                data.try_extend_from_slice(scratch.as_bytes(), &mut sink)?;
            }
            let offset = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
            let mut off_sink = sink.with_role("string offsets");
            offsets.try_push(offset, &mut off_sink)?;
            drop(off_sink);
        }
        drop(scratch);
        drop(_scratch_owner);
        let offsets_buf = sink.buffer(offsets)?;
        let data_buf = sink.buffer(data)?;
        drop(sink);
        source_validity.admit_storage_in(&mut scope)?;
        let strbuf = StrBuffer::try_from_buffers(offsets_buf, data_buf, source_validity)?;
        let col = Column::from_str_buffer(strbuf, source_validity.clone())?;
        scope.commit();
        Ok(col)
    }

    /// Decompose a `datetime64[ns]` column into `[year, week, day]` ISO
    /// calendar `int64` columns sharing a single validity bitmap.
    #[doc(hidden)]
    pub fn dt_isocalendar(&self, budget: &mut MemoryBudget) -> Result<[Column; 3]> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let mut scope = budget.scope();
        let mut sink = scope.sink("isocalendar frame bytes");
        let mut years = sink.vec::<i64>(n)?;
        let mut weeks = sink.vec::<i64>(n)?;
        let mut days = sink.vec::<i64>(n)?;
        for (row, &instant) in ns.iter().enumerate() {
            if !source_validity.is_valid(row) {
                years.try_push(0, &mut sink)?;
                weeks.try_push(0, &mut sink)?;
                days.try_push(0, &mut sink)?;
            } else {
                let (y, w, d) = datetime::isocalendar_ns(instant, &Tz::DATETIME_COLUMN);
                years.try_push(i64::from(y), &mut sink)?;
                weeks.try_push(i64::from(w), &mut sink)?;
                days.try_push(i64::from(d), &mut sink)?;
            }
        }
        let cols = [
            Column { data: ColumnValues::I64(sink.buffer(years)?), validity: source_validity.clone() },
            Column { data: ColumnValues::I64(sink.buffer(weeks)?), validity: source_validity.clone() },
            Column { data: ColumnValues::I64(sink.buffer(days)?), validity: source_validity.clone() },
        ];
        drop(sink);
        source_validity.admit_storage_in(&mut scope)?;
        scope.commit();
        Ok(cols)
    }
}
