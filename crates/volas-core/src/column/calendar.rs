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
    pub(super) fn datetime_ns(&self) -> Result<&[i64]> {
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
        use crate::materialization::{AllocPlan, Utf8BufferLayout, VecLayout};
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let present = self.count();
        let count = n
            .checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
        let mut scope = budget.scope();
        if present == 0 {
            let mut plan = AllocPlan::empty();
            let tok = plan.output(Utf8BufferLayout::new(n, 0))?;
            let funded = plan.fund(&mut scope, "string bytes", count)?;
            let mut builder = funded.alloc(tok)?;
            for _ in 0..n {
                builder.push_empty()?;
            }
            let strbuf = builder.finish()?;
            drop(funded);
            source_validity.admit_storage_in(&mut scope)?;
            let col = Column::from_str_buffer(strbuf, source_validity.clone())?;
            scope.commit();
            return Ok(col);
        }
        // M16(b): refuse below the Utf8 offsets+header metadata floor before
        // compiling the format or scanning timestamps.
        {
            let mut floor_plan = AllocPlan::empty();
            floor_plan.output(Utf8BufferLayout::new(n, 0))?;
            let floor = floor_plan.fund(&mut scope, "string bytes", count)?;
            drop(floor);
        }
        let formatter = {
            let mut tok_sink = scope.sink("strftime format tokens");
            datetime::Strftime::new_in(fmt, &mut tok_sink)?
        };
        let (total_bytes, scratch_bytes) = if formatter.is_fixed_width() {
            let sample = (0..n)
                .find(|&row| source_validity.is_valid(row))
                .expect("present datetime");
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
        let mut plan = AllocPlan::empty();
        let scratch_tok = plan.scratch(VecLayout::<u8>::new(scratch_len))?;
        let out_tok = plan.output(Utf8BufferLayout::new(n, data_len))?;
        let funded = plan.fund(&mut scope, "string bytes", count)?;
        let mut scratch = funded.alloc_scratch(scratch_tok)?;
        scratch.resize_within_capacity(scratch_len, 0);
        let mut builder = funded.alloc(out_tok)?;
        struct SliceWriter<'a> {
            buf: &'a mut [u8],
            len: usize,
        }
        impl std::fmt::Write for SliceWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let b = s.as_bytes();
                self.buf[self.len..self.len + b.len()].copy_from_slice(b);
                self.len += b.len();
                Ok(())
            }
        }
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid(row) {
                let mut writer = SliceWriter { buf: scratch.as_mut_slice(), len: 0 };
                formatter.write_prepared_to(instant, &Tz::DATETIME_COLUMN, &mut writer);
                let len = writer.len;
                let s = std::str::from_utf8(&scratch.as_slice()[..len])
                    .expect("strftime output is valid UTF-8");
                builder.push(s)?;
            } else {
                builder.push_empty()?;
            }
        }
        drop(scratch);
        let strbuf = builder.finish()?;
        drop(funded);
        source_validity.admit_storage_in(&mut scope)?;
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
