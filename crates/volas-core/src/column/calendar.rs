//! Column-level datetime calendar components, predicates, formatting, rounding,
//! and ISO calendar decomposition.

use crate::datetime::{self, Civil, Rounding};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::materialization::{
    BufferKind, Lifetime, MaterializationPlan, MemoryBudget, SharingMode,
    ValiditySpec,
};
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

    fn map_datetime_fixed<T: Default>(
        &self,
        dtype: DType,
        role: &'static str,
        budget: &mut MemoryBudget,
        f: impl Fn(i64) -> Result<T>,
        build: impl FnOnce(Vec<T>, Validity) -> Result<Column>,
    ) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let kind = BufferKind::FixedColumn {
            dtype,
            rows: n,
            spare: 0,
            validity: ValiditySpec::None,
        };
        let mut scope = budget.scope();
        let (plan, slot) = MaterializationPlan::single(role, n, kind);
        let mut admitted = plan.admit(&mut scope)?;
        let mut out = admitted.alloc_vec::<T>(slot, n)?;
        for (row, &instant) in ns.iter().enumerate() {
            out.push(if source_validity.is_valid(row) { f(instant)? } else { T::default() });
        }
        admitted.finish();
        let col = build(out, source_validity.clone())?;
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
            DType::I64,
            "datetime component bytes",
            budget,
            |ns| Ok(eval(ns)),
            Column::i64_with,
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
            DType::Bool,
            "datetime predicate bytes",
            budget,
            |ns| Ok(eval(&Tz::DATETIME_COLUMN.civil(ns))),
            Column::bool_with,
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
        let kind = BufferKind::StrColumn {
            rows: n,
            spare_rows: 0,
            payload_bytes: total_bytes,
            spare_bytes: 0,
            validity: ValiditySpec::None,
        };
        let mut scope = budget.scope();
        let (plan, slot) = MaterializationPlan::single("datetime name bytes", n, kind);
        let mut admitted = plan.admit(&mut scope)?;
        let data_len = usize::try_from(total_bytes).map_err(|_| crate::materialization::capacity_overflow("datetime name bytes"))?;
        let mut builder = admitted.alloc_str_builder(slot, n, 0, data_len, 0)?;
        for (row, &instant) in ns.iter().enumerate() {
            if source_validity.is_valid(row) {
                builder.push(eval(instant, &Tz::DATETIME_COLUMN));
            } else {
                builder.push("");
            }
        }
        admitted.finish();
        let col = Column::from_str_buffer(builder.finish(), source_validity.clone())?;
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
            DType::Datetime,
            "rounded datetime values",
            budget,
            |ns| datetime::round_wall(ns, &Tz::DATETIME_COLUMN, unit_ns, mode),
            Column::datetime_with,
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
    #[doc(hidden)]
    pub fn dt_strftime(&self, fmt: &str, budget: &mut MemoryBudget) -> Result<Column> {
        let ns = self.datetime_ns()?;
        let n = ns.len();
        let source_validity = &self.validity;
        let present = self.count();
        let formatter = if present == 0 {
            None
        } else {
            Some(datetime::Strftime::new_in_budget(fmt, budget)?)
        };
        let (total_bytes, scratch_bytes) = match &formatter {
            None => (0, 0),
            Some(formatter) if formatter.is_fixed_width() => {
                let sample = (0..n).find(|&row| source_validity.is_valid(row)).expect("present datetime");
                let per_row = formatter.output_bytes(ns[sample], &Tz::DATETIME_COLUMN)?;
                (per_row * present as u128, per_row)
            }
            Some(formatter) => {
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
            }
        };
        let kind = BufferKind::StrColumn {
            rows: n,
            spare_rows: 0,
            payload_bytes: total_bytes,
            spare_bytes: 0,
            validity: ValiditySpec::None,
        };
        let data_len = usize::try_from(total_bytes).map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
        let scratch_len = usize::try_from(scratch_bytes).map_err(|_| crate::materialization::capacity_overflow("strftime bytes"))?;
        let token_bytes = formatter.as_ref().map_or(0, datetime::Strftime::token_bytes);
        let mut plan = MaterializationPlan::new("string bytes", n);
        let slot = plan.push(kind, SharingMode::Owned, Lifetime::Persistent);
        let scratch_slot = plan.push(
            BufferKind::Overhead { bytes: scratch_bytes + token_bytes },
            SharingMode::Owned,
            Lifetime::Transient { stage: 0 },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(scratch_slot, token_bytes);
        let mut builder = admitted.alloc_str_builder(slot, n, 0, data_len, 0)?;
        let mut scratch = String::from_utf8(admitted.alloc_vec(scratch_slot, scratch_len)?)
            .expect("empty UTF-8 scratch");
        for (row, &instant) in ns.iter().enumerate() {
            if !source_validity.is_valid(row) {
                builder.push("");
            } else {
                formatter.as_ref().expect("present datetime")
                    .write_prepared(instant, &Tz::DATETIME_COLUMN, &mut scratch);
                builder.push(&scratch);
            }
        }
        admitted.finish();
        let col = Column::from_str_buffer(builder.finish(), source_validity.clone())?;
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
        let mut mat = MaterializationPlan::new("isocalendar frame bytes", n);
        let col_kind = BufferKind::FixedColumn {
            dtype: DType::I64,
            rows: n,
            spare: 0,
            validity: ValiditySpec::None,
        };
        let year_slot = mat.push(col_kind, SharingMode::Owned, Lifetime::Persistent);
        let week_slot = mat.push(col_kind, SharingMode::Owned, Lifetime::Persistent);
        let day_slot = mat.push(col_kind, SharingMode::Owned, Lifetime::Persistent);
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let mut years = admitted.alloc_vec::<i64>(year_slot, n)?;
        let mut weeks = admitted.alloc_vec::<i64>(week_slot, n)?;
        let mut days = admitted.alloc_vec::<i64>(day_slot, n)?;
        for (row, &instant) in ns.iter().enumerate() {
            if !source_validity.is_valid(row) {
                years.push(0);
                weeks.push(0);
                days.push(0);
            } else {
                let (y, w, d) = datetime::isocalendar_ns(instant, &Tz::DATETIME_COLUMN);
                years.push(i64::from(y));
                weeks.push(i64::from(w));
                days.push(i64::from(d));
            }
        }
        admitted.finish();
        let cols = [
            Column::i64_with(years, source_validity.clone())?,
            Column::i64_with(weeks, source_validity.clone())?,
            Column::i64_with(days, source_validity.clone())?,
        ];
        scope.commit();
        Ok(cols)
    }
}
