//! Column-level datetime calendar component, predicate, and name selectors.

use crate::error::{Result, VolasError};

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
}
