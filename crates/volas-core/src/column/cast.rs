//! `Column` dtype casting and datetime conversion (`astype` / `to_datetime`).

use super::*;
pub use crate::datetime::DatetimeParseErrors;
use crate::{datetime::EpochUnit, FloatNaNMode, Tz};

pub(super) fn parse_cell_errors(
    errors: DatetimeParseErrors,
    parsed: Result<i64>,
) -> Result<Option<i64>> {
    match parsed {
        Err(VolasError::Value(_) | VolasError::InvalidCastValue(_) | VolasError::PrecisionLoss(_))
            if errors == DatetimeParseErrors::Coerce =>
        {
            Ok(None)
        }
        result => result.map(Some),
    }
}

/// What `astype` casts a column to: a dtype; a datetime read from a text or
/// datetime column (parsed / shared) or from an int64 epoch counted in
/// `unit` (`"s"` / `"ms"` / `"us"` / `"ns"`); or a datetime ingested as `pandas.to_datetime`
/// reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastTarget<'a> {
    DType(DType),
    Datetime { unit: EpochUnit },
    Ingest {
        unit: EpochUnit,
        format: Option<&'a str>,
        tz: &'a Tz,
        errors: DatetimeParseErrors,
        nan_to_na: FloatNaNMode,
    },
}

impl CastTarget<'_> {
    /// The dtype every cast column has.
    pub fn dtype(self) -> DType {
        match self {
            Self::DType(dtype) => dtype,
            Self::Datetime { .. } | Self::Ingest { .. } => DType::Datetime,
        }
    }

    /// What the cast's storage is called in an admission error.
    pub fn role(self) -> &'static str {
        match self {
            Self::Ingest { .. } => "datetime values",
            Self::DType(_) | Self::Datetime { .. } => "cast values",
        }
    }

    /// Whether this cast takes a column of `dtype`, decided by the dtype alone.
    pub fn check(self, dtype: DType) -> Result<()> {
        match self {
            Self::DType(to) => dtype.check_cast(to),
            Self::Datetime { .. } | Self::Ingest { .. }
                if matches!(dtype, DType::Datetime | DType::Utf8) =>
            {
                Ok(())
            }
            Self::Datetime { .. } => dtype.check_epoch_cast(),
            Self::Ingest { .. } => dtype.check_epoch(EpochConversion::Ingest),
        }
    }

    pub(super) fn metadata_may_introduce_missing(self, source: DType, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        match (self, source) {
            (Self::Ingest { errors: DatetimeParseErrors::Coerce, .. }, DType::Utf8) => true,
            (Self::Ingest { errors, nan_to_na, .. }, s) if s.is_float() => {
                errors == DatetimeParseErrors::Coerce || nan_to_na == FloatNaNMode::AsNA
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
enum EpochConversion {
    Cast,
    Ingest,
}

impl DType {
    /// Whether casting a column of this dtype to `to` is allowed at the dtype level.
    #[doc(hidden)]
    pub fn check_cast(self, to: DType) -> Result<()> {
        match (self, to) {
            (from, to) if from == to => Ok(()),
            (DType::Datetime, DType::F64 | DType::F32) => Err(VolasError::DType(
                "cannot cast a datetime column to float (lossy past 2^53 ns); \
                 use astype('int64') for the exact epoch nanoseconds"
                    .to_string(),
            )),
            (DType::Datetime, DType::I32) => Err(VolasError::DType(
                "cannot cast a datetime column to int32 (epoch nanoseconds do not fit); \
                 use astype('int64') for the exact epoch nanoseconds"
                    .to_string(),
            )),
            (DType::Utf8 | DType::Datetime, DType::Bool) => {
                Err(VolasError::DType(format!("cannot cast a {self} column to bool")))
            }
            (DType::Utf8, DType::Datetime) => Ok(()),
            (_, DType::Datetime) => {
                Err(VolasError::DType(format!("cannot parse a {self} column as datetime")))
            }
            _ => Ok(()),
        }
    }

    /// Whether epoch casting reads a column of this dtype as int64 epoch numbers.
    #[doc(hidden)]
    pub fn check_epoch_cast(self) -> Result<()> {
        self.check_epoch(EpochConversion::Cast)
    }

    fn check_epoch(self, conversion: EpochConversion) -> Result<()> {
        match (self, conversion) {
            (DType::I64, _) | (DType::I32 | DType::F32 | DType::F64, EpochConversion::Ingest) => {
                Ok(())
            }
            (other, conversion) => Err(unreadable_epoch(other, conversion)),
        }
    }
}

fn unreadable_epoch(dtype: DType, conversion: EpochConversion) -> VolasError {
    let expected = match conversion {
        EpochConversion::Cast => "int64",
        EpochConversion::Ingest => "int32 / int64 / float32 / float64",
    };
    VolasError::DType(format!("cannot read a {dtype} column as an epoch timestamp (need {expected})"))
}

/// AR7 cast layout sizing entry point.
#[derive(Debug)]
pub struct CastPlan;

impl CastPlan {
    /// Single AR7 cast-sizing rule for Python `PeakEnvelope` / M12: validate
    /// eligibility and compute the worst-case byte demand for casting a column
    /// of `(source, len, has_nulls)` to `target`.
    ///
    /// Returns `0` for zero-copy casts (same dtype or `Datetime -> I64`).
    #[doc(hidden)]
    pub fn for_layout_bytes(
        source: DType,
        len: usize,
        has_nulls: bool,
        target: CastTarget<'_>,
    ) -> Result<u128> {
        target.check(source)?;
        let dst = target.dtype();
        if source == dst
            || matches!((target, source), (CastTarget::DType(DType::I64), DType::Datetime))
        {
            return Ok(0);
        }
        let val_bytes = |needed: bool| -> u128 {
            if needed && len > 0 {
                (crate::validity::words_for(len) as u128).saturating_mul(8)
            } else {
                0
            }
        };
        let total = match dst {
            DType::Utf8 => {
                let offsets = (len as u128).saturating_add(1).saturating_mul(8);
                let payload = (len as u128).saturating_mul(utf8_cast_cell_max_bytes(source));
                offsets.saturating_add(payload).saturating_add(val_bytes(has_nulls))
            }
            DType::Datetime => {
                let mut bytes = (len as u128).saturating_mul(8);
                if source == DType::Utf8 && len > 0 {
                    if let CastTarget::Ingest { format: Some(fmt), .. } = target {
                        bytes = bytes.saturating_add(datetime::Strptime::token_storage_bytes(fmt));
                    }
                }
                bytes.saturating_add(val_bytes(
                    has_nulls || target.metadata_may_introduce_missing(source, len),
                ))
            }
            dtype => {
                let elem = super::capacity::fixed_elem_bytes(dtype) as u128;
                (len as u128).saturating_mul(elem).saturating_add(val_bytes(has_nulls))
            }
        };
        Ok(total)
    }
}

pub(super) fn utf8_cast_cell_max_bytes(dtype: DType) -> u128 {
    match dtype {
        DType::F64 => 1 + 2 + 324,
        DType::F32 => 1 + 2 + 45,
        DType::I64 => 20,
        DType::I32 => 11,
        DType::Bool => 5,
        DType::Datetime => 29,
        DType::Utf8 => 0,
    }
}

pub(super) fn utf8_cast_payload_bytes(col: &Column) -> usize {
    use std::fmt::Write;
    struct ByteCounter(usize);
    impl Write for ByteCounter {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0 = self.0.saturating_add(s.len());
            Ok(())
        }
    }
    let mut counter = ByteCounter(0);
    for row in 0..col.len() {
        if col.is_valid_in_bounds(row) {
            let _ = match &col.data {
                ColumnValues::F64(v) => write!(counter, "{}", v[row]),
                ColumnValues::F32(v) => write!(counter, "{}", v[row]),
                ColumnValues::I64(v) => write!(counter, "{}", v[row]),
                ColumnValues::I32(v) => write!(counter, "{}", v[row]),
                ColumnValues::Bool(v) => counter.write_str(if v[row] { "True" } else { "False" }),
                ColumnValues::Datetime(v) => datetime::write_ns(&mut counter, v[row]),
                ColumnValues::Str(v) => counter.write_str(v.get(row)),
            };
        }
    }
    counter.0
}

impl Column {
    #[cfg(test)]
    pub(crate) fn to_datetime_in(&self, tz: &Tz) -> Result<Column> {
        self.dtype().check_cast(DType::Datetime)?;
        self.astype(CastTarget::Ingest {
            unit: EpochUnit::Nanoseconds,
            format: None,
            tz,
            errors: DatetimeParseErrors::Raise,
            nan_to_na: FloatNaNMode::Preserve,
        })
    }

    #[cfg(test)]
    pub(crate) fn epoch_to_datetime(&self, unit: EpochUnit) -> Result<Column> {
        self.dtype().check_epoch_cast()?;
        self.astype(CastTarget::Datetime { unit })
    }

    #[doc(hidden)]
    pub fn astype(&self, target: CastTarget<'_>) -> Result<Column> {
        self.astype_funded(target, &MemoryBudget::tracked())
    }

    #[cfg(test)]
    pub(crate) fn cast(&self, to: DType) -> Result<Column> {
        self.astype(CastTarget::DType(to))
    }

    /// Check that every present float cell in this column converts cleanly to
    /// `bool`, rejecting `NaN` with the canonical row-indexed `InvalidCastValue`
    /// error shared with `astype(DType::Bool)`.
    #[doc(hidden)]
    pub fn check_float_to_bool(&self) -> Result<()> {
        match self.view() {
            ColumnView::F64(values, valid) => {
                for (row, &value) in values.iter().enumerate() {
                    if valid.is_valid(row) {
                        crate::numeric::float_to_bool_at(row, value)?;
                    }
                }
                Ok(())
            }
            ColumnView::F32(values, valid) => {
                for (row, &value) in values.iter().enumerate() {
                    if valid.is_valid(row) {
                        crate::numeric::float_to_bool_at(row, f64::from(value))?;
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// Return `true` iff `text` is an explicit ASCII infinity spelling
/// (`inf` / `infinity`, case-insensitive, with optional leading `+` / `-` and surrounding whitespace).
#[doc(hidden)]
#[cold]
#[inline(never)]
pub fn explicit_infinity(text: &str) -> bool {
    let trimmed = text.trim();
    let literal = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    literal.eq_ignore_ascii_case("inf") || literal.eq_ignore_ascii_case("infinity")
}

impl DType {
    /// Single owner of the column write-domain compatibility matrix:
    /// - `Bool`, `Utf8`, and `Datetime` columns accept only their own dtype;
    /// - numeric columns (`F64`, `F32`, `I64`, `I32`) accept numeric dtypes and `Bool`.
    #[doc(hidden)]
    #[inline]
    pub fn accepts_write_from(self, source: DType) -> bool {
        self == source || (self.is_numeric() && (source.is_numeric() || source == DType::Bool))
    }
}

pub(super) fn can_cast_fixed_numeric(from: DType, to: DType) -> bool {
    (from.is_numeric() || from == DType::Bool) && (to.is_numeric() || to == DType::Bool)
}
