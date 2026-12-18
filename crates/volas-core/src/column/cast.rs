//! `Column` dtype casting and datetime conversion (`astype` / `to_datetime`).

use super::*;
use crate::{datetime::EpochUnit, FloatNaNMode, Tz};
pub use crate::datetime::DatetimeParseErrors;

fn parse_cell_errors(errors: DatetimeParseErrors, parsed: Result<i64>) -> Result<Option<i64>> {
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
/// reads it: text parsed (by the strptime `format` when one is given) with a
/// zone-less wall clock read in `tz` (`&Tz::Utc` for UTC) and an offset-aware one
/// absolute, a datetime shared, and an int32 / int64 / float32 / float64 epoch in
/// `unit` rounded to the nearest nanosecond.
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

    /// Whether this cast takes a column of `dtype`, decided by the dtype alone — the
    /// rules the cast applies before reading a value ([`DType::check_cast`], the epoch
    /// read of [`DType::check_epoch_cast`]), for a caller to refuse a cast before it
    /// reads (or materializes) a value. Text and datetime columns parse or pass through
    /// a datetime target; any other column is read as epoch numbers.
    pub fn check(self, dtype: DType) -> Result<()> {
        match self {
            Self::DType(to) => dtype.check_cast(to),
            Self::Datetime { .. } | Self::Ingest { .. } if matches!(dtype, DType::Datetime | DType::Utf8) => Ok(()),
            Self::Datetime { .. } => dtype.check_epoch_cast(),
            Self::Ingest { .. } => dtype.check_epoch(EpochConversion::Ingest),
        }
    }

    /// Lower-bound output bytes required to cast `column` to `self`, returning
    /// `0` when the cast shares backing storage zero-copy.
    pub(crate) fn preflight_bytes(self, column: &Column) -> u128 {
        let from = column.dtype();
        let to = self.dtype();
        if from == to {
            return 0;
        }
        if matches!((self, from), (Self::DType(DType::I64), DType::Datetime)) {
            return 0;
        }
        let rows = column.len() as u128;
        match to {
            DType::Utf8 => {
                let offsets = rows.saturating_add(1).saturating_mul(8);
                let present = column.len().saturating_sub(column.null_count()) as u128;
                let min_cell = match from {
                    DType::Bool => 4,      // "true"
                    DType::Datetime => 19, // "YYYY-MM-DD HH:MM:SS"
                    _ => 1,
                };
                offsets.saturating_add(present.saturating_mul(min_cell))
            }
            dtype => rows.saturating_mul(super::capacity::fixed_elem_bytes(dtype) as u128),
        }
    }
}

#[derive(Clone, Copy)]
enum EpochConversion {
    Cast,
    Ingest,
}

impl DType {
    /// Whether [`Column::cast`] takes a column of this dtype to `to`, decided by the
    /// dtypes alone — the one rule the cast applies before reading a value, published
    /// so that a caller planning a cast refuses it before materializing the column.
    /// A value can still refuse an accepted cast (a float past the int32 range).
    #[doc(hidden)]
    pub fn check_cast(self, to: DType) -> Result<()> {
        match (self, to) {
            (from, to) if from == to => Ok(()),
            // A datetime -> float cast reinterprets epoch nanoseconds as a float,
            // so reject it at the dtype level (pandas does too). `astype('int64')`
            // gives the exact epoch nanoseconds; explicit float exports accept
            // datetime values only when the target float holds them exactly.
            (DType::Datetime, DType::F64 | DType::F32) => Err(VolasError::DType(
                "cannot cast a datetime column to float (lossy past 2^53 ns); \
                 use astype('int64') for the exact epoch nanoseconds"
                    .to_string(),
            )),
            // Epoch nanoseconds never fit int32 (except meaningless near-1970
            // instants), so a datetime -> int32 cast is rejected like the float one.
            (DType::Datetime, DType::I32) => Err(VolasError::DType(
                "cannot cast a datetime column to int32 (epoch nanoseconds do not fit); \
                 use astype('int64') for the exact epoch nanoseconds"
                    .to_string(),
            )),
            // Text has no boolean parse policy and datetimes have no truth value.
            (DType::Utf8 | DType::Datetime, DType::Bool) => {
                Err(VolasError::DType(format!("cannot cast a {self} column to bool")))
            }
            // only text parses as a datetime ([`Column::to_datetime_in`])
            (DType::Utf8, DType::Datetime) => Ok(()),
            (_, DType::Datetime) => {
                Err(VolasError::DType(format!("cannot parse a {self} column as datetime")))
            }
            _ => Ok(()),
        }
    }

    /// Whether [`Column::epoch_to_datetime`] reads a column of this dtype as epoch
    /// numbers (int64), decided by the dtype alone — the rule that cast
    /// applies first, published for a caller planning it.
    #[doc(hidden)]
    pub fn check_epoch_cast(self) -> Result<()> {
        self.check_epoch(EpochConversion::Cast)
    }

    fn check_epoch(self, conversion: EpochConversion) -> Result<()> {
        match (self, conversion) {
            (DType::I64, _) | (DType::I32 | DType::F32 | DType::F64, EpochConversion::Ingest) => Ok(()),
            (other, conversion) => Err(unreadable_epoch(other, conversion)),
        }
    }
}

/// The error of an epoch conversion over a `dtype` column it cannot read.
fn unreadable_epoch(dtype: DType, conversion: EpochConversion) -> VolasError {
    let expected = match conversion {
        EpochConversion::Cast => "int64",
        EpochConversion::Ingest => "int32 / int64 / float32 / float64",
    };
    VolasError::DType(format!("cannot read a {dtype} column as an epoch timestamp (need {expected})"))
}

impl Column {
    #[cfg(test)]
    pub(crate) fn to_datetime_in(&self, tz: &Tz) -> Result<Column> {
        self.dtype().check_cast(DType::Datetime)?;
        self.astype(CastTarget::Ingest {
            unit: EpochUnit::Nanoseconds, format: None, tz, errors: DatetimeParseErrors::Raise,
            nan_to_na: FloatNaNMode::Preserve,
        })
    }

    #[cfg(test)]
    pub(crate) fn epoch_to_datetime(&self, unit: EpochUnit) -> Result<Column> {
        self.dtype().check_epoch_cast()?;
        self.astype(CastTarget::Datetime { unit })
    }

    fn parse_datetime_cell(
        text: &str, parser: Option<&datetime::Strptime<'_>>, tz: &Tz, errors: DatetimeParseErrors,
        budget: &MemoryBudget,
    ) -> Result<Option<i64>> {
        if text.trim().is_empty() || datetime::is_nat_text(text) {
            return Ok(None);
        }
        if let Some(parser) = parser {
            return parser.parse_in_budget(text, tz, errors, budget);
        }
        parse_cell_errors(errors, datetime::parse_ns_in_tz(text, tz))
    }

    fn convert_datetime_cells(
        &self, scope: &mut crate::BudgetScope<'_>,
        role: &'static str,
        expected_new_missing: bool,
        mut convert: impl FnMut(usize, &MemoryBudget) -> Result<Option<i64>>,
    ) -> Result<Column> {
        let workspace = scope.workspace(role);
        let peak = super::selection::admitted_peak_bytes(
            DType::Datetime,
            self.len(),
            expected_new_missing,
            false,
            0,
        );
        if peak > 0 {
            drop(workspace.reserve(self.len(), peak)?);
        }
        let mut values = workspace.vec(self.len())?;
        let mut introduced_missing = false;
        for row in 0..self.len() {
            let present = self.is_valid_in_bounds(row);
            let instant = if present { convert(row, scope)? } else { None };
            introduced_missing |= present && instant.is_none();
            values.try_push(instant.unwrap_or(datetime::NAT), &workspace)?;
        }
        let validity = if introduced_missing {
            Validity::from_flags_in(values.as_slice().iter().map(|&ns| ns != datetime::NAT), false, scope)?
        } else {
            self.validity.clone()
        };
        for value in values.as_mut_slice() {
            if *value == datetime::NAT { *value = 0; }
        }
        Column::from_datetime_buffer(Buffer::from_admitted(values, &workspace)?, validity)
    }

    /// Cast after checking eligibility and funding the physical output.
    #[doc(hidden)]
    pub fn astype_in_budget(&self, target: CastTarget<'_>, budget: &mut MemoryBudget) -> Result<Column> {
        let dtype = self.dtype();
        target.check(dtype)?;
        if dtype == target.dtype() || can_cast_fixed_numeric(dtype, target.dtype()) {
            return self.realize_fixed_cast(target.dtype(), false, budget);
        }
        let mut scope = budget.scope();
        let output = match (target, &self.data) {
            (CastTarget::DType(to), ColumnValues::Str(values)) if to.is_numeric() => {
                Self::cast_str_to_numeric(values, self.validity(), to, &mut scope)?
            }
            (CastTarget::DType(DType::I64), ColumnValues::Datetime(values)) => {
                if values.is_borrowed() {
                    let bytes = (self.len() as u128).saturating_mul(8);
                    if bytes > 0 {
                        drop(scope.workspace(target.role()).reserve(self.len(), bytes)?);
                    }
                }
                Column::from_i64_buffer(values.clone(), self.validity.clone())?
            }
            (CastTarget::DType(DType::Utf8), _) => self.cast_utf8_in(&mut scope)?,
            (target, ColumnValues::Str(values)) => {
                let (format, tz, errors) = match target {
                    CastTarget::Ingest { format, tz, errors, .. } => (format, tz, errors),
                    _ => (None, &Tz::Utc, DatetimeParseErrors::Raise),
                };
                let has_parseable = (0..self.len()).any(|row| {
                    if !self.is_valid_in_bounds(row) {
                        return false;
                    }
                    let text = values.get(row);
                    !(text.trim().is_empty() || datetime::is_nat_text(text))
                });
                let parser = match format {
                    Some(fmt) if has_parseable => {
                        Some(datetime::Strptime::new_in_budget(fmt, &scope.workspace("strptime format tokens"))?)
                    }
                    _ => None,
                };
                let expected_new_missing = !self.is_empty()
                    && (errors == DatetimeParseErrors::Coerce
                        || (0..self.len()).any(|row| {
                            if !self.is_valid_in_bounds(row) {
                                return false;
                            }
                            let text = values.get(row);
                            text.trim().is_empty() || datetime::is_nat_text(text)
                        }));
                self.convert_datetime_cells(&mut scope, target.role(), expected_new_missing, |row, budget| {
                    Self::parse_datetime_cell(values.get(row), parser.as_ref(), tz, errors, budget)
                })?
            }
            (CastTarget::Datetime { unit }, _) => {
                self.convert_datetime_cells(&mut scope, target.role(), false, |row, _| unit.integer_to_ns(self.get_i64(row)).map(Some))?
            }
            (CastTarget::Ingest { unit, errors, nan_to_na, .. }, _) => {
                let expected_new_missing = !self.is_empty()
                    && self.dtype().is_float()
                    && (errors == DatetimeParseErrors::Coerce || nan_to_na == FloatNaNMode::AsNA);
                self.convert_datetime_cells(&mut scope, target.role(), expected_new_missing, |row, _| {
                    let Some(value) = self.valid_float_at(row) else {
                        return unit.integer_to_ns(self.get_i64(row)).map(Some);
                    };
                    if nan_to_na.is_na(value) {
                        return Ok(None);
                    }
                    parse_cell_errors(errors, datetime::epoch_float_to_ns(value, unit))
                })?
            }
            _ => unreachable!("checked cast"),
        };
        scope.commit();
        Ok(output)
    }

    #[doc(hidden)]
    pub fn astype(&self, target: CastTarget<'_>) -> Result<Column> {
        self.astype_in_budget(target, &mut MemoryBudget::ephemeral_host())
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

    fn cast_utf8_in(&self, scope: &mut crate::BudgetScope<'_>) -> Result<Column> {
        use std::fmt::Write;
        struct ByteCounter(usize);
        impl Write for ByteCounter {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                self.0 = self.0.saturating_add(s.len());
                Ok(())
            }
        }
        struct AdmittedBytesWriter<'a> {
            data: &'a mut crate::materialization::AdmittedVec<u8>,
            ws: &'a crate::materialization::AdmittedWorkspace,
            err: Option<VolasError>,
        }
        impl Write for AdmittedBytesWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                if self.err.is_some() {
                    return Err(std::fmt::Error);
                }
                if let Err(err) = self.data.try_extend_from_slice(s.as_bytes(), self.ws) {
                    self.err = Some(err);
                    return Err(std::fmt::Error);
                }
                Ok(())
            }
        }
        let mut counter = ByteCounter(0);
        for row in 0..self.len() {
            if self.is_valid_in_bounds(row) {
                let _ = match &self.data {
                    ColumnValues::F64(v) => write!(counter, "{}", v[row]),
                    ColumnValues::F32(v) => write!(counter, "{}", v[row]),
                    ColumnValues::I64(v) => write!(counter, "{}", v[row]),
                    ColumnValues::I32(v) => write!(counter, "{}", v[row]),
                    ColumnValues::Bool(v) => counter.write_str(if v[row] { "True" } else { "False" }),
                    ColumnValues::Datetime(v) => datetime::write_ns(&mut counter, v[row]),
                    ColumnValues::Str(_) => unreachable!("str->str handled earlier"),
                };
            }
        }
        let workspace = scope.workspace("cast string offsets");
        let off_count = self.len().checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("cast string offsets"))?;
        let peak = super::selection::admitted_peak_bytes(
            DType::Utf8,
            self.len(),
            false,
            false,
            counter.0 as u128,
        );
        drop(workspace.reserve(off_count, peak)?);
        let mut offsets = workspace.vec(off_count)?;
        offsets.try_push(0, &workspace)?;
        let data_workspace = workspace.with_role("cast string bytes");
        let mut data = data_workspace.vec::<u8>(counter.0)?;
        for row in 0..self.len() {
            if self.is_valid_in_bounds(row) {
                let mut writer = AdmittedBytesWriter { data: &mut data, ws: &data_workspace, err: None };
                let _ = match &self.data {
                    ColumnValues::F64(v) => write!(writer, "{}", v[row]),
                    ColumnValues::F32(v) => write!(writer, "{}", v[row]),
                    ColumnValues::I64(v) => write!(writer, "{}", v[row]),
                    ColumnValues::I32(v) => write!(writer, "{}", v[row]),
                    ColumnValues::Bool(v) => writer.write_str(if v[row] { "True" } else { "False" }),
                    ColumnValues::Datetime(v) => datetime::write_ns(&mut writer, v[row]),
                    ColumnValues::Str(_) => unreachable!("str->str handled earlier"),
                };
                if let Some(err) = writer.err {
                    return Err(err);
                }
            }
            let end = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("cast string offsets"))?;
            offsets.try_push(end, &workspace)?;
        }
        let strings = StrBuffer::try_from_buffers(
            Buffer::from_admitted(offsets, &workspace)?,
            Buffer::from_admitted(data, &data_workspace)?,
            self.validity(),
        )?;
        Ok(Column { data: ColumnValues::Str(strings), validity: self.validity.clone() })
    }

    /// Convert to `to` WITHOUT changing any present value — the one lossless
    /// conversion owner behind target-typed writes and ingress. A
    /// missing cell (`NA` / `NaT`) stays missing in the target's validity bitmap;
    /// a present value converts when the target holds it exactly and raises otherwise:
    /// - int / bool -> float: exact or a `PrecisionLoss` error (`2^53 + 1` is not a float64);
    /// - float -> int: integral and in range, else `PrecisionLoss` (`2.5`),
    ///   `InvalidCastValue` (`NaN`), or `Overflow` (`1e20` / `±inf`);
    /// - int -> narrower int: in range, else an `Overflow` error;
    /// - float64 -> float32: rounds to the nearest float32 (the float dtype's own
    ///   precision) but a finite value past the float32 range is an `Overflow` error
    ///   (never a silent `inf`);
    /// - `bool` / `str` / `datetime` targets accept only their own dtype.
    ///
    /// Admits the converted column and any intermediate scratch against `budget`
    /// before allocating.
    #[doc(hidden)]
    pub fn convert_lossless(&self, to: DType, budget: &mut MemoryBudget) -> Result<Column> {
        self.checked_lossless_cast(to, false, budget)
    }

    pub(crate) fn convert_for_write(&self, to: DType, budget: &mut MemoryBudget) -> Result<Column> {
        self.checked_lossless_cast(to, true, budget)
    }

    fn checked_lossless_cast(&self, to: DType, staged: bool, budget: &mut MemoryBudget) -> Result<Column> {
        if !to.accepts_write_from(self.dtype()) {
            return Err(VolasError::DType(format!("cannot store {} values in a {to} column", self.dtype())));
        }
        self.realize_fixed_cast(to, staged, budget)
    }

    fn realize_fixed_cast(&self, to: DType, staged: bool, budget: &mut MemoryBudget) -> Result<Column> {
        if self.dtype() == to {
            return Ok(self.clone());
        }
        let mut scope = budget.scope();
        let data = match to {
            DType::F64 => ColumnValues::F64(self.realize_numeric_values(
                &mut scope, 0.0, ExactTarget::F64, ExactConverted::as_f64,
            )?),
            DType::F32 => ColumnValues::F32(self.realize_numeric_values(
                &mut scope, 0.0, ExactTarget::F32, ExactConverted::as_f32,
            )?),
            DType::I64 => ColumnValues::I64(self.realize_numeric_values(
                &mut scope, 0, ExactTarget::I64, ExactConverted::as_i64,
            )?),
            DType::I32 => ColumnValues::I32(self.realize_numeric_values(
                &mut scope, 0, ExactTarget::I32, ExactConverted::as_i32,
            )?),
            DType::Bool => ColumnValues::Bool(self.realize_numeric_values(
                &mut scope, false, ExactTarget::Bool, ExactConverted::as_bool,
            )?),
            _ => unreachable!("checked numeric cast"),
        };
        let validity = if staged && self.has_missing() {
            Validity::from_flags_in((0..self.len()).map(|row| self.is_valid_in_bounds(row)), false, &mut scope)?
        } else {
            self.validity.clone()
        };
        let output = Column { data, validity };
        scope.commit();
        Ok(output)
    }

    fn realize_numeric_values<T: crate::Element>(
        &self, scope: &mut crate::BudgetScope<'_>, missing: T,
        target: ExactTarget, project: impl Fn(ExactConverted) -> T,
    ) -> Result<Buffer<T>> {
        let workspace = scope.workspace("cast values");
        if !self.is_empty() {
            let peak = (self.len() as u128)
                .saturating_mul(std::mem::size_of::<T>() as u128)
                .saturating_add(Buffer::<T>::VEC_OWNER_BYTES as u128);
            drop(workspace.reserve(self.len(), peak)?);
        }
        let mut values = workspace.vec(self.len())?;
        for row in 0..self.len() {
            let value = if !self.is_valid_in_bounds(row) {
                missing
            } else {
                let cell = match &self.data {
                    ColumnValues::F64(v) => ExactValue::Float(v[row]),
                    ColumnValues::F32(v) => ExactValue::Float(f64::from(v[row])),
                    _ => ExactValue::Int(i128::from(self.get_i64(row))),
                };
                let converted = match (cell, target) {
                    (ExactValue::Float(value), ExactTarget::Bool) => {
                        ExactConverted::Bool(crate::numeric::float_to_bool_at(row, value)?)
                    }
                    _ => exact_into(cell, target)?,
                };
                project(converted)
            };
            values.try_push(value, &workspace)?;
        }
        Buffer::from_admitted(values, &workspace)
    }

    /// Parse a str column into a numeric target for explicit `astype`: a
    /// present, non-empty cell parses (int target -> int literal, so `"1.5"`
    /// raises; float target -> float literal), an empty / whitespace / missing
    /// cell becomes NA, and any other non-empty string raises with the offending
    /// value. Never a silent NaN. `to` is numeric (caller guard).
    fn cast_str_to_numeric(
        v: &StrBuffer, val: &Validity, to: DType, scope: &mut crate::BudgetScope<'_>,
    ) -> Result<Column> {
        fn parse<T: crate::Element + Default>(
            values: &StrBuffer, valid: &Validity, scope: &mut crate::BudgetScope<'_>,
            parse: impl Fn(usize, &str) -> Result<T>,
        ) -> Result<Buffer<T>> {
            let workspace = scope.workspace("cast values");
            let mut out = workspace.vec(values.len())?;
            for (row, text) in values.iter().enumerate() {
                let text = text.trim();
                let value = if valid.is_valid_in_bounds(row) && !text.is_empty() {
                    parse(row, text)?
                } else {
                    T::default()
                };
                out.try_push(value, &workspace)?;
            }
            Buffer::from_admitted(out, &workspace)
        }
        let bad = |i: usize, target: &str| {
            VolasError::InvalidCastValue(format!(
                "cannot convert string {:?} to {target} (astype)",
                v.get(i)
            ))
        };
        let overflow = |i: usize, target: &str| {
            VolasError::Overflow(format!(
                "string {:?} is out of the {target} range (astype)",
                v.get(i)
            ))
        };
        let parse_int_err = |i: usize, target: &str, err: std::num::ParseIntError| {
            if matches!(
                err.kind(),
                std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow
            ) && datetime::signed_ascii_integer(v.get(i).trim()) {
                overflow(i, target)
            } else {
                bad(i, target)
            }
        };
        let has_missing = (0..v.len()).any(|i| !val.is_valid_in_bounds(i) || v.get(i).trim().is_empty());
        let has_present = (0..v.len()).any(|i| val.is_valid_in_bounds(i) && !v.get(i).trim().is_empty());
        let peak = super::selection::admitted_peak_bytes(to, v.len(), has_missing, has_missing && !has_present, 0);
        if peak > 0 {
            drop(scope.workspace("cast values").reserve(v.len(), peak)?);
        }
        let data = match to {
            DType::F64 => ColumnValues::F64(parse(v, val, scope, |i, text| {
                let value = text.parse::<f64>().map_err(|_| bad(i, "float64"))?;
                if value.is_infinite() && !explicit_infinity(text) {
                    return Err(overflow(i, "float64"));
                }
                Ok(value)
            })?),
            DType::F32 => ColumnValues::F32(parse(v, val, scope, |i, text| {
                let value = text.parse::<f32>().map_err(|_| bad(i, "float32"))?;
                if value.is_infinite() && !explicit_infinity(text) {
                    return Err(overflow(i, "float32"));
                }
                Ok(value)
            })?),
            DType::I32 => ColumnValues::I32(parse(v, val, scope, |i, text| {
                text.parse::<i32>().map_err(|err| parse_int_err(i, "int32", err))
            })?),
            DType::I64 => ColumnValues::I64(parse(v, val, scope, |i, text| {
                text.parse::<i64>().map_err(|err| parse_int_err(i, "int64", err))
            })?),
            _ => unreachable!("numeric target checked before parsing"),
        };
        let validity = Validity::from_flags_in(
            (0..v.len()).map(|i| val.is_valid_in_bounds(i) && !v.get(i).trim().is_empty()), false, scope,
        )?;
        Ok(Column { data, validity })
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

fn can_cast_fixed_numeric(from: DType, to: DType) -> bool {
    (from.is_numeric() || from == DType::Bool) && (to.is_numeric() || to == DType::Bool)
}
