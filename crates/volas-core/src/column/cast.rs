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

    fn expected_new_missing(self, column: &Column) -> bool {
        if column.is_empty() {
            return false;
        }
        match (self, &column.data) {
            (target, ColumnValues::Str(values)) if target.dtype() == DType::Datetime => {
                let errors = match target {
                    Self::Ingest { errors, .. } => errors,
                    _ => DatetimeParseErrors::Raise,
                };
                errors == DatetimeParseErrors::Coerce
                    || (0..column.len()).any(|row| {
                        if !column.is_valid_in_bounds(row) {
                            return false;
                        }
                        let text = values.get(row);
                        text.trim().is_empty() || datetime::is_nat_text(text)
                    })
            }
            (Self::Ingest { errors, nan_to_na, .. }, _) if column.dtype().is_float() => {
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

/// Single-owner cast plan binding a source [`Column`] and full [`CastTarget`]
/// for pricing and execution.
#[derive(Debug)]
pub struct CastPlan<'a> {
    source: &'a Column,
    target: CastTarget<'a>,
    peak_bytes: u128,
    text_bytes: Option<usize>,
}

impl<'a> CastPlan<'a> {
    /// Validate eligibility and compute the peak byte footprint for casting a
    /// column of layout `(source, rows, text_bytes, has_validity)` to `target`.
    ///
    /// When `target.dtype() == DType::Utf8` and `text_bytes` is `None`, prices
    /// the worst-case formatted payload for `source` plus validity.
    #[doc(hidden)]
    pub fn quote_layout(
        source: DType,
        rows: usize,
        text_bytes: Option<u128>,
        has_validity: bool,
        target: CastTarget<'_>,
    ) -> Result<u128> {
        target.check(source)?;
        let dst = target.dtype();
        let peak_bytes = if source == dst
            || matches!((target, source), (CastTarget::DType(DType::I64), DType::Datetime))
        {
            0
        } else {
            match dst {
                DType::Utf8 => {
                    let (payload, need_validity) = match text_bytes {
                        Some(bytes) => (bytes, has_validity),
                        None => (
                            (rows as u128).saturating_mul(utf8_cast_cell_max_bytes(source)),
                            has_validity,
                        ),
                    };
                    let storage = match usize::try_from(payload) {
                        Ok(payload) if rows < usize::MAX => {
                            crate::materialization::utf8_buffer_bytes(rows, payload)
                        }
                        _ => u128::MAX,
                    };
                    let validity = if need_validity {
                        crate::materialization::validity_bytes(rows)
                    } else {
                        0
                    };
                    storage.saturating_add(validity)
                }
                DType::Datetime => {
                    let can_mask_epoch = matches!(
                        target,
                        CastTarget::Ingest {
                            errors: DatetimeParseErrors::Coerce,
                            ..
                        }
                    ) || (source.is_float()
                        && matches!(
                            target,
                            CastTarget::Ingest {
                                nan_to_na: FloatNaNMode::AsNA,
                                ..
                            }
                        ));
                    let need_validity = has_validity || can_mask_epoch;
                    let values = super::capacity::fixed_buffer_bytes(dst, rows);
                    let validity = if need_validity {
                        crate::materialization::validity_bytes(rows)
                    } else {
                        0
                    };
                    values.saturating_add(validity)
                }
                dtype => {
                    let values = super::capacity::fixed_buffer_bytes(dtype, rows);
                    let validity = if has_validity {
                        crate::materialization::validity_bytes(rows)
                    } else {
                        0
                    };
                    values.saturating_add(validity)
                }
            }
        };
        Ok(peak_bytes)
    }

    /// Validate eligibility and compute the exact peak byte footprint for
    /// casting `col` to `target`.
    pub fn for_column(col: &'a Column, target: DType) -> Result<Self> {
        Self::for_column_target(col, CastTarget::DType(target))
    }

    /// Validate eligibility and compute the exact peak byte footprint for
    /// casting `col` to `target` (preserving epoch/ingest cast semantics).
    #[doc(hidden)]
    pub fn for_column_target(col: &'a Column, target: CastTarget<'a>) -> Result<Self> {
        target.check(col.dtype())?;
        let dst = target.dtype();
        if col.dtype() == dst {
            return Ok(CastPlan {
                source: col,
                target,
                peak_bytes: 0,
                text_bytes: None,
            });
        }
        if matches!((col.dtype(), target), (DType::Datetime, CastTarget::DType(DType::I64))) {
            return Ok(CastPlan {
                source: col,
                target,
                peak_bytes: 0,
                text_bytes: None,
            });
        }
        let text_bytes = (col.dtype() != DType::Utf8 && dst == DType::Utf8)
            .then(|| utf8_cast_payload_bytes(col));
        // `cast_utf8_in` clones `col.validity` without allocating a new bitmap.
        let has_validity = match (col.dtype(), dst) {
            (from, to) if from == to => false,
            (_, DType::Utf8) => false,
            (DType::Utf8, DType::Datetime) => target.expected_new_missing(col),
            (DType::Utf8, to) if to.is_numeric() => str_to_numeric_needs_validity(col),
            _ => false,
        };
        let peak_bytes = Self::quote_layout(
            col.dtype(),
            col.len(),
            text_bytes.map(|b| b as u128),
            has_validity,
            target,
        )?;
        Ok(CastPlan {
            source: col,
            target,
            peak_bytes,
            text_bytes,
        })
    }

    /// Peak bytes required to execute this cast on the planned column.
    #[inline]
    pub fn peak_bytes(&self) -> u128 {
        self.peak_bytes
    }

    /// Execute the planned cast on its bound source column, funding all output
    /// allocations from `sink`.
    pub fn execute_in(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
        self.source
            .astype_with_precomputed_in(self.target, self.text_bytes, sink)
    }
}

fn utf8_cast_cell_max_bytes(dtype: DType) -> u128 {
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

fn str_to_numeric_needs_validity(col: &Column) -> bool {
    if let ColumnValues::Str(v) = &col.data {
        let n = col.len();
        let val = col.validity();
        let has_missing = (0..n).any(|i| !val.is_valid_in_bounds(i) || v.get(i).trim().is_empty());
        let has_present = (0..n).any(|i| val.is_valid_in_bounds(i) && !v.get(i).trim().is_empty());
        has_missing && has_present
    } else {
        false
    }
}

fn utf8_cast_payload_bytes(col: &Column) -> usize {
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
        text: &str,
        parser: Option<&datetime::Strptime<'_>>,
        tz: &Tz,
        errors: DatetimeParseErrors,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Option<i64>> {
        if text.trim().is_empty() || datetime::is_nat_text(text) {
            return Ok(None);
        }
        if let Some(parser) = parser {
            return parser.parse_in(text, tz, errors, sink);
        }
        parse_cell_errors(errors, datetime::parse_ns_in_tz(text, tz))
    }

    fn convert_datetime_cells_in(
        &self,
        sink: &mut crate::AllocSink<'_, '_>,
        role: &'static str,
        expected_new_missing: bool,
        mut convert: impl FnMut(usize, &mut crate::AllocSink<'_, '_>) -> Result<Option<i64>>,
    ) -> Result<Column> {
        let n = self.len();
        let mut cell_sink = sink.with_role(role);
        let mut values = cell_sink.vec::<i64>(n)?;
        let mut introduced_missing = false;
        for row in 0..n {
            let present = self.is_valid_in_bounds(row);
            let instant = if present { convert(row, &mut cell_sink)? } else { None };
            introduced_missing |= present && instant.is_none();
            values.try_push(instant.unwrap_or(datetime::NAT), &mut cell_sink)?;
        }
        let validity = if introduced_missing {
            if expected_new_missing {
                let mut vb = cell_sink.validity(n)?;
                vb.extend(values.as_slice().iter().map(|&ns| ns != datetime::NAT))?;
                vb.finish()?
            } else {
                let mut val_sink = cell_sink.scope_mut().sink("validity words");
                Validity::from_flags_in(
                    values.as_slice().iter().map(|&ns| ns != datetime::NAT),
                    false,
                    &mut val_sink,
                )?
            }
        } else {
            self.validity.clone()
        };
        for value in values.as_mut_slice() {
            if *value == datetime::NAT { *value = 0; }
        }
        let buf = cell_sink.buffer(values)?;
        Column::from_datetime_buffer(buf, validity)
    }

    /// Cast after checking eligibility and funding the physical output.
    #[doc(hidden)]
    pub fn astype_in_budget(&self, target: CastTarget<'_>, budget: &mut MemoryBudget) -> Result<Column> {
        let plan = CastPlan::for_column_target(self, target)?;
        if self.dtype() == target.dtype() {
            return Ok(self.clone());
        }
        let mut scope = budget.scope();
        let output = {
            let mut sink = scope.pre_reserve(target.role(), self.len(), plan.peak_bytes())?;
            plan.execute_in(&mut sink)?
        };
        scope.commit();
        Ok(output)
    }

    #[doc(hidden)]
    pub fn astype_in(
        &self,
        target: CastTarget<'_>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        self.astype_with_precomputed_in(target, None, sink)
    }

    fn astype_with_precomputed_in(
        &self,
        target: CastTarget<'_>,
        precomputed_text_bytes: Option<usize>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        let dtype = self.dtype();
        target.check(dtype)?;
        if dtype == target.dtype() {
            return Ok(self.clone());
        }
        if can_cast_fixed_numeric(dtype, target.dtype()) {
            return self.realize_fixed_cast_in(target.dtype(), false, sink);
        }
        match (target, &self.data) {
            (CastTarget::DType(to), ColumnValues::Str(values)) if to.is_numeric() => {
                Self::cast_str_to_numeric_in(values, self.validity(), to, sink)
            }
            (CastTarget::DType(DType::I64), ColumnValues::Datetime(values)) => {
                Column::from_i64_buffer(values.clone(), self.validity.clone())
            }
            (CastTarget::DType(DType::Utf8), _) => {
                self.cast_utf8_in(precomputed_text_bytes, sink)
            }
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
                        Some(datetime::Strptime::new_in_budget(fmt, sink.scope_mut().budget_mut())?)
                    }
                    _ => None,
                };
                let expected_new_missing = target.expected_new_missing(self);
                self.convert_datetime_cells_in(sink, target.role(), expected_new_missing, |row, cell_sink| {
                    let mut parse_sink = cell_sink.scope_mut().sink("strptime parse");
                    Self::parse_datetime_cell(
                        values.get(row),
                        parser.as_ref(),
                        tz,
                        errors,
                        &mut parse_sink,
                    )
                })
            }
            (CastTarget::Datetime { unit }, _) => {
                self.convert_datetime_cells_in(sink, target.role(), false, |row, _| {
                    unit.integer_to_ns(self.get_i64(row)).map(Some)
                })
            }
            (CastTarget::Ingest { unit, errors, nan_to_na, .. }, _) => {
                let expected_new_missing = target.expected_new_missing(self);
                self.convert_datetime_cells_in(sink, target.role(), expected_new_missing, |row, _| {
                    let Some(value) = self.valid_float_at(row) else {
                        return unit.integer_to_ns(self.get_i64(row)).map(Some);
                    };
                    if nan_to_na.is_na(value) {
                        return Ok(None);
                    }
                    parse_cell_errors(errors, datetime::epoch_float_to_ns(value, unit))
                })
            }
            _ => unreachable!("checked cast"),
        }
    }

    #[doc(hidden)]
    pub fn astype(&self, target: CastTarget<'_>) -> Result<Column> {
        self.astype_in_budget(target, &mut MemoryBudget::unbounded())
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

    fn cast_utf8_in(
        &self,
        precomputed_payload_len: Option<usize>,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        use std::fmt::Write;
        struct ReservedBytesWriter<'a> {
            data: &'a mut crate::materialization::AdmittedVec<u8>,
        }
        impl Write for ReservedBytesWriter<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let start = self.data.len();
                self.data.resize_within_capacity(start + s.len(), 0);
                self.data.as_mut_slice()[start..].copy_from_slice(s.as_bytes());
                Ok(())
            }
        }
        let payload_len = precomputed_payload_len.unwrap_or_else(|| utf8_cast_payload_bytes(self));
        let off_count = self.len().checked_add(1)
            .ok_or_else(|| crate::materialization::capacity_overflow("cast string offsets"))?;
        let exact = crate::materialization::utf8_buffer_bytes(self.len(), payload_len);
        if let Some(remaining) = sink.remaining_credit() {
            if exact > remaining {
                let mut ext_sink = sink.with_role("cast string bytes");
                ext_sink.extend_credit(off_count, exact - remaining)?;
            }
        }
        let mut offsets = {
            let mut off_sink = sink.with_role("cast string offsets");
            let mut v = off_sink.vec::<i64>(off_count)?;
            v.push_reserved(0);
            v
        };
        let mut data = {
            let mut data_sink = sink.with_role("cast string bytes");
            data_sink.vec::<u8>(payload_len)?
        };
        for row in 0..self.len() {
            if self.is_valid_in_bounds(row) {
                let mut writer = ReservedBytesWriter { data: &mut data };
                let _ = match &self.data {
                    ColumnValues::F64(v) => write!(writer, "{}", v[row]),
                    ColumnValues::F32(v) => write!(writer, "{}", v[row]),
                    ColumnValues::I64(v) => write!(writer, "{}", v[row]),
                    ColumnValues::I32(v) => write!(writer, "{}", v[row]),
                    ColumnValues::Bool(v) => writer.write_str(if v[row] { "True" } else { "False" }),
                    ColumnValues::Datetime(v) => datetime::write_ns(&mut writer, v[row]),
                    ColumnValues::Str(_) => unreachable!("str->str handled earlier"),
                };
            }
            let end = i64::try_from(data.len())
                .map_err(|_| crate::materialization::capacity_overflow("cast string offsets"))?;
            offsets.push_reserved(end);
        }
        let strings = StrBuffer::try_from_buffers(
            sink.buffer(offsets)?,
            sink.buffer(data)?,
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

    pub(crate) fn convert_for_write_in(
        &self,
        to: DType,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        if !to.accepts_write_from(self.dtype()) {
            return Err(VolasError::DType(format!("cannot store {} values in a {to} column", self.dtype())));
        }
        self.realize_fixed_cast_in(to, true, sink)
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
        let val_bytes = super::capacity::fixed_buffer_bytes(to, self.len());
        let mask_bytes = if staged && self.has_missing() && !self.validity.has_inline_missing_prefix() {
            crate::materialization::validity_bytes(self.len())
        } else {
            0
        };
        let output = {
            let mut sink = scope.pre_reserve(
                "cast values",
                self.len(),
                val_bytes.saturating_add(mask_bytes),
            )?;
            self.realize_fixed_cast_in(to, staged, &mut sink)?
        };
        scope.commit();
        Ok(output)
    }

    fn realize_fixed_cast_in(
        &self,
        to: DType,
        staged: bool,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        if self.dtype() == to {
            return Ok(self.clone());
        }
        let data = match to {
            DType::F64 => ColumnValues::F64(self.realize_numeric_values_in(
                sink, 0.0, ExactTarget::F64, ExactConverted::as_f64,
            )?),
            DType::F32 => ColumnValues::F32(self.realize_numeric_values_in(
                sink, 0.0, ExactTarget::F32, ExactConverted::as_f32,
            )?),
            DType::I64 => ColumnValues::I64(self.realize_numeric_values_in(
                sink, 0, ExactTarget::I64, ExactConverted::as_i64,
            )?),
            DType::I32 => ColumnValues::I32(self.realize_numeric_values_in(
                sink, 0, ExactTarget::I32, ExactConverted::as_i32,
            )?),
            DType::Bool => ColumnValues::Bool(self.realize_numeric_values_in(
                sink, false, ExactTarget::Bool, ExactConverted::as_bool,
            )?),
            _ => unreachable!("checked numeric cast"),
        };
        let validity = if staged && self.has_missing() {
            let mut vb = sink.validity(self.len())?;
            vb.extend((0..self.len()).map(|row| self.is_valid_in_bounds(row)))?;
            vb.finish()?
        } else {
            self.validity.clone()
        };
        Ok(Column { data, validity })
    }

    fn realize_numeric_values_in<T: crate::Element>(
        &self,
        sink: &mut crate::AllocSink<'_, '_>,
        missing: T,
        target: ExactTarget,
        project: impl Fn(ExactConverted) -> T,
    ) -> Result<Buffer<T>> {
        let mut val_sink = sink.with_role("cast values");
        let mut values = val_sink.vec::<T>(self.len())?;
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
            values.try_push(value, &mut val_sink)?;
        }
        val_sink.buffer(values)
    }

    /// Parse a str column into a numeric target for explicit `astype`: a
    /// present, non-empty cell parses (int target -> int literal, so `"1.5"`
    /// raises; float target -> float literal), an empty / whitespace / missing
    /// cell becomes NA, and any other non-empty string raises with the offending
    /// value. Never a silent NaN. `to` is numeric (caller guard).
    fn cast_str_to_numeric_in(
        v: &StrBuffer,
        val: &Validity,
        to: DType,
        sink: &mut crate::AllocSink<'_, '_>,
    ) -> Result<Column> {
        fn parse<T: crate::Element + Default>(
            values: &StrBuffer,
            valid: &Validity,
            sink: &mut crate::AllocSink<'_, '_>,
            parse: impl Fn(usize, &str) -> Result<T>,
        ) -> Result<Buffer<T>> {
            let mut val_sink = sink.with_role("cast values");
            let mut out = val_sink.vec::<T>(values.len())?;
            for (row, text) in values.iter().enumerate() {
                let text = text.trim();
                let value = if valid.is_valid_in_bounds(row) && !text.is_empty() {
                    parse(row, text)?
                } else {
                    T::default()
                };
                out.try_push(value, &mut val_sink)?;
            }
            val_sink.buffer(out)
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
        let n = v.len();
        let has_missing = (0..n).any(|i| !val.is_valid_in_bounds(i) || v.get(i).trim().is_empty());
        let has_present = (0..n).any(|i| val.is_valid_in_bounds(i) && !v.get(i).trim().is_empty());
        let all_missing = has_missing && !has_present;
        let data = match to {
            DType::F64 => ColumnValues::F64(parse(v, val, sink, |i, text| {
                let value = text.parse::<f64>().map_err(|_| bad(i, "float64"))?;
                if value.is_infinite() && !explicit_infinity(text) {
                    return Err(overflow(i, "float64"));
                }
                Ok(value)
            })?),
            DType::F32 => ColumnValues::F32(parse(v, val, sink, |i, text| {
                let value = text.parse::<f32>().map_err(|_| bad(i, "float32"))?;
                if value.is_infinite() && !explicit_infinity(text) {
                    return Err(overflow(i, "float32"));
                }
                Ok(value)
            })?),
            DType::I32 => ColumnValues::I32(parse(v, val, sink, |i, text| {
                text.parse::<i32>().map_err(|err| parse_int_err(i, "int32", err))
            })?),
            DType::I64 => ColumnValues::I64(parse(v, val, sink, |i, text| {
                text.parse::<i64>().map_err(|err| parse_int_err(i, "int64", err))
            })?),
            _ => unreachable!("numeric target checked before parsing"),
        };
        let validity = if !has_missing {
            Validity::dense()
        } else if all_missing {
            Validity::missing_prefix(n, n)
        } else {
            let mut vb = sink.validity(n)?;
            vb.extend((0..n).map(|i| val.is_valid_in_bounds(i) && !v.get(i).trim().is_empty()))?;
            vb.finish()?
        };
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
