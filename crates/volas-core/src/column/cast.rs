//! `Column` dtype casting and datetime conversion (`astype` / `to_datetime`).

use super::*;
use crate::{datetime::EpochUnit, FloatNaNMode, Tz, ValidityBuilder};

/// A checked lossless cast and its slots in the caller's allocation plan.
pub struct LosslessCast<'a> {
    source: &'a Column,
    to: DType,
    slots: Option<(crate::PlanSlot, crate::PlanSlot)>,
}

impl LosslessCast<'_> {
    /// Convert the input using the admitted output and scratch storage.
    pub fn execute(self, admitted: &mut crate::AdmittedPlan) -> Result<Column> {
        match self.slots {
            Some((values, scratch)) => self.source.convert_lossless_admitted(self.to, admitted, values, scratch),
            None => Ok(self.source.clone()),
        }
    }

    /// Consume the optional cast's slots when the caller no longer needs its result.
    pub fn discard(self, admitted: &mut crate::AdmittedPlan) {
        if let Some((values, scratch)) = self.slots {
            admitted.claim_external(values, 0);
            admitted.claim_external(scratch, 0);
        }
    }
}

/// How ingestion handles a datetime cell that fails to parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatetimeParseErrors {
    Raise,
    Coerce,
}

impl DatetimeParseErrors {
    fn cell(self, parsed: Result<i64>) -> Result<Option<i64>> {
        match parsed {
            Err(VolasError::Value(_) | VolasError::InvalidCastValue(_) | VolasError::PrecisionLoss(_))
                if self == Self::Coerce =>
            {
                Ok(None)
            }
            result => result.map(Some),
        }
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

    /// The storage casting `col` to this target writes, once the cast's dtype rule
    /// ([`check`](Self::check)) accepted `col`'s dtype — its refusal otherwise: the
    /// one checked action a column cast, a frame cast and a cast planned before its
    /// input exists ([`plan_cast_unbuilt`](crate::plan_cast_unbuilt)) share.
    pub fn action(self, col: &Column) -> Result<ColumnOpAction> {
        self.check(col.dtype())?;
        Ok(super::plan::cast_layout(self, col.dtype(), col.len()).for_column(col))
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
    /// Parse this column into a [`Column`] of datetime values (epoch ns, UTC). `Str`
    /// cells are parsed via [`datetime::parse_ns_in_tz`] (a naive string is read
    /// in `tz`, an offset-aware one is absolute); an already-`Datetime` column is
    /// shared back (cheap). Errors on an unparseable cell or an unsupported dtype.
    pub(crate) fn to_datetime_in(&self, tz: &crate::tz::Tz) -> Result<Column> {
        self.dtype().check_cast(DType::Datetime)?;
        self.parse_datetime(None, tz, DatetimeParseErrors::Raise, &MemoryBudget::host_default())
    }

    fn parse_datetime(&self, format: Option<&str>, tz: &Tz, errors: DatetimeParseErrors, budget: &MemoryBudget) -> Result<Column> {
        let ColumnValues::Str(values) = &self.data else {
            return Ok(self.clone());
        };
        let mut parser = None;
        self.convert_datetime_cells(|row| {
            let text = values.get(row);
            if text.trim().is_empty() || datetime::is_nat_text(text) {
                return Ok(None);
            }
            let parsed = if let Some(format) = format {
                if parser.is_none() {
                    parser = Some(datetime::Strptime::new_in_budget(format, budget)?);
                }
                return parser.as_ref().expect("compiled explicit format")
                    .parse_in_budget(text, tz, errors, budget);
            } else {
                datetime::parse_ns_in_tz(text, tz)
            };
            errors.cell(parsed)
        })
    }

    /// Cast integer epochs in the given unit to nanosecond timestamps.
    pub(crate) fn epoch_to_datetime(&self, unit: EpochUnit) -> Result<Column> {
        self.dtype().check_epoch_cast()?;
        self.convert_datetime_cells(|row| unit.integer_to_ns(self.get_i64(row)).map(Some))
    }

    /// Ingest float epochs rounded to the nearest nanosecond, preserving sub-`unit` fractions (matching
    /// `pandas.to_datetime(..., unit=...)`). Ingestion accepts 32- and 64-bit
    /// integers and floats.
    fn ingest_epoch(&self, unit: EpochUnit, errors: DatetimeParseErrors, nan_to_na: FloatNaNMode) -> Result<Column> {
        self.dtype().check_epoch(EpochConversion::Ingest)?;
        self.convert_datetime_cells(|row| {
            let Some(value) = self.valid_float_at(row) else {
                return unit.integer_to_ns(self.get_i64(row)).map(Some);
            };
            if nan_to_na.is_na(value) {
                return Ok(None);
            }
            errors.cell(datetime::epoch_float_to_ns(value, unit))
        })
    }

    /// Share the source mask until conversion introduces a new missing cell.
    fn convert_datetime_cells(&self, mut convert: impl FnMut(usize) -> Result<Option<i64>>) -> Result<Column> {
        let rows = self.len();
        let mut values = crate::reserve_rows(rows, "datetime values")?;
        let mut mask = None;
        for row in 0..rows {
            let present = self.is_valid_in_bounds(row);
            let instant = if present { convert(row)? } else { None };
            if present && instant.is_none() && mask.is_none() {
                let words = crate::repeat_rows(0, rows.div_ceil(u64::BITS as usize), "validity words")?;
                let mut builder = ValidityBuilder::new(words, rows);
                builder.extend((0..row).map(|i| self.is_valid_in_bounds(i)));
                mask = Some(builder);
            }
            if let Some(mask) = &mut mask {
                mask.extend([instant.is_some()]);
            }
            values.push(instant.unwrap_or(0));
        }
        let validity = mask.map_or_else(|| self.validity().clone(), ValidityBuilder::finish);
        Column::datetime_with(values, validity)
    }

    /// Cast to `target` (pandas `astype`, `pandas.to_datetime`) after admitting the
    /// cast column against `budget`; a dtype the cast does not take is refused before
    /// the admission, and a refused plan allocates nothing. The one entry of every
    /// dtype conversion: it admits the checked action the target derives for this
    /// column ([`CastTarget::action`]).
    #[doc(hidden)]
    pub fn astype_in_budget(&self, target: CastTarget<'_>, budget: &mut MemoryBudget) -> Result<Column> {
        let dtype = self.dtype();
        target.check(dtype)?;
        let layout = super::plan::cast_layout(target, dtype, self.len());
        let lower = layout.preflight();
        budget.check_transient(self.len(), lower.persistent_bytes() + lower.transient_bytes(), target.role())?;
        let plan = super::plan::ColumnOpPlan::for_action(self.len(), layout.for_column(self), target.role());
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let output = self.cast_to(target, &scope)?;
        admitted.record_output(0, self, &output);
        admitted.finish();
        scope.commit();
        Ok(output)
    }

    /// [`astype_in_budget`](Self::astype_in_budget) against the host's physical memory.
    #[doc(hidden)]
    pub fn astype(&self, target: CastTarget<'_>) -> Result<Column> {
        self.astype_in_budget(target, &mut crate::MemoryBudget::host_default())
    }

    /// The cast kernel of [`astype`](Self::astype), run inside an admission.
    pub(crate) fn cast_to(&self, target: CastTarget<'_>, budget: &MemoryBudget) -> Result<Column> {
        match (target, &self.data) {
            (CastTarget::DType(dtype), _) => self.cast(dtype),
            (CastTarget::Datetime { .. }, ColumnValues::Datetime(_) | ColumnValues::Str(_)) => self.to_datetime_in(&crate::tz::Tz::Utc),
            (CastTarget::Ingest { format, tz, errors, .. }, ColumnValues::Datetime(_) | ColumnValues::Str(_)) => {
                self.parse_datetime(format, tz, errors, budget)
            }
            (CastTarget::Datetime { unit }, _) => self.epoch_to_datetime(unit),
            (CastTarget::Ingest { unit, errors, nan_to_na, .. }, _) => self.ingest_epoch(unit, errors, nan_to_na),
        }
    }

    /// Cast to another dtype. A no-op when already the target dtype.
    pub(crate) fn cast(&self, to: DType) -> Result<Column> {
        if self.dtype() == to {
            return Ok(self.clone());
        }
        self.dtype().check_cast(to)?;
        // An int/bool source to an int/bool target keeps its missing cells and
        // converts present values exactly (no f64 round-trip; range-checked).
        if matches!(self.data, ColumnValues::I64(_) | ColumnValues::I32(_) | ColumnValues::Bool(_))
            && matches!(to, DType::I64 | DType::I32 | DType::Bool)
        {
            return self.cast_int_bool(to);
        }
        // `astype` is an EXPLICIT cast, so a str source to a numeric target parses
        // each cell rather than funnelling to a silent all-NaN (`to_f64_vec` reads
        // a str column as NaN): a valid numeric string converts, an empty/missing
        // cell becomes NA, any other non-empty string raises.
        if let ColumnValues::Str(v) = &self.data {
            if matches!(to, DType::F64 | DType::F32 | DType::I64 | DType::I32) {
                return Self::cast_str_to_numeric(v, &self.validity, to);
            }
        }
        match to {
            // a numeric / bool source to a float target: the lossless conversion
            // (an int past the float's exact range raises instead of rounding, a
            // finite float past float32's range raises instead of becoming inf).
            // Runs inside the caller's already-admitted plan without re-admitting
            // against host_default().
            DType::F64 => self.cast_to_f64(),
            DType::F32 => self.cast_to_f32(),
            DType::I64 => match &self.data {
                // Exact conversion for either float width: fractional floats raise
                // PrecisionLoss, NaN raises InvalidCastValue, out-of-range raises Overflow.
                ColumnValues::F64(_) | ColumnValues::F32(_) => {
                    let values = stats::try_collect(self.len(), (0..self.len()).map(|i| {
                        if !self.is_valid_in_bounds(i) { return Ok(0); }
                        exact_into(ExactValue::Float(self.get_f64(i)), ExactTarget::I64)
                            .map(ExactConverted::as_i64)
                    }))?;
                    Column::i64_with(values, self.validity.clone())
                }
                // int/bool sources are handled by `cast_int_bool` above.
                // The exact epoch nanoseconds; a NaT cell stays missing in the
                // int64 validity instead of surfacing the i64::MIN sentinel
                // as a value (pandas raises here; volas's native-NA int carries it).
                ColumnValues::Datetime(v) => Column::from_i64_buffer(v.clone(), self.validity.clone()),
                // unreachable: int/bool go through cast_int_bool, str through
                // cast_str_to_numeric, and F64/F32/Datetime are handled above.
                _ => unreachable!("non-numeric int64 cast handled earlier"), // LCOV_EXCL_LINE
            },
            // Numeric truthiness preserves validity and delegates every present value to
            // the single exactness owner: valid float NaN raises InvalidCastValueError,
            // ±inf and nonzero finite values convert to true, 0.0 / -0.0 convert to false.
            DType::Bool => {
                let values = stats::try_collect(self.len(), (0..self.len()).map(|i| {
                    if !self.is_valid_in_bounds(i) {
                        return Ok(false);
                    }
                    crate::numeric::float_to_bool_at(i, self.get_f64(i))
                }))?;
                Column::bool_with(values, self.validity().clone())
            }
            DType::I32 => {
                let values = stats::try_collect(self.len(), (0..self.len()).map(|i| {
                    if !self.is_valid_in_bounds(i) { return Ok(0); }
                    exact_into(ExactValue::Float(self.get_f64(i)), ExactTarget::I32)
                        .map(ExactConverted::as_i32)
                }))?;
                Column::i32_with(values, self.validity().clone())
            }
            DType::Utf8 => {
                let super::TextCastPrice { payload_bytes: payload, has_missing: has_nulls } =
                    self.text_cast_price();
                self.cast_utf8_pre_admitted(payload, has_nulls)
            }
            DType::Datetime => self.to_datetime_in(&crate::tz::Tz::Utc),
        }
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

    fn cast_to_f64(&self) -> Result<Column> {
        let n = self.len();
        let values = match &self.data {
            ColumnValues::F32(v) => stats::try_collect(n, (0..n).map(|i| {
                Ok(if self.validity.is_valid_in_bounds(i) { f64::from(v[i]) } else { 0.0 })
            }))?,
            _ => stats::try_collect(n, (0..n).map(|i| {
                if !self.is_valid(i) { return Ok(0.0); }
                exact_into(ExactValue::Int(i128::from(self.get_i64(i))), ExactTarget::F64)
                    .map(ExactConverted::as_f64)
            }))?,
        };
        Ok(Column::f64(values).with_validity(self.validity.clone()))
    }

    fn cast_to_f32(&self) -> Result<Column> {
        let n = self.len();
        let values = match &self.data {
            ColumnValues::F64(v) => stats::try_collect(n, (0..n).map(|i| {
                if !self.validity.is_valid_in_bounds(i) { return Ok(0.0); }
                exact_into(ExactValue::Float(v[i]), ExactTarget::F32).map(ExactConverted::as_f32)
            }))?,
            _ => stats::try_collect(n, (0..n).map(|i| {
                if !self.is_valid(i) { return Ok(0.0); }
                exact_into(ExactValue::Int(i128::from(self.get_i64(i))), ExactTarget::F32)
                    .map(ExactConverted::as_f32)
            }))?,
        };
        Ok(Column::f32(values).with_validity(self.validity.clone()))
    }

    fn cast_utf8_pre_admitted(&self, payload: u128, has_nulls: bool) -> Result<Column> {
        let n = self.len();
        let data_len = usize::try_from(payload)
            .map_err(|_| crate::materialization::capacity_overflow("cast column bytes"))?;
        let mut builder = crate::strbuf::StrBufferBuilder::try_with_capacities_admitted(n, data_len)?;
        // Each cell's text and price follow the same encoding.
        let mut scratch = String::new();
        let cells = self.for_each_text_cell(|cell| {
            scratch.clear();
            cell.write(&mut scratch);
            builder.push(&scratch);
        });
        debug_assert!(cells, "a text column is returned before its cast to text");
        let validity = if has_nulls { self.validity.clone() } else { Validity::dense() };
        Ok(Column { data: ColumnValues::Str(builder.finish()), validity })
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
        if self.dtype() == to { return Ok(self.clone()); }
        let mut mat = crate::MaterializationPlan::new("lossless cast bytes", self.len());
        let cast = self.plan_lossless_cast(to, &mut mat, crate::Lifetime::Persistent, 0)?;
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let out = cast.execute(&mut admitted)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    }

    /// Plan a lossless conversion, including its intermediate integer storage.
    #[doc(hidden)]
    pub fn plan_lossless_cast<'a>(
        &'a self, to: DType, mat: &mut crate::MaterializationPlan, lifetime: crate::Lifetime, scratch_stage: u8,
    ) -> Result<LosslessCast<'a>> {
        let n = self.len();
        let slots = if !to.accepts_write_from(self.dtype()) {
            return Err(VolasError::DType(format!("cannot store {} values in a {to} column", self.dtype())));
        } else if self.dtype() == to {
            None
        } else {
            let validity = if matches!(to, DType::I32 | DType::I64) {
                crate::ValiditySpec::Bitmap { rows: n }
            } else {
                crate::ValiditySpec::None
            };
            let values = mat.push(
                crate::BufferKind::FixedColumn { dtype: to, rows: n, spare: 0, validity },
                crate::SharingMode::Owned, lifetime,
            );
            let scratch = if to == DType::I32 {
                mat.push(crate::BufferKind::RawWords { count: n, elem_bytes: 8 },
                    crate::SharingMode::Owned, crate::Lifetime::Transient { stage: scratch_stage })
            } else {
                values
            };
            Some((values, scratch))
        };
        Ok(LosslessCast { source: self, to, slots })
    }

    fn convert_lossless_admitted(
        &self, to: DType, admitted: &mut crate::AdmittedPlan, values: crate::PlanSlot, scratch: crate::PlanSlot,
    ) -> Result<Column> {
        let n = self.len();
        // each present cell as an exact integer or a float (never both)
        let cell = |i: usize| -> Option<ExactValue> {
            self.is_valid(i).then(|| match &self.data {
                ColumnValues::F64(v) => ExactValue::Float(v[i]),
                ColumnValues::F32(v) => ExactValue::Float(f64::from(v[i])),
                _ => ExactValue::Int(i128::from(self.get_i64(i))),
            })
        };
        Ok(match to {
            DType::F64 => {
                let mut out = admitted.alloc_vec(values, n)?;
                match &self.data {
                    ColumnValues::F32(v) =>
                        out.extend((0..n).map(|i| if self.validity.is_valid_in_bounds(i) { f64::from(v[i]) } else { 0.0 })),
                    _ => {
                        for i in 0..n {
                            out.push(if self.is_valid(i) {
                                exact_into(ExactValue::Int(i128::from(self.get_i64(i))), ExactTarget::F64)?.as_f64()
                            } else {
                                0.0
                            });
                        }
                    }
                }
                Column::f64(out).with_validity(self.validity.clone())
            }
            DType::F32 => {
                let mut out = admitted.alloc_vec(values, n)?;
                match &self.data {
                    ColumnValues::F64(v) => {
                        for i in 0..n {
                            out.push(if self.is_valid_in_bounds(i) {
                                exact_into(ExactValue::Float(v[i]), ExactTarget::F32)?.as_f32()
                            } else { 0.0 });
                        }
                    }
                    _ => {
                        for i in 0..n {
                            out.push(if self.is_valid(i) {
                                exact_into(ExactValue::Int(i128::from(self.get_i64(i))), ExactTarget::F32)?.as_f32()
                            } else {
                                0.0
                            });
                        }
                    }
                }
                Column::f32(out).with_validity(self.validity.clone())
            }
            _ => {
                // I64 / I32 (the remaining numeric targets)
                let target = ExactTarget::from_dtype(to).expect("integer lossless target");
                let valid = admitted.alloc_validity_from_iter(values, n, (0..n).map(|i| self.is_valid(i)))?;
                let mut ints = admitted.alloc_vec(scratch, n)?;
                let mut narrow = if to == DType::I32 {
                    admitted.alloc_vec(values, n)?
                } else {
                    Vec::new()
                };
                for i in 0..n {
                    ints.push(match cell(i) {
                        None => 0, // placeholder under the carried validity
                        Some(v) => exact_into(v, target)?.as_i64(),
                    });
                }
                if to == DType::I64 {
                    Column::i64_masked(ints, valid)
                } else {
                    for x in ints {
                        narrow.push(x as i32);
                    }
                    Column::i32_masked(narrow, valid)
                }
            }
        })
    }

    /// Cast an int/bool column to another int/bool dtype, carrying its validity (a
    /// missing cell stays missing) and converting present values exactly (no f64
    /// round-trip). Only a present, out-of-range value (a large `i64` into `i32`)
    /// errors; a missing cell never does.
    fn cast_int_bool(&self, to: DType) -> Result<Column> {
        let validity = self.validity().clone();
        let narrow_i32 = |v: &[i64]| -> Result<Vec<i32>> {
            stats::try_collect(v.len(), v.iter().enumerate().map(|(i, &x)| {
                if validity.is_valid(i) {
                    exact_into(ExactValue::Int(i128::from(x)), ExactTarget::I32).map(ExactConverted::as_i32)
                } else {
                    Ok(0)
                }
            }))
        };
        match (&self.data, to) {
            (ColumnValues::I64(v), DType::I32) => Ok(Column::i32_masked(narrow_i32(v)?, validity)),
            (ColumnValues::I64(v), DType::Bool) => Ok(Column::bool_masked(
                stats::collect_rows(v.iter().map(|&x| x != 0))?,
                validity,
            )),
            (ColumnValues::I32(v), DType::I64) => Ok(Column::i64_masked(
                stats::collect_rows(v.iter().map(|&x| x as i64))?,
                validity,
            )),
            (ColumnValues::I32(v), DType::Bool) => Ok(Column::bool_masked(
                stats::collect_rows(v.iter().map(|&x| x != 0))?,
                validity,
            )),
            (ColumnValues::Bool(v), DType::I64) => Ok(Column::i64_masked(
                stats::collect_rows(v.iter().map(|&b| b as i64))?,
                validity,
            )),
            (ColumnValues::Bool(v), DType::I32) => Ok(Column::i32_masked(
                stats::collect_rows(v.iter().map(|&b| b as i32))?,
                validity,
            )),
            _ => unreachable!("same-dtype is handled in cast"), // LCOV_EXCL_LINE
        }
    }

    /// Parse a str column into a numeric target for explicit `astype`: a
    /// present, non-empty cell parses (int target -> int literal, so `"1.5"`
    /// raises; float target -> float literal), an empty / whitespace / missing
    /// cell becomes NA, and any other non-empty string raises with the offending
    /// value. Never a silent NaN. `to` is numeric (caller guard).
    fn cast_str_to_numeric(v: &StrBuffer, val: &Validity, to: DType) -> Result<Column> {
        // Parse valid nonblank cells and mark the remaining cells missing.
        let parse_me: Vec<bool> = stats::collect_rows(
            (0..v.len()).map(|i| val.is_valid(i) && !v.get(i).trim().is_empty()),
        )?;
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
        let validity = Validity::from_valid_iter(v.len(), parse_me.iter().copied())?;
        match to {
            DType::F64 => {
                let mut out = crate::repeat_rows(0.0_f64, v.len(), "cast values")?;
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        let text = v.get(i).trim();
                        let value = text.parse::<f64>().map_err(|_| bad(i, "float64"))?;
                        if value.is_infinite() && !explicit_infinity(text) {
                            return Err(overflow(i, "float64"));
                        }
                        *slot = value;
                    }
                }
                Column::f64_with(out, validity)
            }
            DType::F32 => {
                let mut out = crate::repeat_rows(0.0_f32, v.len(), "cast values")?;
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        let text = v.get(i).trim();
                        let value = text.parse::<f32>().map_err(|_| bad(i, "float32"))?;
                        if value.is_infinite() && !explicit_infinity(text) {
                            return Err(overflow(i, "float32"));
                        }
                        *slot = value;
                    }
                }
                Column::f32_with(out, validity)
            }
            // int targets: parse an integer literal (no funnel, so "1.5" raises
            // rather than truncating), carrying the blank/missing cells as NA.
            DType::I32 => {
                let mut out = crate::repeat_rows(0i32, v.len(), "cast values")?;
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        *slot = v
                            .get(i)
                            .trim()
                            .parse::<i32>()
                            .map_err(|err| parse_int_err(i, "int32", err))?;
                    }
                }
                Ok(Column::i32_masked(out, validity))
            }
            _ => {
                let mut out = crate::repeat_rows(0i64, v.len(), "cast values")?;
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        *slot = v
                            .get(i)
                            .trim()
                            .parse::<i64>()
                            .map_err(|err| parse_int_err(i, "int64", err))?;
                    }
                }
                Ok(Column::i64_masked(out, validity))
            }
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
