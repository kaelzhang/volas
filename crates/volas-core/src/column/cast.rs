//! `Column` dtype casting and datetime conversion (`astype` / `to_datetime`).

use super::*;
use crate::{datetime::EpochUnit, FloatNaNMode, Tz};
pub use crate::datetime::DatetimeParseErrors;

mod exec;

pub(super) fn parse_cell_errors(errors: DatetimeParseErrors, parsed: Result<i64>) -> Result<Option<i64>> {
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

#[derive(Clone, Copy, Debug)]
enum CastRoute<'a> {
    ZeroCopy,
    F64 {
        values: crate::materialization::LayoutToken<crate::materialization::BufferLayout<f64>>,
        validity: Option<crate::materialization::LayoutToken<crate::materialization::ValidityLayout>>,
    },
    F32 {
        values: crate::materialization::LayoutToken<crate::materialization::BufferLayout<f32>>,
        validity: Option<crate::materialization::LayoutToken<crate::materialization::ValidityLayout>>,
    },
    I64 {
        values: crate::materialization::LayoutToken<crate::materialization::BufferLayout<i64>>,
        validity: Option<crate::materialization::LayoutToken<crate::materialization::ValidityLayout>>,
    },
    I32 {
        values: crate::materialization::LayoutToken<crate::materialization::BufferLayout<i32>>,
        validity: Option<crate::materialization::LayoutToken<crate::materialization::ValidityLayout>>,
    },
    Bool(crate::materialization::LayoutToken<crate::materialization::BufferLayout<bool>>),
    Utf8(crate::materialization::LayoutToken<crate::materialization::Utf8BufferLayout>),
    Datetime {
        values: crate::materialization::LayoutToken<crate::materialization::BufferLayout<i64>>,
        validity: Option<crate::materialization::LayoutToken<crate::materialization::ValidityLayout>>,
        parser: Option<crate::materialization::LayoutToken<datetime::StrptimeLayout<'a>>>,
    },
}

/// Single-owner cast plan binding a source [`Column`] and full [`CastTarget`]
/// for pricing and execution (`M12`, `M17`, `V-06`).
#[derive(Debug)]
pub struct CastPlan<'a> {
    source: &'a Column,
    target: CastTarget<'a>,
    plan: crate::materialization::AllocPlan,
    route: CastRoute<'a>,
    text_bytes: Option<usize>,
}

fn add_fixed_buffer_output(
    plan: &mut crate::materialization::AllocPlan,
    dtype: DType,
    rows: usize,
) -> Result<()> {
    use crate::materialization::BufferLayout;
    match dtype {
        DType::F64 => { plan.output(BufferLayout::<f64>::new(rows))?; }
        DType::F32 => { plan.output(BufferLayout::<f32>::new(rows))?; }
        DType::I64 | DType::Datetime => { plan.output(BufferLayout::<i64>::new(rows))?; }
        DType::I32 => { plan.output(BufferLayout::<i32>::new(rows))?; }
        DType::Bool => { plan.output(BufferLayout::<bool>::new(rows))?; }
        DType::Utf8 => unreachable!("fixed buffer layout called for Utf8"),
    }
    Ok(())
}

impl<'a> CastPlan<'a> {
    /// Validate eligibility and build the [`AllocPlan`] for casting a column of
    /// layout `(source, rows, text_bytes, has_validity)` to `target`.
    pub(crate) fn plan_layout(
        source: DType,
        rows: usize,
        text_bytes: Option<u128>,
        has_validity: bool,
        target: CastTarget<'_>,
    ) -> Result<crate::materialization::AllocPlan> {
        use crate::materialization::{AllocPlan, Utf8BufferLayout, ValidityLayout};
        target.check(source)?;
        let dst = target.dtype();
        if source == dst
            || matches!((target, source), (CastTarget::DType(DType::I64), DType::Datetime))
        {
            return Ok(AllocPlan::empty());
        }
        let mut plan = AllocPlan::empty();
        match dst {
            DType::Utf8 => {
                let payload = match text_bytes {
                    Some(bytes) => bytes,
                    None => (rows as u128).saturating_mul(utf8_cast_cell_max_bytes(source)),
                };
                let payload = usize::try_from(payload)
                    .map_err(|_| crate::materialization::capacity_overflow("cast string bytes"))?;
                plan.output(Utf8BufferLayout::new(rows, payload))?;
                if has_validity {
                    plan.output(ValidityLayout::new(rows))?;
                }
            }
            DType::Datetime => {
                if source == DType::Utf8 && rows > 0 {
                    if let CastTarget::Ingest { format: Some(fmt), .. } = target {
                        let _ = plan.scratch(datetime::StrptimeLayout(fmt))?;
                    }
                }
                add_fixed_buffer_output(&mut plan, dst, rows)?;
                if has_validity || target.metadata_may_introduce_missing(source, rows) {
                    plan.output(ValidityLayout::new(rows))?;
                }
            }
            dtype => {
                add_fixed_buffer_output(&mut plan, dtype, rows)?;
                if has_validity {
                    plan.output(ValidityLayout::new(rows))?;
                }
            }
        }
        Ok(plan)
    }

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
        match Self::plan_layout(source, rows, text_bytes, has_validity, target) {
            Ok(plan) => Ok(plan.peak_bytes()),
            Err(VolasError::Overflow(_)) => Ok(u128::MAX),
            Err(err) => Err(err),
        }
    }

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
                        use crate::materialization::AllocLayout as _;
                        let tok = datetime::StrptimeLayout(fmt).exact_bytes().unwrap_or(u128::MAX);
                        bytes = bytes.saturating_add(tok);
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

    /// Validate eligibility and compute the exact peak byte footprint for
    /// casting `col` to `target`.
    pub fn for_column(col: &'a Column, target: DType) -> Result<Self> {
        Self::for_column_target(col, CastTarget::DType(target))
    }

    /// Validate eligibility and compute the exact peak byte footprint for
    /// casting `col` to `target` (preserving epoch/ingest cast semantics).
    ///
    /// Fixed-layout casts (M16 cat (a)) are planned purely from metadata without
    /// scanning column values; `-> Utf8` (M16 cat (b)) measures formatted payload.
    #[doc(hidden)]
    pub fn for_column_target(col: &'a Column, target: CastTarget<'a>) -> Result<Self> {
        use crate::materialization::{AllocPlan, BufferLayout, Utf8BufferLayout, ValidityLayout};
        target.check(col.dtype())?;
        let dst = target.dtype();
        let rows = col.len();
        if col.dtype() == dst
            || matches!((col.dtype(), target), (DType::Datetime, CastTarget::DType(DType::I64)))
        {
            return Ok(CastPlan {
                source: col,
                target,
                plan: AllocPlan::empty(),
                route: CastRoute::ZeroCopy,
                text_bytes: None,
            });
        }
        let mut plan = AllocPlan::empty();
        let mut text_bytes = None;
        let route = match dst {
            DType::Utf8 => {
                let payload = utf8_cast_payload_bytes(col);
                text_bytes = Some(payload);
                CastRoute::Utf8(plan.output(Utf8BufferLayout::new(rows, payload))?)
            }
            DType::Datetime => {
                let parser = if col.dtype() == DType::Utf8 && rows > col.null_count() {
                    if let CastTarget::Ingest { format: Some(fmt), .. } = target {
                        Some(plan.scratch(datetime::StrptimeLayout(fmt))?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let values = plan.output(BufferLayout::<i64>::new(rows))?;
                let validity = if target.metadata_may_introduce_missing(col.dtype(), rows) {
                    Some(plan.output(ValidityLayout::new(rows))?)
                } else {
                    None
                };
                CastRoute::Datetime { values, validity, parser }
            }
            DType::F64 => {
                let values = plan.output(BufferLayout::<f64>::new(rows))?;
                let validity = if col.dtype() == DType::Utf8 && col.has_missing() {
                    Some(plan.output(ValidityLayout::new(rows))?)
                } else {
                    None
                };
                CastRoute::F64 { values, validity }
            }
            DType::F32 => {
                let values = plan.output(BufferLayout::<f32>::new(rows))?;
                let validity = if col.dtype() == DType::Utf8 && col.has_missing() {
                    Some(plan.output(ValidityLayout::new(rows))?)
                } else {
                    None
                };
                CastRoute::F32 { values, validity }
            }
            DType::I64 => {
                let values = plan.output(BufferLayout::<i64>::new(rows))?;
                let validity = if col.dtype() == DType::Utf8 && col.has_missing() {
                    Some(plan.output(ValidityLayout::new(rows))?)
                } else {
                    None
                };
                CastRoute::I64 { values, validity }
            }
            DType::I32 => {
                let values = plan.output(BufferLayout::<i32>::new(rows))?;
                let validity = if col.dtype() == DType::Utf8 && col.has_missing() {
                    Some(plan.output(ValidityLayout::new(rows))?)
                } else {
                    None
                };
                CastRoute::I32 { values, validity }
            }
            DType::Bool => CastRoute::Bool(plan.output(BufferLayout::<bool>::new(rows))?),
        };
        Ok(CastPlan {
            source: col,
            target,
            plan,
            route,
            text_bytes,
        })
    }

    /// Underlying [`AllocPlan`] for composing into an outer multi-column plan.
    #[inline]
    pub fn alloc_plan(&self) -> &crate::materialization::AllocPlan {
        &self.plan
    }

    /// Peak bytes required to execute this cast on the planned column.
    #[inline]
    pub fn peak_bytes(&self) -> u128 {
        self.plan.peak_bytes()
    }

    #[inline]
    pub(crate) fn has_strptime(&self) -> bool {
        matches!(self.route, CastRoute::Datetime { parser: Some(_), .. })
    }

    #[inline]
    pub(crate) fn output_only_bytes(&self) -> u128 {
        self.plan.retained_bytes()
    }

    /// Execute the planned cast on its bound source column, funding all output
    /// allocations from `sink`.
    pub fn execute_in(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
        self.source
            .astype_with_precomputed_in(self.target, self.text_bytes, sink)
    }

    /// Execute the planned cast on a pre-funded [`FundedPlan`] (`M16`/`M17`),
    /// spending the planned [`LayoutToken`]s directly and using
    /// `funded.growth_sink()` only for unplanned incremental growth.
    pub fn execute_funded(
        self,
        funded: &mut crate::materialization::FundedPlan<'_, '_>,
    ) -> Result<Column> {
        match self.route {
            CastRoute::ZeroCopy => {
                if self.source.dtype() == self.target.dtype() {
                    Ok(self.source.clone())
                } else {
                    let ColumnValues::Datetime(values) = &self.source.data else {
                        unreachable!("checked zero-copy datetime->i64");
                    };
                    Column::from_i64_buffer(values.clone(), self.source.validity.clone())
                }
            }
            CastRoute::Utf8(tok) => {
                let mut builder = funded.alloc(tok)?;
                self.source.fill_utf8_builder(&mut builder)?;
                Ok(Column {
                    data: ColumnValues::Str(builder.finish()?),
                    validity: self.source.validity.clone(),
                })
            }
            CastRoute::Datetime { values, validity, parser } => {
                self.source.execute_datetime_funded(self.target, values, validity, parser, funded)
            }
            CastRoute::F64 { values, validity } => self.source.execute_f64_funded(values, validity, funded),
            CastRoute::F32 { values, validity } => self.source.execute_f32_funded(values, validity, funded),
            CastRoute::I64 { values, validity } => self.source.execute_i64_funded(values, validity, funded),
            CastRoute::I32 { values, validity } => self.source.execute_i32_funded(values, validity, funded),
            CastRoute::Bool(tok) => self.source.execute_bool_funded(tok, funded),
        }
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
            let mut vb = cell_sink.validity(n)?;
            vb.extend(values.as_slice().iter().map(|&ns| ns != datetime::NAT))?;
            vb.finish()?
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
        use crate::materialization::{AllocPlan, Utf8BufferLayout};
        target.check(self.dtype())?;
        if self.dtype() == target.dtype() {
            return Ok(self.clone());
        }
        if matches!((self.dtype(), target), (DType::Datetime, CastTarget::DType(DType::I64))) {
            let ColumnValues::Datetime(values) = &self.data else {
                unreachable!("checked datetime");
            };
            return Column::from_i64_buffer(values.clone(), self.validity.clone());
        }
        // M16(b): check metadata floor for -> Utf8 before scanning values.
        if target.dtype() == DType::Utf8 {
            let mut floor_plan = AllocPlan::empty();
            floor_plan.output(Utf8BufferLayout::new(self.len(), 0))?;
            let mut floor_scope = budget.scope();
            let floor_funded = floor_plan.fund(&mut floor_scope, target.role(), self.len())?;
            drop(floor_funded);
        }
        let plan = CastPlan::for_column_target(self, target)?;
        let mut scope = budget.scope();
        let fund_role = if plan.has_strptime() && scope.ledger().limit() >= plan.output_only_bytes() {
            "strptime format tokens"
        } else {
            target.role()
        };
        let mut funded = plan.alloc_plan().fund(&mut scope, fund_role, self.len())?;
        let output = plan.execute_funded(&mut funded)?;
        drop(funded);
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
                let mut parser = None;
                self.convert_datetime_cells_in(sink, target.role(), |row, cell_sink| {
                    let text = values.get(row);
                    if text.trim().is_empty() || datetime::is_nat_text(text) {
                        return Ok(None);
                    }
                    if parser.is_none() {
                        if let Some(fmt) = format {
                            parser = Some(datetime::Strptime::new_in(fmt, cell_sink)?);
                        }
                    }
                    let mut parse_sink = cell_sink.with_role("strptime parse");
                    Self::parse_datetime_cell(
                        text,
                        parser.as_ref(),
                        tz,
                        errors,
                        &mut parse_sink,
                    )
                })
            }
            (CastTarget::Datetime { unit }, _) => {
                self.convert_datetime_cells_in(sink, target.role(), |row, _| {
                    unit.integer_to_ns(self.get_i64(row)).map(Some)
                })
            }
            (CastTarget::Ingest { unit, errors, nan_to_na, .. }, _) => {
                self.convert_datetime_cells_in(sink, target.role(), |row, _| {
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
        self.astype_in_budget(target, &mut MemoryBudget::tracked())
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

    /// Convert to `to` WITHOUT changing any present value, admitting the converted
    /// column against `budget` before allocating.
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
