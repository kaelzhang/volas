//! `Column` dtype casting and datetime conversion (`astype` / `to_datetime`).

use super::*;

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

/// What `astype` casts a column to: a dtype; a datetime read from a text or
/// datetime column (parsed / shared) or from an int64 / float64 epoch counted in
/// `unit` (`"s"` / `"ms"` / `"us"` / `"ns"`) and truncated to it
/// (`astype('datetime64[unit]')`); or a datetime ingested as `pandas.to_datetime`
/// reads it: text parsed (by the strptime `format` when one is given) with a
/// zone-less wall clock read in `tz` (`&Tz::Utc` for UTC) and an offset-aware one
/// absolute, a datetime shared, and an int32 / int64 / float32 / float64 epoch in
/// `unit` rounded to the nearest nanosecond.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastTarget<'a> {
    DType(DType),
    Datetime { unit: &'a str },
    Ingest { unit: &'a str, format: Option<&'a str>, tz: &'a crate::tz::Tz },
}

impl CastTarget<'_> {
    /// The dtype every cast column has.
    pub fn dtype(self) -> DType {
        match self {
            Self::DType(dtype) => dtype,
            Self::Datetime { .. } | Self::Ingest { .. } => DType::Datetime,
        }
    }

    /// The planned operation whose storage the cast admits.
    pub fn op(self) -> ColumnOp {
        match self {
            Self::Ingest { .. } => ColumnOp::IngestDatetime,
            target => ColumnOp::Astype(target.dtype()),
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
    pub fn check_cast(self, to: DType) -> Result<()> {
        match (self, to) {
            (from, to) if from == to => Ok(()),
            // a datetime -> float cast is a lossy reinterpret of the i64 epoch-ns
            // (values past 2^53 quantize to ~256ns), so reject it (pandas does too).
            // `astype('int64')` gives the exact ns; an explicit `to_numpy(dtype=...)`
            // export is the deliberate opt-in lossy channel.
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
            // str -> bool has no parse policy (owner ruling: error), and a datetime
            // has no truthiness.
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
    /// numbers (int64 / float64), decided by the dtype alone — the rule that cast
    /// applies first, published for a caller planning it.
    pub fn check_epoch_cast(self) -> Result<()> {
        self.check_epoch(EpochConversion::Cast)
    }

    fn check_epoch(self, conversion: EpochConversion) -> Result<()> {
        match (self, conversion) {
            (DType::I64 | DType::F64, _) | (DType::I32 | DType::F32, EpochConversion::Ingest) => Ok(()),
            (other, conversion) => Err(unreadable_epoch(other, conversion)),
        }
    }
}

/// The error of an epoch conversion over a `dtype` column it cannot read.
fn unreadable_epoch(dtype: DType, conversion: EpochConversion) -> VolasError {
    let expected = match conversion {
        EpochConversion::Cast => "int64 / float64",
        EpochConversion::Ingest => "int32 / int64 / float32 / float64",
    };
    VolasError::DType(format!("cannot read a {dtype} column as an epoch timestamp (need {expected})"))
}

/// The error of a `pandas.to_datetime` ingestion of a `dtype` column it cannot read.
pub(super) fn unreadable_ingestion(dtype: DType) -> VolasError {
    unreadable_epoch(dtype, EpochConversion::Ingest)
}

impl Column {
    /// Parse this column into a [`Column`] of datetime values (epoch ns, UTC). `Str`
    /// cells are parsed via [`datetime::parse_cell_ns_in_tz`] (a naive string is read
    /// in `tz`, an offset-aware one is absolute); an already-`Datetime` column is
    /// shared back (cheap). Errors on an unparseable cell or an unsupported dtype.
    pub(crate) fn to_datetime_in(&self, tz: &crate::tz::Tz) -> Result<Column> {
        self.dtype().check_cast(DType::Datetime)?;
        match self {
            Column { data: ColumnData::Str(v, val) } => {
                let mut out = Vec::with_capacity(v.len());
                for (i, s) in v.iter().enumerate() {
                    // A missing (NA) string cell — or a present but empty/blank one —
                    // parses to NaT, matching read_csv(parse_dates) and pandas
                    // `to_datetime("")`. A non-empty unparseable string still errors.
                    if !val.is_valid(i) || s.trim().is_empty() {
                        out.push(datetime::NAT);
                        continue;
                    }
                    out.push(datetime::parse_cell_ns_in_tz(s, tz)?);
                }
                Ok(Column::datetime(out))
            }
            // a datetime column: the rule above admits nothing else
            _ => Ok(self.clone()),
        }
    }

    /// Parse a text column by the explicit strptime `format` (pandas `format=`):
    /// faster and unambiguous. A missing, blank or NaT-word cell is `NaT`; any other
    /// cell must match the format, a zone-less one read in `tz`. Each row is written
    /// into one exactly sized buffer.
    fn to_datetime_formatted(&self, format: &str, tz: &crate::tz::Tz) -> Result<Column> {
        let Column { data: ColumnData::Str(v, val) } = self else {
            return self.to_datetime_in(tz);
        };
        let parser = datetime::Strptime::new(format);
        stats::try_collect(v.len(), v.iter().enumerate().map(|(i, s)| {
            if !val.is_valid(i) || s.trim().is_empty() || datetime::is_nat_text(s) {
                Ok(datetime::NAT)
            } else {
                parser.parse(s, tz)
            }
        }))
        .map(Column::datetime)
    }

    /// Cast an int64 or float64 epoch column to a UTC `Datetime` column, scaling by
    /// `unit` (`"s"` / `"ms"` / `"us"` / `"ns"`). Float epochs are **truncated** to
    /// the whole `unit` (matching a NumPy / pandas `astype('datetime64[unit]')`
    /// cast). The robust ingestion path for exchange APIs that return numeric
    /// timestamps.
    pub(crate) fn epoch_to_datetime(&self, unit: &str) -> Result<Column> {
        // a float epoch past the int64 range is unconvertible, never saturated
        self.epoch_to_datetime_with(unit, EpochConversion::Cast, |x| match i64::try_from_f64(x.trunc()) {
            Some(whole) => datetime::epoch_to_ns(whole, unit),
            None => datetime::epoch_to_ns_f64(x.trunc(), unit),
        })
    }

    /// Like [`epoch_to_datetime`](Self::epoch_to_datetime) but **rounds** float
    /// epochs to the nearest nanosecond, preserving sub-`unit` fractions (matching
    /// `pandas.to_datetime(..., unit=...)`). Ingestion accepts 32- and 64-bit
    /// integers and floats.
    pub(crate) fn epoch_to_datetime_rounded(&self, unit: &str) -> Result<Column> {
        self.epoch_to_datetime_with(unit, EpochConversion::Ingest, |x| datetime::epoch_to_ns_f64(x, unit))
    }

    /// Shared epoch → `Datetime` conversion; `f64_to_ns` chooses how float epochs
    /// map to nanoseconds (truncate vs round). Integers always scale exactly.
    fn epoch_to_datetime_with(
        &self,
        unit: &str,
        conversion: EpochConversion,
        f64_to_ns: impl Fn(f64) -> Result<i64>,
    ) -> Result<Column> {
        datetime::validate_epoch_unit(unit)?;
        self.dtype().check_epoch(conversion)?;
        match (self, conversion) {
            // A missing input maps to `NaT`, not 1970 / an error: read the integer
            // validity bit, and treat a float `NaN` as missing. Every present value
            // passes the instant gate (an unknown unit or an out-of-range instant
            // raises — never saturates or lands on `NaT`).
            // Every arm collects into one exactly sized buffer (the admitted plan's
            // slot), never a doubling `collect` of a `Result` iterator.
            (Column { data: ColumnData::I64(v, val) }, _) => stats::try_collect(v.len(), v.iter().enumerate().map(|(i, &x)| {
                if val.is_valid(i) { datetime::epoch_to_ns(x, unit) } else { Ok(datetime::NAT) }
            }))
            .map(Column::datetime),
            (Column { data: ColumnData::I32(v, val) }, EpochConversion::Ingest) => stats::try_collect(v.len(), v.iter().enumerate().map(|(i, &x)| {
                if val.is_valid(i) { datetime::epoch_to_ns(i64::from(x), unit) } else { Ok(datetime::NAT) }
            }))
            .map(Column::datetime),
            (Column { data: ColumnData::F64(v) }, _) => {
                stats::try_collect(v.len(), v.iter().map(|&x| if x.is_nan() { Ok(datetime::NAT) } else { f64_to_ns(x) }))
                    .map(Column::datetime)
            }
            (Column { data: ColumnData::F32(v) }, EpochConversion::Ingest) => {
                stats::try_collect(v.len(), v.iter().map(|&x| if x.is_nan() { Ok(datetime::NAT) } else { f64_to_ns(f64::from(x)) }))
                    .map(Column::datetime)
            }
            _ => unreachable!("refused by DType::check_epoch"), // LCOV_EXCL_LINE
        }
    }

    /// Cast to `target` (pandas `astype`, `pandas.to_datetime`) after admitting the
    /// cast column against `budget`; a refused plan allocates nothing. The one
    /// entry of every dtype conversion.
    pub fn astype_in_budget(&self, target: CastTarget<'_>, budget: &mut crate::MemoryBudget) -> Result<Column> {
        self.admitted(target.op(), budget, |col| col.cast_to(target))
    }

    /// [`astype_in_budget`](Self::astype_in_budget) against the host's physical memory.
    pub fn astype(&self, target: CastTarget<'_>) -> Result<Column> {
        self.astype_in_budget(target, &mut crate::MemoryBudget::host_default())
    }

    /// The cast kernel of [`astype`](Self::astype), run inside an admission.
    pub(crate) fn cast_to(&self, target: CastTarget<'_>) -> Result<Column> {
        match (target, &self.data) {
            (CastTarget::DType(dtype), _) => self.cast(dtype),
            (CastTarget::Datetime { .. }, ColumnData::Datetime(_) | ColumnData::Str(..)) => self.to_datetime_in(&crate::tz::Tz::Utc),
            (CastTarget::Ingest { format: None, tz, .. }, ColumnData::Datetime(_) | ColumnData::Str(..)) => self.to_datetime_in(tz),
            (CastTarget::Ingest { format: Some(format), tz, .. }, ColumnData::Datetime(_) | ColumnData::Str(..)) => {
                self.to_datetime_formatted(format, tz)
            }
            (CastTarget::Datetime { unit }, _) => self.epoch_to_datetime(unit),
            (CastTarget::Ingest { unit, .. }, _) => self.epoch_to_datetime_rounded(unit),
        }
    }

    /// Cast to another dtype (best-effort, pandas `astype`-like). A no-op when
    /// already the target dtype.
    pub(crate) fn cast(&self, to: DType) -> Result<Column> {
        if self.dtype() == to {
            return Ok(self.clone());
        }
        self.dtype().check_cast(to)?;
        // An int/bool source to an int/bool target keeps its missing cells and
        // converts present values exactly (no f64 round-trip; range-checked).
        if matches!(self, Column { data: ColumnData::I64(..) } | Column { data: ColumnData::I32(..) } | Column { data: ColumnData::Bool(..) })
            && matches!(to, DType::I64 | DType::I32 | DType::Bool)
        {
            return self.cast_int_bool(to);
        }
        // `astype` is an EXPLICIT cast, so a str source to a numeric target parses
        // each cell rather than funnelling to a silent all-NaN (`to_f64_vec` reads
        // a str column as NaN): a valid numeric string converts, an empty/missing
        // cell becomes NA, any other non-empty string raises.
        if let Column { data: ColumnData::Str(v, val) } = self {
            if matches!(to, DType::F64 | DType::F32 | DType::I64 | DType::I32) {
                return Self::cast_str_to_numeric(v, val, to);
            }
        }
        match to {
            // a numeric / bool source to a float target: the lossless conversion
            // (an int past the float's exact range raises instead of rounding, a
            // finite float past float32's range raises instead of becoming inf).
            DType::F64 | DType::F32 => self.convert_lossless(to),
            DType::I64 => match self {
                // An explicit int64 cast truncates either float width toward zero.
                // A float64 column is read in place, a float32 one widened once.
                Column { data: ColumnData::F64(_) } | Column { data: ColumnData::F32(_) } => truncate_to_i64(&self.f64_domain("astype")?),
                // int/bool sources are handled by `cast_int_bool` above.
                // The exact epoch nanoseconds; a NaT cell stays missing in the
                // int64 validity instead of surfacing the i64::MIN sentinel
                // as a value (pandas raises here; volas's native-NA int carries it).
                Column { data: ColumnData::Datetime(v) } => {
                    let validity = Validity::from_valid_iter(v.len(), (0..v.len()).map(|i| self.is_valid(i)))?;
                    Ok(Column::i64_masked(v.to_vec(), validity))
                }
                // unreachable: int/bool go through cast_int_bool, str through
                // cast_str_to_numeric, and F64/F32/Datetime are handled above.
                _ => unreachable!("non-numeric int64 cast handled earlier"), // LCOV_EXCL_LINE
            },
            // numeric -> bool is pandas-nullable truthiness (owner ruling
            // 2026-06-12): nonzero -> True (incl ±inf), zero -> False, and a
            // missing float cell (NaN) STAYS missing — never numpy's
            // NaN-is-truthy footgun. int sources go through `cast_int_bool`.
            DType::Bool => match self {
                Column { data: ColumnData::F64(v) } => Ok(Column::bool_masked(
                    v.iter().map(|&x| x != 0.0).collect(),
                    Validity::from_valid_iter(v.len(), v.iter().map(|x| !x.is_nan()))?,
                )),
                Column { data: ColumnData::F32(v) } => Ok(Column::bool_masked(
                    v.iter().map(|&x| x != 0.0).collect(),
                    Validity::from_valid_iter(v.len(), v.iter().map(|x| !x.is_nan()))?,
                )),
                // str / datetime sources are refused by `check_cast`
                _ => unreachable!("refused by DType::check_cast"), // LCOV_EXCL_LINE
            },
            DType::I32 => {
                let v = self.f64_domain("astype")?;
                stats::try_collect(v.len(), v.iter().map(|&x| i32::try_from_f64(x).ok_or_else(|| float_to_int32_error(x)))).map(Column::i32)
            }
            // EVERY source's missing cells stay missing in the str target —
            // including the in-band sentinels (float NaN, datetime NaT), which the
            // raw bitmap doesn't cover. Without this, stringify materialises the
            // sentinel as a literal 'NaN'/'NaT' value as a present string. The unified is_valid covers all three NA forms.
            DType::Utf8 => {
                let n = self.len();
                let payload = super::plan::astype_str_payload_bytes(self);
                let has_nulls = self.has_missing();
                let kind = crate::BufferKind::StrColumn {
                    rows: n,
                    spare_rows: 0,
                    payload_bytes: payload,
                    spare_bytes: 0,
                    validity: if has_nulls {
                        crate::ValiditySpec::Bitmap { rows: n }
                    } else {
                        crate::ValiditySpec::None
                    },
                };
                let mut budget = crate::MemoryBudget::host_default();
                let (plan, slot) = crate::MaterializationPlan::single("cast column bytes", n, kind);
                let mut admitted = plan.admit(&mut budget)?;
                let out = self.cast_utf8_admitted(payload, has_nulls, &mut admitted, slot)?;
                admitted.finish();
                Ok(out)
            }
            DType::Datetime => self.to_datetime_in(&crate::tz::Tz::Utc),
        }
    }

    fn cast_utf8_admitted(
        &self,
        payload: u128,
        has_nulls: bool,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        let n = self.len();
        let data_len = usize::try_from(payload)
            .map_err(|_| crate::materialization::reservation_error(n, "cast column bytes"))?;
        let mut builder = admitted.alloc_str_builder(slot, n, 0, data_len, 0)?;
        let mut scratch = String::new();
        use std::fmt::Write as _;
        match self {
            Column { data: ColumnData::F64(v) } => {
                for &x in v.iter() {
                    if x.is_nan() {
                        builder.push("");
                    } else {
                        scratch.clear();
                        let _ = write!(scratch, "{x}");
                        builder.push(&scratch);
                    }
                }
            }
            Column { data: ColumnData::F32(v) } => {
                for &x in v.iter() {
                    if x.is_nan() {
                        builder.push("");
                    } else {
                        scratch.clear();
                        let _ = write!(scratch, "{x}");
                        builder.push(&scratch);
                    }
                }
            }
            Column { data: ColumnData::I64(v, val) } => {
                for (i, &x) in v.iter().enumerate() {
                    if val.is_valid_in_bounds(i) {
                        scratch.clear();
                        let _ = write!(scratch, "{x}");
                        builder.push(&scratch);
                    } else {
                        builder.push("");
                    }
                }
            }
            Column { data: ColumnData::I32(v, val) } => {
                for (i, &x) in v.iter().enumerate() {
                    if val.is_valid_in_bounds(i) {
                        scratch.clear();
                        let _ = write!(scratch, "{x}");
                        builder.push(&scratch);
                    } else {
                        builder.push("");
                    }
                }
            }
            Column { data: ColumnData::Bool(v, val) } => {
                for (i, &b) in v.iter().enumerate() {
                    if val.is_valid_in_bounds(i) {
                        builder.push(if b { "True" } else { "False" });
                    } else {
                        builder.push("");
                    }
                }
            }
            Column { data: ColumnData::Datetime(v) } => {
                for &ns in v.iter() {
                    if ns == datetime::NAT {
                        builder.push("");
                    } else {
                        scratch.clear();
                        let _ = datetime::write_ns(&mut scratch, ns);
                        builder.push(&scratch);
                    }
                }
            }
            Column { data: ColumnData::Str(..) } => unreachable!("same-dtype returned above"), // LCOV_EXCL_LINE
        }
        let validity = if has_nulls {
            admitted.alloc_validity_from_iter(slot, n, (0..n).map(|i| self.is_valid(i)))?
        } else {
            Validity::dense()
        };
        Ok(Column { data: ColumnData::Str(builder.finish(), validity) })
    }

    /// Convert to `to` WITHOUT changing any present value — the one lossless
    /// conversion owner behind target-typed writes and ingress. A
    /// missing cell stays missing (NaN / NA / NaT of the target); a present value
    /// converts when the target holds it exactly and raises otherwise:
    /// - int / bool -> float: exact or a `DType` error (`2^53 + 1` is not a float64);
    /// - float -> int: integral and in range, else a `DType` (`2.5`) or `Overflow`
    ///   (`1e20`) error;
    /// - int -> narrower int: in range, else an `Overflow` error;
    /// - float64 -> float32: rounds to the nearest float32 (the float dtype's own
    ///   precision) but a finite value past the float32 range is an `Overflow` error
    ///   (never a silent `inf`);
    /// - `bool` / `str` / `datetime` targets accept only their own dtype.
    pub fn convert_lossless(&self, to: DType) -> Result<Column> {
        if self.dtype() == to { return Ok(self.clone()); }
        let mut mat = crate::MaterializationPlan::new("lossless cast bytes", self.len());
        let cast = self.plan_lossless_cast(to, &mut mat, crate::Lifetime::Persistent, 0)?;
        let mut admitted = mat.admit(&mut crate::MemoryBudget::host_default())?;
        let out = cast.execute(&mut admitted)?;
        admitted.finish();
        Ok(out)
    }

    /// Plan a lossless conversion, including its intermediate integer storage.
    pub fn plan_lossless_cast<'a>(
        &'a self, to: DType, mat: &mut crate::MaterializationPlan, lifetime: crate::Lifetime, scratch_stage: u8,
    ) -> Result<LosslessCast<'a>> {
        let n = self.len();
        let slots = if self.dtype() == to {
            None
        } else {
            if !(self.dtype().is_numeric() || self.dtype() == DType::Bool) || !to.is_numeric() {
                return Err(VolasError::DType(format!("cannot store {} values in a {to} column", self.dtype())));
            }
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
        let inexact = |x: &dyn std::fmt::Display| {
            VolasError::DType(format!("{x} is not exactly representable as {to}"))
        };
        let out_of_range =
            |x: &dyn std::fmt::Display| VolasError::Overflow(format!("{x} is out of the {to} range"));
        // each present cell as an exact integer or a float (never both)
        let cell = |i: usize| -> Option<std::result::Result<i64, f64>> {
            self.is_valid(i).then(|| match self {
                Column { data: ColumnData::F64(v) } => Err(v[i]),
                Column { data: ColumnData::F32(v) } => Err(v[i] as f64),
                other => Ok(other.get_i64(i)),
            })
        };
        Ok(match to {
            DType::F64 => {
                let mut out = admitted.alloc_vec(values, n)?;
                match self {
                    // Float targets carry NaN in-band, including canonicalized NaN payloads.
                    Column { data: ColumnData::F32(v) } =>
                        out.extend(v.iter().map(|&x| if x.is_nan() { f64::NAN } else { x as f64 })),
                    _ => {
                        for i in 0..n {
                            out.push(if self.is_valid(i) {
                                let x = self.get_i64(i);
                                i64_to_f64_exact(x).ok_or_else(|| inexact(&x))?
                            } else {
                                f64::NAN
                            });
                        }
                    }
                }
                Column::f64(out)
            }
            DType::F32 => {
                let mut out = admitted.alloc_vec(values, n)?;
                match self {
                    Column { data: ColumnData::F64(v) } => {
                        for &x in v.iter() {
                            out.push(if x.is_nan() { f32::NAN } else {
                                f64_to_f32_in_range(x).ok_or_else(|| out_of_range(&x))?
                            });
                        }
                    }
                    _ => {
                        for i in 0..n {
                            out.push(if self.is_valid(i) {
                                let x = self.get_i64(i);
                                i64_to_f32_exact(x).ok_or_else(|| inexact(&x))?
                            } else {
                                f32::NAN
                            });
                        }
                    }
                }
                Column::f32(out)
            }
            _ => {
                // I64 / I32 (the remaining numeric targets)
                let valid = admitted.alloc_validity_from_iter(values, n, (0..n).map(|i| self.is_valid(i)))?;
                let mut ints = admitted.alloc_vec(scratch, n)?;
                let mut narrow = if to == DType::I32 {
                    admitted.alloc_vec(values, n)?
                } else {
                    Vec::new()
                };
                for i in 0..n {
                    ints.push(match cell(i) {
                        None => Ok(0), // placeholder under the carried validity
                        Some(Ok(x)) => Ok(x),
                        Some(Err(x)) if x.fract() == 0.0 => {
                            i64::try_from_f64(x).ok_or_else(|| out_of_range(&x))
                        }
                        Some(Err(x)) => Err(inexact(&x)),
                    }?);
                }
                if to == DType::I64 {
                    Column::i64_masked(ints, valid)
                } else {
                    for x in ints {
                        narrow.push(i32::try_from(x).map_err(|_| out_of_range(&x))?);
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
        let validity = self.validity().cloned().unwrap_or_default();
        let narrow_i32 = |v: &[i64]| -> Result<Vec<i32>> {
            stats::try_collect(v.len(), v.iter().enumerate().map(|(i, &x)| {
                if validity.is_valid(i) {
                    i32::try_from(x).map_err(|_| VolasError::Overflow(format!("{x} is out of the int32 range")))
                } else {
                    Ok(0)
                }
            }))
        };
        match (self, to) {
            (Column { data: ColumnData::I64(v, _) }, DType::I32) => Ok(Column::i32_masked(narrow_i32(v)?, validity)),
            (Column { data: ColumnData::I64(v, _) }, DType::Bool) => Ok(Column::bool_masked(
                v.iter().map(|&x| x != 0).collect(),
                validity,
            )),
            (Column { data: ColumnData::I32(v, _) }, DType::I64) => Ok(Column::i64_masked(
                v.iter().map(|&x| x as i64).collect(),
                validity,
            )),
            (Column { data: ColumnData::I32(v, _) }, DType::Bool) => Ok(Column::bool_masked(
                v.iter().map(|&x| x != 0).collect(),
                validity,
            )),
            (Column { data: ColumnData::Bool(v, _) }, DType::I64) => Ok(Column::i64_masked(
                v.iter().map(|&b| b as i64).collect(),
                validity,
            )),
            (Column { data: ColumnData::Bool(v, _) }, DType::I32) => Ok(Column::i32_masked(
                v.iter().map(|&b| b as i32).collect(),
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
        // The cells we parse: present AND not blank. Blank / missing cells are NA
        // in the result (an int target carries this in its validity; a float
        // target writes NaN).
        let parse_me: Vec<bool> = (0..v.len())
            .map(|i| val.is_valid(i) && !v.get(i).trim().is_empty())
            .collect();
        let bad = |i: usize, target: &str| {
            VolasError::Value(format!(
                "cannot convert string {:?} to {target} (astype)",
                v.get(i)
            ))
        };
        match to {
            DType::F64 => {
                let mut out = vec![f64::NAN; v.len()];
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        *slot = v.get(i).trim().parse::<f64>().map_err(|_| bad(i, "float64"))?;
                    }
                }
                Ok(Column::f64(out))
            }
            DType::F32 => {
                let mut out = vec![f32::NAN; v.len()];
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        let text = v.get(i).trim();
                        let value = text.parse::<f32>().map_err(|_| bad(i, "float32"))?;
                        if value.is_infinite() && !explicit_infinity(text) {
                            return Err(bad(i, "float32"));
                        }
                        *slot = value;
                    }
                }
                Ok(Column::f32(out))
            }
            // int targets: parse an integer literal (no funnel, so "1.5" raises
            // rather than truncating), carrying the blank/missing cells as NA.
            _ => {
                let validity = Validity::from_valid_iter(v.len(), parse_me.iter().copied())?;
                let mut out = vec![0i64; v.len()];
                for (i, slot) in out.iter_mut().enumerate() {
                    if parse_me[i] {
                        *slot = v.get(i).trim().parse::<i64>().map_err(|_| bad(i, "int64"))?;
                    }
                }
                if to == DType::I32 {
                    let narrowed = stats::try_collect(out.len(), out.iter().enumerate().map(|(i, &x)| {
                        if parse_me[i] { i32::try_from(x).map_err(|_| bad(i, "int32")) } else { Ok(0) }
                    }))?;
                    Ok(Column::i32_masked(narrowed, validity))
                } else {
                    Ok(Column::i64_masked(out, validity))
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
fn explicit_infinity(text: &str) -> bool {
    let literal = text.strip_prefix(['+', '-']).unwrap_or(text);
    literal.eq_ignore_ascii_case("inf") || literal.eq_ignore_ascii_case("infinity")
}

#[cold]
#[inline(never)]
fn float_to_int32_error(value: f64) -> VolasError {
    if !value.is_finite() {
        VolasError::Value(format!("cannot convert non-finite {value} to int32"))
    } else if value.fract() != 0.0 {
        VolasError::DType(format!("{value} is not exactly representable as int32"))
    } else {
        VolasError::Overflow(format!("{value} is out of the int32 range"))
    }
}

/// `astype` float -> int64: truncate toward zero (pandas `astype`), but a
/// non-finite value or one past the int64 range raises instead of saturating to
/// `i64::MAX` / `i64::MIN` (pandas raises on NaN / inf only).
fn truncate_to_i64(v: &[f64]) -> Result<Column> {
    stats::try_collect(v.len(), v.iter().map(|&x| {
            if !x.is_finite() {
                return Err(VolasError::Value(format!(
                    "cannot convert non-finite value ({x}) to int64 (NaN / inf); \
                     fill or drop it first"
                )));
            }
            i64::try_from_f64(x.trunc()).ok_or_else(|| {
                VolasError::Overflow(format!("{x} is out of the int64 range (astype)"))
            })
        }))
        .map(Column::i64)
}
