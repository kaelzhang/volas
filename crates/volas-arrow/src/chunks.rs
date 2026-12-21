//! Plan the exact storage of an owned column and fill it in batch order.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, OffsetSizeTrait};
use arrow_buffer::i256;
use arrow_data::ArrayData;
use arrow_schema::{DataType, TimeUnit};
use volas_core::materialization::{
    capacity_overflow, AdmittedBufferBuilder, AdmittedUtf8Builder, AdmittedValidityBuilder,
    AllocLayout, AllocPlan, BufferLayout, FundedPlan, LayoutToken, Utf8BufferLayout,
    ValidityLayout, VecLayout,
};
use volas_core::{
    datetime, Column, DType, FloatNaNMode, Result, Validity, VolasError,
};
use volas_numeric::decimal;

use crate::align;
use crate::c_abi::{scan_string_offsets, Imported};
use crate::rows::{cell, dtype};

#[derive(Clone, Copy)]
pub(crate) enum IntegerSource {
    Signed8,
    Signed16,
    Signed64,
    Unsigned8,
    Unsigned16,
    Unsigned32,
    Unsigned64,
}

#[derive(Clone, Copy)]
pub(crate) enum InstantSource {
    Nanoseconds,
    Microseconds,
    Milliseconds,
    Seconds,
    Date32,
    Date64,
}

#[derive(Clone, Copy)]
pub(crate) enum TextSource {
    Utf8,
    LargeUtf8,
    View,
}

#[derive(Clone, Copy)]
enum Source {
    Value(CellSource),
    Text(TextSource),
}

#[derive(Clone, Copy)]
enum CellSource {
    F64,
    Decimal128(i32),
    Decimal256(i32),
    Null,
    F32,
    I64(IntegerSource),
    I32,
    Instant(InstantSource),
    Bool,
}

impl Source {
    fn of(source: &DataType) -> Result<Self> {
        use CellSource::*;
        Ok(Self::Value(match dtype(source) {
            DataType::Float64 => F64,
            DataType::Decimal128(_, scale) => Decimal128(i32::from(*scale)),
            DataType::Decimal256(_, scale) => Decimal256(i32::from(*scale)),
            DataType::Null => Null,
            DataType::Timestamp(TimeUnit::Nanosecond, _) => Instant(InstantSource::Nanoseconds),
            DataType::Timestamp(TimeUnit::Microsecond, _) => Instant(InstantSource::Microseconds),
            DataType::Timestamp(TimeUnit::Millisecond, _) => Instant(InstantSource::Milliseconds),
            DataType::Timestamp(TimeUnit::Second, _) => Instant(InstantSource::Seconds),
            DataType::Date32 => Instant(InstantSource::Date32),
            DataType::Date64 => Instant(InstantSource::Date64),
            DataType::Float32 => F32,
            DataType::Int32 => I32,
            DataType::Boolean => Bool,
            DataType::Utf8 => return Ok(Self::Text(TextSource::Utf8)),
            DataType::LargeUtf8 => return Ok(Self::Text(TextSource::LargeUtf8)),
            DataType::Utf8View => return Ok(Self::Text(TextSource::View)),
            DataType::Int8 => I64(IntegerSource::Signed8),
            DataType::Int16 => I64(IntegerSource::Signed16),
            DataType::Int64 => I64(IntegerSource::Signed64),
            DataType::UInt8 => I64(IntegerSource::Unsigned8),
            DataType::UInt16 => I64(IntegerSource::Unsigned16),
            DataType::UInt32 => I64(IntegerSource::Unsigned32),
            DataType::UInt64 => I64(IntegerSource::Unsigned64),
            other => {
                return Err(VolasError::UnsupportedDType(format!(
                    "volas cannot import an Arrow {other:?} column"
                )))
            }
        }))
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Value(
                CellSource::F64
                | CellSource::Decimal128(_)
                | CellSource::Decimal256(_)
                | CellSource::Null,
            ) => DType::F64,
            Self::Value(CellSource::F32) => DType::F32,
            Self::Value(CellSource::I64(_)) => DType::I64,
            Self::Value(CellSource::I32) => DType::I32,
            Self::Value(CellSource::Instant(_)) => DType::Datetime,
            Self::Value(CellSource::Bool) => DType::Bool,
            Self::Text(_) => DType::Utf8,
        }
    }
}

pub(crate) fn target_dtype(dtype: &DataType) -> Result<DType> {
    Ok(Source::of(dtype)?.dtype())
}

/// Minimum owned storage bytes required for `rows` of `dtype`, excluding variable text.
pub(crate) fn owned_lower_bound(dtype: &DataType, rows: usize) -> Result<u128> {
    let source = Source::of(dtype)?;
    let mask = rows != 0 && matches!(source, Source::Value(CellSource::Null));
    let mut plan = AllocPlan::empty();
    record_source_layout(source, rows, 0, mask, &mut plan)?;
    Ok(plan.peak_bytes())
}

fn record_source_layout(
    source: Source,
    rows: usize,
    text: usize,
    mask: bool,
    plan: &mut AllocPlan,
) -> Result<()> {
    match source {
        Source::Value(cell) => match cell {
            CellSource::Null
            | CellSource::F64
            | CellSource::Decimal128(_)
            | CellSource::Decimal256(_) => {
                plan.output(BufferLayout::<f64>::new(rows))?;
            }
            CellSource::F32 => {
                plan.output(BufferLayout::<f32>::new(rows))?;
            }
            CellSource::I64(_) | CellSource::Instant(_) => {
                plan.output(BufferLayout::<i64>::new(rows))?;
            }
            CellSource::I32 => {
                plan.output(BufferLayout::<i32>::new(rows))?;
            }
            CellSource::Bool => {
                plan.output(BufferLayout::<bool>::new(rows))?;
            }
        },
        Source::Text(_) => {
            plan.output(Utf8BufferLayout::new(rows, text))?;
        }
    }
    if mask || (rows != 0 && matches!(source, Source::Value(CellSource::Null))) {
        plan.output(ValidityLayout::new(rows))?;
    }
    Ok(())
}

/// The same conversion reads either a checked byte window before admission
/// or a validated Arrow array while writing the final column.
#[derive(Clone, Copy)]
enum Leaf<'a> {
    Bytes(&'a ArrayData, usize),
    Validated(&'a ArrayRef, usize),
}

impl Leaf<'_> {
    fn boolean(self) -> Result<bool> {
        match self {
            Self::Bytes(a, i) => align::bit(a, i),
            Self::Validated(a, i) => Ok(a.as_boolean().value(i)),
        }
    }

    fn f32(self) -> Result<f32> {
        match self {
            Self::Bytes(a, i) => Ok(f32::from_ne_bytes(align::item::<4>(a, i)?)),
            Self::Validated(a, i) => Ok(a.as_primitive::<Float32Type>().value(i)),
        }
    }

    fn f64(self) -> Result<f64> {
        match self {
            Self::Bytes(a, i) => Ok(f64::from_ne_bytes(align::item::<8>(a, i)?)),
            Self::Validated(a, i) => Ok(a.as_primitive::<Float64Type>().value(i)),
        }
    }

    /// Single owner of the row-level Arrow cell presence rule across planning,
    /// writing, and borrowing: an invalid cell, a `Null`-typed cell, or a NaN
    /// float under `FloatNaNMode::AsNA` is absent.
    fn present(self, mode: FloatNaNMode) -> Result<bool> {
        let (valid, dtype) = match self {
            Self::Bytes(a, i) => (a.is_valid(i), a.data_type()),
            Self::Validated(a, i) => (a.is_valid(i), a.data_type()),
        };
        if !valid {
            return Ok(false);
        }
        Ok(match dtype {
            DataType::Null => false,
            DataType::Float32 if mode == FloatNaNMode::AsNA => !mode.is_na(self.f32()?),
            DataType::Float64 if mode == FloatNaNMode::AsNA => !mode.is_na(self.f64()?),
            _ => true,
        })
    }

    fn primitive<P: ArrowPrimitiveType, const N: usize>(
        self,
        decode: impl FnOnce([u8; N]) -> P::Native,
    ) -> Result<P::Native> {
        match self {
            Self::Bytes(a, i) => Ok(decode(align::item(a, i)?)),
            Self::Validated(a, i) => Ok(a.as_primitive::<P>().value(i)),
        }
    }
}

impl IntegerSource {
    fn read(self, leaf: Leaf<'_>) -> Result<i64> {
        Ok(match self {
            Self::Signed8 => i64::from(leaf.primitive::<Int8Type, 1>(i8::from_ne_bytes)?),
            Self::Signed16 => i64::from(leaf.primitive::<Int16Type, 2>(i16::from_ne_bytes)?),
            Self::Signed64 => leaf.primitive::<Int64Type, 8>(i64::from_ne_bytes)?,
            Self::Unsigned8 => i64::from(leaf.primitive::<UInt8Type, 1>(u8::from_ne_bytes)?),
            Self::Unsigned16 => i64::from(leaf.primitive::<UInt16Type, 2>(u16::from_ne_bytes)?),
            Self::Unsigned32 => i64::from(leaf.primitive::<UInt32Type, 4>(u32::from_ne_bytes)?),
            Self::Unsigned64 => {
                let v = leaf.primitive::<UInt64Type, 8>(u64::from_ne_bytes)?;
                if v > i64::MAX as u64 {
                    return Err(VolasError::Overflow(format!(
                        "Arrow UInt64 value {v} exceeds i64::MAX; volas has no unsigned \
                         64-bit column dtype — narrow it upstream first"
                    )));
                }
                v as i64
            }
        })
    }
}

impl InstantSource {
    fn read(self, leaf: Leaf<'_>) -> Result<i64> {
        let (value, unit) = match self {
            Self::Nanoseconds => (
                leaf.primitive::<TimestampNanosecondType, 8>(i64::from_ne_bytes)?,
                datetime::TimeUnit::NANOSECOND,
            ),
            Self::Microseconds => (
                leaf.primitive::<TimestampMicrosecondType, 8>(i64::from_ne_bytes)?,
                datetime::TimeUnit::MICROSECOND,
            ),
            Self::Milliseconds => (
                leaf.primitive::<TimestampMillisecondType, 8>(i64::from_ne_bytes)?,
                datetime::TimeUnit::MILLISECOND,
            ),
            Self::Seconds => (
                leaf.primitive::<TimestampSecondType, 8>(i64::from_ne_bytes)?,
                datetime::TimeUnit::SECOND,
            ),
            Self::Date32 => (
                i64::from(leaf.primitive::<Date32Type, 4>(i32::from_ne_bytes)?),
                datetime::TimeUnit::DAY,
            ),
            Self::Date64 => (
                leaf.primitive::<Date64Type, 8>(i64::from_ne_bytes)?,
                datetime::TimeUnit::MILLISECOND,
            ),
        };
        if value == datetime::NAT {
            return datetime::instant(Some(value));
        }
        datetime::epoch_value_to_ns(value, unit)
    }
}

fn decimal128(leaf: Leaf<'_>, scale: i32) -> Result<f64> {
    let mantissa = leaf.primitive::<Decimal128Type, 16>(i128::from_ne_bytes)?;
    decimal_f64(i256::from_i128(mantissa), scale)
}

fn decimal256(leaf: Leaf<'_>, scale: i32) -> Result<f64> {
    let mantissa = leaf.primitive::<Decimal256Type, 32>(align::decimal256)?;
    decimal_f64(mantissa, scale)
}

fn decimal_f64(mantissa: i256, scale: i32) -> Result<f64> {
    let value = match mantissa.to_i128() {
        Some(m) => decimal::scaled_to_f64(m, scale),
        None => decimal::scaled_text_to_f64(&mantissa.to_string(), scale),
    };
    value.ok_or_else(|| {
        VolasError::Overflow(format!(
            "an Arrow decimal of scale {scale} is past the float range"
        ))
    })
}

/// Resolve validity before reading a payload, including through dictionary keys.
pub(crate) fn present(src: &ArrayRef, i: usize, mode: FloatNaNMode) -> bool {
    cell(src, i).is_some_and(|(a, i)| {
        Leaf::Validated(a, i)
            .present(mode)
            .expect("validated Arrow leaf is in range")
    })
}

pub(crate) fn needs_validity(src: &Imported, mode: FloatNaNMode) -> Result<bool> {
    if src.null_count() != 0 {
        return Ok(true);
    }
    if let Some(array) = src.array() {
        return match array.data_type() {
            DataType::Null => Ok(!array.is_empty()),
            DataType::Dictionary(..) => Ok((0..array.len()).any(|row| !present(array, row, mode))),
            DataType::Float32 if mode == FloatNaNMode::AsNA => Ok(array
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .any(|&v| mode.is_na(v))),
            DataType::Float64 if mode == FloatNaNMode::AsNA => Ok(array
                .as_primitive::<Float64Type>()
                .values()
                .iter()
                .any(|&v| mode.is_na(v))),
            _ => Ok(false),
        };
    }
    let data = src.unaligned_data().expect("Imported is either readable or unaligned");
    match data.data_type() {
        DataType::Null => Ok(!data.is_empty()),
        DataType::Dictionary(..) => {
            for row in 0..data.len() {
                let is_present = match align::leaf_row(data, row)? {
                    Some((leaf, i)) => Leaf::Bytes(leaf, i).present(mode)?,
                    None => false,
                };
                if !is_present {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        DataType::Float32 | DataType::Float64 if mode == FloatNaNMode::AsNA => {
            for row in 0..data.len() {
                if !Leaf::Bytes(data, row).present(mode)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

pub(crate) enum OwnedValueTokens {
    F64(LayoutToken<BufferLayout<f64>>),
    Null(LayoutToken<BufferLayout<f64>>),
    Decimal128(LayoutToken<BufferLayout<f64>>, i32),
    Decimal256(LayoutToken<BufferLayout<f64>>, i32),
    F32(LayoutToken<BufferLayout<f32>>),
    I64(LayoutToken<BufferLayout<i64>>, IntegerSource),
    I32(LayoutToken<BufferLayout<i32>>),
    Instant(LayoutToken<BufferLayout<i64>>, InstantSource),
    Bool(LayoutToken<BufferLayout<bool>>),
    Text(LayoutToken<Utf8BufferLayout>, TextSource),
}

pub(crate) struct OwnedTokens {
    values: OwnedValueTokens,
    validity: Option<LayoutToken<ValidityLayout>>,
    rows: usize,
    mode: FloatNaNMode,
}

/// Metadata-only floor for fixed-layout columns so standalone/batch import
/// refuses insufficient caps before scanning float values for `AsNA` (`V-15`).
pub(crate) struct FixedFloorTokens {
    values: OwnedValueTokens,
    validity: Option<LayoutToken<ValidityLayout>>,
    rows: usize,
    mode: FloatNaNMode,
}

pub(crate) fn plan_fixed_floor(
    dtype: &DataType,
    rows: usize,
    null_count: usize,
    mode: FloatNaNMode,
    plan: &mut AllocPlan,
) -> Result<Option<FixedFloorTokens>> {
    let source = Source::of(dtype)?;
    let Source::Value(cell) = source else {
        return Ok(None);
    };
    let values = match cell {
        CellSource::Null => OwnedValueTokens::Null(plan.output(BufferLayout::<f64>::new(rows))?),
        CellSource::F64 => OwnedValueTokens::F64(plan.output(BufferLayout::<f64>::new(rows))?),
        CellSource::Decimal128(s) => {
            OwnedValueTokens::Decimal128(plan.output(BufferLayout::<f64>::new(rows))?, s)
        }
        CellSource::Decimal256(s) => {
            OwnedValueTokens::Decimal256(plan.output(BufferLayout::<f64>::new(rows))?, s)
        }
        CellSource::F32 => OwnedValueTokens::F32(plan.output(BufferLayout::<f32>::new(rows))?),
        CellSource::I64(layout) => {
            OwnedValueTokens::I64(plan.output(BufferLayout::<i64>::new(rows))?, layout)
        }
        CellSource::I32 => OwnedValueTokens::I32(plan.output(BufferLayout::<i32>::new(rows))?),
        CellSource::Instant(layout) => {
            OwnedValueTokens::Instant(plan.output(BufferLayout::<i64>::new(rows))?, layout)
        }
        CellSource::Bool => OwnedValueTokens::Bool(plan.output(BufferLayout::<bool>::new(rows))?),
    };
    let known_mask = null_count != 0 || (rows != 0 && matches!(cell, CellSource::Null));
    let validity = if known_mask {
        Some(plan.output(ValidityLayout::new(rows))?)
    } else {
        None
    };
    Ok(Some(FixedFloorTokens {
        values,
        validity,
        rows,
        mode,
    }))
}

/// Exact `u128` minimum payload bytes for a fixed-layout column whose row count
/// overflows `isize::MAX / elem_size` in [`BufferLayout`], derived from unit
/// [`VecLayout`] element widths so standalone import reports the host/cap refusal
/// with the full materialized byte count.
pub(crate) fn fixed_floor_bytes_u128(
    dtype: &DataType,
    rows: usize,
    null_count: usize,
) -> Result<Option<u128>> {
    let source = Source::of(dtype)?;
    let Source::Value(cell) = source else {
        return Ok(None);
    };
    let elem_bytes = match cell {
        CellSource::Null
        | CellSource::F64
        | CellSource::Decimal128(_)
        | CellSource::Decimal256(_) => VecLayout::<f64>::new(1).exact_bytes()?,
        CellSource::F32 => VecLayout::<f32>::new(1).exact_bytes()?,
        CellSource::I64(_) | CellSource::Instant(_) => VecLayout::<i64>::new(1).exact_bytes()?,
        CellSource::I32 => VecLayout::<i32>::new(1).exact_bytes()?,
        CellSource::Bool => VecLayout::<bool>::new(1).exact_bytes()?,
    };
    let rows_u128 = rows as u128;
    let mut total = rows_u128
        .checked_mul(elem_bytes)
        .ok_or_else(|| capacity_overflow("Arrow import"))?;
    let known_mask = null_count != 0 || (rows != 0 && matches!(cell, CellSource::Null));
    if known_mask {
        let word_bytes = VecLayout::<u64>::new(1).exact_bytes()?;
        let words = rows_u128.div_ceil(64);
        let mask_bytes = words
            .checked_mul(word_bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        total = total
            .checked_add(mask_bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
    }
    Ok(Some(total))
}

impl FixedFloorTokens {
    pub(crate) fn allocate_from_funded(
        self,
        funded: &mut FundedPlan<'_, '_>,
        column: &Imported,
    ) -> Result<Writer> {
        let values = alloc_values(self.values, self.rows, funded)?;
        let validity = match self.validity {
            Some(tok) => Some(funded.alloc(tok)?),
            None => {
                if needs_validity(column, self.mode)? {
                    Some(ValidityLayout::new(self.rows).allocate(&mut funded.growth_sink())?)
                } else {
                    None
                }
            }
        };
        Ok(Writer {
            values,
            validity,
            mode: self.mode,
        })
    }
}

fn alloc_values(
    tokens: OwnedValueTokens,
    rows: usize,
    funded: &FundedPlan<'_, '_>,
) -> Result<Values> {
    Ok(match tokens {
        OwnedValueTokens::Null(tok) => Values::Null(
            funded
                .alloc(tok)
                .map_err(|error| null_allocation_error(rows, error))?,
        ),
        OwnedValueTokens::F64(tok) => Values::F64(funded.alloc(tok)?),
        OwnedValueTokens::Decimal128(tok, scale) => Values::Decimal128(funded.alloc(tok)?, scale),
        OwnedValueTokens::Decimal256(tok, scale) => Values::Decimal256(funded.alloc(tok)?, scale),
        OwnedValueTokens::F32(tok) => Values::F32(funded.alloc(tok)?),
        OwnedValueTokens::I64(tok, layout) => Values::I64(funded.alloc(tok)?, layout),
        OwnedValueTokens::I32(tok) => Values::I32(funded.alloc(tok)?),
        OwnedValueTokens::Instant(tok, layout) => Values::Instant(funded.alloc(tok)?, layout),
        OwnedValueTokens::Bool(tok) => Values::Bool(funded.alloc(tok)?),
        OwnedValueTokens::Text(tok, layout) => Values::Text {
            builder: funded.alloc(tok)?,
            layout,
        },
    })
}

/// Final storage, computed from the stream height and each batch's logical text bytes.
pub(crate) struct Owned {
    rows: usize,
    source: Source,
    text: u128,
    mask: bool,
    mode: FloatNaNMode,
}

impl Owned {
    pub(crate) fn plan<'a>(
        dtype: &DataType,
        rows: usize,
        chunks: impl Iterator<Item = &'a Imported>,
        mode: FloatNaNMode,
    ) -> Result<Self> {
        let source = Source::of(dtype)?;
        let mut text = 0u128;
        let mut mask = false;
        for src in chunks {
            if src.data_type() != dtype {
                return Err(VolasError::Value(format!(
                    "Arrow column chunks have mismatched types: {dtype:?} vs {:?}",
                    src.data_type()
                )));
            }
            mask |= needs_validity(src, mode)?;
            if let Source::Text(layout) = source {
                let bytes = match layout {
                    TextSource::Utf8 => string_bytes::<i32>(src)?,
                    TextSource::LargeUtf8 => string_bytes::<i64>(src)?,
                    TextSource::View => align::view_text_bytes(&src.data())?,
                };
                text = text.saturating_add(bytes);
            }
        }
        Ok(Self {
            rows,
            source,
            text,
            mask,
            mode,
        })
    }

    pub(crate) fn storage_bytes(&self) -> Result<u128> {
        let mut plan = AllocPlan::empty();
        let text = match self.source {
            Source::Text(_) => addressable_text(self.text)?,
            Source::Value(_) => 0,
        };
        record_source_layout(self.source, self.rows, text, self.mask, &mut plan)?;
        Ok(plan.peak_bytes())
    }

    pub(crate) fn record_plan(self, plan: &mut AllocPlan) -> Result<OwnedTokens> {
        let rows = self.rows;
        let values = match self.source {
            Source::Value(source) => match source {
                CellSource::Null => {
                    OwnedValueTokens::Null(plan.output(BufferLayout::<f64>::new(rows))?)
                }
                CellSource::F64 => {
                    OwnedValueTokens::F64(plan.output(BufferLayout::<f64>::new(rows))?)
                }
                CellSource::Decimal128(scale) => {
                    OwnedValueTokens::Decimal128(plan.output(BufferLayout::<f64>::new(rows))?, scale)
                }
                CellSource::Decimal256(scale) => {
                    OwnedValueTokens::Decimal256(plan.output(BufferLayout::<f64>::new(rows))?, scale)
                }
                CellSource::F32 => {
                    OwnedValueTokens::F32(plan.output(BufferLayout::<f32>::new(rows))?)
                }
                CellSource::I64(layout) => {
                    OwnedValueTokens::I64(plan.output(BufferLayout::<i64>::new(rows))?, layout)
                }
                CellSource::I32 => {
                    OwnedValueTokens::I32(plan.output(BufferLayout::<i32>::new(rows))?)
                }
                CellSource::Instant(layout) => {
                    OwnedValueTokens::Instant(plan.output(BufferLayout::<i64>::new(rows))?, layout)
                }
                CellSource::Bool => {
                    OwnedValueTokens::Bool(plan.output(BufferLayout::<bool>::new(rows))?)
                }
            },
            Source::Text(layout) => {
                let bytes = addressable_text(self.text)?;
                OwnedValueTokens::Text(plan.output(Utf8BufferLayout::new(rows, bytes))?, layout)
            }
        };
        let validity = if self.mask || (rows != 0 && matches!(self.source, Source::Value(CellSource::Null))) {
            Some(plan.output(ValidityLayout::new(rows))?)
        } else {
            None
        };
        Ok(OwnedTokens {
            values,
            validity,
            rows,
            mode: self.mode,
        })
    }
}

impl OwnedTokens {
    pub(crate) fn allocate(self, funded: &FundedPlan<'_, '_>) -> Result<Writer> {
        let values = alloc_values(self.values, self.rows, funded)?;
        let validity = match self.validity {
            Some(tok) => Some(funded.alloc(tok)?),
            None => None,
        };
        Ok(Writer {
            values,
            validity,
            mode: self.mode,
        })
    }
}

/// Count the text of present cells using the unified single-pass offset scanner.
/// A dictionary may copy a leaf once per key, so the resulting total uses u128
/// even when all source buffers are small.
fn string_bytes<O: OffsetSizeTrait>(src: &Imported) -> Result<u128> {
    let s = src
        .array()
        .ok_or_else(|| VolasError::Value("string offsets must be aligned".into()))?;
    let mut leaf = s;
    while matches!(leaf.data_type(), DataType::Dictionary(..)) {
        leaf = leaf.as_any_dictionary().values();
    }
    if leaf.is_empty() {
        return Ok(0);
    }
    let a = leaf.as_string::<O>();
    let offsets = a.value_offsets();
    let limit = a.value_data().len();
    if !matches!(s.data_type(), DataType::Dictionary(..)) {
        return scan_string_offsets(offsets, limit, |i| a.is_valid(i));
    }
    scan_string_offsets(offsets, limit, |_| false)?;
    Ok((0..s.len())
        .filter_map(|i| cell(s, i))
        .filter(|(a, i)| a.is_valid(*i))
        .map(|(a, i)| {
            let offsets = a.as_string::<O>().value_offsets();
            (offsets[i + 1].as_usize() - offsets[i].as_usize()) as u128
        })
        .sum())
}

enum Values {
    F64(AdmittedBufferBuilder<f64>),
    Null(AdmittedBufferBuilder<f64>),
    Decimal128(AdmittedBufferBuilder<f64>, i32),
    Decimal256(AdmittedBufferBuilder<f64>, i32),
    F32(AdmittedBufferBuilder<f32>),
    I64(AdmittedBufferBuilder<i64>, IntegerSource),
    I32(AdmittedBufferBuilder<i32>),
    Instant(AdmittedBufferBuilder<i64>, InstantSource),
    Bool(AdmittedBufferBuilder<bool>),
    Text {
        builder: AdmittedUtf8Builder,
        layout: TextSource,
    },
}

pub(crate) struct Writer {
    values: Values,
    validity: Option<AdmittedValidityBuilder>,
    mode: FloatNaNMode,
}

impl Writer {
    pub(crate) fn copy(&mut self, src: &ArrayRef) -> Result<()> {
        macro_rules! native {
            ($out:ident, $ty:ty, $n:literal, $decode:expr, $zero:expr) => {{
                if src.null_count() == 0 && !matches!(src.data_type(), DataType::Dictionary(..)) {
                    $out.extend_from_slice(src.as_primitive::<$ty>().values());
                } else {
                    copy_present($out, src, $zero, |leaf| leaf.primitive::<$ty, $n>($decode))?;
                }
            }};
        }
        match &mut self.values {
            Values::F64(out) => native!(out, Float64Type, 8, f64::from_ne_bytes, 0.0),
            Values::F32(out) => native!(out, Float32Type, 4, f32::from_ne_bytes, 0.0),
            Values::I64(out, IntegerSource::Signed64) => {
                native!(out, Int64Type, 8, i64::from_ne_bytes, 0)
            }
            Values::I32(out) => native!(out, Int32Type, 4, i32::from_ne_bytes, 0),
            Values::I64(out, width) => copy_present(out, src, 0, |leaf| width.read(leaf))?,
            Values::Bool(out) => copy_present(out, src, false, |leaf| leaf.boolean())?,
            Values::Instant(out, unit) => copy_present(out, src, 0, |leaf| unit.read(leaf))?,
            Values::Decimal128(out, scale) => {
                copy_present(out, src, 0.0, |leaf| decimal128(leaf, *scale))?
            }
            Values::Decimal256(out, scale) => {
                copy_present(out, src, 0.0, |leaf| decimal256(leaf, *scale))?
            }
            Values::Null(out) => {
                for _ in 0..src.len() {
                    out.push(0.0);
                }
            }
            Values::Text { builder, layout: TextSource::Utf8 } => {
                strings::<i32>(builder, src)?
            }
            Values::Text { builder, layout: TextSource::LargeUtf8 } => {
                strings::<i64>(builder, src)?
            }
            Values::Text { builder, layout: TextSource::View } => {
                for i in 0..src.len() {
                    let text = match cell(src, i).filter(|(a, i)| a.is_valid(*i)) {
                        Some((a, i)) => a.as_string_view().value(i),
                        None => "",
                    };
                    builder.push(text)?;
                }
            }
        }
        if let Some(validity) = &mut self.validity {
            for i in 0..src.len() {
                validity.push(present(src, i, self.mode));
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> volas_core::Result<Column> {
        let validity = match self.validity {
            Some(validity) => validity.finish()?,
            None => Validity::dense(),
        };
        // Values and validity always advance by the same number of rows, from one plan.
        match self.values {
            Values::F64(out)
            | Values::Null(out)
            | Values::Decimal128(out, _)
            | Values::Decimal256(out, _) => Column::from_f64_buffer(out.finish()?, validity),
            Values::F32(out) => Column::from_f32_buffer(out.finish()?, validity),
            Values::Instant(out, _) => Column::from_datetime_buffer(out.finish()?, validity),
            Values::I64(out, _) => Column::from_i64_buffer(out.finish()?, validity),
            Values::I32(out) => Column::from_i32_buffer(out.finish()?, validity),
            Values::Bool(out) => Column::from_bool_buffer(out.finish()?, validity),
            Values::Text { builder, .. } => Column::from_str_buffer(builder.finish()?, validity),
        }
    }
}

fn copy_present<T: volas_core::Element>(
    out: &mut AdmittedBufferBuilder<T>,
    src: &ArrayRef,
    missing: T,
    mut read: impl FnMut(Leaf<'_>) -> Result<T>,
) -> Result<()> {
    for i in 0..src.len() {
        let value = match cell(src, i).filter(|(a, i)| a.is_valid(*i)) {
            Some((a, i)) => read(Leaf::Validated(a, i))?,
            None => missing,
        };
        out.push(value);
    }
    Ok(())
}

fn addressable_text(bytes: u128) -> Result<usize> {
    usize::try_from(bytes).map_err(|_| capacity_overflow("Arrow string payload"))
}

/// A UInt64 comparison probe preserves the unsigned value and ignores masked payloads.
pub(crate) fn uint64_probe_at(data: &ArrayData, row: usize) -> Result<Option<u64>> {
    let Some((leaf, index)) = align::leaf_row(data, row)? else {
        return Ok(None);
    };
    let leaf = Leaf::Bytes(leaf, index);
    if !leaf.present(FloatNaNMode::Preserve)? {
        return Ok(None);
    }
    leaf.primitive::<UInt64Type, 8>(u64::from_ne_bytes).map(Some)
}

/// Offsets were checked during planning. Validate each present value's UTF-8 as it is copied.
#[inline(never)]
fn strings<O: OffsetSizeTrait>(
    builder: &mut AdmittedUtf8Builder,
    src: &ArrayRef,
) -> Result<()> {
    let value = |s, i| -> Result<&str> {
        let Some((a, i)) = cell(s, i) else {
            return Ok("");
        };
        if a.is_null(i) {
            return Ok("");
        }
        let a = a.as_string::<O>();
        let offsets = a.value_offsets();
        let bytes = &a.value_data()[offsets[i].as_usize()..offsets[i + 1].as_usize()];
        std::str::from_utf8(bytes).map_err(|e| {
            VolasError::Value(format!("invalid string buffer: invalid UTF-8: {e}"))
        })
    };
    for i in 0..src.len() {
        let text = value(src, i)?;
        builder.push(text)?;
    }
    Ok(())
}

fn null_allocation_error(rows: usize, error: VolasError) -> VolasError {
    error.map_message(|m| format!("cannot hold {rows} missing values: {m}"))
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, LargeStringArray, StringArray};
    use volas_core::VolasError;

    use super::{Imported, Owned};

    #[test]
    fn offset_text_planning_rejects_a_chunk_without_readable_offsets() {
        for data in [
            StringArray::from(vec!["text"]).to_data(),
            LargeStringArray::from(vec!["text"]).to_data(),
        ] {
            let dtype = data.data_type().clone();
            // Exercise the planner boundary independently of the current alignment rules.
            let chunk = Imported::from_unaligned(data);
            assert!(matches!(
                Owned::plan(&dtype, chunk.len(), std::iter::once(&chunk), volas_core::FloatNaNMode::Preserve),
                Err(VolasError::Value(message)) if message == "string offsets must be aligned"
            ));
        }
    }

    #[test]
    fn a_text_past_the_address_space_is_refused_before_any_reservation() {
        let past = usize::MAX as u128 + 1;
        let error = super::addressable_text(past).unwrap_err();
        assert!(matches!(error, VolasError::Overflow(message)
            if message == "cannot reserve Arrow string payload: capacity overflow"));
    }

    #[test]
    fn decimal_past_float_range_returns_volas_overflow() {
        for mantissa in [
            arrow_buffer::i256::from_i128(1),
            arrow_buffer::i256::from_parts(0, 1),
        ] {
            let err = super::decimal_f64(mantissa, -400).unwrap_err();
            assert!(matches!(
                err,
                VolasError::Overflow(msg) if msg.contains("past the float range")
            ));
        }
    }

    #[test]
    fn null_column_allocation_error_has_no_display_variant_prefix() {
        let err = super::null_allocation_error(
            64,
            VolasError::Value("cannot allocate 512 bytes".into()),
        );
        let detail = err.detail();
        assert!(detail.contains("cannot hold 64 missing values:"), "{detail}");
        assert!(!detail.contains("value error:"), "{detail}");
    }
}
