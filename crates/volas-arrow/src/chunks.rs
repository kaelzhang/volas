//! Plan the exact storage of an owned column and fill it in batch order.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, OffsetSizeTrait};
use arrow_buffer::i256;
use arrow_data::ArrayData;
use arrow_schema::{DataType, TimeUnit};
use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, try_extend_exact_vec, try_push_exact_vec,
    MemoryReservation,
};
use volas_core::{
    datetime, Buffer, Column, DType, FloatNaNMode, Result, StrBuffer, Validity, VolasError,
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

impl CellSource {
    fn elem_width(self) -> usize {
        match self {
            Self::Null | Self::F64 | Self::Decimal128(_) | Self::Decimal256(_) => size_of::<f64>(),
            Self::F32 => size_of::<f32>(),
            Self::I64(_) | Self::Instant(_) => size_of::<i64>(),
            Self::I32 => size_of::<i32>(),
            Self::Bool => size_of::<bool>(),
        }
    }
}

pub(crate) fn target_dtype(dtype: &DataType) -> Result<DType> {
    Ok(Source::of(dtype)?.dtype())
}

#[inline]
pub(crate) fn validity_bytes(rows: usize) -> u128 {
    (rows as u128).div_ceil(64).saturating_mul(8)
}

#[inline]
pub(crate) fn utf8_offsets_floor_bytes(rows: usize) -> Result<u128> {
    (rows as u128)
        .checked_add(1)
        .and_then(|n| n.checked_mul(size_of::<i64>() as u128))
        .ok_or_else(|| capacity_overflow("Arrow import"))
}

/// Minimum owned storage bytes required for `rows` of `dtype`, excluding variable text.
pub(crate) fn owned_lower_bound(dtype: &DataType, rows: usize) -> Result<u128> {
    let source = Source::of(dtype)?;
    let rows_u128 = rows as u128;
    match source {
        Source::Value(cell) => {
            let mut total = rows_u128
                .checked_mul(cell.elem_width() as u128)
                .ok_or_else(|| capacity_overflow("Arrow import"))?;
            if rows != 0 && matches!(cell, CellSource::Null) {
                let mask = rows_u128
                    .div_ceil(64)
                    .checked_mul(size_of::<u64>() as u128)
                    .ok_or_else(|| capacity_overflow("Arrow import"))?;
                total = total
                    .checked_add(mask)
                    .ok_or_else(|| capacity_overflow("Arrow import"))?;
            }
            Ok(total)
        }
        Source::Text(_) => utf8_offsets_floor_bytes(rows),
    }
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

/// Allocate an exact-capacity `Vec<T>` whose `cap * size_of::<T>()` bytes were
/// already admitted on the caller's [`MemoryReservation`].
fn alloc_pre_funded_vec<T>(cap: usize, role: &'static str) -> Result<Vec<T>> {
    if cap == 0 || size_of::<T>() == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(cap).map_err(|_| capacity_overflow(role))?;
    // SAFETY: `layout.size() > 0` because `cap > 0` and `size_of::<T>() > 0`.
    let raw = unsafe { std::alloc::alloc(layout) }.cast::<T>();
    if raw.is_null() {
        return Err(VolasError::allocator_failure(cap, role));
    }
    // SAFETY: `raw` was allocated by the global allocator with `Layout::array::<T>(cap)`.
    Ok(unsafe { Vec::from_raw_parts(raw, 0, cap) })
}

#[inline]
fn cap_bytes<T>(vec: &Vec<T>) -> u64 {
    (vec.capacity() as u128)
        .saturating_mul(size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64
}

fn carve_vec<T>(vec: Vec<T>, parent: &mut MemoryReservation, role: &'static str) -> Result<(Vec<T>, MemoryReservation)> {
    let bytes = cap_bytes(&vec);
    match parent.carve_retained(bytes, role) {
        Ok(res) => Ok((vec, res)),
        Err(err) => {
            drop(vec);
            Err(err)
        }
    }
}

struct OwnedBuffer<T> {
    // Field order is load-bearing (AR7 §5.2): `values` drops strictly BEFORE `res` refunds.
    values: Vec<T>,
    res: MemoryReservation,
}

impl<T: volas_core::Element> OwnedBuffer<T> {
    fn alloc_pre_funded(rows: usize, parent: &mut MemoryReservation, role: &'static str) -> Result<Self> {
        let (values, res) = carve_vec(alloc_pre_funded_vec::<T>(rows, role)?, parent, role)?;
        Ok(Self { values, res })
    }

    #[inline]
    fn push(&mut self, value: T) { self.values.push(value); }

    #[inline]
    fn extend_from_slice(&mut self, slice: &[T]) { self.values.extend_from_slice(slice); }

    fn finish(self) -> Result<Buffer<T>> {
        Buffer::try_from_vec_with_reservation(self.values, self.res)
    }
}

struct OwnedUtf8 {
    // Field order is load-bearing (AR7 §5.2): Vecs drop strictly BEFORE reservations refund.
    offsets: Vec<i64>,
    data: Vec<u8>,
    off_res: MemoryReservation,
    data_res: MemoryReservation,
}

impl OwnedUtf8 {
    fn alloc_pre_funded(rows: usize, text_bytes: usize, parent: &mut MemoryReservation) -> Result<Self> {
        let off_cap = rows.checked_add(1).ok_or_else(|| capacity_overflow("string offsets"))?;
        let mut offsets = alloc_pre_funded_vec::<i64>(off_cap, "string offsets")?;
        offsets.push(0);
        let (offsets, off_res) = carve_vec(offsets, parent, "string offsets")?;
        let (data, data_res) = match alloc_pre_funded_vec::<u8>(text_bytes, "string bytes")
            .and_then(|d| carve_vec(d, parent, "string bytes"))
        {
            Ok(pair) => pair,
            Err(err) => {
                drop(offsets);
                drop(off_res);
                return Err(err);
            }
        };
        Ok(Self { offsets, data, off_res, data_res })
    }

    #[inline]
    fn push(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            if self.data.len() + text.len() <= self.data.capacity() {
                self.data.extend_from_slice(text.as_bytes());
            } else {
                try_extend_exact_vec(&mut self.data, text.as_bytes(), &mut self.data_res, "string bytes")?;
            }
        }
        let end = i64::try_from(self.data.len()).map_err(|_| capacity_overflow("string offsets"))?;
        if self.offsets.len() < self.offsets.capacity() {
            self.offsets.push(end);
        } else {
            try_push_exact_vec(&mut self.offsets, end, &mut self.off_res, "string offsets")?;
        }
        Ok(())
    }

    fn finish(self) -> Result<StrBuffer> {
        StrBuffer::try_from_vecs_with_reservations(self.offsets, self.off_res, self.data, self.data_res)
    }
}

pub(crate) struct OwnedValidity {
    // Field order is load-bearing (AR7 §5.2): `words` drops strictly BEFORE `res` refunds.
    words: Vec<u64>,
    res: MemoryReservation,
    len: usize,
    written: usize,
}

impl OwnedValidity {
    pub(crate) fn alloc_pre_funded(rows: usize, parent: &mut MemoryReservation) -> Result<Self> {
        let count = rows.div_ceil(64);
        let mut words = alloc_pre_funded_vec::<u64>(count, "validity words")?;
        words.resize(count, 0);
        let (words, res) = carve_vec(words, parent, "validity words")?;
        Ok(Self { words, res, len: rows, written: 0 })
    }

    fn alloc_growing(rows: usize, parent: &mut MemoryReservation) -> Result<Self> {
        let count = rows.div_ceil(64);
        let mut words = try_alloc_exact_vec::<u64>(count, parent, "validity words")?;
        words.resize(count, 0);
        let bytes = cap_bytes(&words);
        let res = match parent.carve_retained(bytes, "validity words") {
            Ok(r) => r,
            Err(err) => {
                drop(words);
                parent.shrink(bytes);
                return Err(err);
            }
        };
        Ok(Self { words, res, len: rows, written: 0 })
    }

    #[inline]
    pub(crate) fn push(&mut self, valid: bool) {
        if self.written < self.len {
            if valid {
                self.words[self.written / 64] |= 1u64 << (self.written % 64);
            }
            self.written += 1;
        }
    }

    pub(crate) fn finish(self) -> Result<Validity> {
        Validity::from_words_funded(self.words, self.len, self.res)
    }
}

/// Metadata-only floor bytes in `u128` for a fixed-layout column (`None` for text).
/// Covers the value buffer and any metadata-known null mask so standalone/batch
/// import refuses insufficient caps before scanning float values for `AsNA` (`M16(a)`).
pub(crate) fn fixed_floor_bytes(
    dtype: &DataType,
    rows: usize,
    null_count: usize,
) -> Result<Option<u128>> {
    let source = Source::of(dtype)?;
    let Source::Value(cell) = source else {
        return Ok(None);
    };
    let rows_u128 = rows as u128;
    let mut total = rows_u128
        .checked_mul(cell.elem_width() as u128)
        .ok_or_else(|| capacity_overflow("Arrow import"))?;
    let known_mask = null_count != 0 || (rows != 0 && matches!(cell, CellSource::Null));
    if known_mask {
        let mask = rows_u128
            .div_ceil(64)
            .checked_mul(size_of::<u64>() as u128)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
        total = total
            .checked_add(mask)
            .ok_or_else(|| capacity_overflow("Arrow import"))?;
    }
    Ok(Some(total))
}

/// Allocate a fixed-layout [`Writer`] whose metadata floor (`fixed_floor_bytes`)
/// has already been admitted on `res`, scanning for `AsNA` masks only afterward.
pub(crate) fn allocate_fixed_floor(
    dtype: &DataType,
    rows: usize,
    null_count: usize,
    mode: FloatNaNMode,
    column: &Imported,
    res: &mut MemoryReservation,
) -> Result<Writer> {
    let Source::Value(cell) = Source::of(dtype)? else {
        unreachable!("fixed_floor_bytes returned Some only for Source::Value")
    };
    let values = alloc_cell_values(cell, rows, res)?;
    let known_mask = null_count != 0 || (rows != 0 && matches!(cell, CellSource::Null));
    let validity = if known_mask {
        Some(OwnedValidity::alloc_pre_funded(rows, res)?)
    } else if needs_validity(column, mode)? {
        Some(OwnedValidity::alloc_growing(rows, res)?)
    } else {
        None
    };
    Ok(Writer {
        values,
        validity,
        mode,
    })
}

fn alloc_cell_values(cell: CellSource, rows: usize, res: &mut MemoryReservation) -> Result<Values> {
    Ok(match cell {
        CellSource::Null => Values::Null(
            OwnedBuffer::<f64>::alloc_pre_funded(rows, res, "float64 values")
                .map_err(|error| null_allocation_error(rows, error))?,
        ),
        CellSource::F64 => Values::F64(OwnedBuffer::alloc_pre_funded(rows, res, "float64 values")?),
        CellSource::Decimal128(s) => Values::Decimal128(OwnedBuffer::alloc_pre_funded(rows, res, "float64 values")?, s),
        CellSource::Decimal256(s) => Values::Decimal256(OwnedBuffer::alloc_pre_funded(rows, res, "float64 values")?, s),
        CellSource::F32 => Values::F32(OwnedBuffer::alloc_pre_funded(rows, res, "float32 values")?),
        CellSource::I64(l) => Values::I64(OwnedBuffer::alloc_pre_funded(rows, res, "int64 values")?, l),
        CellSource::I32 => Values::I32(OwnedBuffer::alloc_pre_funded(rows, res, "int32 values")?),
        CellSource::Instant(l) => Values::Instant(OwnedBuffer::alloc_pre_funded(rows, res, "datetime values")?, l),
        CellSource::Bool => Values::Bool(OwnedBuffer::alloc_pre_funded(rows, res, "bool values")?),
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
        let rows_u128 = self.rows as u128;
        let mut total = match self.source {
            Source::Value(cell) => rows_u128
                .checked_mul(cell.elem_width() as u128)
                .ok_or_else(|| capacity_overflow("Arrow import"))?,
            Source::Text(_) => {
                let text = addressable_text(self.text)? as u128;
                utf8_offsets_floor_bytes(self.rows)?
                    .checked_add(text)
                    .ok_or_else(|| capacity_overflow("Arrow import"))?
            }
        };
        if self.mask || (self.rows != 0 && matches!(self.source, Source::Value(CellSource::Null))) {
            total = total
                .checked_add(validity_bytes(self.rows))
                .ok_or_else(|| capacity_overflow("Arrow import"))?;
        }
        Ok(total)
    }

    /// Allocate a [`Writer`] whose `self.storage_bytes()` have already been admitted on `res`.
    pub(crate) fn allocate_pre_funded(self, res: &mut MemoryReservation) -> Result<Writer> {
        let rows = self.rows;
        let values = match self.source {
            Source::Value(cell) => alloc_cell_values(cell, rows, res)?,
            Source::Text(layout) => {
                let text_bytes = addressable_text(self.text)?;
                Values::Text {
                    builder: OwnedUtf8::alloc_pre_funded(rows, text_bytes, res)?,
                    layout,
                }
            }
        };
        let has_mask =
            self.mask || (rows != 0 && matches!(self.source, Source::Value(CellSource::Null)));
        let validity = if has_mask {
            Some(OwnedValidity::alloc_pre_funded(rows, res)?)
        } else {
            None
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
    F64(OwnedBuffer<f64>),
    Null(OwnedBuffer<f64>),
    Decimal128(OwnedBuffer<f64>, i32),
    Decimal256(OwnedBuffer<f64>, i32),
    F32(OwnedBuffer<f32>),
    I64(OwnedBuffer<i64>, IntegerSource),
    I32(OwnedBuffer<i32>),
    Instant(OwnedBuffer<i64>, InstantSource),
    Bool(OwnedBuffer<bool>),
    Text {
        builder: OwnedUtf8,
        layout: TextSource,
    },
}

pub(crate) struct Writer {
    values: Values,
    validity: Option<OwnedValidity>,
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
    out: &mut OwnedBuffer<T>,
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
fn strings<O: OffsetSizeTrait>(builder: &mut OwnedUtf8, src: &ArrayRef) -> Result<()> {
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
