//! Plan the exact storage of an owned column and fill it in batch order.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, OffsetSizeTrait};
use arrow_buffer::i256;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_core::{
    datetime, AdmittedPlan, Buffer, BufferKind, Column, DType, PlanSlot, StrBufferBuilder,
    TextCastCell, TextCastPrice, Validity, ValidityBuilder, ValiditySpec,
};
use volas_numeric::decimal;

use crate::align;
use crate::import::Imported;
use crate::refused;
use crate::rows::{cell, dtype, valid};

#[derive(Clone, Copy)]
enum IntegerSource {
    Signed8,
    Signed16,
    Signed64,
    Unsigned8,
    Unsigned16,
    Unsigned32,
    Unsigned64,
}

#[derive(Clone, Copy)]
enum InstantSource {
    Nanoseconds,
    Microseconds,
    Milliseconds,
    Seconds,
    Date32,
    Date64,
}

#[derive(Clone, Copy)]
enum TextSource {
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
    fn of(source: &DataType) -> Result<Self, ArrowError> {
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
            other => return Err(ArrowError::NotYetImplemented(format!(
                "volas cannot import an Arrow {other:?} column"
            ))),
        }))
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Value(source) => source.dtype(),
            Self::Text(_) => DType::Utf8,
        }
    }
}

impl CellSource {
    fn dtype(self) -> DType {
        match self {
            Self::F64 | Self::Decimal128(_) | Self::Decimal256(_) | Self::Null => DType::F64,
            Self::F32 => DType::F32,
            Self::I64(_) => DType::I64,
            Self::I32 => DType::I32,
            Self::Instant(_) => DType::Datetime,
            Self::Bool => DType::Bool,
        }
    }

    fn missing(self) -> TextCastCell {
        match self {
            Self::F64 | Self::Decimal128(_) | Self::Decimal256(_) | Self::Null => TextCastCell::F64(f64::NAN),
            Self::F32 => TextCastCell::F32(f32::NAN),
            Self::Instant(_) => TextCastCell::Datetime(datetime::NAT),
            Self::I64(_) | Self::I32 | Self::Bool => TextCastCell::Missing,
        }
    }

    fn text_cell(self, data: &ArrayData, i: usize) -> Result<TextCastCell, ArrowError> {
        let Some((a, i)) = align::leaf_row(data, i)?.filter(|(a, i)| a.is_valid(*i)) else {
            return Ok(self.missing());
        };
        let leaf = Leaf::Bytes(a, i);
        Ok(match self {
            Self::F64 => TextCastCell::F64(leaf.primitive::<Float64Type, 8>(f64::from_ne_bytes)?),
            Self::F32 => TextCastCell::F32(leaf.primitive::<Float32Type, 4>(f32::from_ne_bytes)?),
            Self::Decimal128(scale) => TextCastCell::F64(decimal128(leaf, scale)?),
            Self::Decimal256(scale) => TextCastCell::F64(decimal256(leaf, scale)?),
            Self::Null => self.missing(),
            Self::I64(width) => TextCastCell::I64(width.read(leaf, || true)?),
            Self::I32 => TextCastCell::I32(leaf.primitive::<Int32Type, 4>(i32::from_ne_bytes)?),
            Self::Bool => TextCastCell::Bool(align::bit(a, i)?),
            Self::Instant(unit) => TextCastCell::Datetime(unit.read(leaf)?),
        })
    }
}

/// The same conversion reads either a checked byte window before admission
/// or a validated Arrow array while writing the final column.
enum Leaf<'a> {
    Bytes(&'a ArrayData, usize),
    Validated(&'a ArrayRef, usize),
}

impl Leaf<'_> {
    fn primitive<P: ArrowPrimitiveType, const N: usize>(
        self, decode: impl FnOnce([u8; N]) -> P::Native,
    ) -> Result<P::Native, ArrowError> {
        let bytes = match self {
            Self::Bytes(a, i) => align::item(a, i),
            Self::Validated(a, i) => {
                // The scalar buffer already represents the array's logical window.
                align::buffer_item(Some(a.as_primitive::<P>().values().inner()), 0, i)
            }
        }?;
        Ok(decode(bytes))
    }
}

impl IntegerSource {
    fn read(self, leaf: Leaf<'_>, present: impl FnOnce() -> bool) -> Result<i64, ArrowError> {
        Ok(match self {
            Self::Signed8 => i64::from(leaf.primitive::<Int8Type, 1>(i8::from_ne_bytes)?),
            Self::Signed16 => i64::from(leaf.primitive::<Int16Type, 2>(i16::from_ne_bytes)?),
            Self::Signed64 => leaf.primitive::<Int64Type, 8>(i64::from_ne_bytes)?,
            Self::Unsigned8 => i64::from(leaf.primitive::<UInt8Type, 1>(u8::from_ne_bytes)?),
            Self::Unsigned16 => i64::from(leaf.primitive::<UInt16Type, 2>(u16::from_ne_bytes)?),
            Self::Unsigned32 => i64::from(leaf.primitive::<UInt32Type, 4>(u32::from_ne_bytes)?),
            Self::Unsigned64 => {
                let v = leaf.primitive::<UInt64Type, 8>(u64::from_ne_bytes)?;
                if v > i64::MAX as u64 && present() {
                    return Err(ArrowError::InvalidArgumentError(format!(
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
    fn read(self, leaf: Leaf<'_>) -> Result<i64, ArrowError> {
        let (value, unit) = match self {
            Self::Nanoseconds => (leaf.primitive::<TimestampNanosecondType, 8>(i64::from_ne_bytes)?, "ns"),
            Self::Microseconds => (leaf.primitive::<TimestampMicrosecondType, 8>(i64::from_ne_bytes)?, "us"),
            Self::Milliseconds => (leaf.primitive::<TimestampMillisecondType, 8>(i64::from_ne_bytes)?, "ms"),
            Self::Seconds => (leaf.primitive::<TimestampSecondType, 8>(i64::from_ne_bytes)?, "s"),
            Self::Date32 => (i64::from(leaf.primitive::<Date32Type, 4>(i32::from_ne_bytes)?), "D"),
            Self::Date64 => (leaf.primitive::<Date64Type, 8>(i64::from_ne_bytes)?, "ms"),
        };
        datetime::datetime64_to_ns(value, unit, 1).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))
    }
}

fn decimal128(leaf: Leaf<'_>, scale: i32) -> Result<f64, ArrowError> {
    let mantissa = leaf.primitive::<Decimal128Type, 16>(i128::from_ne_bytes)?;
    decimal_f64(i256::from_i128(mantissa), scale)
}

fn decimal256(leaf: Leaf<'_>, scale: i32) -> Result<f64, ArrowError> {
    let mantissa = leaf.primitive::<Decimal256Type, 32>(align::decimal256)?;
    decimal_f64(mantissa, scale)
}

fn decimal_f64(mantissa: i256, scale: i32) -> Result<f64, ArrowError> {
    let value = match mantissa.to_i128() {
        Some(m) => decimal::scaled_to_f64(m, scale),
        None => decimal::scaled_text_to_f64(&mantissa.to_string(), scale),
    };
    value.ok_or_else(|| ArrowError::InvalidArgumentError(format!("an Arrow decimal of scale {scale} is past the float range")))
}

/// Price a cast from unmaterialized Arrow cells. Text columns are already strings.
pub(crate) fn text_cast_price(data: &ArrayData) -> Result<Option<TextCastPrice>, ArrowError> {
    let Source::Value(source) = Source::of(data.data_type())? else {
        return Ok(None);
    };
    let mut error = None;
    let cells = (0..data.len()).map_while(|i| match source.text_cell(data, i) {
        Ok(cell) => Some(cell),
        Err(e) => {
            error = Some(e);
            None
        }
    });
    let price = volas_core::text_cast_price(cells);
    error.map_or(Ok(Some(price)), Err)
}

/// Final storage, computed from the stream height and each batch's logical text bytes.
pub(crate) struct Owned {
    rows: usize,
    source: Source,
    text: u128,
}

impl Owned {
    pub(crate) fn plan<'a>(
        dtype: &DataType, rows: usize, chunks: impl Iterator<Item = &'a Imported>,
    ) -> Result<Self, ArrowError> {
        let source = Source::of(dtype)?;
        let mut text = 0u128;
        if let Source::Text(layout) = source {
            for src in chunks {
                let bytes = match layout {
                    TextSource::Utf8 => string_bytes::<i32>(src)?,
                    TextSource::LargeUtf8 => string_bytes::<i64>(src)?,
                    TextSource::View => align::view_text_bytes(&src.data())?,
                };
                text = text.saturating_add(bytes);
            }
        }
        Ok(Self { rows, source, text })
    }

    pub(crate) fn storage(&self) -> BufferKind {
        let rows = self.rows;
        let validity = self.validity();
        let dtype = self.source.dtype();
        if dtype == DType::Utf8 {
            BufferKind::StrColumn {
                rows, spare_rows: 0, payload_bytes: self.text, spare_bytes: 0, validity,
            }
        } else {
            BufferKind::FixedColumn { dtype, rows, spare: 0, validity }
        }
    }

    fn validity(&self) -> ValiditySpec {
        match self.source.dtype() {
            DType::F64 | DType::F32 | DType::Datetime => ValiditySpec::None,
            _ => ValiditySpec::Bitmap { rows: self.rows },
        }
    }

    pub(crate) fn allocate(self, slot: PlanSlot, admitted: &mut AdmittedPlan) -> Result<Writer, ArrowError> {
        let rows = self.rows;
        let mask = self.validity();
        macro_rules! values {
            () => { admitted.alloc_vec(slot, rows).map_err(refused)? };
        }
        let values = match self.source {
            Source::Value(source) => match source {
                CellSource::Null => {
                    let out = admitted.alloc_vec(slot, rows).map_err(|error| {
                        ArrowError::MemoryError(format!("cannot hold {rows} missing values: {error}"))
                    })?;
                    Values::Null(out)
                }
                CellSource::F64 => Values::F64(values!()),
                CellSource::Decimal128(scale) => Values::Decimal128(values!(), scale),
                CellSource::Decimal256(scale) => Values::Decimal256(values!(), scale),
                CellSource::F32 => Values::F32(values!()),
                CellSource::I64(layout) => Values::I64(values!(), layout),
                CellSource::I32 => Values::I32(values!()),
                CellSource::Instant(layout) => Values::Instant(values!(), layout),
                CellSource::Bool => Values::Bool(values!()),
            },
            Source::Text(layout) => {
                let bytes = addressable_text(rows, self.text)?;
                let out = admitted.alloc_str_builder(slot, rows, 0, bytes, 0).map_err(refused)?;
                Values::Text(out, layout)
            }
        };
        let validity = match mask {
            ValiditySpec::None => None,
            _ => Some(admitted.alloc_validity_builder(slot, rows).map_err(refused)?),
        };
        Ok(Writer { values, validity })
    }
}

/// Count the text of present cells. A dictionary may copy a leaf once per key,
/// so the resulting total uses u128 even when all source buffers are small.
fn string_bytes<O: OffsetSizeTrait>(src: &Imported) -> Result<u128, ArrowError> {
    let s = src.array().ok_or_else(|| ArrowError::InvalidArgumentError("string offsets must be aligned".into()))?;
    let mut leaf = s;
    while matches!(leaf.data_type(), DataType::Dictionary(..)) {
        leaf = leaf.as_any_dictionary().values();
    }
    if leaf.is_empty() { return Ok(0); }
    let a = leaf.as_string::<O>();
    let offsets = a.value_offsets();
    let first = offsets[0].to_usize();
    let last = offsets[offsets.len() - 1].to_usize();
    let (Some(first), Some(last)) = (first, last) else {
        return Err(ArrowError::InvalidArgumentError("string offsets outside data buffer".into()));
    };
    if first > last || last > a.value_data().len() {
        return Err(ArrowError::InvalidArgumentError("string offsets outside data buffer".into()));
    }
    if offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(ArrowError::InvalidArgumentError("string offsets are not monotonic".into()));
    }
    Ok((0..s.len()).filter_map(|i| cell(s, i)).filter(|(a, i)| a.is_valid(*i)).map(|(a, i)| {
        let offsets = a.as_string::<O>().value_offsets();
        (offsets[i + 1].as_usize() - offsets[i].as_usize()) as u128
    }).sum())
}

enum Values {
    F64(Vec<f64>),
    Null(Vec<f64>),
    Decimal128(Vec<f64>, i32),
    Decimal256(Vec<f64>, i32),
    F32(Vec<f32>),
    I64(Vec<i64>, IntegerSource),
    I32(Vec<i32>),
    Instant(Vec<i64>, InstantSource),
    Bool(Vec<bool>),
    Text(StrBufferBuilder, TextSource),
}

pub(crate) struct Writer {
    values: Values,
    validity: Option<ValidityBuilder>,
}

impl Writer {
    pub(crate) fn copy(&mut self, src: &ArrayRef) -> Result<(), ArrowError> {
        let dictionary = matches!(src.data_type(), DataType::Dictionary(..));
        macro_rules! values {
            ($out:ident, $ty:ty, $f:expr, $missing:expr) => {{
                $out.extend((0..src.len()).map(|i| match cell(src, i) {
                    Some((a, i)) => ($f)(a.as_primitive::<$ty>(), i),
                    None => $missing,
                }));
            }};
        }
        macro_rules! native {
            ($out:ident, $ty:ty) => {{
                if dictionary {
                    values!($out, $ty, |a: &arrow_array::PrimitiveArray<$ty>, i| a.value(i), 0);
                } else {
                    $out.extend_from_slice(src.as_primitive::<$ty>().values());
                }
            }};
        }
        macro_rules! float {
            ($out:ident, $ty:ty, $nan:expr) => {{
                if dictionary {
                    $out.extend((0..src.len()).map(|i| match cell(src, i) {
                        Some((a, i)) if a.is_valid(i) => a.as_primitive::<$ty>().value(i),
                        _ => $nan,
                    }));
                } else {
                    let a = src.as_primitive::<$ty>();
                    if a.nulls().is_none() {
                        $out.extend_from_slice(a.values());
                    } else {
                        $out.extend((0..a.len()).map(|i| if a.is_null(i) { $nan } else { a.value(i) }));
                    }
                }
            }};
        }
        match &mut self.values {
            Values::F64(out) => float!(out, Float64Type, f64::NAN),
            Values::F32(out) => float!(out, Float32Type, f32::NAN),
            Values::I64(out, IntegerSource::Signed64) => native!(out, Int64Type),
            Values::I32(out) => native!(out, Int32Type),
            Values::I64(out, width) => {
                for i in 0..src.len() {
                    out.push(match cell(src, i) {
                        Some((a, i)) => width.read(Leaf::Validated(a, i), || a.is_valid(i))?,
                        None => 0,
                    });
                }
            }
            Values::Bool(out) => {
                if dictionary {
                    out.extend((0..src.len()).map(|i| cell(src, i).is_some_and(|(a, i)| a.as_boolean().value(i))));
                } else {
                    out.extend(src.as_boolean().values().iter());
                }
            }
            Values::Instant(out, unit) => {
                copy_present(out, src, datetime::NAT, |leaf| unit.read(leaf))?;
            }
            Values::Decimal128(out, scale) => copy_present(out, src, f64::NAN, |leaf| decimal128(leaf, *scale))?,
            Values::Decimal256(out, scale) => copy_present(out, src, f64::NAN, |leaf| decimal256(leaf, *scale))?,
            Values::Null(out) => out.resize(out.len() + src.len(), f64::NAN),
            Values::Text(out, TextSource::Utf8) => strings::<i32>(out, src)?,
            Values::Text(out, TextSource::LargeUtf8) => strings::<i64>(out, src)?,
            Values::Text(out, TextSource::View) => {
                for i in 0..src.len() {
                    out.push(match cell(src, i).filter(|(a, i)| a.is_valid(*i)) {
                        Some((a, i)) => a.as_string_view().value(i),
                        None => "",
                    });
                }
            }
        }
        if let Some(validity) = &mut self.validity {
            validity.extend((0..src.len()).map(|i| valid(src, i)));
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Column {
        let validity = self.validity.map_or_else(Validity::dense, ValidityBuilder::finish);
        // Values and validity always advance by the same number of rows, from one plan.
        match self.values {
            Values::F64(out) | Values::Null(out) | Values::Decimal128(out, _) | Values::Decimal256(out, _) => {
                Column::from_f64_buffer(Buffer::from_vec(out))
            }
            Values::F32(out) => Column::from_f32_buffer(Buffer::from_vec(out)),
            Values::Instant(out, _) => Column::from_datetime_buffer(Buffer::from_vec(out)),
            Values::I64(out, _) => Column::from_i64_buffer(Buffer::from_vec(out), validity).expect("planned validity"),
            Values::I32(out) => Column::from_i32_buffer(Buffer::from_vec(out), validity).expect("planned validity"),
            Values::Bool(out) => Column::from_bool_buffer(Buffer::from_vec(out), validity).expect("planned validity"),
            Values::Text(out, _) => Column::from_str_buffer(out.finish(), validity).expect("planned validity"),
        }
    }
}

fn copy_present<T: Copy>(
    out: &mut Vec<T>, src: &ArrayRef, missing: T, mut read: impl FnMut(Leaf<'_>) -> Result<T, ArrowError>,
) -> Result<(), ArrowError> {
    for i in 0..src.len() {
        out.push(match cell(src, i).filter(|(a, i)| a.is_valid(*i)) {
            Some((a, i)) => read(Leaf::Validated(a, i))?,
            None => missing,
        });
    }
    Ok(())
}

fn addressable_text(len: usize, bytes: u128) -> Result<usize, ArrowError> {
    usize::try_from(bytes)
        .map_err(|_| ArrowError::MemoryError(format!("cannot reserve {len} strings of {bytes} bytes: past the address space")))
}

/// Offsets were checked during planning. Validate each present value's UTF-8 as it is copied.
#[inline(never)]
fn strings<O: OffsetSizeTrait>(out: &mut StrBufferBuilder, src: &ArrayRef) -> Result<(), ArrowError> {
    let value = |s, i| -> Result<&str, ArrowError> {
        let Some((a, i)) = cell(s, i) else { return Ok(""); };
        if a.is_null(i) { return Ok(""); }
        let a = a.as_string::<O>();
        let offsets = a.value_offsets();
        let bytes = &a.value_data()[offsets[i].as_usize()..offsets[i + 1].as_usize()];
        std::str::from_utf8(bytes).map_err(|e| {
            ArrowError::InvalidArgumentError(format!("invalid string buffer: invalid UTF-8: {e}"))
        })
    };
    for i in 0..src.len() { out.push(value(src, i)?); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, LargeStringArray, StringArray};
    use arrow_schema::ArrowError;

    use super::{Imported, Owned};

    #[test]
    fn offset_text_planning_rejects_a_chunk_without_readable_offsets() {
        for data in [StringArray::from(vec!["text"]).to_data(), LargeStringArray::from(vec!["text"]).to_data()] {
            let dtype = data.data_type().clone();
            // Exercise the planner boundary independently of the current alignment rules.
            let chunk = Imported::Unaligned { data, copies: 0 };
            assert!(matches!(
                Owned::plan(&dtype, chunk.len(), std::iter::once(&chunk)),
                Err(ArrowError::InvalidArgumentError(message)) if message == "string offsets must be aligned"
            ));
        }
    }

    #[test]
    fn a_text_past_the_address_space_is_refused_before_any_reservation() {
        let past = usize::MAX as u128 + 1;
        let error = super::addressable_text(1, past).unwrap_err().to_string();
        assert!(error.contains(&format!("cannot reserve 1 strings of {past} bytes: past the address space")), "{error}");
    }
}
