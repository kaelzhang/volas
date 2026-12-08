//! Plan the exact storage of an owned column and fill it in batch order.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, OffsetSizeTrait};
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_core::{
    datetime, AdmittedPlan, Buffer, BufferKind, Column, DType, PlanSlot, StrBufferBuilder,
    Validity, ValidityBuilder, ValiditySpec,
};

use crate::import::decimal_f64;
use crate::refused;
use crate::rows::{cell, dtype, valid};

#[derive(Clone, Copy)]
enum FloatSource {
    Native,
    Decimal128(i8),
    Decimal256(i8),
    Null,
}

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

enum Source {
    F64(FloatSource),
    F32,
    I64(IntegerSource),
    I32,
    Instant(InstantSource),
    Bool,
    Text(TextSource),
}

impl Source {
    fn dtype(&self) -> DType {
        match self {
            Self::F64(_) => DType::F64,
            Self::F32 => DType::F32,
            Self::I64(_) => DType::I64,
            Self::I32 => DType::I32,
            Self::Instant(_) => DType::Datetime,
            Self::Bool => DType::Bool,
            Self::Text(_) => DType::Utf8,
        }
    }
}

/// Final storage, computed from the stream height and each batch's logical text bytes.
pub(crate) struct Owned {
    rows: usize,
    source: Source,
    text: u128,
}

impl Owned {
    pub(crate) fn plan<'a>(
        source: &DataType, rows: usize, chunks: impl IntoIterator<Item = &'a ArrayRef>,
    ) -> Result<Self, ArrowError> {
        let source = match dtype(source) {
            DataType::Float64 => Source::F64(FloatSource::Native),
            DataType::Decimal128(_, scale) => Source::F64(FloatSource::Decimal128(*scale)),
            DataType::Decimal256(_, scale) => Source::F64(FloatSource::Decimal256(*scale)),
            DataType::Null => Source::F64(FloatSource::Null),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => Source::Instant(InstantSource::Nanoseconds),
            DataType::Timestamp(TimeUnit::Microsecond, _) => Source::Instant(InstantSource::Microseconds),
            DataType::Timestamp(TimeUnit::Millisecond, _) => Source::Instant(InstantSource::Milliseconds),
            DataType::Timestamp(TimeUnit::Second, _) => Source::Instant(InstantSource::Seconds),
            DataType::Date32 => Source::Instant(InstantSource::Date32),
            DataType::Date64 => Source::Instant(InstantSource::Date64),
            DataType::Float32 => Source::F32,
            DataType::Int32 => Source::I32,
            DataType::Boolean => Source::Bool,
            DataType::Utf8 => Source::Text(TextSource::Utf8),
            DataType::LargeUtf8 => Source::Text(TextSource::LargeUtf8),
            DataType::Utf8View => Source::Text(TextSource::View),
            DataType::Int8 => Source::I64(IntegerSource::Signed8),
            DataType::Int16 => Source::I64(IntegerSource::Signed16),
            DataType::Int64 => Source::I64(IntegerSource::Signed64),
            DataType::UInt8 => Source::I64(IntegerSource::Unsigned8),
            DataType::UInt16 => Source::I64(IntegerSource::Unsigned16),
            DataType::UInt32 => Source::I64(IntegerSource::Unsigned32),
            DataType::UInt64 => Source::I64(IntegerSource::Unsigned64),
            other => return Err(ArrowError::NotYetImplemented(format!(
                "volas cannot import an Arrow {other:?} column"
            ))),
        };
        let mut text = 0;
        if let Source::Text(layout) = source {
            for src in chunks {
                text += match layout {
                    TextSource::Utf8 => string_bytes::<i32>(src)?,
                    TextSource::LargeUtf8 => string_bytes::<i64>(src)?,
                    TextSource::View => (0..src.len()).filter_map(|i| cell(src, i))
                        .filter(|(a, i)| a.is_valid(*i))
                        .map(|(a, i)| a.as_string_view().value(i).len() as u128)
                        .sum::<u128>(),
                };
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
            Source::F64(FloatSource::Null) => {
                let out = admitted.alloc_vec(slot, rows).map_err(|error| {
                    ArrowError::MemoryError(format!("cannot hold {rows} missing values: {error}"))
                })?;
                Values::F64(out, FloatSource::Null)
            }
            Source::F64(layout) => Values::F64(values!(), layout),
            Source::F32 => Values::F32(values!()),
            Source::I64(layout) => Values::I64(values!(), layout),
            Source::I32 => Values::I32(values!()),
            Source::Instant(layout) => Values::Instant(values!(), layout),
            Source::Bool => Values::Bool(values!()),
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
fn string_bytes<O: OffsetSizeTrait>(s: &ArrayRef) -> Result<u128, ArrowError> {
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
    F64(Vec<f64>, FloatSource),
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
        macro_rules! integer {
            ($out:ident, $ty:ty) => {
                values!($out, $ty, |a: &arrow_array::PrimitiveArray<$ty>, i| a.value(i) as i64, 0)
            };
        }
        macro_rules! instant {
            ($out:ident, $ty:ty, $unit:expr) => {{
                for i in 0..src.len() {
                    $out.push(match cell(src, i) {
                        Some((a, i)) if a.is_valid(i) => {
                            datetime::datetime64_to_ns(a.as_primitive::<$ty>().value(i) as i64, $unit, 1)
                                .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?
                        }
                        _ => datetime::NAT,
                    });
                }
            }};
        }
        match &mut self.values {
            Values::F64(out, FloatSource::Native) => float!(out, Float64Type, f64::NAN),
            Values::F32(out) => float!(out, Float32Type, f32::NAN),
            Values::I64(out, IntegerSource::Signed64) => native!(out, Int64Type),
            Values::I32(out) => native!(out, Int32Type),
            Values::I64(out, IntegerSource::Signed8) => integer!(out, Int8Type),
            Values::I64(out, IntegerSource::Signed16) => integer!(out, Int16Type),
            Values::I64(out, IntegerSource::Unsigned8) => integer!(out, UInt8Type),
            Values::I64(out, IntegerSource::Unsigned16) => integer!(out, UInt16Type),
            Values::I64(out, IntegerSource::Unsigned32) => integer!(out, UInt32Type),
            Values::I64(out, IntegerSource::Unsigned64) => {
                for i in 0..src.len() {
                    let Some((a, i)) = cell(src, i) else { out.push(0); continue; };
                    let a = a.as_primitive::<UInt64Type>();
                    let v = a.value(i);
                    if a.is_valid(i) && v > i64::MAX as u64 {
                        return Err(ArrowError::InvalidArgumentError(format!(
                            "Arrow UInt64 value {v} exceeds i64::MAX; volas has no unsigned \
                             64-bit column dtype — narrow it upstream first"
                        )));
                    }
                    out.push(v as i64);
                }
            }
            Values::Bool(out) => {
                if dictionary {
                    out.extend((0..src.len()).map(|i| cell(src, i).is_some_and(|(a, i)| a.as_boolean().value(i))));
                } else {
                    out.extend(src.as_boolean().values().iter());
                }
            }
            Values::Instant(out, InstantSource::Nanoseconds) => instant!(out, TimestampNanosecondType, "ns"),
            Values::Instant(out, InstantSource::Microseconds) => instant!(out, TimestampMicrosecondType, "us"),
            Values::Instant(out, InstantSource::Milliseconds) => instant!(out, TimestampMillisecondType, "ms"),
            Values::Instant(out, InstantSource::Seconds) => instant!(out, TimestampSecondType, "s"),
            Values::Instant(out, InstantSource::Date32) => instant!(out, Date32Type, "D"),
            Values::Instant(out, InstantSource::Date64) => instant!(out, Date64Type, "ms"),
            Values::F64(out, source @ (FloatSource::Decimal128(_) | FloatSource::Decimal256(_))) => {
                for row in 0..src.len() {
                    let value = match cell(src, row).filter(|(a, i)| a.is_valid(*i)) {
                        Some((a, i)) => match *source {
                            FloatSource::Decimal128(scale) => {
                                let mantissa = arrow_buffer::i256::from_i128(a.as_primitive::<Decimal128Type>().value(i));
                                decimal_f64(mantissa, i32::from(scale))?
                            }
                            FloatSource::Decimal256(scale) => decimal_f64(a.as_primitive::<Decimal256Type>().value(i), i32::from(scale))?,
                            FloatSource::Native | FloatSource::Null => unreachable!(),
                        },
                        None => f64::NAN,
                    };
                    out.push(value);
                }
            }
            Values::F64(out, FloatSource::Null) => out.resize(out.len() + src.len(), f64::NAN),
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
            Values::F64(out, _) => Column::from_f64_buffer(Buffer::from_vec(out)),
            Values::F32(out) => Column::from_f32_buffer(Buffer::from_vec(out)),
            Values::Instant(out, _) => Column::from_datetime_buffer(Buffer::from_vec(out)),
            Values::I64(out, _) => Column::from_i64_buffer(Buffer::from_vec(out), validity).expect("planned validity"),
            Values::I32(out) => Column::from_i32_buffer(Buffer::from_vec(out), validity).expect("planned validity"),
            Values::Bool(out) => Column::from_bool_buffer(Buffer::from_vec(out), validity).expect("planned validity"),
            Values::Text(out, _) => Column::from_str_buffer(out.finish(), validity).expect("planned validity"),
        }
    }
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
    #[test]
    fn a_text_past_the_address_space_is_refused_before_any_reservation() {
        let past = usize::MAX as u128 + 1;
        let error = super::addressable_text(1, past).unwrap_err().to_string();
        assert!(error.contains(&format!("cannot reserve 1 strings of {past} bytes: past the address space")), "{error}");
    }
}
