//! Multi-batch imports write directly into the final owned buffers. No Arrow
//! concatenation buffer is needed before dtype or missing-value conversion.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, OffsetSizeTrait};
use arrow_schema::{ArrowError, DataType, TimeUnit};
use crate::budget::mask_bytes;
use crate::refused;
use crate::rows::{cell, dtype, valid};
use volas_core::{datetime, Buffer, Column, StrBufferBuilder, Validity};
use volas_numeric::decimal;

/// A column to be written into owned storage from its chunks (one per batch), planned
/// before anything is allocated: its cells and, for a string column, the bytes of text
/// its present cells hold — a dictionary's keys each copy their value, so that total
/// is bounded by no memory the input holds, nor by the address space: it is counted
/// exactly, in `u128` (fewer than 2^64 cells of fewer than 2^64 bytes each).
pub(crate) struct Owned<'a> {
    src: &'a [ArrayRef],
    len: usize,
    text: u128,
}

impl<'a> Owned<'a> {
    /// Plan `src` (at least one chunk, all of one dtype: the stream schema guarantees
    /// it; the row count was admitted by its owner). A string column's offsets are
    /// checked here, before its text is counted from them.
    pub(crate) fn plan(src: &'a [ArrayRef]) -> Result<Self, ArrowError> {
        let len = src.iter().map(|a| a.len()).sum();
        let text = match dtype(src[0].data_type()) {
            DataType::Utf8 => string_bytes::<i32>(src)?,
            DataType::LargeUtf8 => string_bytes::<i64>(src)?,
            DataType::Utf8View => view_bytes(src),
            _ => 0,
        };
        Ok(Self { src, len, text })
    }

    /// The bytes [`Self::build`] allocates: the values in volas's storage width, a
    /// missing-value mask for the dtypes that keep one (floats and instants keep their
    /// missing values in band), and a string column's 8-byte offsets and its text.
    pub(crate) fn bytes(&self) -> u128 {
        let (len, mask) = (self.len as u128, mask_bytes(self.len));
        match dtype(self.src[0].data_type()) {
            DataType::Float64 | DataType::Decimal128(..) | DataType::Decimal256(..) | DataType::Null => 8 * len,
            DataType::Timestamp(..) | DataType::Date32 | DataType::Date64 => 8 * len,
            DataType::Float32 => 4 * len,
            DataType::Int32 => 4 * len + mask,
            DataType::Boolean => len + mask,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => 8 * (len + 1) + self.text + mask,
            _ => 8 * len + mask, // every other integer widens to `i64`
        }
    }

    pub(crate) fn build(self) -> Result<Column, ArrowError> {
        owned_chunks(self.src, self.len, self.text)
    }
}

/// The text a string column's present cells hold, read from its offsets once they are
/// checked (in range, monotonic) — nothing is decoded.
fn string_bytes<O: OffsetSizeTrait>(src: &[ArrayRef]) -> Result<u128, ArrowError> {
    for s in src {
        let mut leaf = s;
        while matches!(leaf.data_type(), DataType::Dictionary(..)) {
            leaf = leaf.as_any_dictionary().values();
        }
        if leaf.is_empty() { continue; }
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
    }
    let mut bytes = 0u128;
    for s in src {
        for i in 0..s.len() {
            if let Some((a, i)) = cell(s, i).filter(|(a, i)| a.is_valid(*i)) {
                let offsets = a.as_string::<O>().value_offsets();
                bytes += (offsets[i + 1].as_usize() - offsets[i].as_usize()) as u128;
            }
        }
    }
    Ok(bytes)
}

/// The text a string view column's present cells hold, counted as [`string_bytes`].
fn view_bytes(src: &[ArrayRef]) -> u128 {
    let mut bytes = 0u128;
    for s in src {
        for i in 0..s.len() {
            if let Some((a, i)) = cell(s, i).filter(|(a, i)| a.is_valid(*i)) {
                bytes += a.as_string_view().value(i).len() as u128;
            }
        }
    }
    bytes
}

/// Write `src` (planned by [`Owned::plan`]: `len` cells, `text` bytes of string text)
/// into its owned column.
fn owned_chunks(src: &[ArrayRef], len: usize, text: u128) -> Result<Column, ArrowError> {
    let validity = || Validity::from_valid_iter(len, src.iter().flat_map(|a| {
        (0..a.len()).map(|i| valid(a, i))
    })).map_err(refused);
    macro_rules! values {
        ($ty:ty, $f:expr, $missing:expr) => {{
            let mut out = reserved(len)?;
            for s in src {
                out.extend((0..s.len()).map(|i| match cell(s, i) {
                    Some((a, i)) => ($f)(a.as_primitive::<$ty>(), i),
                    None => $missing,
                }));
            }
            out
        }};
    }
    macro_rules! native {
        ($ty:ty) => {{
            let mut out = reserved(len)?;
            for s in src {
                if matches!(s.data_type(), DataType::Dictionary(..)) {
                    out.extend((0..s.len()).map(|i| match cell(s, i) {
                        Some((a, i)) => a.as_primitive::<$ty>().value(i),
                        None => Default::default(),
                    }));
                } else { out.extend_from_slice(s.as_primitive::<$ty>().values()); }
            }
            Buffer::from_vec(out)
        }};
    }
    macro_rules! float {
        ($ty:ty, $nan:expr) => {{
            let mut out = reserved(len)?;
            for s in src {
                if matches!(s.data_type(), DataType::Dictionary(..)) {
                    out.extend((0..s.len()).map(|i| match cell(s, i) {
                        Some((a, i)) if a.is_valid(i) => a.as_primitive::<$ty>().value(i),
                        _ => $nan,
                    }));
                    continue;
                }
                let a = s.as_primitive::<$ty>();
                if a.nulls().is_none() {
                    out.extend_from_slice(a.values());
                } else {
                    out.extend((0..a.len()).map(|i| if a.is_null(i) { $nan } else { a.value(i) }));
                }
            }
            Buffer::from_vec(out)
        }};
    }
    macro_rules! integer {
        ($ty:ty) => { Column::from_i64_buffer(Buffer::from_vec(values!($ty, |a: &arrow_array::PrimitiveArray<$ty>, i| a.value(i) as i64, 0)), validity()?).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))? };
    }
    macro_rules! instant {
        ($ty:ty, $unit:expr) => {{
            let mut out = reserved(len)?;
            for s in src {
                for i in 0..s.len() {
                    out.push(match cell(s, i) {
                        Some((a, i)) if a.is_valid(i) => {
                            datetime::datetime64_to_ns(a.as_primitive::<$ty>().value(i) as i64, $unit, 1)
                                .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?
                        }
                        _ => datetime::NAT,
                    });
                }
            }
            Column::from_datetime_buffer(Buffer::from_vec(out))
        }};
    }
    Ok(match dtype(src[0].data_type()) {
        DataType::Float64 => Column::from_f64_buffer(float!(Float64Type, f64::NAN)),
        DataType::Float32 => Column::from_f32_buffer(float!(Float32Type, f32::NAN)),
        DataType::Int64 => Column::from_i64_buffer(native!(Int64Type), validity()?).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?,
        DataType::Int32 => Column::from_i32_buffer(native!(Int32Type), validity()?).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?,
        DataType::Int8 => integer!(Int8Type),
        DataType::Int16 => integer!(Int16Type),
        DataType::UInt8 => integer!(UInt8Type),
        DataType::UInt16 => integer!(UInt16Type),
        DataType::UInt32 => integer!(UInt32Type),
        DataType::UInt64 => {
            let mut out = reserved(len)?;
            for s in src {
                for i in 0..s.len() {
                    let Some((a, i)) = cell(s, i) else { out.push(0); continue; };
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
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?
        }
        DataType::Boolean => {
            let mut out = reserved(len)?;
            for s in src {
                if matches!(s.data_type(), DataType::Dictionary(..)) {
                    out.extend((0..s.len()).map(|i| cell(s, i).is_some_and(|(a, i)| a.as_boolean().value(i))));
                } else { out.extend(s.as_boolean().values().iter()); }
            }
            Column::from_bool_buffer(Buffer::from_vec(out), validity()?).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => instant!(TimestampNanosecondType, "ns"),
        DataType::Timestamp(TimeUnit::Microsecond, _) => instant!(TimestampMicrosecondType, "us"),
        DataType::Timestamp(TimeUnit::Millisecond, _) => instant!(TimestampMillisecondType, "ms"),
        DataType::Timestamp(TimeUnit::Second, _) => instant!(TimestampSecondType, "s"),
        DataType::Date32 => instant!(Date32Type, "D"),
        DataType::Date64 => instant!(Date64Type, "ms"),
        DataType::Decimal128(_, scale) => Column::from_f64_buffer(Buffer::from_vec(values!(Decimal128Type,
            |a: &arrow_array::Decimal128Array, i| if a.is_null(i) { f64::NAN } else {
                decimal::scaled_to_f64(a.value(i), *scale as i32).expect("Arrow decimal fits f64")
            }, f64::NAN))),
        DataType::Decimal256(_, scale) => Column::from_f64_buffer(Buffer::from_vec(values!(Decimal256Type,
            |a: &arrow_array::Decimal256Array, i| if a.is_null(i) { f64::NAN } else {
                match a.value(i).to_i128() {
                    Some(m) => decimal::scaled_to_f64(m, *scale as i32),
                    None => decimal::scaled_text_to_f64(&a.value(i).to_string(), *scale as i32),
                }.expect("Arrow decimal fits f64")
            }, f64::NAN))),
        DataType::Utf8 => strings::<i32>(src, len, text)?,
        DataType::LargeUtf8 => strings::<i64>(src, len, text)?,
        DataType::Null => Column::f64(missing_floats(len)?),
        DataType::Utf8View => string_views(src, len, text)?,
        other => return Err(ArrowError::NotYetImplemented(format!(
            "volas cannot import an Arrow {other:?} column"
        ))),
    })
}

/// Room for an owned column's `len` cells: the import's budget admitted them, and a
/// reservation the host still refuses is an import error, never an abort.
fn reserved<T>(len: usize) -> Result<Vec<T>, ArrowError> {
    volas_core::reserve_rows(len, "imported values").map_err(refused)
}

/// A `null` array's cells as `NaN`s. Such an array has no buffers, so no memory backs
/// its declared length: the import's budget admitted it, and the allocation stays
/// fallible — an error, never an abort, on a host that refuses it.
fn missing_floats(len: usize) -> Result<Vec<f64>, ArrowError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| ArrowError::MemoryError(format!("cannot hold {len} missing values: {e}")))?;
    out.resize(len, f64::NAN);
    Ok(out)
}

/// The builder of `len` imported strings of `bytes` in all. Dictionary keys repeat
/// their values, so the total is bounded by no memory the input holds: the import's
/// budget admitted it, and a reservation the host refuses — or one past the address
/// space, which a 32-bit process meets below a budget it admits — is an error, never
/// an abort.
fn expanded(len: usize, bytes: u128) -> Result<StrBufferBuilder, ArrowError> {
    let bytes = usize::try_from(bytes)
        .map_err(|_| ArrowError::MemoryError(format!("cannot reserve {len} strings of {bytes} bytes: past the address space")))?;
    StrBufferBuilder::try_with_capacities(len, bytes).map_err(|e| ArrowError::MemoryError(e.to_string()))
}

/// A string column: `text` bytes (counted by [`string_bytes`], whose offset checks
/// make every slice below in range), each present value's UTF-8 checked as it is copied.
// Out of line, as `string_views`: the per-cell numeric loops of `owned_chunks` keep
// registers the string builders would otherwise take.
#[inline(never)]
fn strings<O: OffsetSizeTrait>(src: &[ArrayRef], len: usize, text: u128) -> Result<Column, ArrowError> {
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
    let mut builder = expanded(len, text)?;
    for s in src { for i in 0..s.len() { builder.push(value(s, i)?); } }
    let validity = Validity::from_valid_iter(len, src.iter().flat_map(|a| {
        (0..a.len()).map(|i| valid(a, i))
    })).map_err(refused)?;
    Column::from_str_buffer(builder.finish(), validity).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))
}

#[inline(never)]
fn string_views(src: &[ArrayRef], len: usize, text: u128) -> Result<Column, ArrowError> {
    let mut builder = expanded(len, text)?;
    for s in src {
        for i in 0..s.len() {
            builder.push(match cell(s, i).filter(|(a, i)| a.is_valid(*i)) {
                Some((a, i)) => a.as_string_view().value(i),
                None => "",
            });
        }
    }
    let validity = Validity::from_valid_iter(len, src.iter().flat_map(|a| (0..a.len()).map(|i| valid(a, i))))
        .map_err(refused)?;
    Column::from_str_buffer(builder.finish(), validity).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_text_past_the_address_space_is_refused_before_any_reservation() {
        let past = usize::MAX as u128 + 1;
        let error = super::expanded(1, past).err().unwrap().to_string();
        assert!(error.contains(&format!("cannot reserve 1 strings of {past} bytes: past the address space")), "{error}");
    }
}
