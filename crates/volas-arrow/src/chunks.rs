//! Plan the exact storage of an owned column and fill it in batch order.

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, OffsetSizeTrait};
use arrow_buffer::i256;
use arrow_data::ArrayData;
use arrow_schema::{DataType, TimeUnit};
use volas_core::materialization::{capacity_overflow, AdmittedVec, AdmittedWorkspace};
use volas_core::{
    datetime, Buffer, Column, DType, FloatNaNMode, Result, StrBuffer, TextCastCell,
    TextCastPrice, Validity, VolasError,
};
use volas_numeric::decimal;

use crate::align;
use crate::import::Imported;
use crate::rows::{cell, dtype};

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

pub(crate) fn owned_lower_bound(dtype: &DataType, rows: usize) -> Result<u128> {
    let source = Source::of(dtype)?;
    let mask = rows != 0 && matches!(source, Source::Value(CellSource::Null));
    Owned { rows, source, text: 0, mask, mode: FloatNaNMode::Preserve }.storage_bytes()
}

impl CellSource {
    fn text_cell(
        self,
        data: &ArrayData,
        i: usize,
        mode: FloatNaNMode,
    ) -> Result<TextCastCell> {
        let Some((a, i)) = align::leaf_row(data, i)?.filter(|(a, i)| a.is_valid(*i)) else {
            return Ok(TextCastCell::Missing);
        };
        let leaf = Leaf::Bytes(a, i);
        let cell = match self {
            Self::F64 => TextCastCell::F64(leaf.primitive::<Float64Type, 8>(f64::from_ne_bytes)?),
            Self::F32 => TextCastCell::F32(leaf.primitive::<Float32Type, 4>(f32::from_ne_bytes)?),
            Self::Decimal128(scale) => TextCastCell::F64(decimal128(leaf, scale)?),
            Self::Decimal256(scale) => TextCastCell::F64(decimal256(leaf, scale)?),
            Self::Null => TextCastCell::Missing,
            Self::I64(width) => TextCastCell::I64(width.read(leaf)?),
            Self::I32 => TextCastCell::I32(leaf.primitive::<Int32Type, 4>(i32::from_ne_bytes)?),
            Self::Bool => TextCastCell::Bool(leaf.boolean()?),
            Self::Instant(unit) => TextCastCell::Datetime(unit.read(leaf)?),
        };
        Ok(match cell {
            TextCastCell::F64(x) if mode.is_na(x) => TextCastCell::Missing,
            TextCastCell::F32(x) if mode.is_na(x) => TextCastCell::Missing,
            _ => cell,
        })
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

/// Price a cast from unmaterialized Arrow cells. Text columns are already strings.
pub(crate) fn text_cast_price(
    data: &ArrayData,
    mode: FloatNaNMode,
) -> Result<Option<TextCastPrice>> {
    let Source::Value(source) = Source::of(data.data_type())? else {
        return Ok(None);
    };
    let mut error = None;
    let cells = (0..data.len()).map_while(|i| match source.text_cell(data, i, mode) {
        Ok(cell) => Some(cell),
        Err(e) => {
            error = Some(e);
            None
        }
    });
    let price = volas_core::text_cast_price(cells);
    error.map_or(Ok(Some(price)), Err)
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
    match (src, src.data_type()) {
        (_, DataType::Null) => Ok(!src.is_empty()),
        (Imported::Readable(array), DataType::Dictionary(..)) => {
            Ok((0..array.len()).any(|row| !present(array, row, mode)))
        }
        (Imported::Unaligned { data, .. }, DataType::Dictionary(..)) => {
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
        (Imported::Readable(array), DataType::Float32) if mode == FloatNaNMode::AsNA => Ok(array
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .any(|&v| mode.is_na(v))),
        (Imported::Readable(array), DataType::Float64) if mode == FloatNaNMode::AsNA => Ok(array
            .as_primitive::<Float64Type>()
            .values()
            .iter()
            .any(|&v| mode.is_na(v))),
        (Imported::Unaligned { data, .. }, DataType::Float32 | DataType::Float64)
            if mode == FloatNaNMode::AsNA =>
        {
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
            mask |= src.needs_validity(mode)?;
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
        let validity_bytes = if self.mask {
            (self.rows.div_ceil(64) as u128)
                .checked_mul(size_of::<u64>() as u128)
                .ok_or_else(|| capacity_overflow("Arrow import"))?
        } else {
            0
        };
        let value_bytes = match self.source.dtype() {
            DType::Utf8 => {
                let offsets = (self.rows as u128)
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(size_of::<i64>() as u128))
                    .ok_or_else(|| capacity_overflow("Arrow import"))?;
                offsets
                    .checked_add(self.text)
                    .ok_or_else(|| capacity_overflow("Arrow import"))?
            }
            DType::F64 | DType::I64 | DType::Datetime => (self.rows as u128)
                .checked_mul(8)
                .ok_or_else(|| capacity_overflow("Arrow import"))?,
            DType::F32 | DType::I32 => (self.rows as u128)
                .checked_mul(4)
                .ok_or_else(|| capacity_overflow("Arrow import"))?,
            DType::Bool => self.rows as u128,
        };
        value_bytes
            .checked_add(validity_bytes)
            .ok_or_else(|| capacity_overflow("Arrow import"))
    }

    pub(crate) fn allocate(
        self,
        workspace: &AdmittedWorkspace,
    ) -> Result<Writer> {
        let rows = self.rows;
        macro_rules! values {
            () => {
                workspace.vec(rows)?
            };
        }
        let values = match self.source {
            Source::Value(source) => match source {
                CellSource::Null => {
                    let out = workspace
                        .vec(rows)
                        .map_err(|error| null_allocation_error(rows, error))?;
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
                let bytes = addressable_text(self.text)?;
                let offsets_len = rows
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow("string offsets"))?;
                let offset_ws = workspace.with_role("string offsets");
                let mut offsets = offset_ws.vec::<i64>(offsets_len)?;
                offsets.try_push(0, &offset_ws)?;
                let data = workspace.with_role("string bytes").vec::<u8>(bytes)?;
                Values::Text { offsets, data, layout }
            }
        };
        let validity = if self.mask {
            Some(FundedValidity::new(rows, workspace)?)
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

/// Count the text of present cells. A dictionary may copy a leaf once per key,
/// so the resulting total uses u128 even when all source buffers are small.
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
    let (Some(first), Some(last)) = (offsets[0].to_usize(), offsets[offsets.len() - 1].to_usize())
    else {
        return Err(VolasError::Value(
            "string offsets outside data buffer".into(),
        ));
    };
    if first > last || last > limit {
        return Err(VolasError::Value(
            "string offsets outside data buffer".into(),
        ));
    }
    if !matches!(s.data_type(), DataType::Dictionary(..)) {
        let mut total = 0u128;
        let mut prev = first;
        for (i, o) in offsets[1..].iter().enumerate() {
            let Some(cur) = o.to_usize() else {
                return Err(VolasError::Value(
                    "string offsets outside data buffer".into(),
                ));
            };
            if cur < prev {
                return Err(VolasError::Value(
                    "string offsets are not monotonic".into(),
                ));
            }
            if a.is_valid(i) {
                total += (cur - prev) as u128;
            }
            prev = cur;
        }
        return Ok(total);
    }
    if offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(VolasError::Value(
            "string offsets are not monotonic".into(),
        ));
    }
    Ok((0..s.len())
        .filter_map(|i| cell(s, i))
        .filter(|(a, i)| a.is_valid(*i))
        .map(|(a, i)| {
            let offsets = a.as_string::<O>().value_offsets();
            (offsets[i + 1].as_usize() - offsets[i].as_usize()) as u128
        })
        .sum())
}

pub(crate) struct FundedValidity {
    words: AdmittedVec<u64>,
    len: usize,
    written: usize,
}

impl FundedValidity {
    pub(crate) fn new(rows: usize, workspace: &AdmittedWorkspace) -> Result<Self> {
        let word_count = rows.div_ceil(64);
        let ws = workspace.with_role("validity words");
        let mut words = ws.vec::<u64>(word_count)?;
        for _ in 0..word_count {
            words.try_push(0, &ws)?;
        }
        Ok(Self { words, len: rows, written: 0 })
    }

    pub(crate) fn extend(&mut self, valid: impl IntoIterator<Item = bool>) {
        let words = self.words.as_mut_slice();
        for is_valid in valid {
            if self.written >= self.len {
                break;
            }
            if is_valid {
                words[self.written / 64] |= 1u64 << (self.written % 64);
            }
            self.written += 1;
        }
    }

    pub(crate) fn finish(self, workspace: &AdmittedWorkspace) -> Result<Validity> {
        Validity::from_admitted_words(self.words, self.len, workspace)
    }
}

enum Values {
    F64(AdmittedVec<f64>),
    Null(AdmittedVec<f64>),
    Decimal128(AdmittedVec<f64>, i32),
    Decimal256(AdmittedVec<f64>, i32),
    F32(AdmittedVec<f32>),
    I64(AdmittedVec<i64>, IntegerSource),
    I32(AdmittedVec<i32>),
    Instant(AdmittedVec<i64>, InstantSource),
    Bool(AdmittedVec<bool>),
    Text {
        offsets: AdmittedVec<i64>,
        data: AdmittedVec<u8>,
        layout: TextSource,
    },
}

pub(crate) struct Writer {
    values: Values,
    validity: Option<FundedValidity>,
    mode: FloatNaNMode,
}

impl Writer {
    pub(crate) fn copy(&mut self, src: &ArrayRef, workspace: &AdmittedWorkspace) -> Result<()> {
        macro_rules! native {
            ($out:ident, $ty:ty, $n:literal, $decode:expr, $zero:expr) => {{
                if src.null_count() == 0 && !matches!(src.data_type(), DataType::Dictionary(..)) {
                    $out.try_extend_from_slice(src.as_primitive::<$ty>().values(), workspace)?;
                } else {
                    copy_present($out, src, $zero, workspace, |leaf| leaf.primitive::<$ty, $n>($decode))?;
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
            Values::I64(out, width) => copy_present(out, src, 0, workspace, |leaf| width.read(leaf))?,
            Values::Bool(out) => copy_present(out, src, false, workspace, |leaf| leaf.boolean())?,
            Values::Instant(out, unit) => copy_present(out, src, 0, workspace, |leaf| unit.read(leaf))?,
            Values::Decimal128(out, scale) => {
                copy_present(out, src, 0.0, workspace, |leaf| decimal128(leaf, *scale))?
            }
            Values::Decimal256(out, scale) => {
                copy_present(out, src, 0.0, workspace, |leaf| decimal256(leaf, *scale))?
            }
            Values::Null(out) => {
                for _ in 0..src.len() {
                    out.try_push(0.0, workspace)?;
                }
            }
            Values::Text { offsets, data, layout: TextSource::Utf8 } => {
                strings::<i32>(offsets, data, src, workspace)?
            }
            Values::Text { offsets, data, layout: TextSource::LargeUtf8 } => {
                strings::<i64>(offsets, data, src, workspace)?
            }
            Values::Text { offsets, data, layout: TextSource::View } => {
                let offset_ws = workspace.with_role("string offsets");
                let data_ws = workspace.with_role("string bytes");
                for i in 0..src.len() {
                    let text = match cell(src, i).filter(|(a, i)| a.is_valid(*i)) {
                        Some((a, i)) => a.as_string_view().value(i),
                        None => "",
                    };
                    data.try_extend_from_slice(text.as_bytes(), &data_ws)?;
                    let offset = i64::try_from(data.len())
                        .map_err(|_| capacity_overflow("string offsets"))?;
                    offsets.try_push(offset, &offset_ws)?;
                }
            }
        }
        if let Some(validity) = &mut self.validity {
            validity.extend((0..src.len()).map(|i| present(src, i, self.mode)));
        }
        Ok(())
    }

    pub(crate) fn finish(self, workspace: &AdmittedWorkspace) -> volas_core::Result<Column> {
        let validity = match self.validity {
            Some(builder) => builder.finish(workspace)?,
            None => Validity::dense(),
        };
        // Values and validity always advance by the same number of rows, from one plan.
        match self.values {
            Values::F64(out)
            | Values::Null(out)
            | Values::Decimal128(out, _)
            | Values::Decimal256(out, _) => {
                Column::from_f64_buffer(Buffer::from_admitted(out, workspace)?, validity)
            }
            Values::F32(out) => {
                Column::from_f32_buffer(Buffer::from_admitted(out, workspace)?, validity)
            }
            Values::Instant(out, _) => {
                Column::from_datetime_buffer(Buffer::from_admitted(out, workspace)?, validity)
            }
            Values::I64(out, _) => {
                Column::from_i64_buffer(Buffer::from_admitted(out, workspace)?, validity)
            }
            Values::I32(out) => {
                Column::from_i32_buffer(Buffer::from_admitted(out, workspace)?, validity)
            }
            Values::Bool(out) => {
                Column::from_bool_buffer(Buffer::from_admitted(out, workspace)?, validity)
            }
            Values::Text { offsets, data, .. } => {
                let offsets = Buffer::from_admitted(offsets, workspace)?;
                let data = Buffer::from_admitted(data, workspace)?;
                let str_buf = StrBuffer::try_from_buffers(offsets, data, &validity)?;
                Column::from_str_buffer(str_buf, validity)
            }
        }
    }
}

fn copy_present<T: Copy>(
    out: &mut AdmittedVec<T>,
    src: &ArrayRef,
    missing: T,
    workspace: &AdmittedWorkspace,
    mut read: impl FnMut(Leaf<'_>) -> Result<T>,
) -> Result<()> {
    for i in 0..src.len() {
        let value = match cell(src, i).filter(|(a, i)| a.is_valid(*i)) {
            Some((a, i)) => read(Leaf::Validated(a, i))?,
            None => missing,
        };
        out.try_push(value, workspace)?;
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
    offsets: &mut AdmittedVec<i64>,
    data: &mut AdmittedVec<u8>,
    src: &ArrayRef,
    workspace: &AdmittedWorkspace,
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
    let offset_ws = workspace.with_role("string offsets");
    let data_ws = workspace.with_role("string bytes");
    for i in 0..src.len() {
        let text = value(src, i)?;
        data.try_extend_from_slice(text.as_bytes(), &data_ws)?;
        let offset = i64::try_from(data.len())
            .map_err(|_| capacity_overflow("string offsets"))?;
        offsets.try_push(offset, &offset_ws)?;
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
            let chunk = Imported::Unaligned { data, copies: 0 };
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
            VolasError::Memory("cannot allocate 512 bytes".into()),
        );
        let VolasError::Memory(msg) = err else {
            panic!("expected VolasError::Memory, got {err:?}");
        };
        assert!(msg.contains("cannot hold 64 missing values:"), "{msg}");
        assert!(!msg.contains("memory error:"), "{msg}");
    }
}
