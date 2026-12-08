//! Arrow imports borrow immutable matching buffers or convert into owned storage. Every
//! import is planned first: what each column materializes — and the live slices of any
//! buffer Rust cannot read where it lies, copied before the column is read — is counted
//! and admitted against the import's shared memory budget before any of it is allocated.

use std::borrow::Cow;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{make_array, Array, ArrayRef};
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_core::materialization::{AdmittedWorkspace, WorkspaceSlot};
use volas_core::{
    datetime, AdmittedPlan, BufferKind, Column, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
    TextCastCell, TextCastPrice, Validity, ValiditySpec,
};
use volas_numeric::decimal;

use crate::align;
use crate::chunks::{Owned, Writer};
use crate::ffi::validate_imported;
use crate::{borrow_primitive, refused};

/// How an Arrow import takes its data: whether it borrows or copies, and how many bytes
/// it may materialize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// `false` borrows the buffers whose layout volas shares (dense numeric and
    /// ns-datetime data); `true` takes an owned snapshot. Other layouts are converted
    /// either way.
    pub copy: bool,
    /// The most bytes the import may materialize — every column of every batch, a
    /// borrowed column only for what it builds (its missing-value mask), and the
    /// buffers it copies to read them in place. `None` sets the budget to the host's
    /// physical memory, which a larger value does not raise.
    pub max_bytes: Option<u64>,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self { copy: crate::DEFAULT_IMPORT_COPY, max_bytes: None }
    }
}

/// Import immutable Arrow data, borrowing matching buffers by default.
/// The producer and every alias must never write borrowed memory while columns or views survive.
pub fn column_from_arrow(src: &ArrayRef) -> Result<Column, ArrowError> {
    column_from_arrow_with(src, ImportOptions::default())
}

/// Import with explicit options. With `copy=false`, the producer and every alias must
/// never write borrowed memory again while imported columns or views survive. Layouts
/// needing conversion still copy. An import that would materialize more than its
/// budget (`max_bytes`, at most the host's physical memory) is refused before it
/// allocates.
pub fn column_from_arrow_with(src: &ArrayRef, options: ImportOptions) -> Result<Column, ArrowError> {
    import_batch(vec![Imported::Readable(src.clone())], options).map(|mut cols| cols.swap_remove(0))
}

/// One column of Arrow data an import reads.
pub(crate) enum Imported {
    /// Validated, with every buffer where Rust borrows it.
    Readable(ArrayRef),
    /// Valid Arrow whose layout puts a buffer where Rust cannot borrow it (a string
    /// view or a decimal on Arrow's 8-byte alignment, not Rust's 16): read through
    /// checked byte views until the admitted import copies the `copies` bytes of its
    /// live slices, then validated and read as a copy.
    Unaligned { data: ArrayData, copies: u128 },
}

impl Imported {
    /// A column a foreign producer handed over (a C-Data array, or a stream batch's
    /// column) as arrow-rs built it, unchecked: its buffers held to Arrow's alignment,
    /// and validated now unless one lies where Rust cannot borrow it.
    pub(crate) fn foreign(data: ArrayData) -> Result<Self, ArrowError> {
        Ok(match align::unborrowable(&data)? {
            None => Self::Readable(make_array(validate_imported(data)?)),
            Some(copies) => Self::Unaligned { data, copies },
        })
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Readable(src) => src.len(),
            Self::Unaligned { data, .. } => data.len(),
        }
    }

    fn data_type(&self) -> &DataType {
        match self {
            Self::Readable(src) => src.data_type(),
            Self::Unaligned { data, .. } => data.data_type(),
        }
    }

    fn array(&self) -> Option<&ArrayRef> {
        match self {
            Self::Readable(src) => Some(src),
            Self::Unaligned { .. } => None,
        }
    }

    fn data(&self) -> Cow<'_, ArrayData> {
        match self {
            Self::Readable(src) => Cow::Owned(src.to_data()),
            Self::Unaligned { data, .. } => Cow::Borrowed(data),
        }
    }

    /// The column as an array read in place: an unaligned one first copied within
    /// `scratch` (`live` bytes of which are held) and validated.
    fn readable(self, scratch: Option<&AdmittedWorkspace>, live: &mut u128) -> Result<ArrayRef, ArrowError> {
        match self {
            Self::Readable(src) => Ok(src),
            Self::Unaligned { data, .. } => {
                let scratch = scratch.expect("an import with an unaligned column admits its copies");
                Ok(make_array(validate_imported(align::realigned(&data, scratch, live)?)?))
            }
        }
    }
}

/// Import one admitted column. Dense floating-point storage read in place needs only
/// its value buffer and coordinates, so its final owner borrows that buffer without a
/// plan: a borrow materializes nothing.
pub(crate) fn column_from_imported(column: Imported, options: ImportOptions) -> Result<Column, ArrowError> {
    if let Some(src) = column.array().filter(|src| !options.copy && src.nulls().is_none()) {
        match src.data_type() {
            DataType::Float64 => return Ok(Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values()))),
            DataType::Float32 => return Ok(Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values()))),
            _ => {}
        }
    }
    import_batch(vec![column], options).map(|mut cols| cols.swap_remove(0))
}

/// One batch can borrow a matching column. Everything that needs to copy uses
/// the same storage plan and writer as a multi-batch import.
pub(crate) fn import_batch(columns: Vec<Imported>, options: ImportOptions) -> Result<Vec<Column>, ArrowError> {
    import_batches(vec![columns], 0, options)
}

/// What importing `columns` (one batch) under `options` takes: `(peak, retained)`.
pub(crate) fn import_bytes(columns: &[Imported], options: ImportOptions) -> Result<(u128, u128), ArrowError> {
    let planned = plan(&[columns], 0, options)?;
    Ok((planned.buffers.peak_bytes(), planned.buffers.persistent_bytes()))
}

/// Import at least one batch into one column each (`rows` names a multi-batch import's
/// height in its plan, 0 for one batch), planning the final column storage — and the
/// copies of what Rust cannot read in place — while holding every batch. After
/// admission those copies are made and validated, every batch is read as arrays, and
/// each batch, taken by value, is released with its producer buffers and copies once
/// it is written into the final columns.
pub(crate) fn import_batches(batches: Vec<Vec<Imported>>, rows: usize, options: ImportOptions) -> Result<Vec<Column>, ArrowError> {
    let Planned { buffers, columns, copies } = plan(&batches, rows, options)?;
    let mut admitted = admit_import(buffers, &mut MemoryBudget::with_cap(options.max_bytes), options.max_bytes)?;
    let scratch = copies.map(|slot| admitted.workspace(slot)).transpose().map_err(refused)?;
    let mut live = 0u128;
    let mut arrays: Vec<Vec<ArrayRef>> = reserved(batches.len())?;
    for batch in batches {
        let mut read = reserved(batch.len())?;
        for column in batch {
            read.push(column.readable(scratch.as_ref(), &mut live)?);
        }
        arrays.push(read);
    }
    let mut builds: Vec<Build> = reserved(columns.len())?;
    for (i, (storage, slot)) in columns.into_iter().enumerate() {
        let chunks = || arrays.iter().map(move |batch| &batch[i]);
        builds.push(match storage {
            Storage::Borrow(layout) => Build::Borrowed(borrow(&arrays[0][i], layout, slot, &mut admitted)?),
            Storage::Own(owned) => Build::Writing(owned.allocate(slot, &mut admitted)?),
            Storage::Copied(priced) => {
                let height = chunks().fold(0usize, |rows, src| rows.saturating_add(src.len()));
                let owned = Owned::plan(arrays[0][i].data_type(), height, chunks())?;
                debug_assert_eq!(owned.storage(), priced, "a copied column is written as it was priced");
                Build::Writing(owned.allocate(slot, &mut admitted)?)
            }
        });
    }
    for batch in arrays {
        for (build, src) in builds.iter_mut().zip(&batch) {
            if let Build::Writing(writer) = build {
                writer.copy(src)?;
            }
        }
        drop(batch);
    }
    let mut output = reserved(builds.len())?;
    for build in builds {
        output.push(match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer.finish(),
        });
    }
    admitted.finish();
    Ok(output)
}

fn reserved<T>(len: usize) -> Result<Vec<T>, ArrowError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|err| ArrowError::MemoryError(err.to_string()))?;
    Ok(values)
}

/// How one column is stored.
enum Storage {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow(Shared),
    /// Written into owned storage.
    Own(Owned),
    /// Written into owned storage once its unaligned chunks are copied: priced from
    /// their bytes where they lie, its writer planned from the copies.
    Copied(BufferKind),
}

/// A column being built.
enum Build {
    Borrowed(Column),
    Writing(Writer),
}

/// An import's plan: each column's storage with its slot, and the workspace the
/// copies of its unaligned columns take (all held together until their batch is
/// written).
struct Planned {
    buffers: MaterializationPlan,
    columns: Vec<(Storage, PlanSlot)>,
    copies: Option<WorkspaceSlot>,
}

/// Plan the import of `batches` (at least one, all with the first's columns).
fn plan<B: AsRef<[Imported]>>(batches: &[B], rows: usize, options: ImportOptions) -> Result<Planned, ArrowError> {
    let first = batches[0].as_ref();
    let single = batches.len() == 1;
    let mut buffers = MaterializationPlan::new("Arrow import", rows);
    let mut columns = reserved(first.len())?;
    let mut copies: Option<u128> = None;
    for (i, column) in first.iter().enumerate() {
        let chunks = || batches.iter().map(move |batch| &batch.as_ref()[i]);
        let height = chunks().fold(0usize, |rows, chunk| rows.saturating_add(chunk.len()));
        for chunk in chunks() {
            if let Imported::Unaligned { copies: bytes, .. } = chunk {
                copies = Some(copies.unwrap_or(0).saturating_add(*bytes));
            }
        }
        let (storage, kind, sharing) = if chunks().any(|chunk| chunk.array().is_none()) {
            let kind = unaligned_storage(column.data_type(), height, chunks())?;
            (Storage::Copied(kind), kind, SharingMode::Owned)
        } else if let Some((src, layout)) =
            column.array().filter(|_| single && !options.copy).and_then(|src| shared(src).map(|layout| (src, layout)))
        {
            let (kind, sharing) = borrowed_storage(src);
            (Storage::Borrow(layout), kind, sharing)
        } else {
            let owned = Owned::plan(column.data_type(), height, chunks().filter_map(Imported::array))?;
            let kind = owned.storage();
            (Storage::Own(owned), kind, SharingMode::Owned)
        };
        let slot = buffers.push(kind, sharing, Lifetime::Persistent);
        columns.push((storage, slot));
    }
    let copies = copies.map(|bytes| buffers.push_workspace(0, bytes));
    Ok(Planned { buffers, columns, copies })
}

/// What borrowing `src` builds: its missing-value mask, if it has missing values.
fn borrowed_storage(src: &ArrayRef) -> (BufferKind, SharingMode) {
    let (validity, sharing) = if src.nulls().is_some() {
        (ValiditySpec::Bitmap { rows: src.len() }, SharingMode::Owned)
    } else {
        (ValiditySpec::None, SharingMode::ZeroCopy)
    };
    (BufferKind::Overhead { bytes: validity.bytes() }, sharing)
}

/// The owned storage of a column of `rows` some chunk of which Rust cannot read in
/// place, priced before anything is copied: a string view column's text counted from
/// its views where they lie, every other storage from its type and rows alone.
fn unaligned_storage<'a>(
    dtype: &DataType, rows: usize, chunks: impl Iterator<Item = &'a Imported>,
) -> Result<BufferKind, ArrowError> {
    match Owned::plan(dtype, rows, std::iter::empty())?.storage() {
        BufferKind::StrColumn { rows, spare_rows, spare_bytes, validity, .. } => {
            let mut payload_bytes = 0u128;
            for chunk in chunks {
                payload_bytes = payload_bytes.saturating_add(align::view_text_bytes(&chunk.data())?);
            }
            Ok(BufferKind::StrColumn { rows, spare_rows, payload_bytes, spare_bytes, validity })
        }
        kind => Ok(kind),
    }
}

#[derive(Clone, Copy)]
enum Shared {
    F64,
    F32,
    I64,
    I32,
    Instant,
}

/// The layout `src` shares with volas, if any: dense floats, integers of its widths
/// (their mask rebuilt) and dense ns instants none of which is the NaT sentinel (the
/// instant owner rejects a present value colliding with it).
fn shared(src: &ArrayRef) -> Option<Shared> {
    let dense = src.nulls().is_none();
    match src.data_type() {
        DataType::Float64 if dense => Some(Shared::F64),
        DataType::Float32 if dense => Some(Shared::F32),
        DataType::Int64 => Some(Shared::I64),
        DataType::Int32 => Some(Shared::I32),
        DataType::Timestamp(TimeUnit::Nanosecond, _)
            if dense && !src.as_primitive::<TimestampNanosecondType>().values().contains(&datetime::NAT) =>
        {
            Some(Shared::Instant)
        }
        _ => None,
    }
}

/// A column over `src`'s buffers in the layout [`shared`] found.
fn borrow(src: &ArrayRef, layout: Shared, slot: PlanSlot, admitted: &mut AdmittedPlan) -> Result<Column, ArrowError> {
    let mut validity = || match src.nulls() {
        Some(nulls) => admitted.alloc_validity_from_iter(slot, src.len(), (0..src.len()).map(|i| nulls.is_valid(i))).map_err(refused),
        None => Ok(Validity::dense()),
    };
    let invalid = |e: volas_core::VolasError| ArrowError::InvalidArgumentError(e.to_string());
    Ok(match layout {
        Shared::F64 => Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values())),
        Shared::F32 => Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values())),
        Shared::I64 => Column::from_i64_buffer(
            borrow_primitive(src.as_primitive::<Int64Type>().values()),
            validity()?,
        ).map_err(invalid)?,
        Shared::I32 => Column::from_i32_buffer(
            borrow_primitive(src.as_primitive::<Int32Type>().values()),
            validity()?,
        ).map_err(invalid)?,
        Shared::Instant => Column::from_datetime_buffer(borrow_primitive(src.as_primitive::<TimestampNanosecondType>().values())),
    })
}

/// The price of casting the column `column` imports into to `str`, read before
/// anything is materialized: each value read where it lies — through its dictionary
/// keys, in native byte order — and normalized as the import stores it (floats and
/// instants hold a missing value in band, the other dtypes mask it). `None` for a text
/// column, which that cast keeps.
pub(crate) fn text_cast_price(column: &Imported) -> Result<Option<TextCastPrice>, ArrowError> {
    let data = column.data();
    let Some(value) = Value::of(crate::rows::dtype(data.data_type()))? else {
        return Ok(None);
    };
    let mut error = None;
    let cells = (0..data.len()).map_while(|i| match value.cell(&data, i) {
        Ok(cell) => Some(cell),
        Err(e) => {
            error = Some(e);
            None
        }
    });
    let price = volas_core::text_cast_price(cells);
    error.map_or(Ok(Some(price)), Err)
}

/// How an Arrow leaf type's values become a column's cells.
#[derive(Clone, Copy)]
enum Value {
    F64,
    F32,
    Null,
    Decimal128(i32),
    Decimal256(i32),
    I64(Widened),
    I32,
    Bool,
    Instant(&'static str),
    Date32,
}

/// The integer widths an `int64` column widens.
#[derive(Clone, Copy)]
enum Widened {
    Signed8,
    Signed16,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl Value {
    /// `None` for a text leaf.
    fn of(dtype: &DataType) -> Result<Option<Self>, ArrowError> {
        Ok(Some(match dtype {
            DataType::Float64 => Self::F64,
            DataType::Float32 => Self::F32,
            DataType::Null => Self::Null,
            DataType::Decimal128(_, scale) => Self::Decimal128(i32::from(*scale)),
            DataType::Decimal256(_, scale) => Self::Decimal256(i32::from(*scale)),
            DataType::Int8 => Self::I64(Widened::Signed8),
            DataType::Int16 => Self::I64(Widened::Signed16),
            DataType::Int64 => Self::I64(Widened::I64),
            DataType::UInt8 => Self::I64(Widened::U8),
            DataType::UInt16 => Self::I64(Widened::U16),
            DataType::UInt32 => Self::I64(Widened::U32),
            DataType::UInt64 => Self::I64(Widened::U64),
            DataType::Int32 => Self::I32,
            DataType::Boolean => Self::Bool,
            DataType::Timestamp(TimeUnit::Second, _) => Self::Instant("s"),
            DataType::Timestamp(TimeUnit::Millisecond, _) => Self::Instant("ms"),
            DataType::Timestamp(TimeUnit::Microsecond, _) => Self::Instant("us"),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => Self::Instant("ns"),
            DataType::Date32 => Self::Date32,
            DataType::Date64 => Self::Instant("ms"),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => return Ok(None),
            other => return Err(ArrowError::NotYetImplemented(format!("volas cannot import an Arrow {other:?} column"))),
        }))
    }

    /// The cell a missing row becomes.
    fn missing(self) -> TextCastCell {
        match self {
            Self::F64 | Self::Null | Self::Decimal128(_) | Self::Decimal256(_) => TextCastCell::F64(f64::NAN),
            Self::F32 => TextCastCell::F32(f32::NAN),
            Self::Instant(_) | Self::Date32 => TextCastCell::Datetime(datetime::NAT),
            Self::I64(_) | Self::I32 | Self::Bool => TextCastCell::Missing,
        }
    }

    /// Logical row `i` of `data` as the import stores it.
    fn cell(self, data: &ArrayData, i: usize) -> Result<TextCastCell, ArrowError> {
        let Some((leaf, j)) = align::leaf_row(data, i)?.filter(|(leaf, j)| leaf.is_valid(*j)) else {
            return Ok(self.missing());
        };
        let instant = |value: i64, unit| {
            datetime::datetime64_to_ns(value, unit, 1).map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))
        };
        Ok(match self {
            Self::F64 => TextCastCell::F64(f64::from_ne_bytes(align::item(leaf, j)?)),
            Self::F32 => TextCastCell::F32(f32::from_ne_bytes(align::item(leaf, j)?)),
            Self::Null => self.missing(),
            Self::Decimal128(scale) => {
                let mantissa = i128::from_ne_bytes(align::item(leaf, j)?);
                TextCastCell::F64(decimal_f64(arrow_buffer::i256::from_i128(mantissa), scale)?)
            }
            Self::Decimal256(scale) => {
                let mantissa = align::decimal256(align::item(leaf, j)?);
                TextCastCell::F64(decimal_f64(mantissa, scale)?)
            }
            Self::I64(width) => TextCastCell::I64(width.read(leaf, j)?),
            Self::I32 => TextCastCell::I32(i32::from_ne_bytes(align::item(leaf, j)?)),
            Self::Bool => TextCastCell::Bool(align::bit(leaf, j)?),
            Self::Instant(unit) => TextCastCell::Datetime(instant(i64::from_ne_bytes(align::item(leaf, j)?), unit)?),
            Self::Date32 => TextCastCell::Datetime(instant(i64::from(i32::from_ne_bytes(align::item(leaf, j)?)), "D")?),
        })
    }
}

impl Widened {
    fn read(self, a: &ArrayData, i: usize) -> Result<i64, ArrowError> {
        Ok(match self {
            Self::Signed8 => i64::from(i8::from_ne_bytes(align::item(a, i)?)),
            Self::Signed16 => i64::from(i16::from_ne_bytes(align::item(a, i)?)),
            Self::I64 => i64::from_ne_bytes(align::item(a, i)?),
            Self::U8 => i64::from(u8::from_ne_bytes(align::item(a, i)?)),
            Self::U16 => i64::from(u16::from_ne_bytes(align::item(a, i)?)),
            Self::U32 => i64::from(u32::from_ne_bytes(align::item(a, i)?)),
            Self::U64 => {
                let v = u64::from_ne_bytes(align::item(a, i)?);
                i64::try_from(v).map_err(|_| ArrowError::InvalidArgumentError(format!(
                    "Arrow UInt64 value {v} exceeds i64::MAX; volas has no unsigned \
                     64-bit column dtype — narrow it upstream first"
                )))?
            }
        })
    }
}

/// A decimal's float, which a decimal past the `f64` range has none of.
/// One conversion for the writer and its pre-materialization text price.
pub(crate) fn decimal_f64(mantissa: arrow_buffer::i256, scale: i32) -> Result<f64, ArrowError> {
    let value = match mantissa.to_i128() {
        Some(m) => decimal::scaled_to_f64(m, scale),
        None => decimal::scaled_text_to_f64(&mantissa.to_string(), scale),
    };
    value.ok_or_else(|| ArrowError::InvalidArgumentError(format!("an Arrow decimal of scale {scale} is past the float range")))
}

pub(crate) fn admit_import(
    plan: MaterializationPlan,
    budget: &mut MemoryBudget,
    max_bytes: Option<u64>,
) -> Result<AdmittedPlan, ArrowError> {
    let bytes = budget.committed().saturating_add(plan.peak_bytes());
    plan.admit(budget).map_err(|error| {
        if bytes <= budget.limit() {
            return refused(error);
        }
        let limit = budget.limit();
        let over = if max_bytes.is_some_and(|cap| u128::from(cap) == limit && cap < volas_core::host_memory()) {
            format!("max_bytes={limit}")
        } else {
            format!("the host's physical memory of {limit} bytes")
        };
        ArrowError::InvalidArgumentError(format!("the Arrow import would materialize {bytes} bytes, over {over}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_the_host_memory_unless_max_bytes_tightens_it() {
        let admit = |bytes, cap| {
            let mut budget = MemoryBudget::with_cap(cap);
            let (plan, _) = MaterializationPlan::single("Arrow import", 0, BufferKind::Overhead { bytes });
            admit_import(plan, &mut budget, cap).map(drop)
        };
        let host = volas_core::host_memory();
        let limit = |max_bytes| ImportOptions { copy: false, max_bytes };
        assert!(admit(u128::from(host), None).is_ok());
        let error = admit(u128::from(host) + 1, None).unwrap_err().to_string();
        assert!(error.contains(&format!("would materialize {} bytes, over the host's physical memory of {host} bytes", u128::from(host) + 1)), "{error}");
        assert!(admit(u128::from(host) + 1, Some(u64::MAX)).unwrap_err().to_string().contains("physical memory"));
        assert!(admit(10, Some(10)).is_ok());
        let error = admit(11, Some(10)).unwrap_err().to_string();
        assert!(error.contains("would materialize 11 bytes, over max_bytes=10"), "{error}");
        assert_eq!(ImportOptions::default(), limit(None));
    }

    #[test]
    fn a_mask_holds_one_bit_per_cell_in_whole_words() {
        assert_eq!([0, 1, 64, 65, 1 << 20].map(|rows| ValiditySpec::Bitmap { rows }.bytes()), [0, 8, 8, 16, 1 << 17]);
    }
}
