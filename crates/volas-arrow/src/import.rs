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
    AdmittedPlan, BufferKind, Column, FloatNaNMode, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode,
    TextCastPrice, Validity, ValiditySpec,
};

use crate::align;
use crate::chunks::{self, Owned, Writer};
use crate::ffi::validate_imported;
use crate::{borrow_primitive, refused};

/// How an Arrow import takes its data: whether it borrows or copies, and how many bytes
/// it may materialize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// `false` borrows matching numeric and nanosecond datetime buffers.
    /// `true` takes an owned snapshot. Layout conversion allocates new buffers.
    pub copy: bool,
    /// The materialization peak includes final column storage, any masks built for
    /// borrowed columns, and the largest batch's alignment copies. `None` sets the
    /// budget to the host's physical memory, which a larger value does not raise.
    pub max_bytes: Option<u64>,
    /// Whether to mark present floating-point NaNs as missing.
    pub nan_to_na: FloatNaNMode,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            copy: crate::DEFAULT_IMPORT_COPY,
            max_bytes: None,
            nan_to_na: FloatNaNMode::Preserve,
        }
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
    column_from_imported(Imported::Readable(src.clone()), options)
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

    pub(crate) fn array(&self) -> Option<&ArrayRef> {
        match self {
            Self::Readable(src) => Some(src),
            Self::Unaligned { .. } => None,
        }
    }

    pub(crate) fn needs_validity(&self, mode: FloatNaNMode) -> Result<bool, ArrowError> {
        chunks::needs_validity_data(&self.data(), mode)
    }

    pub(crate) fn data(&self) -> Cow<'_, ArrayData> {
        match self {
            Self::Readable(src) => Cow::Owned(src.to_data()),
            Self::Unaligned { data, .. } => Cow::Borrowed(data),
        }
    }

    /// The column as an array read in place: an unaligned one first copied within
    /// `scratch` (`live` bytes of which are held) and validated.
    fn readable(&self, scratch: Option<&AdmittedWorkspace>, live: &mut u128) -> Result<ArrayRef, ArrowError> {
        match self {
            Self::Readable(src) => Ok(src.clone()),
            Self::Unaligned { data, .. } => {
                let scratch = scratch.expect("an import with an unaligned column admits its copies");
                Ok(make_array(validate_imported(align::realigned(data, scratch, live)?)?))
            }
        }
    }
}

/// Import one admitted column. Dense floating-point storage read in place needs only
/// its value buffer and coordinates, so its final owner borrows that buffer without a
/// plan: a borrow materializes nothing.
pub(crate) fn column_from_imported(column: Imported, options: ImportOptions) -> Result<Column, ArrowError> {
    if let Some(src) = column.array().filter(|src| !options.copy && options.nan_to_na == FloatNaNMode::Preserve && src.null_count() == 0) {
        match src.data_type() {
            DataType::Float64 => return Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values()), Validity::dense()).map_err(invalid),
            DataType::Float32 => return Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values()), Validity::dense()).map_err(invalid),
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
    let batches = [columns];
    let planned = plan(&batches, 0, options)?;
    Ok((planned.buffers.peak_bytes(), planned.buffers.persistent_bytes()))
}

/// Import at least one batch into one column each (`rows` is the planned height
/// for a multi-batch import). Keep the producer batches through pricing. After
/// admitting final storage and the largest batch's copies, write and release
/// one batch at a time.
pub(crate) fn import_batches(batches: Vec<Vec<Imported>>, rows: usize, options: ImportOptions) -> Result<Vec<Column>, ArrowError> {
    let Planned { buffers, columns, copies } = plan(&batches, rows, options)?;
    let mut admitted = admit_import(buffers, &mut MemoryBudget::with_cap(options.max_bytes), options.max_bytes)?;
    let scratch = copies.map(|slot| admitted.workspace(slot)).transpose().map_err(refused)?;
    let mut builds = reserved(columns.len())?;
    for (storage, slot) in columns {
        builds.push(match storage {
            Storage::Borrow { src, layout, mask } => {
                Build::Borrowed(borrow(src, layout, slot, &mut admitted, mask, options.nan_to_na)?)
            },
            Storage::Own(owned) => Build::Writing(owned.allocate(slot, &mut admitted)?),
        });
    }
    for batch in batches {
        // Scratch and producer references fall out of scope before the next batch.
        let mut live = 0;
        let mut readable = reserved(batch.len())?;
        for column in &batch {
            readable.push(column.readable(scratch.as_ref(), &mut live)?);
        }
        for (build, src) in builds.iter_mut().zip(&readable) {
            if let Build::Writing(writer) = build {
                writer.copy(src)?;
            }
        }
    }
    let mut output = reserved(builds.len())?;
    for build in builds {
        output.push(match build {
            Build::Borrowed(column) => column,
            Build::Writing(writer) => writer.finish().map_err(invalid)?,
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
enum Storage<'a> {
    /// Borrowing its single batch, building only a missing-value mask.
    Borrow { src: &'a ArrayRef, layout: Shared, mask: bool },
    /// Written into owned storage.
    Own(Owned),
}

/// A column being built.
enum Build {
    Borrowed(Column),
    Writing(Writer),
}

/// An import's plan: each column's storage with its slot, and the workspace the
/// copies of its unaligned columns take (all held together until their batch is
/// written).
struct Planned<'a> {
    buffers: MaterializationPlan,
    columns: Vec<(Storage<'a>, PlanSlot)>,
    copies: Option<WorkspaceSlot>,
}

/// Plan the import of `batches` (at least one, all with the first's columns).
fn plan<B: AsRef<[Imported]>>(batches: &[B], rows: usize, options: ImportOptions) -> Result<Planned<'_>, ArrowError> {
    let first = batches[0].as_ref();
    let single = batches.len() == 1;
    let mut buffers = MaterializationPlan::new("Arrow import", rows);
    let mut columns = reserved(first.len())?;
    for (i, column) in first.iter().enumerate() {
        let (storage, kind, sharing) = if let Some((src, layout)) =
            column.array().filter(|_| single && !options.copy).and_then(|src| shared(src).map(|layout| (src, layout)))
        {
            let mask = column.needs_validity(options.nan_to_na)?;
            let (kind, sharing) = borrowed_storage(src.len(), mask);
            (Storage::Borrow { src, layout, mask }, kind, sharing)
        } else {
            let chunks = || batches.iter().map(move |batch| &batch.as_ref()[i]);
            let height = chunks().fold(0usize, |rows, chunk| rows.saturating_add(chunk.len()));
            let owned = Owned::plan(column.data_type(), height, chunks(), options.nan_to_na)?;
            let kind = owned.storage();
            (Storage::Own(owned), kind, SharingMode::Owned)
        };
        let slot = buffers.push(kind, sharing, Lifetime::Persistent);
        columns.push((storage, slot));
    }
    let copies = batches.iter().filter_map(|batch| {
        batch.as_ref().iter().filter_map(|column| match column {
            Imported::Readable(_) => None,
            Imported::Unaligned { copies, .. } => Some(*copies),
        }).reduce(u128::saturating_add)
    }).max().map(|bytes| buffers.push_workspace(0, bytes));
    Ok(Planned { buffers, columns, copies })
}

/// What borrowing `src` builds: its missing-value mask, if it has missing values.
fn borrowed_storage(rows: usize, mask: bool) -> (BufferKind, SharingMode) {
    let (validity, sharing) = if mask {
        (ValiditySpec::Bitmap { rows }, SharingMode::Owned)
    } else {
        (ValiditySpec::None, SharingMode::ZeroCopy)
    };
    (BufferKind::Overhead { bytes: validity.bytes() }, sharing)
}

#[derive(Clone, Copy)]
enum Shared {
    F64,
    F32,
    I64,
    I32,
    Instant,
}

/// Matching values can be borrowed while validity is rebuilt independently.
fn shared(src: &ArrayRef) -> Option<Shared> {
    match src.data_type() {
        DataType::Float64 => Some(Shared::F64),
        DataType::Float32 => Some(Shared::F32),
        DataType::Int64 => Some(Shared::I64),
        DataType::Int32 => Some(Shared::I32),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => Some(Shared::Instant),
        _ => None,
    }
}

/// A column over `src`'s buffers in the layout [`shared`] found.
fn borrow(
    src: &ArrayRef, layout: Shared, slot: PlanSlot, admitted: &mut AdmittedPlan, mask: bool, mode: FloatNaNMode,
) -> Result<Column, ArrowError> {
    let validity = if mask {
        admitted.alloc_validity_from_iter(slot, src.len(), (0..src.len()).map(|i| {
            chunks::present(src, i, mode)
        })).map_err(refused)?
    } else {
        Validity::dense()
    };
    match layout {
        Shared::F64 => Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values()), validity),
        Shared::F32 => Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values()), validity),
        Shared::I64 => Column::from_i64_buffer(borrow_primitive(src.as_primitive::<Int64Type>().values()), validity),
        Shared::I32 => Column::from_i32_buffer(borrow_primitive(src.as_primitive::<Int32Type>().values()), validity),
        Shared::Instant => Column::from_datetime_buffer(
            borrow_primitive(src.as_primitive::<TimestampNanosecondType>().values()), validity,
        ),
    }.map_err(invalid)
}

pub(crate) fn invalid(error: volas_core::VolasError) -> ArrowError {
    ArrowError::ExternalError(Box::new(error))
}

/// The price of casting the decoded Arrow cells to text, before materialization.
pub(crate) fn text_cast_price(column: &Imported, mode: FloatNaNMode) -> Result<Option<TextCastPrice>, ArrowError> {
    chunks::text_cast_price(&column.data(), mode)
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
        let limit = |max_bytes| ImportOptions { max_bytes, ..ImportOptions::default() };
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
    fn a_float_remask_charges_only_validity_and_preserves_the_borrow() {
        use arrow_array::Float32Array;

        let array = Float32Array::from(vec![1.0, f32::from_bits(0x7fc0_1234)]);
        let pointer = array.values().as_ptr();
        let src: ArrayRef = std::sync::Arc::new(array);
        let dense = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(0), ..Default::default() }).unwrap();
        let volas_core::ColumnView::F32(values, validity) = dense.view() else { panic!("expected float32") };
        assert_eq!(values.as_ptr(), pointer);
        assert_eq!(values[1].to_bits(), 0x7fc0_1234);
        assert!(!validity.has_nulls());

        let options = ImportOptions { max_bytes: Some(8), nan_to_na: FloatNaNMode::AsNA, ..Default::default() };
        let masked = column_from_arrow_with(&src, options).unwrap();
        let volas_core::ColumnView::F32(values, validity) = masked.view() else { panic!("expected float32") };
        assert_eq!(values.as_ptr(), pointer);
        assert!(validity.is_valid(0) && !validity.is_valid(1));
        let error = column_from_arrow_with(&src, ImportOptions { max_bytes: Some(7), ..options }).unwrap_err();
        assert!(error.to_string().contains("would materialize 8 bytes"));
    }

    #[test]
    fn a_mask_holds_one_bit_per_cell_in_whole_words() {
        assert_eq!([0, 1, 64, 65, 1 << 20].map(|rows| ValiditySpec::Bitmap { rows }.bytes()), [0, 8, 8, 16, 1 << 17]);
    }

    #[test]
    fn unaligned_needs_validity_matches_readable_for_null_and_nan_as_na() {
        use std::sync::Arc;
        use arrow_array::types::Int8Type;
        use arrow_array::{DictionaryArray, Float32Array, Float64Array, Int8Array, NullArray};

        let f64_array = Float64Array::from(vec![1.0_f64, f64::NAN]);
        let f64_unaligned = Imported::Unaligned { data: f64_array.to_data(), copies: 0 };
        let f64_readable = Imported::Readable(Arc::new(f64_array));
        assert!(f64_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());
        assert!(!f64_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());
        assert_eq!(
            f64_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap(),
            f64_readable.needs_validity(FloatNaNMode::AsNA).unwrap(),
        );
        assert_eq!(
            f64_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap(),
            f64_readable.needs_validity(FloatNaNMode::Preserve).unwrap(),
        );

        let f32_unaligned = Imported::Unaligned {
            data: Float32Array::from(vec![1.0_f32, f32::NAN]).to_data(),
            copies: 0,
        };
        assert!(f32_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());
        assert!(!f32_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());

        let null_unaligned = Imported::Unaligned { data: NullArray::new(2).to_data(), copies: 0 };
        assert!(null_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());
        assert!(null_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());

        let empty_null = Imported::Unaligned { data: NullArray::new(0).to_data(), copies: 0 };
        assert!(!empty_null.needs_validity(FloatNaNMode::Preserve).unwrap());

        let dict_values: ArrayRef = Arc::new(Float64Array::from(vec![1.0_f64, f64::NAN]));
        let dict = DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8, 1]), dict_values).unwrap();
        let dict_unaligned = Imported::Unaligned { data: dict.to_data(), copies: 0 };
        assert!(dict_unaligned.needs_validity(FloatNaNMode::AsNA).unwrap());
        assert!(!dict_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());

        let null_values: ArrayRef = Arc::new(NullArray::new(1));
        let null_dict = DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0i8]), null_values).unwrap();
        let null_dict_unaligned = Imported::Unaligned { data: null_dict.to_data(), copies: 0 };
        assert!(null_dict_unaligned.needs_validity(FloatNaNMode::Preserve).unwrap());
    }
}
