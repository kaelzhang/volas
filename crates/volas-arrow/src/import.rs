//! Arrow imports borrow immutable matching buffers or convert into owned storage. Every
//! import is planned first: what each column materializes is counted and admitted
//! against the import's shared memory budget before its buffers are allocated.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{make_array, Array, ArrayRef};
use arrow_buffer::ScalarBuffer;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_core::{datetime, AdmittedPlan, BufferKind, Column, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot, SharingMode, Validity, ValiditySpec};

use crate::chunks::{Owned, Writer};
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
    /// borrowed column only for what it builds (its missing-value mask). `None` sets
    /// the budget to the host's physical memory, which a larger value does not raise.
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
    import_batch(std::slice::from_ref(src), options).map(|mut cols| cols.swap_remove(0))
}

/// One batch can borrow a matching column. Everything that needs to copy uses
/// the same storage plan and writer as a multi-batch import.
pub(crate) fn import_batch(columns: &[ArrayRef], options: ImportOptions) -> Result<Vec<Column>, ArrowError> {
    let mut buffers = MaterializationPlan::new("Arrow import", 0);
    let mut columns_to_build = reserved(columns.len())?;
    for src in columns {
        let column = if let Some(layout) = (!options.copy).then(|| shared(src)).flatten() {
            Plan::Borrow(layout)
        } else {
            Plan::Own(Owned::plan(src.data_type(), src.len(), [src])?)
        };
        let (kind, sharing) = column.storage(src);
        let slot = buffers.push(kind, sharing, Lifetime::Persistent);
        columns_to_build.push((column, slot));
    }
    let mut admitted = admit_import(buffers, &mut MemoryBudget::with_cap(options.max_bytes), options.max_bytes)?;
    let mut output = reserved(columns.len())?;
    for (src, (column, slot)) in columns.iter().zip(columns_to_build) {
        output.push(match column {
            Plan::Borrow(layout) => borrow(src, layout, slot, &mut admitted)?,
            Plan::Own(owned) => {
                let mut writer = owned.allocate(slot, &mut admitted)?;
                writer.copy(src)?;
                writer.finish()
            }
        });
    }
    admitted.finish();
    Ok(output)
}

/// Plan a stream's final column storage while borrowing its batch handles.
/// After admission, take each batch by value and release it at the end of its copy.
pub(crate) fn import_batches(
    batches: Vec<Vec<ArrayRef>>, rows: usize, options: ImportOptions,
) -> Result<Vec<Column>, ArrowError> {
    let first = &batches[0];
    let mut buffers = MaterializationPlan::new("Arrow import", rows);
    let mut columns_to_build = reserved(first.len())?;
    for (i, src) in first.iter().enumerate() {
        let column = Owned::plan(src.data_type(), rows, batches.iter().map(|batch| &batch[i]))?;
        let slot = buffers.push(column.storage(), SharingMode::Owned, Lifetime::Persistent);
        columns_to_build.push((column, slot));
    }
    let mut admitted = admit_import(buffers, &mut MemoryBudget::with_cap(options.max_bytes), options.max_bytes)?;
    let mut writers: Vec<Writer> = reserved(first.len())?;
    for (column, slot) in columns_to_build {
        writers.push(column.allocate(slot, &mut admitted)?);
    }
    for batch in batches {
        for (writer, src) in writers.iter_mut().zip(&batch) {
            writer.copy(src)?;
        }
        drop(batch);
    }
    let mut output = reserved(writers.len())?;
    for writer in writers {
        output.push(writer.finish());
    }
    admitted.finish();
    Ok(output)
}

fn reserved<T>(len: usize) -> Result<Vec<T>, ArrowError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|err| ArrowError::MemoryError(err.to_string()))?;
    Ok(values)
}

/// How one column is imported: borrowing the single batch or writing a snapshot.
enum Plan {
    Borrow(Shared),
    Own(Owned),
}

#[derive(Clone, Copy)]
enum Shared {
    F64,
    F32,
    I64,
    I32,
    Instant,
}

impl Plan {
    fn storage(&self, src: &ArrayRef) -> (BufferKind, SharingMode) {
        match self {
            Plan::Borrow(_) => {
                let (validity, sharing) = if src.nulls().is_some() {
                    (ValiditySpec::Bitmap { rows: src.len() }, SharingMode::Owned)
                } else {
                    (ValiditySpec::None, SharingMode::ZeroCopy)
                };
                (BufferKind::Overhead { bytes: validity.bytes() }, sharing)
            }
            Plan::Own(owned) => (owned.storage(), SharingMode::Owned),
        }
    }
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

/// Import validated C-Data. Dense floating-point storage needs only its value
/// buffer and coordinates, so construct its final owner without an ArrayRef: a borrow
/// materializes nothing.
pub(crate) fn column_from_validated_data(data: ArrayData, options: ImportOptions) -> Result<Column, ArrowError> {
    if !options.copy && data.nulls().is_none() {
        let values = || data.buffers()[0].clone();
        let (offset, len) = (data.offset(), data.len());
        match data.data_type() {
            DataType::Float64 => {
                let values = ScalarBuffer::new(values(), offset, len);
                return Ok(Column::from_f64_buffer(borrow_primitive(&values)));
            }
            DataType::Float32 => {
                let values = ScalarBuffer::new(values(), offset, len);
                return Ok(Column::from_f32_buffer(borrow_primitive(&values)));
            }
            _ => {}
        }
    }
    column_from_arrow_with(&make_array(data), options)
}


/// The bytes an import of `data` taking an owned snapshot materializes: the storage
/// [`import_batch`] admits for it with [`ImportOptions::copy`].
pub(crate) fn owned_bytes(data: &ArrayData) -> Result<u128, ArrowError> {
    let src = make_array(data.clone());
    Ok(Owned::plan(src.data_type(), src.len(), [&src])?.storage().bytes())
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
