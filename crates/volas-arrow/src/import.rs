//! Arrow imports borrow immutable matching buffers or convert into owned storage. Every
//! import is planned first: what each column materializes is counted and admitted
//! against the import's budget ([`crate::budget`]) before anything is allocated.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{make_array, Array, ArrayRef};
use arrow_buffer::ScalarBuffer;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use volas_core::{datetime, Column};

use crate::budget::{self, ImportOptions};
use crate::chunks::Owned;
use crate::{borrow_primitive, validity_of};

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
    import_columns(&[std::slice::from_ref(src)], options).map(|mut cols| cols.swap_remove(0))
}

/// Import columns, each from its chunks (a stream's batches), as one admission: their
/// materialized bytes together within the budget, or none of them is built.
pub(crate) fn import_columns<C: AsRef<[ArrayRef]>>(columns: &[C], options: ImportOptions) -> Result<Vec<Column>, ArrowError> {
    let plans = columns.iter().map(|chunks| Plan::of(chunks.as_ref(), options.copy)).collect::<Result<Vec<_>, _>>()?;
    budget::admit(plans.iter().map(Plan::bytes).fold(0, u128::saturating_add), options)?;
    plans.into_iter().map(Plan::build).collect()
}

/// How one column is imported: borrowing its one array's buffers, or written into
/// owned storage.
enum Plan<'a> {
    Borrow(&'a ArrayRef, Shared),
    Own(Owned<'a>),
}

/// The layouts volas shares with Arrow.
#[derive(Clone, Copy)]
enum Shared {
    F64,
    F32,
    I64,
    I32,
    Instant,
}

impl<'a> Plan<'a> {
    fn of(chunks: &'a [ArrayRef], copy: bool) -> Result<Self, ArrowError> {
        match chunks {
            [src] if !copy => match shared(src) {
                Some(layout) => Ok(Plan::Borrow(src, layout)),
                None => Owned::plan(chunks).map(Plan::Own),
            },
            _ => Owned::plan(chunks).map(Plan::Own),
        }
    }

    /// What building the column allocates: a borrowed column only its missing-value
    /// mask, rebuilt from the Arrow null buffer.
    fn bytes(&self) -> u128 {
        match self {
            Plan::Borrow(src, _) if src.nulls().is_some() => budget::mask_bytes(src.len()),
            Plan::Borrow(..) => 0,
            Plan::Own(owned) => owned.bytes(),
        }
    }

    fn build(self) -> Result<Column, ArrowError> {
        match self {
            Plan::Borrow(src, layout) => borrow(src, layout),
            Plan::Own(owned) => owned.build(),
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
fn borrow(src: &ArrayRef, layout: Shared) -> Result<Column, ArrowError> {
    let invalid = |e: volas_core::VolasError| ArrowError::InvalidArgumentError(e.to_string());
    Ok(match layout {
        Shared::F64 => Column::from_f64_buffer(borrow_primitive(src.as_primitive::<Float64Type>().values())),
        Shared::F32 => Column::from_f32_buffer(borrow_primitive(src.as_primitive::<Float32Type>().values())),
        Shared::I64 => Column::from_i64_buffer(
            borrow_primitive(src.as_primitive::<Int64Type>().values()),
            validity_of(src.nulls(), src.len())?,
        ).map_err(invalid)?,
        Shared::I32 => Column::from_i32_buffer(
            borrow_primitive(src.as_primitive::<Int32Type>().values()),
            validity_of(src.nulls(), src.len())?,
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
