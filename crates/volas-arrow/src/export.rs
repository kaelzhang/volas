//! Arrow export plans the repacked bitmaps once per shared column. Matching
//! data buffers are published zero-copy.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType};
use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeStringArray, PrimitiveArray, RecordBatch,
    RecordBatchIterator, RecordBatchOptions,
};
use arrow_buffer::{BooleanBuffer, Buffer as ArrowBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType, Field, Schema, TimeUnit};
use volas_core::{
    AdmittedPlan, Buffer, BufferKind, Column, ColumnIdentity, ColumnView, DType, Lifetime,
    MaterializationPlan, MemoryBudget, PlanSlot, ShareKey, SharingMode, StrBuffer, Tz, Validity,
};

use crate::{arrow_buffer_of, refused};

/// Build a volas column as an Arrow array. Numeric, string and datetime data
/// buffers are shared. Boolean values and nulls are packed into Arrow bitmaps.
pub fn column_to_arrow(col: &Column) -> Result<ArrayRef, ArrowError> {
    export_column(col, |col, bitmap| bitmap.array(col))
}

/// C-Data export moves a stack array's buffers directly into ArrayData without an ArrayRef.
pub(crate) fn column_to_data(col: &Column) -> Result<ArrayData, ArrowError> {
    export_column(col, |col, bitmap| bitmap.into_data(col))
}

fn export_column<T>(
    col: &Column,
    build: impl FnOnce(&Column, ColumnExport<'_>) -> Result<T, ArrowError>,
) -> Result<T, ArrowError> {
    let layout = ColumnExportPlan::new(col);
    let (plan, slot) =
        MaterializationPlan::single("Arrow export", col.len(), layout.kind());
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).map_err(refused)?;
    let result = build(
        col,
        ColumnExport {
            admitted: &mut admitted,
            layout,
            slot,
        },
    )?;
    admitted.finish();
    scope.commit();
    Ok(result)
}

struct ArrowExportPlan {
    buffers: MaterializationPlan,
    arrays: PlanSlot,
    fields: PlanSlot,
    bookkeeping: (PlanSlot, u128),
    cache: (PlanSlot, BufferKind),
    unique: HashMap<ColumnIdentity, UniqueColumn>,
}

struct UniqueColumn {
    first: usize,
    layout: ColumnExportPlan,
    slot: PlanSlot,
}

impl ArrowExportPlan {
    fn new(names: &[String], cols: &[Column], height: usize) -> Result<Self, ArrowError> {
        let mut buffers = MaterializationPlan::new("Arrow export", height);
        let mut owned = |kind| buffers.push(kind, SharingMode::Owned, Lifetime::Persistent);
        let arrays = owned(BufferKind::RawWords {
            count: cols.len(),
            elem_bytes: size_of::<ArrayRef>(),
        });
        let fields = owned(BufferKind::RawWords {
            count: cols.len(),
            elem_bytes: size_of::<Field>(),
        });
        // Field names and the Arc, schema and C-Data descriptors for each field.
        let bookkeeping_bytes = names
            .iter()
            .map(|name| name.len() as u128 + 1)
            .sum::<u128>()
            + cols.len() as u128 * 256;
        let bookkeeping = owned(BufferKind::Overhead {
            bytes: bookkeeping_bytes,
        });
        let mut unique = HashMap::new();
        for (first, col) in cols.iter().enumerate() {
            let identity = col.storage_identity();
            if unique.contains_key(&identity) {
                continue;
            }
            unique
                .try_reserve(1)
                .map_err(|err| ArrowError::MemoryError(err.to_string()))?;
            let layout = ColumnExportPlan::new(col);
            let slot = buffers.push(
                layout.kind(),
                SharingMode::Shared(ShareKey::Column(identity)),
                Lifetime::Persistent,
            );
            unique.insert(
                identity,
                UniqueColumn {
                    first,
                    layout,
                    slot,
                },
            );
        }
        let cache = BufferKind::HashTable {
            entries: unique.len(),
            slot_bytes: size_of::<(ColumnIdentity, UniqueColumn)>(),
        };
        // The cache is live from planning through the array construction.
        let cache_slot = buffers.push(cache, SharingMode::Owned, Lifetime::Transient { stage: 0 });
        Ok(Self {
            buffers,
            arrays,
            fields,
            bookkeeping: (bookkeeping, bookkeeping_bytes),
            cache: (cache_slot, cache),
            unique,
        })
    }

    fn build(
        self,
        names: &[String],
        cols: &[Column],
        height: usize,
        budget: &mut MemoryBudget,
    ) -> Result<FFI_ArrowArrayStream, ArrowError> {
        let mut scope = budget.scope();
        let mut admitted = self.buffers.admit(&mut scope).map_err(refused)?;
        let mut arrays: Vec<ArrayRef> = admitted
            .alloc_vec(self.arrays, cols.len())
            .map_err(refused)?;
        let mut fields = admitted
            .alloc_vec(self.fields, cols.len())
            .map_err(refused)?;
        admitted.claim_external(self.bookkeeping.0, self.bookkeeping.1);
        admitted.claim_external(self.cache.0, self.cache.1.bytes());
        for (i, (name, col)) in names.iter().zip(cols).enumerate() {
            let entry = &self.unique[&col.storage_identity()];
            let array = if i == entry.first {
                ColumnExport {
                    admitted: &mut admitted,
                    layout: entry.layout,
                    slot: entry.slot,
                }
                .array(col)?
            } else {
                arrays[entry.first].clone()
            };
            let mut field_name = String::new();
            field_name
                .try_reserve_exact(name.len())
                .map_err(|err| ArrowError::MemoryError(err.to_string()))?;
            field_name.push_str(name);
            fields.push(Field::new(field_name, array.data_type().clone(), true));
            arrays.push(array);
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new_with_options(
            schema.clone(),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(height)),
        )?;
        let reader = RecordBatchIterator::new(std::iter::once(Ok(batch)), schema);
        admitted.finish();
        scope.commit();
        Ok(FFI_ArrowArrayStream::new(Box::new(reader)))
    }
}

pub(crate) fn export_stream(
    names: &[String],
    cols: &[Column],
    height: usize,
) -> Result<FFI_ArrowArrayStream, ArrowError> {
    ArrowExportPlan::new(names, cols, height)?.build(
        names,
        cols,
        height,
        &mut MemoryBudget::host_default(),
    )
}

/// The bitmap allocations required by a single Arrow column export.
#[derive(Clone, Copy)]
pub struct ColumnExportPlan {
    len: usize,
    values: bool,
    pack_nulls: bool,
}

impl ColumnExportPlan {
    /// Inspect the source layout without reading column values.
    pub fn new(col: &Column) -> Self {
        let validity = col.validity();
        Self {
            len: col.len(),
            values: col.dtype() == DType::Bool,
            pack_nulls: validity.has_nulls() && borrowed_validity(validity).is_none(),
        }
    }

    /// Bytes requested by each bitmap allocation, in build order.
    pub fn bitmap_allocations(self) -> impl Iterator<Item = usize> {
        [self.values, self.pack_nulls]
            .into_iter()
            .filter(move |&copy| copy && self.len != 0)
            .map(move |_| self.words() * size_of::<u64>())
    }

    fn words(self) -> usize {
        self.len.div_ceil(64)
    }

    fn kind(self) -> BufferKind {
        BufferKind::ArrowBitmaps {
            len: self.len,
            value_bitmap: self.values,
            null_bitmap: self.pack_nulls,
        }
    }
}

struct ColumnExport<'a> {
    admitted: &'a mut AdmittedPlan,
    layout: ColumnExportPlan,
    slot: PlanSlot,
}

impl ColumnExport<'_> {
    fn into_data(mut self, col: &Column) -> Result<ArrayData, ArrowError> {
        Ok(match col.view() {
            ColumnView::F64(v, val) => {
                PrimitiveArray::<Float64Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::F32(v, val) => {
                PrimitiveArray::<Float32Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::I64(v, val) => {
                PrimitiveArray::<Int64Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::I32(v, val) => {
                PrimitiveArray::<Int32Type>::new(scalar(v), self.validity(val)?).into_data()
            }
            ColumnView::Bool(v, val) => {
                let bits = self.bitmap(|i| val.is_valid(i) && v[i])?;
                BooleanArray::new(bits, self.validity(val)?).into_data()
            }
            ColumnView::Str(v, val) => self.text(v, val)?.into_data(),
            ColumnView::Datetime(v, val) => PrimitiveArray::<TimestampNanosecondType>::new(
                scalar(v),
                self.validity(val)?,
            )
            .with_timezone(Tz::DATETIME_COLUMN.name())
            .into_data(),
        })
    }

    fn array(mut self, col: &Column) -> Result<ArrayRef, ArrowError> {
        Ok(match col.view() {
            ColumnView::F64(v, val) => Arc::new(PrimitiveArray::<Float64Type>::new(
                scalar(v),
                self.validity(val)?,
            )),
            ColumnView::F32(v, val) => Arc::new(PrimitiveArray::<Float32Type>::new(
                scalar(v),
                self.validity(val)?,
            )),
            ColumnView::I64(v, val) => Arc::new(PrimitiveArray::<Int64Type>::new(
                scalar(v),
                self.validity(val)?,
            )),
            ColumnView::I32(v, val) => Arc::new(PrimitiveArray::<Int32Type>::new(
                scalar(v),
                self.validity(val)?,
            )),
            ColumnView::Bool(v, val) => {
                let bits = self.bitmap(|i| val.is_valid(i) && v[i])?;
                Arc::new(BooleanArray::new(bits, self.validity(val)?))
            }
            ColumnView::Str(v, val) => Arc::new(self.text(v, val)?),
            ColumnView::Datetime(v, val) => Arc::new(
                PrimitiveArray::<TimestampNanosecondType>::new(
                    scalar(v),
                    self.validity(val)?,
                )
                .with_timezone(Tz::DATETIME_COLUMN.name()),
            ),
        })
    }

    fn text(&mut self, values: &StrBuffer, validity: &Validity) -> Result<LargeStringArray, ArrowError> {
        let (offsets, data) = values.buffers();
        let offsets = ScalarBuffer::new(arrow_buffer_of(offsets), 0, offsets.len());
        let nulls = self.validity(validity)?;
        // SAFETY: StrBuffer owns monotonic, in-bounds offsets and valid UTF-8.
        let offsets = unsafe { OffsetBuffer::new_unchecked(offsets) };
        Ok(unsafe { LargeStringArray::new_unchecked(offsets, arrow_buffer_of(data), nulls) })
    }

    fn validity(&mut self, validity: &Validity) -> Result<Option<NullBuffer>, ArrowError> {
        let bits = if self.layout.pack_nulls {
            self.bitmap(|i| validity.is_valid(i))?
        } else if let Some(words) = borrowed_validity(validity) {
            BooleanBuffer::new(arrow_buffer_of(words), 0, self.layout.len)
        } else {
            return Ok(None);
        };
        // SAFETY: both layouts expose the same validity bits over this column.
        Ok(Some(unsafe { NullBuffer::new_unchecked(bits, validity.null_count()) }))
    }

    fn bitmap(
        &mut self,
        mut bit: impl FnMut(usize) -> bool,
    ) -> Result<BooleanBuffer, ArrowError> {
        let len = self.layout.len;
        let mut words = self
            .admitted
            .alloc_vec(self.slot, self.layout.words())
            .map_err(refused)?;
        for start in (0..len).step_by(64) {
            let mut packed = 0u64;
            for offset in 0..(len - start).min(64) {
                packed |= u64::from(bit(start + offset)) << offset;
            }
            words.push(packed.to_le());
        }
        Ok(BooleanBuffer::new(ArrowBuffer::from_vec(words), 0, len))
    }
}

fn borrowed_validity(validity: &Validity) -> Option<&Buffer<u64>> {
    if cfg!(target_endian = "little") {
        validity.contiguous_words()
    } else {
        None
    }
}

/// The Arrow type a column of `dtype` exports as. The schema-only export reads
/// the dtype without looking at the values.
pub(crate) fn arrow_type(dtype: DType) -> DataType {
    match dtype {
        DType::F64 => DataType::Float64,
        DType::F32 => DataType::Float32,
        DType::Bool => DataType::Boolean,
        DType::I64 => DataType::Int64,
        DType::I32 => DataType::Int32,
        DType::Datetime => DataType::Timestamp(
            TimeUnit::Nanosecond,
            Some(Tz::DATETIME_COLUMN.name().into()),
        ),
        DType::Utf8 => DataType::LargeUtf8,
    }
}

/// A volas numeric buffer as a zero-copy Arrow scalar buffer.
fn scalar<T: arrow_buffer::ArrowNativeType + volas_core::Element>(
    v: &Buffer<T>,
) -> ScalarBuffer<T> {
    ScalarBuffer::new(arrow_buffer_of(v), 0, v.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_export_budget_admits_shared_bitmaps_once_and_refuses_distinct_bitmaps() {
        // Appending leaves the last bitmap word separate, so export must pack it.
        let col = || {
            let mut col = Column::f64(vec![1.0]);
            col.append(&Column::na_of(DType::F64, 1).unwrap()).unwrap();
            assert!(col.validity().contiguous_words().is_none());
            col
        };
        let names = [String::from("first"), String::from("second")];
        let first = col();
        let shared = [first.clone(), first];
        let shared_plan = ArrowExportPlan::new(&names, &shared, 2).unwrap();
        let limit = u64::try_from(shared_plan.buffers.peak_bytes()).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(limit));
        assert!(shared_plan.build(&names, &shared, 2, &mut budget).is_ok());

        let distinct = [col(), col()];
        let distinct_plan = ArrowExportPlan::new(&names, &distinct, 2).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(limit));
        let result = distinct_plan.build(&names, &distinct, 2, &mut budget);
        assert!(matches!(result, Err(ArrowError::MemoryError(_))));
        assert_eq!(budget.committed(), 0);
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn export_borrows_the_whole_bitmap_across_append_and_drop() {
        let valid = Validity::from_valid_iter(65, (0..65).map(|row| row != 2)).unwrap();
        let mut col = Column::f64_with(vec![1.0; 65], valid).unwrap();
        let words = col.validity().contiguous_words().unwrap().as_ptr();
        assert_eq!(ColumnExportPlan::new(&col).bitmap_allocations().count(), 0);

        let array = column_to_arrow(&col).unwrap();
        assert_eq!(array.nulls().unwrap().inner().values().as_ptr(), words.cast());
        col.append(&Column::na_of(DType::F64, 1).unwrap()).unwrap();
        drop(col);

        assert_eq!(array.len(), 65);
        assert_eq!(array.null_count(), 1);
        assert!(array.is_null(2));
        assert!(array.is_valid(64));
    }
}
