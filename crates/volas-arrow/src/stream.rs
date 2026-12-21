//! The Arrow **C-Stream interface** for a frame of columns: produce / consume an
//! `FFI_ArrowArrayStream` (one `RecordBatch`), backing the `__arrow_c_stream__`
//! protocol so a whole DataFrame crosses the boundary in one handshake.

use std::ffi::{c_int, CStr};

use arrow_array::ffi::{from_ffi_and_data_type, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::new_empty_array;
use arrow_data::ArrayData;
use arrow_schema::{DataType, Schema as ArrowSchema};
use volas_core::budget::{
    capacity_overflow, try_alloc_exact_string, try_alloc_exact_vec, try_grow_exact_vec, BudgetArg,
    MemoryBudget, MemoryHold, MemoryReservation,
};
use volas_core::index::SharedIndex;
use volas_core::{Column, DataFrame, Index, Result, VolasError};

use crate::arrow_error;
use crate::c_abi::{
    aligned_struct, arrow_schema_storage, check_array, check_schema_kind, named_columns,
    stream_fields_into, stream_schema_storage, validate_imported, Imported, SchemaKind,
};
use crate::export::export_stream;
use crate::import::{
    budget_for_standalone, map_standalone_cap, materialize_batches, BudgetImportOptions,
    ImportOptions,
};

/// Export a frame on the caller's budget.
pub fn frame_to_c_stream_in_budget(
    names: &[String],
    columns: &[Column],
    height: usize,
    budget: &mut impl BudgetArg,
) -> Result<FFI_ArrowArrayStream> {
    named_columns(names, columns)?;
    if let Some(bad) = names.iter().find(|n| n.contains('\0')) {
        return Err(VolasError::Value(format!(
            "column name {bad:?} contains a NUL byte, which the Arrow C interface cannot carry"
        )));
    }
    let ar7 = budget.ar7_budget();
    export_stream(names, columns, height, &ar7)
}

/// Take ownership of an `FFI_ArrowArrayStream` from a live capsule payload,
/// leaving an empty (released) struct in place so the capsule's destructor is a
/// no-op and any second consumer sees a released stream.
///
/// # Safety
/// `stream` must be null or point to a live `FFI_ArrowArrayStream` struct whose
/// access is serialized by the caller (for example, while holding the Python GIL).
pub unsafe fn take_c_stream(stream: *mut std::ffi::c_void) -> Result<FFI_ArrowArrayStream> {
    let stream = stream.cast::<FFI_ArrowArrayStream>();
    aligned_struct(stream, "stream")?;
    let taken = stream
        .as_mut()
        .map_or_else(FFI_ArrowArrayStream::empty, |s| {
            std::mem::replace(s, FFI_ArrowArrayStream::empty())
        });
    if taken.get_schema.is_none() || taken.get_next.is_none() || taken.release.is_none() {
        return Err(VolasError::Value(
            "input stream is already released".into(),
        ));
    }
    Ok(taken)
}

/// Consume an owned Arrow stream as a checked frame using the standalone cap.
///
/// # Safety
/// The Arrow C Stream callbacks and all returned schemas and arrays must be live
/// and satisfy the C ABI's pointer and extent requirements. For borrowing, the
/// producer must keep retained values immutable until the last view drops.
pub unsafe fn import_frame_stream(
    stream: FFI_ArrowArrayStream,
    options: ImportOptions,
) -> Result<DataFrame> {
    let budget = budget_for_standalone(options.max_bytes)?;
    unsafe { consume_frame(stream, options.data_options(), &budget, true) }
}

/// Physical working-set byte quote for [`import_frame_stream_in`] under default
/// ownership rules (`copy = false`: borrow single-batch compatible columns,
/// materialize multi-batch or converted columns) given `schema` and each
/// batch's row count in `chunk_rows`.
///
/// Separate from [`ImportOptions::max_bytes`], which enforces a standalone
/// payload cap policy; this quote accounts for stream schema metadata, batch
/// directories, column builders, final buffers/validity, and DataFrame schema
/// indexing on a caller [`MemoryBudget`]. Variable-width UTF-8 payload bytes
/// are not encoded in `ArrowSchema` and are excluded from the lower bound.
pub fn import_frame_stream_bytes(schema: &ArrowSchema, chunk_rows: &[usize]) -> u128 {
    let width = schema.fields().len();
    let total_rows = chunk_rows
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    let non_empty_batches = chunk_rows.iter().filter(|&&rows| rows > 0).count();
    let batch_slots = if width == 0 {
        0
    } else {
        non_empty_batches.max(1)
    };
    let single_batch = batch_slots <= 1;

    let vec_b = |n: usize, size: usize| (n as u128).saturating_mul(size as u128);
    let schema_bytes = arrow_schema_storage(schema);
    let field_scratch = vec_b(width, size_of::<arrow_schema::FieldRef>());
    let phase_schema = schema_bytes.saturating_add(field_scratch);

    let name_text_bytes: u128 = schema
        .fields()
        .iter()
        .map(|field| field.name().len() as u128)
        .fold(0u128, u128::saturating_add);
    let names_dir = vec_b(width, size_of::<String>());
    let names_total = names_dir.saturating_add(name_text_bytes);

    let batch_cap = if batch_slots == 0 {
        0
    } else {
        batch_slots.next_power_of_two()
    };
    let batches_growth = if batch_cap == 0 {
        0
    } else {
        vec_b(batch_cap, size_of::<Batch>()).saturating_add(vec_b(batch_cap / 2, size_of::<Batch>()))
    };
    let imported_dir = vec_b(width, size_of::<Imported>());
    let batches_live = vec_b(batch_cap, size_of::<Batch>())
        .saturating_add(imported_dir.saturating_mul(batch_slots as u128));
    let phase_ingest = schema_bytes
        .saturating_add(names_total)
        .saturating_add(batches_growth)
        .saturating_add(imported_dir.saturating_mul(batch_slots as u128));

    let column_storage: u128 = schema
        .fields()
        .iter()
        .map(|field| {
            let dtype = field.data_type();
            let borrow = single_batch && crate::import::can_borrow_type(dtype);
            let value_bytes = if borrow {
                0u128
            } else {
                crate::chunks::owned_lower_bound(dtype, total_rows).unwrap_or(u128::MAX)
            };
            let null_already_counted = !borrow && *crate::rows::dtype(dtype) == DataType::Null;
            let mask_bytes = if field.is_nullable() && total_rows > 0 && !null_already_counted {
                crate::chunks::validity_bytes(total_rows)
            } else {
                0
            };
            value_bytes.saturating_add(mask_bytes)
        })
        .fold(0u128, u128::saturating_add);

    let col_dir = vec_b(width, size_of::<Column>());
    let materialize_dirs = crate::import::materialize_dir_bytes(width);
    let phase_materialize = names_total
        .saturating_add(batches_live)
        .saturating_add(materialize_dirs)
        .saturating_add(column_storage);

    let map_buckets = if width == 0 {
        0
    } else if width < 8 {
        ((width + 1) as u128).next_power_of_two().max(4)
    } else {
        ((width as u128).saturating_mul(8) / 7 + 1).next_power_of_two()
    };
    let schema_map = map_buckets
        .saturating_mul((size_of::<(String, usize)>() + 1) as u128)
        .saturating_add(name_text_bytes);
    let phase_frame = names_total
        .saturating_add(schema_map)
        .saturating_add(col_dir)
        .saturating_add(column_storage);

    phase_schema
        .max(phase_ingest)
        .max(phase_materialize)
        .max(phase_frame)
}

/// Consume an owned Arrow stream as a checked frame on the caller's budget.
///
/// # Safety
/// The stream must satisfy [`import_frame_stream`]'s safety conditions.
pub unsafe fn import_frame_stream_in(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &mut impl BudgetArg,
) -> Result<DataFrame> {
    let ar7 = budget.ar7_budget();
    unsafe { consume_frame(stream, options, &ar7, false) }
}

unsafe fn consume_frame(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &MemoryBudget,
    standalone: bool,
) -> Result<DataFrame> {
    let mut res = budget.try_reserve(0, "Arrow stream")?;
    let (names, columns, height) =
        unsafe { consume_batches(stream, options, &mut res, standalone, false)? };
    let index = Index::positional(height)?;
    let shared_index = SharedIndex::try_new_funded(index)?;
    if columns.is_empty() {
        let frame = DataFrame::try_from_funded_parts(
            names,
            columns,
            MemoryHold::empty(),
            shared_index,
            Some(height),
            &mut res,
            budget,
        )
        .map_err(|err| map_standalone_cap(standalone, err))?;
        drop(res);
        return Ok(frame);
    }
    let cols_bytes = (columns.capacity() as u128)
        .saturating_mul(size_of::<Column>() as u128)
        .min(u64::MAX as u128) as u64;
    let cols_hold = res
        .carve_retained(cols_bytes, "frame columns")
        .map_err(|err| map_standalone_cap(standalone, err))?
        .into_hold()?;
    let frame = DataFrame::try_from_funded_parts_with_funded_names(
        names,
        columns,
        cols_hold,
        shared_index,
        Some(height),
        &mut res,
        budget,
    )
    .map_err(|err| map_standalone_cap(standalone, err))?;
    drop(res);
    Ok(frame)
}

/// Import one stream column under the standalone cap.
///
/// # Safety
/// The stream must satisfy [`import_frame_stream`]'s safety conditions.
pub unsafe fn import_column_stream(
    stream: FFI_ArrowArrayStream,
    options: ImportOptions,
) -> Result<Column> {
    let budget = budget_for_standalone(options.max_bytes)?;
    unsafe { consume_column(stream, options.data_options(), &budget, true) }
}

/// Import one stream column on the caller's budget.
///
/// # Safety
/// The stream must satisfy [`import_frame_stream`]'s safety conditions.
pub unsafe fn import_column_stream_in(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    let ar7 = budget.ar7_budget();
    unsafe { consume_column(stream, options, &ar7, false) }
}

unsafe fn consume_column(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &MemoryBudget,
    standalone: bool,
) -> Result<Column> {
    let mut res = budget.try_reserve(0, "Arrow stream")?;
    let (_, mut columns, _) =
        unsafe { consume_batches(stream, options, &mut res, standalone, true)? };
    let column = columns.swap_remove(0);
    drop(columns);
    drop(res);
    Ok(column)
}

type ConsumedBatches = (Vec<String>, Vec<Column>, usize);

#[inline]
fn vec_cap_bytes<T>(vec: &Vec<T>) -> u64 {
    (vec.capacity() as u128)
        .saturating_mul(size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64
}

unsafe fn consume_batches(
    mut stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    res: &mut MemoryReservation,
    standalone: bool,
    single_column: bool,
) -> Result<ConsumedBatches> {
    let (Some(get_schema), Some(get_next), Some(_)) =
        (stream.get_schema, stream.get_next, stream.release)
    else {
        return Err(VolasError::Value("input stream is already released".into()));
    };
    let mut ffi_schema = FFI_ArrowSchema::empty();
    let rc = get_schema(&mut stream, &mut ffi_schema);
    if rc != 0 {
        return Err(stream_error(&mut stream, rc));
    }
    check_schema_kind(&ffi_schema, SchemaKind::Stream)?;
    let width = ffi_schema.children().count();
    if single_column && width != 1 {
        return Err(VolasError::Value(format!(
            "expected a single-column Arrow stream, got {width} columns"
        )));
    }
    let schema_bytes = stream_schema_storage(&ffi_schema);
    res.try_grow(schema_bytes, "Arrow stream schema")
        .map_err(|err| map_standalone_cap(standalone, err))?;
    let fields = stream_fields_into(&ffi_schema, res)
        .map_err(|err| map_standalone_cap(standalone, err))?;
    let mut names = try_alloc_exact_vec::<String>(
        if single_column { 0 } else { width },
        res,
        "Arrow stream names",
    )
    .map_err(|err| map_standalone_cap(standalone, err))?;
    if !single_column {
        for field in &fields {
            let mut owned = try_alloc_exact_string(
                field.name().len(),
                res,
                "Arrow stream name text",
            )
            .map_err(|err| map_standalone_cap(standalone, err))?;
            owned.push_str(field.name());
            names.push(owned);
        }
    }
    let row_type = DataType::Struct(fields.clone());
    let mut batches = Vec::<Batch>::new();
    let mut inner_batch_bytes = 0u64;
    let mut held_lower = 0u64;
    let mut height = 0usize;
    loop {
        let mut array = FFI_ArrowArray::empty();
        let rc = get_next(&mut stream, &mut array);
        if rc != 0 {
            return Err(stream_error(&mut stream, rc));
        }
        if array.is_released() {
            break;
        }
        check_array(&array, &ffi_schema)?;
        let data = from_ffi_and_data_type(array, row_type.clone()).map_err(arrow_error)?;
        if data.is_empty() {
            continue;
        }
        data.validate_nulls().map_err(arrow_error)?;
        if data.null_count() > 0 {
            return Err(VolasError::Value(
                "a stream batch cannot hold null rows (a top-level struct with nulls is not a record batch)".into(),
            ));
        }
        height = height
            .checked_add(data.len())
            .ok_or_else(|| capacity_overflow("Arrow stream row count"))?;
        volas_core::admit_rows(height)?;
        if !fields.is_empty() {
            // AR7 stream floor stopping: admit the current batch's cumulative
            // floor BEFORE requesting the NEXT producer batch.
            let must_copy = options.copy || !batches.is_empty();
            let lower = fields
                .iter()
                .map(|field| field.data_type())
                .filter(|dtype| must_copy || !crate::import::can_borrow_type(dtype))
                .try_fold(0u128, |bytes, dtype| {
                    bytes
                        .checked_add(crate::chunks::owned_lower_bound(dtype, height)?)
                        .ok_or_else(|| capacity_overflow("Arrow import"))
                })?;
            if lower > u128::from(held_lower) {
                let delta = lower - u128::from(held_lower);
                res.try_grow(delta, "Arrow import")
                    .map_err(|err| map_standalone_cap(standalone, err))?;
                held_lower = lower as u64;
            }
            let columns = batch_columns(&data, res, standalone)?;
            inner_batch_bytes = inner_batch_bytes.saturating_add(vec_cap_bytes(&columns));
            push_batch(&mut batches, Batch(columns), res, standalone)?;
        }
    }
    if fields.is_empty() {
        drop(row_type);
        drop(fields);
        res.shrink(schema_bytes.min(u64::MAX as u128) as u64);
        return Ok((names, Vec::new(), height));
    }
    if batches.is_empty() {
        let mut columns = try_alloc_exact_vec::<Imported>(width, res, "Arrow stream columns")
            .map_err(|err| map_standalone_cap(standalone, err))?;
        for field in &fields {
            columns.push(Imported::from_readable(new_empty_array(field.data_type())));
        }
        inner_batch_bytes = inner_batch_bytes.saturating_add(vec_cap_bytes(&columns));
        push_batch(&mut batches, Batch(columns), res, standalone)?;
    }
    drop(row_type);
    drop(fields);
    res.shrink(schema_bytes.min(u64::MAX as u128) as u64);
    let batches_dir_bytes = vec_cap_bytes(&batches).saturating_add(inner_batch_bytes);
    let cols = materialize_batches(
        batches,
        batches_dir_bytes,
        height,
        options,
        res,
        standalone,
        held_lower,
    )?;
    Ok((names, cols, height))
}

impl AsRef<[Imported]> for Batch {
    fn as_ref(&self) -> &[Imported] {
        self.0.as_slice()
    }
}

struct Batch(Vec<Imported>);

fn push_batch(
    batches: &mut Vec<Batch>,
    batch: Batch,
    res: &mut MemoryReservation,
    standalone: bool,
) -> Result<()> {
    if batches.len() == batches.capacity() {
        let next_cap = if batches.capacity() == 0 {
            1
        } else {
            batches
                .capacity()
                .checked_mul(2)
                .ok_or_else(|| capacity_overflow("Arrow stream batches"))?
        };
        try_grow_exact_vec(batches, next_cap, res, "Arrow stream batches")
            .map_err(|err| map_standalone_cap(standalone, err))?;
    }
    batches.push(batch);
    Ok(())
}

fn batch_columns(
    batch: &ArrayData,
    res: &mut MemoryReservation,
    standalone: bool,
) -> Result<Vec<Imported>> {
    let mut columns = try_alloc_exact_vec::<Imported>(
        batch.child_data().len(),
        res,
        "Arrow stream columns",
    )
    .map_err(|err| map_standalone_cap(standalone, err))?;
    for column in batch.child_data() {
        let imported = validate_imported(column.slice(batch.offset(), batch.len()), res)
            .map_err(|err| map_standalone_cap(standalone, err))?;
        columns.push(imported);
    }
    Ok(columns)
}

unsafe fn stream_error(stream: &mut FFI_ArrowArrayStream, rc: c_int) -> VolasError {
    let msg = stream
        .get_last_error
        .map(|f| f(stream))
        .filter(|p| !p.is_null())
        .map(|p| CStr::from_ptr(p).to_string_lossy().into_owned());
    VolasError::Value(msg.unwrap_or_else(|| format!("stream error code {rc}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchOptions};
    use arrow_schema::{ArrowError, Field, Schema};

    #[test]
    fn multi_batch_dictionaries_import_through_their_own_keys() {
        use arrow_array::{DictionaryArray, Int8Array, StringViewArray};
        let batch = |prefix: &str| {
            let values = StringViewArray::from_iter_values((0..64).map(|i| format!("{prefix}{i}")));
            let column = DictionaryArray::try_new(
                Int8Array::from(vec![Some(0), None, Some(63)]),
                Arc::new(values),
            )
            .unwrap();
            RecordBatch::try_from_iter([("x", Arc::new(column) as ArrayRef)]).unwrap()
        };
        let (a, b) = (batch("a"), batch("b"));
        for copy in [false, true] {
            let reader = RecordBatchIterator::new(vec![Ok(a.clone()), Ok(b.clone())], a.schema());
            let stream = FFI_ArrowArrayStream::new(Box::new(reader));
            let options = ImportOptions {
                copy,
                ..ImportOptions::default()
            };
            let imported = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                import_frame_stream(stream, options)
            }))
            .expect("an error, not a panic");
            let frame = imported.unwrap();
            let (cols, height) = (frame.columns(), frame.height());
            let cells = (0..height)
                .map(|i| cols[0].is_valid(i).then(|| cols[0].str_at(i)).flatten())
                .collect::<Vec<_>>();
            assert_eq!(cells, [Some("a0"), None, Some("a63"), Some("b0"), None, Some("b63")]);
        }
    }

    #[test]
    fn unsupported_stream_fields_are_rejected_before_requesting_batches() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("price", DataType::Float64, false),
            Field::new("payload", DataType::FixedSizeBinary(64), true),
        ]));
        let batches = vec![Err(ArrowError::CDataInterface("a batch was requested".into()))];
        let stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
        let error = unsafe { import_frame_stream(stream, ImportOptions::default()) }
            .unwrap_err()
            .to_string();
        assert!(error.contains(r#"unsupported Arrow column format "w:64""#), "{error}");
    }

    #[test]
    fn zero_column_stream_keeps_rows_in_both_directions() {
        let stream =
            frame_to_c_stream_in_budget(&[], &[], 3, &mut MemoryBudget::tracked()).unwrap();
        let frame = unsafe { import_frame_stream(stream, ImportOptions::default()) }.unwrap();
        assert_eq!((frame.width(), frame.height()), (0, 3));
    }

    #[test]
    fn frame_stream_rejects_row_count_mismatching_its_columns() {
        assert!(frame_to_c_stream_in_budget(
            &["x".into()],
            &[Column::i64(vec![1])],
            2,
            &mut MemoryBudget::tracked()
        )
        .is_err());
    }

    #[test]
    fn zero_column_stream_admits_its_total_rows_against_the_frame_capacity() {
        let import = |lengths: &[usize]| {
            let schema = Arc::new(Schema::empty());
            let batches = lengths
                .iter()
                .map(|&n| {
                    RecordBatch::try_new_with_options(
                        schema.clone(),
                        vec![],
                        &RecordBatchOptions::new().with_row_count(Some(n)),
                    )
                })
                .collect::<Vec<_>>();
            let stream =
                FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
            unsafe { import_frame_stream(stream, ImportOptions::default()) }
                .map(|frame| frame.height())
        };
        let max = volas_core::MAX_ROWS;
        assert_eq!(import(&[max - 1, 1]).unwrap(), max);
        for lengths in [
            &[max + 1][..],
            &[i64::MAX as usize, i64::MAX as usize, i64::MAX as usize],
            &[max, 1],
            &[1 << 59, 1 << 59],
        ] {
            let error = import(lengths).unwrap_err().to_string();
            assert!(
                error.contains(&format!("a frame holds at most {max} rows, not ")),
                "{error}"
            );
        }
    }

    #[test]
    fn take_c_stream_empties_slot_and_moves_send_stream_across_threads() {
        fn assert_send<T: Send>() {}
        assert_send::<FFI_ArrowArrayStream>();

        let mut raw = frame_to_c_stream_in_budget(
            &["a".into()],
            &[Column::i64(vec![10, 20])],
            2,
            &mut MemoryBudget::tracked(),
        )
        .unwrap();
        let ptr = (&mut raw as *mut FFI_ArrowArrayStream).cast::<std::ffi::c_void>();
        let owned = unsafe { take_c_stream(ptr) }.unwrap();
        assert!(raw.release.is_none(), "source stream slot must be emptied on take");
        let second = unsafe { take_c_stream(ptr) }.unwrap_err().to_string();
        assert!(second.contains("already released"), "{second}");
        drop(raw);

        let frame = std::thread::spawn(move || unsafe {
            import_frame_stream(owned, ImportOptions::default())
        })
        .join()
        .unwrap()
        .unwrap();
        assert_eq!(frame.names(), ["a"]);
        assert_eq!(frame.height(), 2);
        assert_eq!(frame.column("a").unwrap().as_i64().unwrap(), &[10, 20]);
    }
}
