//! The Arrow **C-Stream interface** for a frame of columns: produce / consume an
//! `FFI_ArrowArrayStream` (one `RecordBatch`), backing the `__arrow_c_stream__`
//! protocol so a whole DataFrame crosses the boundary in one handshake.

use std::ffi::{c_int, c_void, CStr};

use arrow_array::ffi::{from_ffi_and_data_type, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::new_empty_array;
use arrow_data::ArrayData;
use arrow_schema::DataType;
use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};

use crate::arrow_error;
use crate::{BudgetImportOptions, ImportOptions};
use crate::export::export_stream;
use crate::import::{
    check_import_peak, grow_import_directory, materialize_batches, reserve_entries,
    stream_materialization_directory, ImportBudget, Imported,
};
use crate::ffi::{
    aligned_struct, check_array, check_schema, copy_stream_name, stream_fields, stream_schema_storage,
    SchemaKind,
};

/// Export a frame on the caller's budget.
pub fn frame_to_c_stream_in_budget(
    names: &[String],
    cols: &[Column],
    height: usize,
    budget: &mut MemoryBudget,
) -> Result<FFI_ArrowArrayStream> {
    // Checked here, never inside the stream's `extern "C"` callbacks (a panic there
    // aborts the process): one name per column, none holding a NUL byte (the C
    // interface carries names as NUL-terminated strings).
    named_columns(names, cols)?;
    if let Some(bad) = names.iter().find(|n| n.contains('\0')) {
        return Err(VolasError::Value(format!(
            "column name {bad:?} contains a NUL byte, which the Arrow C interface cannot carry"
        )));
    }
    export_stream(names, cols, height, budget)
}

/// A frame's columns as an export (or an export request) reads them: one name each.
pub(crate) fn named_columns(names: &[String], cols: &[Column]) -> Result<()> {
    if names.len() != cols.len() {
        return Err(VolasError::Value(format!("{} names for {} columns", names.len(), cols.len())));
    }
    Ok(())
}

/// Take ownership of an `FFI_ArrowArrayStream` from a live capsule payload,
/// leaving an empty (released) struct in place so the capsule's destructor is a
/// no-op and any second consumer sees a released stream.
///
/// # Safety
/// `stream` must be null or point to a live `FFI_ArrowArrayStream` struct whose
/// access is serialized by the caller (for example, while holding the Python GIL).
pub unsafe fn take_c_stream(stream: *mut c_void) -> Result<FFI_ArrowArrayStream> {
    let stream = stream.cast::<FFI_ArrowArrayStream>();
    aligned_struct(stream, "stream")?;
    // A null stream reads as a released one.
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

/// Consume an owned `FFI_ArrowArrayStream` with explicit options. Conversion layouts
/// and multi-batch imports copy (many batches share no buffer to borrow). What every
/// column of every batch would materialize is admitted together, before allocating
/// column storage. A copied batch is released when its data has been written to the
/// final columns.
///
/// # Safety
/// `stream` must be a valid Arrow C-Stream whose callbacks conform to the Arrow C
/// Stream Interface. For `copy=false`, the producer and every alias must never write
/// borrowed memory again while imported columns or views survive.
pub unsafe fn frame_from_c_stream(
    stream: FFI_ArrowArrayStream,
    options: ImportOptions,
) -> Result<(Vec<String>, Vec<Column>, usize)> {
    materialize_stream(
        stream,
        options.data_options(),
        ImportBudget::Standalone(options.max_bytes),
        false,
        false,
    )
}

/// Consume a stream and assemble the Core frame on the same standalone ledger.
///
/// # Safety
/// The stream must satisfy [`frame_from_c_stream`]'s safety conditions.
#[doc(hidden)]
pub unsafe fn dataframe_from_c_stream(stream: FFI_ArrowArrayStream, options: ImportOptions) -> Result<DataFrame> {
    ImportBudget::Standalone(options.max_bytes).run(|budget, standalone| {
        let mut scope = budget.scope();
        let (names, columns, height) = unsafe {
            consume_batches(stream, options.data_options(), &mut scope, standalone, false, true)?
        };
        let input = names.capacity() as u128 * size_of::<String>() as u128
            + names.iter().map(|name| name.capacity() as u128).sum::<u128>()
            + columns.capacity() as u128 * size_of::<Column>() as u128;
        let schema = DataFrame::quote_schema_storage(&names)?;
        check_import_peak(&scope, standalone, height, input + schema, "Arrow frame schema")?;
        scope.charge_persistent(height, input, "Arrow frame input directories")?;
        DataFrame::from_columns_in_budget(names, columns, height, &mut scope)
    })
}

/// Import one Arrow stream column under the standalone `max_bytes` policy.
///
/// # Safety
/// `stream` must satisfy [`frame_from_c_stream`]'s safety conditions.
pub unsafe fn column_from_c_stream(
    stream: FFI_ArrowArrayStream,
    options: ImportOptions,
) -> Result<Column> {
    unsafe {
        materialize_single_column_stream(
            stream,
            options.data_options(),
            ImportBudget::Standalone(options.max_bytes),
        )
    }
}

/// Import one Arrow stream column against the caller's budget.
///
/// # Safety
/// `stream` must satisfy [`frame_from_c_stream`]'s safety conditions.
pub unsafe fn column_from_c_stream_in_budget(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
) -> Result<Column> {
    unsafe { materialize_single_column_stream(stream, options, ImportBudget::Caller(budget)) }
}

unsafe fn materialize_single_column_stream(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: ImportBudget<'_>,
) -> Result<Column> {
    let (_, mut cols, _) = unsafe { materialize_stream(stream, options, budget, true, false) }?;
    Ok(cols.swap_remove(0))
}

/// Validate an owned stream and materialize its batches together.
///
/// # Safety
/// `stream` must satisfy [`frame_from_c_stream`]'s safety conditions.
unsafe fn materialize_stream(
    stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    admission: ImportBudget<'_>,
    single_column: bool,
    build_frame: bool,
) -> Result<(Vec<String>, Vec<Column>, usize)> {
    admission.run(|budget, standalone| {
        unsafe { consume_batches(stream, options, budget, standalone, single_column, build_frame) }
    })
}

unsafe fn consume_batches(
    mut stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    standalone: bool,
    single_column: bool,
    build_frame: bool,
) -> Result<(Vec<String>, Vec<Column>, usize)> {
    // Drive the stream by hand rather than through arrow-rs's reader, which builds each
    // batch from the producer's buffers unchecked: every batch is admitted against the
    // stream's schema (`check_array`) before arrow-rs reads it, and each of its columns
    // is admitted like a C-Data column (`Imported::foreign`) before any of its values
    // is used.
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
    check_schema(&ffi_schema, SchemaKind::Stream)?;
    let width = ffi_schema.children().count();
    if single_column && width != 1 {
        return Err(VolasError::Value(format!(
            "expected a single-column Arrow stream, got {width} columns"
        )));
    }
    let (schema_bytes, name_bytes) = stream_schema_storage(&ffi_schema);
    let name_bytes = if single_column { 0 } else { name_bytes };
    let field_scratch = width as u128 * size_of::<arrow_schema::FieldRef>() as u128;
    let materialization = stream_materialization_directory(width);
    let empty_directory = width as u128 * size_of::<Imported>() as u128;
    let frame_inputs = name_bytes + width as u128 * size_of::<Column>() as u128;
    check_import_peak(
        budget, standalone, 0, schema_bytes + field_scratch.max(name_bytes + empty_directory + materialization),
        "Arrow stream schema",
    )?;
    let mut directory = budget.scope();
    directory.charge_persistent(width, schema_bytes + name_bytes, "Arrow stream schema")?;
    let fields = stream_fields(&ffi_schema)?;
    let mut names = reserve_entries(if single_column { 0 } else { width }, "Arrow stream names")?;
    if !single_column {
        for field in &fields {
            names.push(copy_stream_name(field.name())?);
        }
    }
    if build_frame {
        let bytes = frame_inputs + DataFrame::quote_schema_storage(&names)?;
        check_import_peak(&directory, standalone, 0, bytes.saturating_sub(directory.added_bytes()), "Arrow frame schema")?;
    }
    let row_type = DataType::Struct(fields.clone());
    let mut batches = Vec::new();
    let mut height = 0usize;
    loop {
        let mut array = FFI_ArrowArray::empty();
        let rc = get_next(&mut stream, &mut array);
        if rc != 0 {
            return Err(stream_error(&mut stream, rc));
        }
        if array.is_released() {
            break; // end of stream
        }
        check_array(&array, &ffi_schema)?;
        let data = from_ffi_and_data_type(array, row_type.clone()).map_err(arrow_error)?;
        if data.is_empty() {
            // A zero-row batch contributes nothing and is never read (a zero-length
            // string slice may carry its parent's offset, which arrow-rs's import
            // pairs with an empty value buffer).
            continue;
        }
        data.validate_nulls().map_err(arrow_error)?;
        if data.null_count() > 0 {
            // A stream's batch is a struct of its columns: a null row names no value in
            // any of them, so it is no record batch.
            return Err(VolasError::Value(
                "a stream batch cannot hold null rows (a top-level struct with nulls is not a record batch)".into(),
            ));
        }
        height = height.checked_add(data.len())
            .ok_or_else(|| volas_core::materialization::capacity_overflow("Arrow stream row count"))?;
        volas_core::admit_rows(height)?;
        if !fields.is_empty() {
            let must_copy = options.copy || !batches.is_empty();
            let lower = fields.iter().try_fold(0u128, |bytes, field| {
                let dtype = field.data_type();
                if must_copy || !crate::import::can_borrow_type(dtype) {
                    Ok::<_, VolasError>(bytes + crate::chunks::owned_lower_bound(dtype, height)?)
                } else {
                    Ok(bytes)
                }
            })?;
            grow_import_directory(
                &mut batches, usize::MAX, height, (empty_directory, lower + materialization),
                standalone, &mut directory, "Arrow stream batches",
            )?;
            let columns = batch_columns(&data)?;
            batches.push(columns);
        }
    }
    if fields.is_empty() {
        return Ok((Vec::new(), Vec::new(), height));
    }
    let cols = if batches.is_empty() {
        let bytes = fields.len() as u128 * size_of::<Imported>() as u128;
        check_import_peak(&directory, standalone, height, bytes, "Arrow stream columns")?;
        directory.charge_persistent(height, bytes, "Arrow stream columns")?;
        let mut columns = reserve_entries(fields.len(), "Arrow stream columns")?;
        columns.extend(fields.iter().map(|f| Imported::Readable(new_empty_array(f.data_type()))));
        directory.mark_transient();
        materialize_batches([columns], height, options, &mut directory, standalone, "Arrow import", materialization)?
    } else {
        directory.mark_transient();
        materialize_batches(batches, height, options, &mut directory, standalone, "Arrow import", materialization)?
    };
    directory.commit();
    Ok((names, cols, height))
}

/// Take ownership of a live stream capsule payload and consume it with explicit options.
///
/// # Safety
/// `stream` must satisfy [`take_c_stream`] and [`frame_from_c_stream`]'s safety conditions.
#[cfg(test)]
pub(crate) unsafe fn frame_from_c_stream_with(
    stream: *mut c_void,
    options: ImportOptions,
) -> Result<(Vec<String>, Vec<Column>, usize)> {
    frame_from_c_stream(take_c_stream(stream)?, options)
}

/// A stream batch's columns, each the batch's window of its child, admitted as a
/// column of its own (the batch's top-level null count was already checked).
fn batch_columns(batch: &ArrayData) -> Result<Vec<Imported>> {
    let mut columns = reserve_entries(batch.child_data().len(), "Arrow stream columns")?;
    for column in batch.child_data() {
        // `check_array` admitted the batch's window inside every column
        columns.push(Imported::foreign(column.slice(batch.offset(), batch.len()))?);
    }
    Ok(columns)
}

/// The producer's error for a failed stream call (`get_last_error`, else the code).
///
/// # Safety
/// `stream` must be a live, non-released `FFI_ArrowArrayStream` whose `get_last_error`
/// callback (when present) conforms to the Arrow C Stream Interface and returns either
/// null or a valid NUL-terminated C string pointer that stays alive until the next
/// stream call or release.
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

    /// Every batch of a stream is read through its own dictionary: two batches whose
    /// 64-entry dictionaries merge past an `int8` key import, whether borrowing or copying.
    #[test]
    fn multi_batch_dictionaries_import_through_their_own_keys() {
        use arrow_array::{DictionaryArray, Int8Array, StringViewArray};
        let batch = |prefix: &str| {
            let values = StringViewArray::from_iter_values((0..64).map(|i| format!("{prefix}{i}")));
            let column = DictionaryArray::try_new(Int8Array::from(vec![Some(0), None, Some(63)]), Arc::new(values)).unwrap();
            RecordBatch::try_from_iter([("x", Arc::new(column) as ArrayRef)]).unwrap()
        };
        let (a, b) = (batch("a"), batch("b"));
        for copy in [false, true] {
            let reader = RecordBatchIterator::new(vec![Ok(a.clone()), Ok(b.clone())], a.schema());
            let mut stream = FFI_ArrowArrayStream::new(Box::new(reader));
            let stream: *mut FFI_ArrowArrayStream = &mut stream;
            // SAFETY: a fresh stream owned by this test.
            let options = ImportOptions { copy, ..ImportOptions::default() };
            let imported = std::panic::catch_unwind(|| unsafe { frame_from_c_stream_with(stream.cast(), options) })
                .expect("an error, not a panic");
            let (_, cols, height) = imported.unwrap();
            let cells = (0..height).map(|i| cols[0].is_valid(i).then(|| cols[0].str_at(i)).flatten()).collect::<Vec<_>>();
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
        let mut stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
        // SAFETY: a fresh stream owned by this test.
        let error = unsafe {
            frame_from_c_stream_with(
                (&mut stream as *mut FFI_ArrowArrayStream).cast(),
                ImportOptions::default(),
            )
        }
            .unwrap_err()
            .to_string();
        assert!(error.contains(r#"unsupported Arrow column format "w:64""#), "{error}");
    }

    #[test]
    fn zero_column_stream_keeps_rows_in_both_directions() {
        let mut stream = frame_to_c_stream_in_budget(&[], &[], 3, &mut MemoryBudget::host_default()).unwrap();
        // SAFETY: a fresh stream owned by this test.
        let (names, cols, height) = unsafe {
            frame_from_c_stream_with(&mut stream as *mut _ as *mut c_void, ImportOptions::default())
        }
        .unwrap();
        assert!(names.is_empty() && cols.is_empty());
        assert_eq!(height, 3);
    }

    #[test]
    fn frame_stream_rejects_row_count_mismatching_its_columns() {
        assert!(frame_to_c_stream_in_budget(&["x".into()], &[Column::i64(vec![1])], 2, &mut MemoryBudget::host_default()).is_err());
    }

    #[test]
    fn zero_column_stream_admits_its_total_rows_against_the_frame_capacity() {
        let import = |lengths: &[usize]| {
            let schema = Arc::new(Schema::empty());
            let batches = lengths.iter().map(|&n| RecordBatch::try_new_with_options(
                schema.clone(), vec![], &RecordBatchOptions::new().with_row_count(Some(n)),
            )).collect::<Vec<_>>();
            let mut stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
            // SAFETY: a fresh stream owned by this test, each batch length fits int64.
            unsafe { frame_from_c_stream_with(&mut stream as *mut _ as *mut c_void, ImportOptions::default()) }
                .map(|(_, _, height)| height)
        };
        let max = volas_core::MAX_ROWS;
        assert_eq!(import(&[max - 1, 1]).unwrap(), max);
        for lengths in [&[max + 1][..], &[i64::MAX as usize, i64::MAX as usize, i64::MAX as usize], &[max, 1], &[1 << 59, 1 << 59]] {
            let error = import(lengths).unwrap_err().to_string();
            assert!(error.contains(&format!("a frame holds at most {max} rows, not ")), "{error}");
        }
    }

    #[test]
    fn take_c_stream_empties_slot_and_moves_send_stream_across_threads() {
        fn assert_send<T: Send>() {}
        assert_send::<FFI_ArrowArrayStream>();

        let mut raw = frame_to_c_stream_in_budget(&["a".into()], &[Column::i64(vec![10, 20])], 2, &mut MemoryBudget::host_default()).unwrap();
        let ptr = (&mut raw as *mut FFI_ArrowArrayStream).cast::<c_void>();
        // SAFETY: `raw` is a fresh stream owned by this test.
        let owned = unsafe { take_c_stream(ptr) }.unwrap();
        assert!(raw.release.is_none(), "source stream slot must be emptied on take");
        // SAFETY: `raw` is still alive and now empty/released.
        let second = unsafe { take_c_stream(ptr) }.unwrap_err().to_string();
        assert!(second.contains("already released"), "{second}");
        drop(raw);

        let (names, cols, height) = std::thread::spawn(move || {
            // SAFETY: `owned` is exclusively owned and detached from the original slot.
            unsafe { frame_from_c_stream(owned, ImportOptions::default()) }
        })
        .join()
        .unwrap()
        .unwrap();
        assert_eq!(names, ["a"]);
        assert_eq!(height, 2);
        assert_eq!(cols[0].as_i64().unwrap(), &[10, 20]);
    }
}
