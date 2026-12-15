//! The Arrow **C-Stream interface** for a frame of columns: produce / consume an
//! `FFI_ArrowArrayStream` (one `RecordBatch`), backing the `__arrow_c_stream__`
//! protocol so a whole DataFrame crosses the boundary in one handshake.

use std::ffi::{c_int, c_void, CStr};

use arrow_array::ffi::{from_ffi_and_data_type, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::new_empty_array;
use arrow_data::ArrayData;
use arrow_schema::DataType;
use volas_core::{Column, MemoryBudget, Result, VolasError};

use crate::arrow_error;
use crate::{BudgetImportOptions, ImportOptions};
use crate::export::export_stream;
use crate::import::{check_import_peak, materialize_batches, reserve_entries, ImportBudget, Imported};
use crate::ffi::{aligned_struct, check_array, check_schema, stream_fields, SchemaKind};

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
    )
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
    let (_, mut cols, _) = unsafe { materialize_stream(stream, options, budget, true) }?;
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
) -> Result<(Vec<String>, Vec<Column>, usize)> {
    admission.run(|budget, standalone| {
        unsafe { consume_batches(stream, options, budget, standalone, single_column) }
    })
}

unsafe fn consume_batches(
    mut stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    budget: &mut MemoryBudget,
    standalone: bool,
    single_column: bool,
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
    let fields = stream_fields(&ffi_schema)?;
    if single_column && fields.len() != 1 {
        return Err(VolasError::Value(format!(
            "expected a single-column Arrow stream, got {} columns",
            fields.len()
        )));
    }
    let row_type = DataType::Struct(fields.clone());
    let mut batches = Vec::new();
    let mut directory = budget.scope();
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
            reserve_batch_directory(&mut batches, fields.len(), height, lower, standalone, &mut directory)?;
            let columns = batch_columns(&data)?;
            batches.push(columns);
        }
    }
    if fields.is_empty() {
        return Ok((Vec::new(), Vec::new(), height));
    }
    let names: Vec<String> = fields.iter().map(|f| f.name().clone()).collect();
    let cols = if batches.is_empty() {
        let bytes = fields.len() as u128 * size_of::<Imported>() as u128;
        check_import_peak(&directory, standalone, height, bytes, "Arrow stream columns")?;
        directory.charge_persistent(height, bytes, "Arrow stream columns")?;
        let mut columns = reserve_entries(fields.len(), "Arrow stream columns")?;
        columns.extend(fields.iter().map(|f| Imported::Readable(new_empty_array(f.data_type()))));
        directory.mark_transient();
        materialize_batches([columns], height, options, &mut directory, standalone, "Arrow import")?
    } else {
        directory.mark_transient();
        materialize_batches(batches, height, options, &mut directory, standalone, "Arrow import")?
    };
    directory.commit();
    Ok((names, cols, height))
}

/// Price the next directory growth before allocating any entries for this batch.
/// A growing outer vector may need its old allocation while acquiring the new one.
fn reserve_batch_directory(
    batches: &mut Vec<Vec<Imported>>,
    width: usize,
    rows: usize,
    lower: u128,
    standalone: bool,
    budget: &mut MemoryBudget,
) -> Result<()> {
    const ROLE: &str = "Arrow stream batches";
    let count = batches.len().checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow(ROLE))?;
    let old = batches.capacity();
    let new = old.max(volas_core::materialization::growth_capacity(old, count));
    let step = size_of::<Vec<Imported>>() as u128;
    let inner = width as u128 * size_of::<Imported>() as u128;
    let resize = if new > old { new as u128 * step } else { 0 };
    let extra = (new - old) as u128 * step + inner;
    std::alloc::Layout::array::<Vec<Imported>>(new)
        .map_err(|_| volas_core::materialization::capacity_overflow(ROLE))?;
    check_import_peak(budget, standalone, rows, resize.max(extra + lower), ROLE)?;
    if new > old {
        let extra = new - batches.len();
        volas_core::reserve_row_storage(count, ROLE, |_| batches.try_reserve_exact(extra))?;
    }
    let actual = (batches.capacity() - old) as u128 * step + inner;
    let mut charge = budget.scope();
    charge.charge_persistent(rows, actual, ROLE)?;
    charge.commit();
    Ok(())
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
