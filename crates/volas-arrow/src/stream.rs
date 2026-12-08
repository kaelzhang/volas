//! The Arrow **C-Stream interface** for a frame of columns: produce / consume an
//! `FFI_ArrowArrayStream` (one `RecordBatch`), backing the `__arrow_c_stream__`
//! protocol so a whole DataFrame crosses the boundary in one handshake.

use std::ffi::{c_int, c_void, CStr};

use arrow_array::ffi::{from_ffi_and_data_type, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::new_empty_array;
use arrow_data::ArrayData;
use arrow_schema::{ArrowError, DataType};
use volas_core::Column;

use crate::ImportOptions;
use crate::export::export_stream;
use crate::import::{import_batch, import_batches, Imported};
use crate::ffi::{aligned_struct, check_array, check_schema, stream_fields, SchemaKind};

/// Named columns as a one-batch Arrow C-Stream (the DataFrame export). Every column's
/// data buffer is shared with Arrow (no copy); the stream yields a single `RecordBatch`.
pub fn columns_to_c_stream(
    names: &[String],
    cols: &[Column],
) -> Result<FFI_ArrowArrayStream, ArrowError> {
    frame_to_c_stream(names, cols, cols.first().map_or(0, Column::len))
}

/// Export a frame with an explicit row count, including zero-column frames.
pub fn frame_to_c_stream(
    names: &[String],
    cols: &[Column],
    height: usize,
) -> Result<FFI_ArrowArrayStream, ArrowError> {
    // Checked here, never inside the stream's `extern "C"` callbacks (a panic there
    // aborts the process): one name per column, none holding a NUL byte (the C
    // interface carries names as NUL-terminated strings).
    named_columns(names, cols)?;
    if let Some(bad) = names.iter().find(|n| n.contains('\0')) {
        return Err(ArrowError::InvalidArgumentError(format!(
            "column name {bad:?} contains a NUL byte, which the Arrow C interface cannot carry"
        )));
    }
    export_stream(names, cols, height)
}

/// A frame's columns as an export (or an export request) reads them: one name each.
pub(crate) fn named_columns(names: &[String], cols: &[Column]) -> Result<(), ArrowError> {
    if names.len() != cols.len() {
        return Err(ArrowError::InvalidArgumentError(format!("{} names for {} columns", names.len(), cols.len())));
    }
    Ok(())
}

/// Consume an Arrow C-Stream capsule payload into `(names, columns)` (the DataFrame
/// import). A multi-chunk producer (a pyarrow `Table`) lands as one column each, every
/// batch written into it in turn.
///
/// # Safety
/// `stream` must be the live `"arrow_array_stream"` capsule payload, not yet consumed.
/// The producer and every alias must never write borrowed memory while columns or views survive.
pub unsafe fn columns_from_c_stream(
    stream: *mut c_void,
) -> Result<(Vec<String>, Vec<Column>), ArrowError> {
    frame_from_c_stream(stream).map(|(names, cols, _)| (names, cols))
}

/// Consume a columns-only stream with explicit options (ownership and memory budget).
///
/// # Safety
/// Same preconditions as `frame_from_c_stream_with`.
pub unsafe fn columns_from_c_stream_with(
    stream: *mut c_void,
    options: ImportOptions,
) -> Result<(Vec<String>, Vec<Column>), ArrowError> {
    frame_from_c_stream_with(stream, options).map(|(names, cols, _)| (names, cols))
}

/// Consume a frame stream, preserving its row count independently of its columns.
///
/// # Safety
/// `stream` must be a live, not-yet-consumed Arrow C-Stream capsule payload.
/// The producer and every alias must never write borrowed memory while columns or views survive.
pub unsafe fn frame_from_c_stream(
    stream: *mut c_void,
) -> Result<(Vec<String>, Vec<Column>, usize), ArrowError> {
    frame_from_c_stream_with(stream, ImportOptions::default())
}

/// Consume a stream with explicit options. Conversion layouts and multi-batch imports
/// copy (many batches share no buffer to borrow). What every column of every batch
/// would materialize is admitted together, before allocating column storage.
/// A copied batch is released when its data has been written to the final columns.
///
/// # Safety
/// `stream` must be live and valid. For `copy=false`, the producer and every alias
/// must never write borrowed memory again while imported columns or views survive.
pub unsafe fn frame_from_c_stream_with(
    stream: *mut c_void,
    options: ImportOptions,
) -> Result<(Vec<String>, Vec<Column>, usize), ArrowError> {
    let stream = stream.cast::<FFI_ArrowArrayStream>();
    aligned_struct(stream, "stream")?;
    // A null stream reads as a released one.
    let mut stream = stream
        .as_mut()
        .map_or_else(FFI_ArrowArrayStream::empty, |s| std::mem::replace(s, FFI_ArrowArrayStream::empty()));
    // Drive the stream by hand rather than through arrow-rs's reader, which builds each
    // batch from the producer's buffers unchecked: every batch is admitted against the
    // stream's schema (`check_array`) before arrow-rs reads it, and each of its columns
    // is admitted like a C-Data column (`Imported::foreign`) before any of its values
    // is used.
    let (Some(get_schema), Some(get_next), Some(_)) =
        (stream.get_schema, stream.get_next, stream.release)
    else {
        return Err(ArrowError::CDataInterface("input stream is already released".into()));
    };
    let mut ffi_schema = FFI_ArrowSchema::empty();
    let rc = get_schema(&mut stream, &mut ffi_schema);
    if rc != 0 {
        return Err(stream_error(&mut stream, rc));
    }
    check_schema(&ffi_schema, SchemaKind::Stream)?;
    let fields = stream_fields(&ffi_schema)?;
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
        let data = from_ffi_and_data_type(array, row_type.clone())?;
        if data.is_empty() {
            // A zero-row batch contributes nothing and is never read (a zero-length
            // string slice may carry its parent's offset, which arrow-rs's import
            // pairs with an empty value buffer).
            continue;
        }
        let columns = batch_columns(&data)?;
        // A zero-column batch has no buffers, so nothing backs its length: the rows
        // are admitted against the frame's capacity as they arrive. The sum saturates
        // rather than wraps (on a 32-bit target two batch lengths can pass `usize::MAX`),
        // and a saturated sum is past the capacity.
        height = height.saturating_add(data.len());
        volas_core::admit_rows(height).map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        if data.null_count() > 0 {
            // A stream's batch is a struct of its columns: a null row names no value in
            // any of them, so it is no record batch.
            return Err(ArrowError::InvalidArgumentError(
                "a stream batch cannot hold null rows (a top-level struct with nulls is not a record batch)".into(),
            ));
        }
        if !fields.is_empty() {
            batches.try_reserve(1).map_err(|err| ArrowError::MemoryError(err.to_string()))?;
            batches.push(columns);
        }
    }
    let names: Vec<String> = fields.iter().map(|f| f.name().clone()).collect();
    let cols = match batches.len() {
        0 => import_batch(fields.iter().map(|f| Imported::Readable(new_empty_array(f.data_type()))).collect(), options)?,
        1 => import_batch(batches.swap_remove(0), options)?,
        _ => import_batches(batches, height, options)?,
    };
    Ok((names, cols, height))
}

/// A stream batch's columns, each the batch's window of its child: the batch's own
/// null count checked (and its non-nullable fields against it), then each column
/// admitted as a column of its own.
fn batch_columns(batch: &ArrayData) -> Result<Vec<Imported>, ArrowError> {
    batch.validate_nulls()?;
    let mut columns = Vec::new();
    columns.try_reserve_exact(batch.child_data().len()).map_err(|err| ArrowError::MemoryError(err.to_string()))?;
    for column in batch.child_data() {
        // `check_array` admitted the batch's window inside every column
        columns.push(Imported::foreign(column.slice(batch.offset(), batch.len()))?);
    }
    Ok(columns)
}

/// The producer's error for a failed stream call (`get_last_error`, else the code).
unsafe fn stream_error(stream: &mut FFI_ArrowArrayStream, rc: c_int) -> ArrowError {
    let msg = stream
        .get_last_error
        .map(|f| f(stream))
        .filter(|p| !p.is_null())
        .map(|p| CStr::from_ptr(p).to_string_lossy().into_owned());
    ArrowError::CDataInterface(msg.unwrap_or_else(|| format!("stream error code {rc}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchOptions};
    use arrow_schema::{Field, Schema};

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
        let error = unsafe { frame_from_c_stream((&mut stream as *mut FFI_ArrowArrayStream).cast()) }
            .unwrap_err()
            .to_string();
        assert!(error.contains(r#"unsupported Arrow column format "w:64""#), "{error}");
    }

    #[test]
    fn zero_column_stream_keeps_rows_in_both_directions() {
        let mut stream = frame_to_c_stream(&[], &[], 3).unwrap();
        // SAFETY: a fresh stream owned by this test.
        let (names, cols, height) = unsafe {
            frame_from_c_stream(&mut stream as *mut _ as *mut c_void)
        }
        .unwrap();
        assert!(names.is_empty() && cols.is_empty());
        assert_eq!(height, 3);
    }

    #[test]
    fn frame_stream_rejects_row_count_mismatching_its_columns() {
        assert!(frame_to_c_stream(&["x".into()], &[Column::i64(vec![1])], 2).is_err());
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
            unsafe { frame_from_c_stream(&mut stream as *mut _ as *mut c_void) }.map(|(_, _, height)| height)
        };
        let max = volas_core::MAX_ROWS;
        assert_eq!(import(&[max - 1, 1]).unwrap(), max);
        for lengths in [&[max + 1][..], &[i64::MAX as usize, i64::MAX as usize, i64::MAX as usize], &[max, 1], &[1 << 59, 1 << 59]] {
            let error = import(lengths).unwrap_err().to_string();
            assert!(error.contains(&format!("a frame holds at most {max} rows, not ")), "{error}");
        }
    }
}
