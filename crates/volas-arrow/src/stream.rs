//! The Arrow **C-Stream interface** for a frame of columns: produce / consume an
//! `FFI_ArrowArrayStream` (one `RecordBatch`), backing the `__arrow_c_stream__`
//! protocol so a whole DataFrame crosses the boundary in one handshake.

use std::ffi::{c_int, CStr};

use arrow_array::ffi::{from_ffi_and_data_type, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::new_empty_array;
use arrow_data::ArrayData;
use arrow_schema::DataType;
use volas_core::materialization::{AdmittedVec, BudgetScope};
use volas_core::{Column, DataFrame, Index, MemoryBudget, Result, VolasError};

use crate::arrow_error;
use crate::import::{BudgetImportOptions, ImportOptions};
use crate::export::export_stream;
use crate::import::{
    check_import_peak, import_vec, map_standalone_cap, materialize_batches, Imported,
};
use crate::ffi::{
    aligned_struct, check_array, check_schema, copy_stream_name, stream_fields, stream_schema_storage,
    SchemaKind,
};

/// Export a frame on the caller's budget.
pub fn frame_to_c_stream_in_budget(
    names: &[String], columns: &[Column], height: usize, budget: &mut MemoryBudget,
) -> Result<FFI_ArrowArrayStream> {
    // Checked here, never inside the stream's `extern "C"` callbacks (a panic there
    // aborts the process): one name per column, none holding a NUL byte (the C
    // interface carries names as NUL-terminated strings).
    named_columns(names, columns)?;
    if let Some(bad) = names.iter().find(|n| n.contains('\0')) {
        return Err(VolasError::Value(format!(
            "column name {bad:?} contains a NUL byte, which the Arrow C interface cannot carry"
        )));
    }
    export_stream(names, columns, height, budget)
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
pub unsafe fn take_c_stream(
    stream: *mut std::ffi::c_void,
) -> Result<FFI_ArrowArrayStream> {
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

/// Consume an owned Arrow stream as a checked frame using the standalone cap.
///
/// # Safety
/// The Arrow C Stream callbacks and all returned schemas and arrays must be live
/// and satisfy the C ABI's pointer and extent requirements. For borrowing, the
/// producer must keep retained values immutable until the last view drops.
pub unsafe fn import_frame_stream(
    stream: FFI_ArrowArrayStream, options: ImportOptions,
) -> Result<DataFrame> {
    let mut budget = MemoryBudget::with_cap(options.max_bytes);
    unsafe { consume_frame(stream, options.data_options(), &mut budget, true) }
}

/// Consume an owned Arrow stream as a checked frame on the caller's budget.
///
/// # Safety
/// The stream must satisfy [`import_frame_stream`]'s safety conditions.
pub unsafe fn import_frame_stream_in(
    stream: FFI_ArrowArrayStream, options: BudgetImportOptions, budget: &mut MemoryBudget,
) -> Result<DataFrame> {
    unsafe { consume_frame(stream, options, budget, false) }
}

unsafe fn consume_frame(
    stream: FFI_ArrowArrayStream, options: BudgetImportOptions, budget: &mut MemoryBudget,
    standalone: bool,
) -> Result<DataFrame> {
    let mut scope = budget.scope();
    let (names, columns, height) = unsafe {
        consume_batches(stream, options, &mut scope, standalone, false)?
    };
    let index = Index::positional(height)?;
    let frame = DataFrame::from_admitted_parts(names, columns, index, &mut scope)
        .map_err(|err| map_standalone_cap(&scope, standalone, err))?;
    scope.commit();
    Ok(frame)
}

/// Import one stream column under the standalone cap.
///
/// # Safety
/// The stream must satisfy [`import_frame_stream`]'s safety conditions.
pub unsafe fn import_column_stream(
    stream: FFI_ArrowArrayStream, options: ImportOptions,
) -> Result<Column> {
    let mut budget = MemoryBudget::with_cap(options.max_bytes);
    unsafe { consume_column(stream, options.data_options(), &mut budget, true) }
}

/// Import one stream column on the caller's budget.
///
/// # Safety
/// The stream must satisfy [`import_frame_stream`]'s safety conditions.
pub unsafe fn import_column_stream_in(
    stream: FFI_ArrowArrayStream, options: BudgetImportOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    unsafe { consume_column(stream, options, budget, false) }
}

unsafe fn consume_column(
    stream: FFI_ArrowArrayStream, options: BudgetImportOptions, budget: &mut MemoryBudget,
    standalone: bool,
) -> Result<Column> {
    let mut scope = budget.scope();
    let (_, columns, _) = unsafe {
        consume_batches(stream, options, &mut scope, standalone, true)?
    };
    let column = columns.into_parts().0.swap_remove(0);
    scope.commit();
    Ok(column)
}

unsafe fn consume_batches(
    mut stream: FFI_ArrowArrayStream,
    options: BudgetImportOptions,
    scope: &mut BudgetScope<'_>,
    standalone: bool,
    single_column: bool,
) -> Result<(AdmittedVec<String>, AdmittedVec<Column>, usize)> {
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
    let schema_bytes = stream_schema_storage(&ffi_schema);
    let field_scratch = width as u128 * size_of::<arrow_schema::FieldRef>() as u128;
    let schema_peak = schema_bytes + field_scratch;
    check_import_peak(scope, standalone, width, schema_peak, "Arrow stream schema")?;
    let schema_charge = scope.workspace("Arrow stream schema").reserve(width, schema_peak)?;
    let fields = stream_fields(&ffi_schema)?;
    let schema_owner = schema_charge.publish_from_scope(scope, schema_bytes)?;
    let workspace = scope.workspace("Arrow stream batches");
    let mut names = import_vec(scope, &workspace, if single_column { 0 } else { width }, standalone, "Arrow stream names")?;
    let mut name_owners = import_vec(scope, &workspace, names.capacity(), standalone, "Arrow name owners")?;
    if !single_column {
        for field in &fields {
            let name = field.name();
            let upper = name.len() as u128;
            check_import_peak(scope, standalone, width, upper, "Arrow stream name text")?;
            let reservation = workspace.with_role("Arrow stream name text").reserve(width, upper)?;
            let name = copy_stream_name(name)?;
            let owner = reservation.publish_from_scope(scope, name.capacity() as u128)?;
            names.try_push(name, &workspace)?;
            name_owners.try_push(owner, &workspace)?;
        }
    }
    let row_type = DataType::Struct(fields.clone());
    let mut batches = workspace.vec::<Batch>(0)?;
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
            let lower = fields.iter().map(|field| field.data_type())
                .filter(|dtype| must_copy || !crate::import::can_borrow_type(dtype))
                .try_fold(0u128, |bytes, dtype| {
                    bytes.checked_add(crate::chunks::owned_lower_bound(dtype, height)?)
                        .ok_or_else(|| volas_core::materialization::capacity_overflow("Arrow import"))
                })?;
            check_import_peak(scope, standalone, height, lower, "Arrow import")?;
            let columns = batch_columns(&data, scope, standalone)?;
            push_batch(&mut batches, columns, scope, standalone)?;
        }
    }
    if fields.is_empty() {
        let cols = workspace.vec::<Column>(0)?;
        return Ok((names, cols, height));
    }
    if batches.is_empty() {
        let mut columns = import_vec(scope, &workspace, width, standalone, "Arrow stream columns")?;
        for field in &fields {
            columns.try_push(Imported::Readable(new_empty_array(field.data_type())), &workspace)?;
        }
        push_batch(&mut batches, columns, scope, standalone)?;
    }
    drop(row_type);
    drop(fields);
    let (batches, _directory) = batches.into_parts();
    let cols = materialize_batches(batches, height, options, scope, standalone)?;
    drop(schema_owner);
    drop(name_owners);
    Ok((names, cols, height))
}

fn push_batch(
    batches: &mut AdmittedVec<Batch>, columns: AdmittedVec<Imported>,
    scope: &BudgetScope<'_>, standalone: bool,
) -> Result<()> {
    let count = batches.len().checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("Arrow stream batches"))?;
    let workspace = scope.workspace("Arrow stream batches");
    if count > batches.capacity() {
        let capacity = volas_core::materialization::growth_capacity(batches.capacity(), count);
        let bytes = std::alloc::Layout::array::<Batch>(capacity)
            .map_err(|_| volas_core::materialization::capacity_overflow("Arrow stream batches"))?.size();
        check_import_peak(scope, standalone, count, bytes as u128, "Arrow stream batches")?;
        batches.try_reserve_exact(capacity - batches.len(), &workspace)?;
    }
    batches.try_push(Batch(columns), &workspace)
}

impl AsRef<[Imported]> for Batch {
    fn as_ref(&self) -> &[Imported] {
        self.0.as_slice()
    }
}

struct Batch(AdmittedVec<Imported>);

/// Each column is the batch's window of that child. The checked top-level
/// array guarantees the window lies inside every child.
fn batch_columns(batch: &ArrayData, scope: &BudgetScope<'_>, standalone: bool) -> Result<AdmittedVec<Imported>> {
    let workspace = scope.workspace("Arrow stream columns");
    let mut columns = import_vec(scope, &workspace, batch.child_data().len(), standalone, "Arrow stream columns")?;
    for column in batch.child_data() {
        columns.try_push(Imported::foreign(column.slice(batch.offset(), batch.len()))?, &workspace)?;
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
            let stream = FFI_ArrowArrayStream::new(Box::new(reader));

            // SAFETY: a fresh stream owned by this test.
            let options = ImportOptions { copy, ..ImportOptions::default() };
            let imported = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { import_frame_stream(stream, options) }))
                .expect("an error, not a panic");
            let frame = imported.unwrap();
            let (cols, height) = (frame.columns(), frame.height());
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
        let stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
        // SAFETY: a fresh stream owned by this test.
        let error = unsafe {
            import_frame_stream(stream, ImportOptions::default())
        }
            .unwrap_err()
            .to_string();
        assert!(error.contains(r#"unsupported Arrow column format "w:64""#), "{error}");
    }

    #[test]
    fn zero_column_stream_keeps_rows_in_both_directions() {
        let stream = frame_to_c_stream_in_budget(&[], &[], 3, &mut MemoryBudget::host_default()).unwrap();
        // SAFETY: a fresh stream owned by this test.
        let frame = unsafe { import_frame_stream(stream, ImportOptions::default()) }.unwrap();
        assert_eq!((frame.width(), frame.height()), (0, 3));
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
            let stream = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
            // SAFETY: a fresh stream owned by this test, each batch length fits int64.
            unsafe { import_frame_stream(stream, ImportOptions::default()) }.map(|frame| frame.height())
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
        let ptr = (&mut raw as *mut FFI_ArrowArrayStream).cast::<std::ffi::c_void>();
        // SAFETY: `raw` is a fresh stream owned by this test.
        let owned = unsafe { take_c_stream(ptr) }.unwrap();
        assert!(raw.release.is_none(), "source stream slot must be emptied on take");
        // SAFETY: `raw` is still alive and now empty/released.
        let second = unsafe { take_c_stream(ptr) }.unwrap_err().to_string();
        assert!(second.contains("already released"), "{second}");
        drop(raw);

        let frame = std::thread::spawn(move || {
            // SAFETY: `owned` is exclusively owned and detached from the original slot.
            unsafe { import_frame_stream(owned, ImportOptions::default()) }
        })
        .join()
        .unwrap()
        .unwrap();
        assert_eq!(frame.names(), ["a"]);
        assert_eq!(frame.height(), 2);
        assert_eq!(frame.column("a").unwrap().as_i64().unwrap(), &[10, 20]);
    }
}
