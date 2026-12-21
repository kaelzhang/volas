//! A known dense buffer exports in constant space, sharing its data.
mod support;
#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use support::tracked_budget;
use volas_core::{Column, DType};

#[test]
fn stream_export_shares_bitmap_capacity_for_aliased_columns() {
    use arrow_array::ffi_stream::ArrowArrayStreamReader;
    use arrow_array::cast::AsArray;
    use arrow_array::Array;
    use volas_core::Validity;

    const ROWS: usize = 8192;
    let bools = || Column::bool_with(
        vec![true; ROWS], Validity::from_valid_iter(ROWS, (0..ROWS).map(|row| row != 2)).unwrap(),
    ).unwrap();
    let shared = bools();
    let names = ["first".into(), "second".into()];
    let (shared_handle, mut shared_budget) = tracked_budget();
    let (distinct_handle, mut distinct_budget) = tracked_budget();
    let shared_stream = volas_arrow::frame_to_c_stream_in_budget(
        &names, &[shared.clone(), shared], ROWS, &mut shared_budget,
    ).unwrap();
    let distinct_stream = volas_arrow::frame_to_c_stream_in_budget(
        &names, &[bools(), bools()], ROWS, &mut distinct_budget,
    ).unwrap();
    assert!(shared_handle.committed() < distinct_handle.committed());

    for stream in [shared_stream, distinct_stream] {
        let batch = ArrowArrayStreamReader::try_new(stream).unwrap().next().unwrap().unwrap();
        for column in batch.columns() {
            let array = column.as_boolean();
            assert_eq!(array.len(), ROWS);
            assert_eq!(array.null_count(), 1);
            assert!(array.value(0) && array.is_null(2));
        }
    }
    assert_eq!(shared_handle.committed(), 0);
    assert_eq!(distinct_handle.committed(), 0);
}

#[test]
fn aliased_nullable_floats_share_the_export_mask_after_append() {
    let values = || {
        let validity = volas_core::Validity::from_valid_iter(8192, (0..8192).map(|row| row != 2)).unwrap();
        let mut column = Column::f64_with(vec![1.0; 8192], validity).unwrap();
        { let mut b = volas_core::MemoryBudget::tracked(); let na = Column::na_of_in_budget(DType::F64, 1, &mut b).unwrap(); column.append_in_budget(&na, &mut b).unwrap(); }
        column
    };
    let first = values();
    let names = ["first".into(), "second".into()];
    let (shared_handle, mut shared_budget) = tracked_budget();
    let (distinct_handle, mut distinct_budget) = tracked_budget();
    let shared = volas_arrow::frame_to_c_stream_in_budget(
        &names, &[first.clone(), first], 8193, &mut shared_budget,
    ).unwrap();
    let distinct = volas_arrow::frame_to_c_stream_in_budget(
        &names, &[values(), values()], 8193, &mut distinct_budget,
    ).unwrap();
    assert!(shared_handle.committed() < distinct_handle.committed());
    for stream in [shared, distinct] {
        let frame = unsafe { volas_arrow::import_frame_stream(stream, volas_arrow::ImportOptions::default()) }.unwrap();
        assert_eq!(frame.height(), 8193);
        for column in frame.columns() {
            assert!(column.is_valid(8191) && !column.is_valid(8192));
        }
    }
}

#[test]
fn export_retains_validity_after_the_source_appends_and_drops() {
    use volas_core::Validity;

    let validity = Validity::from_valid_iter(65, (0..65).map(|row| row != 2)).unwrap();
    let mut column = Column::f64_with(vec![1.0; 65], validity).unwrap();
    let exported = ffi_helpers::column_to_arrow(&column).unwrap();
    { let mut b = volas_core::MemoryBudget::tracked(); let na = Column::na_of_in_budget(DType::F64, 1, &mut b).unwrap(); column.append_in_budget(&na, &mut b).unwrap(); }
    drop(column);
    assert_eq!(exported.len(), 65);
    assert_eq!(exported.null_count(), 1);
    assert!(exported.is_null(2) && exported.is_valid(64));
}

#[test]
fn c_data_float_export_keeps_values_and_owner() {
    for dtype in [DType::F64, DType::F32] {
        for values in [vec![-0., f64::INFINITY, f64::NEG_INFINITY], vec![1., f64::NAN, 3.]] {
            let expected = Column::f64(values.clone()).astype(volas_core::CastTarget::DType(dtype)).unwrap();
            let col = Column::f64(values).astype(volas_core::CastTarget::DType(dtype)).unwrap();
            let (mut array, schema) = volas_arrow::column_to_c_data(&col).unwrap();
            drop(col);
            // SAFETY: the fresh C-Data pair owns its buffers even after the source drops.
            let back = unsafe {
                ffi_helpers::column_from_c_capsules_with(
                    (&mut array as *mut volas_arrow::FFI_ArrowArray).cast(),
                    (&schema as *const volas_arrow::FFI_ArrowSchema).cast(),
                    volas_arrow::ImportOptions::default(),
                )
            }
            .unwrap();
            assert!(back.equals(&expected));
            assert_eq!(back.get_f64(0).to_bits(), expected.get_f64(0).to_bits());
            assert_eq!(back.has_nan(), expected.has_nan());
        }
    }
}

#[test]
fn dense_float_export_space_is_independent_of_row_count() {
    for dtype in [DType::F64, DType::F32] {
        let export = |rows| {
            let c = Column::f64(vec![1.; rows]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
            let ((array, schema), _, bytes) = allocation::measure(|| volas_arrow::column_to_c_data(&c).unwrap());
            let data = unsafe { arrow_array::ffi::from_ffi(array, &schema) }.unwrap();
            assert_eq!(data.null_count(), 0);
            assert!(data.nulls().is_none());
            assert_eq!(data.len(), rows);
            bytes
        };
        assert_eq!(export(1000), export(100_000));
    }
}

#[test]
fn export_uses_validity_without_scanning_nan_facts() {
    use std::{
        ptr::NonNull,
        sync::Arc,
    };
    use volas_core::{Buffer, Validity};
    let owned = Column::f64(vec![-0., 1.]);
    assert_eq!(owned.known_has_nan(), None);
    assert_eq!(ffi_helpers::column_to_arrow(&owned).unwrap().null_count(), 0);
    assert_eq!(owned.known_has_nan(), None);
    assert!(!owned.has_nan());
    assert_eq!(owned.known_has_nan(), Some(false));
    let memory = Arc::new(vec![-0f64, f64::NAN]);
    let ptr = NonNull::new(memory.as_ptr() as *mut f64).unwrap();
    // SAFETY: the guard owns an immutable allocation for the entire borrow lifetime.
    let buffer = unsafe { Buffer::from_foreign(ptr, 2, memory) };
    let c = Column::from_f64_buffer(buffer.clone(), Validity::dense()).unwrap();
    assert_eq!(ffi_helpers::column_to_arrow(&c).unwrap().null_count(), 0);
    assert_eq!(c.known_has_nan(), None);
    let a = ffi_helpers::column_to_arrow(&c).unwrap();
    assert_eq!(a.null_count(), 0);
    assert!(!a.is_null(1));
    let floats = a.as_any().downcast_ref::<arrow_array::Float64Array>().unwrap();
    assert_eq!(floats.value(1).to_bits(), f64::NAN.to_bits());
    drop(a);
    assert_eq!(c.known_has_nan(), None);
    let fill = Column::f64(vec![7.0]);
    let fill_missing = |source: &Column| {
        use volas_core::column::selection::{Keep, Replacement, Selection};
        Selection::new(source, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&fill))
            .unwrap().execute(&mut volas_core::MemoryBudget::tracked()).unwrap()
    };
    let filled = fill_missing(&c);
    assert_eq!(filled.as_f64().unwrap()[0].to_bits(), (-0f64).to_bits());
    assert_eq!(filled.as_f64().unwrap()[1].to_bits(), f64::NAN.to_bits());
    assert_eq!(ffi_helpers::column_to_arrow(&c).unwrap().null_count(), 0);
    assert_eq!(c.known_has_nan(), None);
    let missing = Validity::from_valid_iter(2, [true, false]).unwrap();
    let nullable = Column::from_f64_buffer(buffer, missing).unwrap();
    let a = ffi_helpers::column_to_arrow(&nullable).unwrap();
    assert_eq!(a.null_count(), 1);
    assert!(a.is_null(1));
    assert_eq!(fill_missing(&nullable).get_f64(1), 7.);
}

/// `__arrow_c_schema__` describes a column by its dtype: no scan of the values for
/// missing cells and no repack, whatever the column holds — the same type the data
/// export carries.
#[test]
fn the_c_schema_is_read_from_the_dtype_alone() {
    use volas_core::{Buffer, StrBuffer, Validity};
    let n = 100_000;
    let missing_every_other = || Validity::from_valid_iter(n, (0..n).map(|i| i % 2 == 0)).unwrap();
    let columns = [
        Column::f64((0..n).map(|i| if i % 2 == 0 { f64::NAN } else { 1. }).collect()),
        Column::f64(vec![f64::NAN; n]).astype(volas_core::CastTarget::DType(DType::F32)).unwrap(),
        Column::from_bool_buffer(Buffer::from_vec(vec![true; n]), missing_every_other()).unwrap(),
        Column::i64_with(vec![1; n], missing_every_other()).unwrap(),
        Column::i64_with(vec![1; n], missing_every_other()).unwrap().astype(volas_core::CastTarget::DType(DType::I32)).unwrap(),
        Column::from_datetime_buffer(
            Buffer::from_vec(vec![i64::MIN; n]), Validity::from_valid_iter(n, std::iter::repeat_n(false, n)).unwrap(),
        ).unwrap(),
        Column::from_str_buffer(StrBuffer::from_vec(vec!["a".to_string(); n]), missing_every_other()).unwrap(),
    ];
    assert_eq!(columns.iter().map(Column::dtype).collect::<Vec<_>>(), DType::ALL);
    for col in &columns {
        let (schema, _, bytes) = allocation::measure(|| volas_arrow::column_to_c_schema(col));
        assert!(bytes < 1024, "{}: {bytes} bytes", col.dtype());
        let described = arrow_schema::DataType::try_from(&schema.unwrap()).unwrap();
        assert_eq!(&described, ffi_helpers::column_to_arrow(col).unwrap().data_type());
    }
}

#[test]
fn c_stream_callbacks_reject_null_and_released_handles() {
    use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
    use arrow_array::ffi_stream::FFI_ArrowArrayStream;

    let (handle, mut budget) = tracked_budget();
    let names = ["x".to_string()];
    let columns = [Column::f64(vec![1.0, 2.0])];
    let mut stream = volas_arrow::frame_to_c_stream_in_budget(
        &names,
        &columns,
        2,
        &mut budget,
    )
    .unwrap();

    let get_schema = stream.get_schema.expect("stream exports get_schema");
    let get_next = stream.get_next.expect("stream exports get_next");
    let get_last_error = stream.get_last_error.expect("stream exports get_last_error");
    let release = stream.release.expect("stream exports release");

    let mut schema_out = FFI_ArrowSchema::empty();
    let mut array_out = FFI_ArrowArray::empty();

    unsafe {
        assert_eq!(get_schema(std::ptr::null_mut(), &mut schema_out), 22);
        assert_eq!(get_next(std::ptr::null_mut(), &mut array_out), 22);
        assert!(get_last_error(std::ptr::null_mut()).is_null());
        release(std::ptr::null_mut());

        assert_eq!(get_schema(&mut stream, std::ptr::null_mut()), 22);
        assert_eq!(get_next(&mut stream, std::ptr::null_mut()), 22);
        assert!(handle.committed() > 0);

        release(&mut stream);
        assert!(stream.private_data.is_null());
        assert_eq!(handle.committed(), 0);

        // Releasing an already-released or zeroed stream must be a safe no-op.
        release(&mut stream);
        assert_eq!(get_schema(&mut stream, &mut schema_out), 22);
        assert_eq!(get_next(&mut stream, &mut array_out), 22);
        assert!(get_last_error(&mut stream).is_null());

        let mut zeroed = FFI_ArrowArrayStream::empty();
        release(&mut zeroed);
        assert_eq!(get_schema(&mut zeroed, &mut schema_out), 22);
        assert_eq!(get_next(&mut zeroed, &mut array_out), 22);
        assert!(get_last_error(&mut zeroed).is_null());
    }
}
