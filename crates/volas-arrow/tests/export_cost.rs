//! A known dense buffer exports in constant space, sharing its data.
#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use volas_core::{Column, DType};

#[test]
fn stream_export_reuses_shared_boolean_value_and_null_bitmaps() {
    use arrow_array::ffi_stream::ArrowArrayStreamReader;
    use arrow_array::cast::AsArray;
    use volas_core::Validity;

    let bools = || {
        Column::bool_with(vec![true, false], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap()
    };
    let shared = bools();
    let names = ["first".into(), "alias".into(), "separate".into()];
    let stream = volas_arrow::frame_to_c_stream_in_budget(&names, &[shared.clone(), shared, bools()], 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let batch = ArrowArrayStreamReader::try_new(stream).unwrap().next().unwrap().unwrap();
    let bitmaps = |i| {
        use arrow_array::Array;
        let array = batch.column(i).as_boolean();
        (array.values().inner().as_ptr(), array.nulls().unwrap().buffer().as_ptr())
    };
    assert_eq!(bitmaps(0), bitmaps(1));
    assert_ne!(bitmaps(0), bitmaps(2));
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
fn dense_float_export_does_not_allocate_a_bitmap() {
    for dtype in [DType::F64, DType::F32] {
        let c = Column::f64(vec![1.; 100_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        assert!(!c.has_nan());
        let (array, _, bytes) = allocation::measure(|| ffi_helpers::column_to_arrow(&c).unwrap());
        assert_eq!(array.null_count(), 0);
        assert!(array.nulls().is_none());
        assert!(bytes < 1024, "{dtype}: {bytes} bytes");
        let (direct, calls, bytes) = allocation::measure(|| volas_arrow::column_to_c_data(&c));
        let (indirect, old_calls, old_bytes) = allocation::measure(|| {
            arrow_array::ffi::to_ffi(&ffi_helpers::column_to_arrow(&c).unwrap().to_data())
        });
        assert!(direct.is_ok() && indirect.is_ok());
        assert!(calls < old_calls);
        assert!(bytes < old_bytes);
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
            .unwrap().execute(&mut volas_core::MemoryBudget::host_default()).unwrap()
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
