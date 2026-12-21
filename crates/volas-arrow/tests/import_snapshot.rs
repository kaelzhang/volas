//! Every Rust foreign import entry point borrows by default and offers explicit owned snapshots.
#[path = "support/ffi_helpers.rs"]
mod ffi_helpers;
use volas_core::ColumnView;
use std::ffi::c_void;
use std::sync::Arc;
use arrow_array::{ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, TimestampNanosecondArray};
use volas_arrow::*;
use ffi_helpers::{column_from_arrow, column_from_arrow_with, column_from_c_capsules_with, take_and_import_frame};
use volas_core::Column;

fn borrowed(c: &Column) -> bool {
    match c.view() {
        ColumnView::F64(b, _) => b.is_borrowed() && b.is_excluded_producer(),
        ColumnView::F32(b, _) => b.is_borrowed() && b.is_excluded_producer(),
        ColumnView::I64(b, _) | ColumnView::Datetime(b, _) => {
            b.is_borrowed() && b.is_excluded_producer()
        }
        ColumnView::I32(b, _) => b.is_borrowed() && b.is_excluded_producer(),
        _ => panic!("native primitive expected"),
    }
}

#[test]
fn all_import_entry_points_default_to_borrowed() {
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(Float64Array::from(vec![1., 2.])),
        Arc::new(Float32Array::from(vec![1., 2.])),
        Arc::new(Int64Array::from(vec![1, 2])),
        Arc::new(Int32Array::from(vec![1, 2])),
        Arc::new(TimestampNanosecondArray::from(vec![1, 2])),
    ];
    for a in arrays {
        let owned = column_from_arrow_with(&a, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: true, max_bytes: None }).unwrap();
        assert!(!borrowed(&owned));
        assert!(borrowed(&column_from_arrow(&a).unwrap()));
        let (mut array, schema) = column_to_c_data(&owned).unwrap();
        // SAFETY: fresh exported structs, kept alive for this call.
        assert!(borrowed(&unsafe {
            column_from_c_capsules_with(
                &mut array as *mut _ as *mut c_void,
                &schema as *const _ as *const c_void,
                ImportOptions::default(),
            )
        }.unwrap()));
        let (mut array, schema) = column_to_c_data(&owned).unwrap();
        // SAFETY: fresh exported structs; the owned source is immutable while shared.
        assert!(borrowed(&unsafe {
            column_from_c_capsules_with(
                &mut array as *mut _ as *mut c_void,
                &schema as *const _ as *const c_void,
                ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy: false, max_bytes: None },
            )
        }.unwrap()));
        let (mut array, schema) = column_to_c_data(&owned).unwrap();
        // SAFETY: these fresh C-Data payloads live through the call; source is immutable.
        let capsule_column = unsafe {
            column_from_c_capsules_with(
                &mut array as *mut _ as *mut c_void,
                &schema as *const _ as *const c_void,
                ImportOptions::default(),
            )
        }.unwrap();
        assert!(borrowed(&capsule_column));
        let names = vec!["close".into()];
        let height = owned.len();
        let cols = vec![owned];
        let mut stream = frame_to_c_stream_in_budget(&names, &cols, height, &mut volas_core::budget::MemoryBudget::tracked()).unwrap();
        // SAFETY: fresh stream; immutable columns stay alive through the import.
        let got = unsafe {
            take_and_import_frame(&mut stream as *mut _ as *mut c_void, ImportOptions::default())
        }.unwrap();
        assert!(borrowed(&got.columns()[0]));
        for copy in [true, false] {
            let mut stream = frame_to_c_stream_in_budget(&names, &cols, height, &mut volas_core::budget::MemoryBudget::tracked()).unwrap();
            // SAFETY: fresh stream with immutable source columns.
            let got = unsafe {
                take_and_import_frame(&mut stream as *mut _ as *mut c_void, ImportOptions { nan_to_na: volas_core::FloatNaNMode::Preserve, copy, max_bytes: None })
            }.unwrap();
            assert_eq!(borrowed(&got.columns()[0]), !copy);
        }
    }
}

#[test]
fn negative_foreign_string_offsets_are_rejected_before_any_read() {
    use arrow_array::LargeStringArray;
    use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer};
    // Deliberately malformed foreign metadata: the import gate must reject it
    // before constructing a string slice, just like a C-Data producer's input.
    let a = unsafe {
        LargeStringArray::new_unchecked(
            OffsetBuffer::new_unchecked(ScalarBuffer::from(vec![-1i64, 1])),
            Buffer::from(b"a".to_vec()), None,
        )
    };
    let error = column_from_arrow(&(Arc::new(a) as ArrayRef)).unwrap_err();
    assert!(error.to_string().contains("offset[0] (-1)"), "{error}");
}
