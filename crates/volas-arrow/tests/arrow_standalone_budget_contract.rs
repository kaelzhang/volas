//! Boundary contract tests for standalone Arrow borrowing under `max_bytes`
//! and budgeted Arrow imports reporting zero reserved bytes after drop.

mod support;

use std::ffi::c_void;

use arrow_array::ffi::to_ffi;
use arrow_array::{Array, Float64Array};
use support::{ar7_capped_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed};
use volas_arrow::{ArrowColumnImport, ArrowInput, BudgetImportOptions, ImportOptions};
use volas_core::{ColumnView, FloatNaNMode, MemoryRefusalOrigin, VolasError};

fn make_input(array: &dyn Array) -> ArrowInput {
    let (mut ffi_array, ffi_schema) = to_ffi(&array.to_data()).expect("export to FFI");
    // SAFETY: `ffi_array` and `ffi_schema` are live, aligned structs owned by this helper.
    unsafe {
        ArrowInput::from_c_capsules(
            (&mut ffi_array as *mut arrow_array::ffi::FFI_ArrowArray).cast::<c_void>(),
            (&ffi_schema as *const arrow_array::ffi::FFI_ArrowSchema).cast::<c_void>(),
        )
        .expect("admit FFI array")
    }
}

#[test]
fn standalone_borrow_with_rebuilt_validity_enforces_max_bytes() {
    // 1024 floats with a NaN: under FloatNaNMode::AsNA + copy=false, the values
    // buffer is borrowed zero-copy (ExcludedProducer: 0 payload bytes) while
    // the validity bitmap (128 bytes) must be allocated and charged.
    let mut raw = vec![1.0_f64; 1024];
    raw[512] = f64::NAN;
    let array = Float64Array::from(raw);

    // A tiny explicit cap must reject the rebuilt validity bitmap as Value("...max_bytes=...").
    let err = make_input(&array)
        .into_column(ImportOptions {
            copy: false,
            max_bytes: Some(16),
            nan_to_na: FloatNaNMode::AsNA,
        })
        .unwrap_err();
    assert!(
        matches!(&err, VolasError::Value(msg) if msg.contains("max_bytes=16")),
        "expected standalone max_bytes=16 refusal, got: {err:?}"
    );

    // A sufficient cap succeeds, borrows the values buffer as ExcludedProducer, and masks NaN.
    let col = make_input(&array)
        .into_column(ImportOptions {
            copy: false,
            max_bytes: Some(64 * 1024),
            nan_to_na: FloatNaNMode::AsNA,
        })
        .expect("sufficient cap succeeds");
    let ColumnView::F64(values, validity) = col.view() else {
        panic!("expected F64 column");
    };
    assert!(values.is_borrowed(), "matching f64 buffer must stay borrowed");
    assert!(values.is_excluded_producer(), "borrowed Arrow payload must be ExcludedProducer");
    assert!(validity.is_valid(0));
    assert!(!validity.is_valid(512));
    assert_eq!(validity.null_count(), 1);
}

#[test]
fn budgeted_borrow_refuses_under_tight_cap_and_refunds_to_zero_on_drop() {
    let mut raw = vec![Some(1.0_f64); 1024];
    raw[10] = None;
    let array = Float64Array::from(raw);
    let options = BudgetImportOptions {
        copy: false,
        nan_to_na: FloatNaNMode::Preserve,
    };

    // Tight cap: refusal must leave reserved_bytes == 0 and record refusal_count >= 1.
    let tight = ar7_capped_budget(16);
    let mut import = ArrowColumnImport::new_funded(options, &tight);
    let result = import
        .push(make_input(&array))
        .and_then(|()| import.finish_funded(&tight));
    assert!(
        matches!(result, Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::ExplicitCap),
        "expected explicit cap Memory refusal under tight cap, got: {result:?}"
    );
    assert_eq!(
        tight.report().reserved_bytes,
        0,
        "refused budgeted import must roll back to zero"
    );
    assert!(tight.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&tight);

    // Sufficient cap: reserved_bytes covers validity bitmap while column lives and returns to 0 on drop.
    let ample = ar7_capped_budget(256 * 1024);
    let mut import = ArrowColumnImport::new_funded(options, &ample);
    import.push(make_input(&array)).expect("push chunk");
    let col = import.finish_funded(&ample).expect("finish import");
    let expected_mask = (1024usize.div_ceil(64) * 8) as u64;
    assert!(
        ample.report().reserved_bytes >= expected_mask,
        "rebuilt validity bitmap must remain charged while column lives"
    );
    assert!(
        ample.report().reserved_bytes < 1024 * 8,
        "borrowed f64 payload must stay excluded (M10), observed {}",
        ample.report().reserved_bytes
    );
    assert_ar7_cap_bounded(&ample);
    assert!(!col.is_valid(10));
    drop(col);
    assert_ar7_reclaimed(&ample, expected_mask);
}
