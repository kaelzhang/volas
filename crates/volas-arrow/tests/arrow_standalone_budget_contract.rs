//! Boundary contract tests for standalone Arrow borrowing under `max_bytes`
//! and budgeted Arrow imports reporting zero committed bytes after drop.

use std::ffi::c_void;

use arrow_array::ffi::to_ffi;
use arrow_array::{Array, Float64Array};
use volas_arrow::{ArrowColumnImport, ArrowInput, BudgetImportOptions, ImportOptions};
use volas_core::{ColumnView, FloatNaNMode, VolasError};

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
    // buffer is borrowed zero-copy while the validity bitmap must be allocated.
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

    // A sufficient cap succeeds, borrows the values buffer, and masks the NaN row.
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

    // Tight cap: refusal must leave committed_bytes == 0.
    let tight_handle = volas_core::BudgetLedgerHandle::with_cap(16);
    let mut tight = tight_handle.open_budget();
    let mut import = ArrowColumnImport::new_in(options, &tight);
    let result = import.push(make_input(&array)).and_then(|()| {
        let mut scope = tight.scope();
        let col = import.finish(&mut scope)?;
        scope.commit();
        Ok(col)
    });
    assert!(
        matches!(result, Err(VolasError::Memory(_))),
        "expected memory refusal under tight cap, got: {result:?}"
    );
    assert_eq!(
        tight_handle.report().committed_bytes,
        0,
        "refused budgeted import must refund to zero"
    );

    // Sufficient cap: committed_bytes rises while column lives and returns to zero on drop.
    let ample_handle = volas_core::BudgetLedgerHandle::with_cap(256 * 1024);
    let mut ample = ample_handle.open_budget();
    let mut import = ArrowColumnImport::new_in(options, &ample);
    import.push(make_input(&array)).expect("push chunk");
    let col = {
        let mut scope = ample.scope();
        let col = import.finish(&mut scope).expect("finish import");
        scope.commit();
        col
    };
    assert!(
        ample_handle.report().committed_bytes > 0,
        "rebuilt validity bitmap must remain charged while column lives"
    );
    assert!(!col.is_valid(10));
    drop(col);
    assert_eq!(
        ample_handle.report().committed_bytes,
        0,
        "dropping imported column must return committed_bytes to zero"
    );
}
