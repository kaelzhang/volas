use std::sync::Arc;

use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::Int32Type;
use arrow_array::{Array, DictionaryArray, Int32Array, StringArray};
use arrow_data::ArrayData;
use volas_arrow::ArrowInput;
use volas_core::budget::MemoryBudget;
use volas_core::{MemoryRefusalOrigin, VolasError};

fn make_dictionary() -> DictionaryArray<Int32Type> {
    DictionaryArray::try_new(
        Int32Array::from(vec![0, 1, 0, 2, 1]),
        Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])),
    )
    .unwrap()
}

fn import_in(array: &dyn Array, budget: &MemoryBudget) -> volas_core::Result<ArrowInput> {
    let (mut ffi_array, ffi_schema) = to_ffi(&array.to_data()).unwrap();
    // SAFETY: `ffi_array` and `ffi_schema` are live C-Data structs exported by arrow-rs.
    unsafe {
        ArrowInput::from_c_capsules_in(
            (&mut ffi_array as *mut FFI_ArrowArray).cast(),
            (&ffi_schema as *const FFI_ArrowSchema).cast(),
            budget,
        )
    }
}

#[test]
fn from_c_capsules_in_charges_validation_to_caller_budget_and_enforces_cap() {
    let dict = make_dictionary();

    // Uncapped tracked budget with quantum=1 records exact validation child-data hold.
    let tracked = MemoryBudget::tracked_with_quantum(1);
    let input = import_in(&dict, &tracked).unwrap();
    let validation_bytes = tracked.report().reserved_bytes;
    assert!(
        validation_bytes >= std::mem::size_of::<ArrayData>() as u64,
        "expected dictionary child validation hold >= size_of::<ArrayData>(), got {validation_bytes}"
    );
    drop(input);
    assert_eq!(tracked.report().reserved_bytes, 0);

    // A cap 1 byte below the required validation hold refuses cleanly on the caller's budget.
    let tight = MemoryBudget::with_cap_and_quantum(validation_bytes - 1, 1);
    let err = import_in(&dict, &tight)
        .err()
        .expect("tight budget must refuse dictionary capsule validation");
    assert!(
        matches!(
            &err,
            VolasError::Memory(failure) if failure.origin == MemoryRefusalOrigin::ExplicitCap
        ),
        "expected ExplicitCap memory error, got {err:?}"
    );
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    // An exact cap matching the validation hold succeeds and reclaims on drop.
    let exact = MemoryBudget::with_cap_and_quantum(validation_bytes, 1);
    let input = import_in(&dict, &exact).unwrap();
    assert_eq!(exact.report().reserved_bytes, validation_bytes);
    drop(input);
    assert_eq!(exact.report().reserved_bytes, 0);
}
