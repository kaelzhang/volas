//! Pure `DataFrame::slice_rows_funded` allocation-sharing cost test.

#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::{Column, DataFrame, SliceMode};

#[test]
fn a_short_interior_float_selection_has_one_value_owner() {
    let names = (0..12).map(|i| format!("input{i}")).collect();
    let columns = (0..12).map(|_| Column::f64(vec![1.0; 1000])).collect();
    let frame = DataFrame::new(names, columns, None).unwrap();
    let budget = volas_core::MemoryBudget::tracked();
    let (copy, calls, _) = measure(|| {
        frame
            .slice_rows_funded(400, 500, SliceMode::ReadOnly, &budget)
            .unwrap()
    });
    assert_eq!(copy.height(), 100);
    assert_eq!(copy.width(), 12);
    assert!(calls <= 16, "short copies should not allocate two buffers per input: {calls}");
}
