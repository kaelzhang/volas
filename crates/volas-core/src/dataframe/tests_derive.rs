//! Pure-table derivation tests: row slices, projections, schema changes, and label admission.

use std::sync::Arc;
use super::*;

mod schema;

fn frame(rows: usize) -> DataFrame {
    let values: Vec<f64> = (0..rows).map(|i| i as f64).collect();
    DataFrame::new(
        vec!["close".into(), "ma".into(), "ema".into()],
        vec![Column::f64(values.clone()), Column::f64(values.clone()), Column::f64(values)],
        None,
    )
    .unwrap()
}

#[test]
fn interior_float_copies_keep_column_nan_facts_and_independent_writes() {
    let mut df = DataFrame::new(
        vec!["clean".into(), "mixed".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0]), Column::f64(vec![f64::NAN, 5.0, 6.0, 7.0])],
        None,
    )
    .unwrap();
    assert!(!df.column("clean").unwrap().has_nan());
    assert!(df.column("mixed").unwrap().has_nan());
    let mut copy = df.slice_rows_in_budget(1, 3, SliceMode::ReadOnly, &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(copy.column("clean").unwrap().known_has_nan(), Some(false));
    assert_eq!(copy.column("mixed").unwrap().known_has_nan(), None);
    assert!(!copy.column("mixed").unwrap().has_nan());
    assert_eq!(copy.column("mixed").unwrap().known_has_nan(), Some(false));
    df.set_column_in_budget("mixed", Column::f64(vec![9.0; 4]), &mut crate::MemoryBudget::tracked()).unwrap();
    copy.stage_cell_writes(&[CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![8.0]) }], &mut crate::MemoryBudget::tracked())
        .unwrap()
        .land();
    assert_eq!(copy.column("clean").unwrap().to_f64_vec().unwrap(), vec![8.0, 3.0]);
    assert_eq!(copy.column("mixed").unwrap().to_f64_vec().unwrap(), vec![5.0, 6.0]);
    assert_eq!(df.column("clean").unwrap().to_f64_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn an_interior_float_copy_releases_its_source_and_memoizes_only_its_own_bytes() {
    let owner = Arc::new(vec![1.0, 2.0, 3.0, 4.0]);
    let weak = Arc::downgrade(&owner);
    let buffer = crate::buffer::Buffer::from_shared_range(Arc::clone(&owner), 0..4).unwrap();
    let mut df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::from_f64_buffer(buffer, crate::Validity::dense()).unwrap(), Column::f64(vec![0.0; 4])],
        None,
    )
    .unwrap();
    drop(owner);
    let copy = df.slice_rows_in_budget(1, 3, SliceMode::ReadOnly, &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(copy.column("a").unwrap().known_has_nan(), None);
    assert!(!copy.column("a").unwrap().has_nan());
    df.stage_cell_writes(&[CellWrite { col: 0, rows: vec![1], values: Column::f64(vec![f64::NAN]) }], &mut crate::MemoryBudget::tracked())
        .unwrap()
        .land();
    assert_eq!(copy.column("a").unwrap().known_has_nan(), Some(false));
    assert_eq!(copy.column("a").unwrap().to_f64_vec().unwrap(), vec![2.0, 3.0]);
    drop(df);
    assert!(weak.upgrade().is_none(), "the copied slab does not pin its source allocation");
}
