//! A column remembers whether it holds a NaN; every way a frame's values change must
//! keep that fact right.

use crate::dataframe::replacement_row::append_replacement;

use super::*;

const NAN: f64 = f64::NAN;

/// A frame whose float columns `x` and `c` are both known to hold no NaN.
fn known_clean() -> DataFrame {
    let df = DataFrame::new(
        vec!["x".into(), "c".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0]),
            Column::f64(vec![4.0, 5.0, 6.0]),
        ],
        None,
    )
    .unwrap();
    assert!(!df.column("x").unwrap().has_nan());
    assert!(!df.column("c").unwrap().has_nan());
    assert_eq!(df.column("x").unwrap().known_has_nan(), Some(false));
    df
}

fn x(df: &DataFrame) -> &Column {
    df.column("x").unwrap()
}

fn data_row(xs: f64) -> DataFrame {
    DataFrame::new(vec!["x".into()], vec![Column::f64(vec![xs])], None).unwrap()
}

#[test]
fn append_of_a_nan_row() {
    let budget = crate::MemoryBudget::tracked();
    let mut df = known_clean();
    df.append_in_window_funded(&data_row(NAN), 0, 0, &budget).unwrap();
    assert!(x(&df).has_nan());
    // a clean row keeps the fact without a rescan
    let mut df = known_clean();
    df.append_in_window_funded(&data_row(4.0), 0, 0, &budget).unwrap();
    assert_eq!(x(&df).known_has_nan(), Some(false));
}

#[test]
fn append_by_name_pads_missing_columns_without_nan() {
    let budget = crate::MemoryBudget::tracked();
    let mut df = known_clean();
    let only_c = DataFrame::new(vec!["c".into()], vec![Column::f64(vec![7.0])], None).unwrap();
    df.append_in_window_funded(&only_c, 0, 0, &budget).unwrap(); // `x` is padded with NA
    assert!(!x(&df).has_nan());
    assert!(!x(&df).is_valid(3));
    let mut df = known_clean();
    let only_x = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![7.0])], None).unwrap();
    df.append_in_window_funded(&only_x, 0, 0, &budget).unwrap();
    assert!(!df.column("c").unwrap().has_nan());
    assert!(!df.column("c").unwrap().is_valid(3));
    assert_eq!(x(&df).known_has_nan(), Some(false));
}

#[test]
fn replace_last_row_over_the_only_nan() {
    let mut df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, NAN])], None).unwrap();
    assert!(x(&df).has_nan());
    let src = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![5.0])], None).unwrap();
    append_replacement(&mut df, &src, 0).unwrap();
    assert!(!x(&df).has_nan());
}

#[test]
fn write_cells_writing_a_nan_and_clearing_one() {
    let mut df = known_clean();
    df.write_one(0, &[1], &Column::f64(vec![NAN])).unwrap();
    assert!(x(&df).has_nan());
    df.write_one(0, &[1], &Column::f64(vec![2.0])).unwrap();
    assert!(!x(&df).has_nan());
}

#[test]
fn set_column_replacing_with_a_nan_column() {
    let mut df = known_clean();
    df.set_column_funded("x", Column::f64(vec![1.0, NAN, 3.0]), &crate::MemoryBudget::tracked()).unwrap();
    assert!(x(&df).has_nan());
}

#[test]
fn slicing_and_selecting_keep_the_fact_right() {
    let budget = crate::MemoryBudget::tracked();
    let df = known_clean();
    assert_eq!(x(&df.slice_rows_funded(0, 2, SliceMode::LiveAppend, &budget).unwrap()).known_has_nan(), Some(false));
    assert_eq!(
        x(&df.slice_rows_funded(1, 3, SliceMode::ReadOnly, &budget).unwrap()).known_has_nan(),
        Some(false)
    );
    assert_eq!(
        x(&df.project_funded(&["x".into()], 0, df.height(), &budget).unwrap()).known_has_nan(),
        Some(false)
    );
    let nan = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![NAN, 1.0])], None).unwrap();
    assert!(x(&nan).has_nan());
    assert!(x(&nan.slice_rows_funded(0, 1, SliceMode::LiveAppend, &budget).unwrap()).has_nan());
    assert!(!x(&nan.slice_rows_funded(1, 2, SliceMode::LiveAppend, &budget).unwrap()).has_nan());
    assert!(x(&nan.project_funded(&["x".into()], 0, nan.height(), &budget).unwrap()).has_nan());
}

#[test]
fn a_write_to_a_shared_copy_leaves_the_other_untouched() {
    let a = known_clean();
    let mut b = a.clone();
    b.write_one(0, &[0], &Column::f64(vec![NAN])).unwrap();
    assert!(x(&b).has_nan());
    assert!(!x(&a).has_nan());
    let mut c = a.clone();
    c.append_in_window_funded(&data_row(NAN), 0, 0, &crate::MemoryBudget::tracked()).unwrap();
    assert!(x(&c).has_nan());
    assert_eq!(x(&a).known_has_nan(), Some(false));
}

#[test]
fn non_float_validity_does_not_create_nan_facts() {
    let ints = Column::i64_from_options([Some(1), None]);
    assert_eq!(ints.null_count(), 1);
    assert_eq!(ints.known_has_nan(), Some(false));
    assert!(!ints.has_nan());
    let budget = crate::MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "na col").unwrap();
    assert!(!Column::na_of_funded(crate::DType::Datetime, 1, &mut res).unwrap().has_nan());
    assert!(!Column::str(vec!["a".into()]).has_nan());
}
