//! Cell writes land in place, all or nothing, and the forming row a batch leaves is
//! read without touching the rest of the frame.

use super::*;
use crate::{CellWrite, Label, Validity};

fn w(col: usize, rows: &[usize], values: Column) -> CellWrite {
    CellWrite { col, rows: rows.to_vec(), values }
}

/// `x` (float), `n` (int with a hole at row 0), `c` (float), 4 rows.
fn frame() -> DataFrame {
    DataFrame::new(
        vec!["x".into(), "n".into(), "c".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
            Column::i64_masked(vec![0, 20, 30, 40], Validity::from_valid_iter(4, [false, true, true, true]).unwrap()),
            Column::f64(vec![5.0, 6.0, 7.0, 8.0]),
        ],
        None,
    )
    .unwrap()
}

fn f64s(df: &DataFrame, name: &str) -> Vec<f64> {
    df.column(name).unwrap().as_f64().unwrap().to_vec()
}

#[test]
fn a_uniquely_owned_column_preserves_unselected_values() {
    let mut df = frame();
    df.stage_cell_writes_funded(&[w(0, &[2], Column::f64(vec![9.0]))], &crate::MemoryBudget::tracked()).unwrap().land();
    assert_eq!(f64s(&df, "x"), [1.0, 2.0, 9.0, 4.0]);
}

#[test]
fn a_shared_column_is_copied_once_and_the_holder_keeps_its_values() {
    let mut df = frame();
    let held = df.column("x").unwrap().clone();
    df.write_one(0, &[0], &Column::f64(vec![-1.0])).unwrap();
    assert_eq!(held.as_f64().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(f64s(&df, "x"), [-1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn a_refused_batch_leaves_the_frame_unchanged() {
    let mut df = frame();
    let snapshot = df.clone();
    // the first write is fine; the second is lossy: nothing lands
    let r = df.stage_cell_writes_funded(&[w(0, &[1], Column::f64(vec![9.0])), w(1, &[1], Column::f64(vec![2.5]))], &crate::MemoryBudget::tracked());
    assert!(matches!(r.unwrap_err(), VolasError::PrecisionLoss(_)));
    assert!(df.equals(&snapshot));
    // each check, in order: the column, the value count, the rows, the dtype
    let check_index = |df: &mut DataFrame, writes: &[CellWrite], says: &str| {
        matches!(df.stage_cell_writes_funded(writes, &crate::MemoryBudget::tracked()), Err(VolasError::Index(m)) if m.contains(says))
    };
    let check_shape = |df: &mut DataFrame, writes: &[CellWrite], says: &str| {
        matches!(df.stage_cell_writes_funded(writes, &crate::MemoryBudget::tracked()), Err(VolasError::Shape(m)) if m.contains(says))
    };
    assert!(check_index(&mut df, &[w(7, &[0], Column::f64(vec![1.0]))], "column position 7"));
    assert!(check_shape(&mut df, &[w(0, &[0, 1], Column::f64(vec![1.0, 2.0, 3.0]))], "3 values to 2"));
    assert!(check_index(&mut df, &[w(0, &[4], Column::f64(vec![1.0]))], "row position 4"));
    let mut dt = DataFrame::new(vec!["t".into()], vec![Column::datetime(vec![1, 2]).unwrap()], None).unwrap();
    let r = dt.write_one(0, &[0], &Column::f64(vec![1.0]));
    assert!(matches!(r, Err(VolasError::DType(m)) if m.starts_with("cannot select a ") && m.ends_with(" column as datetime")));
}

#[test]
fn a_write_selecting_no_row_is_dropped_unchecked() {
    let mut df = frame();
    let snapshot = df.clone();
    // an out-of-range column and a lossy value: no row selected, nothing checked
    df.stage_cell_writes_funded(&[w(9, &[], Column::f64(vec![1.0])), w(1, &[], Column::f64(vec![2.5]))], &crate::MemoryBudget::tracked())
        .unwrap()
        .land();
    assert!(df.equals(&snapshot));
}

#[test]
fn landing_writes_updates_validity_and_last_repeat_wins() {
    let mut df = frame();
    df.stage_cell_writes_funded(&[w(1, &[0, 3], crate::column::nullable_f64([Some(1.0), None])), w(2, &[1, 1], Column::i64(vec![60, 61]))], &crate::MemoryBudget::tracked())
        .unwrap()
        .land();
    let n = df.column("n").unwrap();
    assert!(n.is_valid(0) && !n.is_valid(3), "a filled hole and a new one");
    assert_eq!(n.get_i64(0), 1);
    assert_eq!(f64s(&df, "c"), [5.0, 61.0, 7.0, 8.0], "a later repeat wins");
}

#[test]
fn row_selection_after_a_batch_uses_the_final_cell_values() {
    let df = frame();
    let mut candidate = df.try_clone().unwrap();
    let writes = candidate
        .stage_cell_writes_funded(&[
            w(0, &[3, 0, 3], Column::f64(vec![10.0, 11.0, 12.0])),
            w(1, &[3], crate::column::nullable_f64([None])),
            w(2, &[0], Column::f64(vec![99.0])),
        ], &crate::MemoryBudget::tracked())
        .unwrap();
    writes.land();
    let row = candidate.slice_rows_funded(3, 4, super::SliceMode::ReadOnly, &crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(row.names(), ["x", "n", "c"]);
    assert_eq!(row.height(), 1);
    assert_eq!(f64s(&row, "x"), [12.0]);
    assert!(!row.column("n").unwrap().is_valid(0));
    assert_eq!(f64s(&row, "c"), [8.0]);
    assert_eq!(f64s(&df, "x"), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn data_rows_hold_all_columns_at_their_labels() {
    let df = frame();
    assert_eq!(
        (df.slice_rows_funded(4, 4, super::SliceMode::ReadOnly, &crate::MemoryBudget::tracked()).unwrap().height(), df.slice_rows_funded(4, 4, super::SliceMode::ReadOnly, &crate::MemoryBudget::tracked()).unwrap().names()),
        (0, &["x".to_string(), "n".to_string(), "c".to_string()][..])
    );
    let row = df.slice_rows_funded(2, 3, super::SliceMode::ReadOnly, &crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(row.names(), ["x", "n", "c"]);
    assert_eq!(row.index().label_at(0), Label::I64(2));
    assert_eq!(f64s(&row, "x"), [3.0]);
}

#[test]
fn a_checked_batch_only_changes_the_rows_it_writes() {
    for (rows, expected) in [([0, 1], 4.0), ([1, 3], 9.0)] {
        let mut df = frame();
        df.stage_cell_writes_funded(
            &[w(0, &rows, Column::f64(vec![9.0]))],
            &crate::MemoryBudget::tracked(),
        ).unwrap().land();
        assert_eq!(df.column("x").unwrap().as_f64().unwrap()[3], expected);
    }
}

#[test]
fn unsorted_str_stage_cell_writes_respects_tight_budget() {
    let n = 2000;
    let mut df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![String::new(); n])],
        None,
    ).unwrap();
    let rows: Vec<usize> = (0..n).rev().collect();
    let tight = crate::MemoryBudget::with_cap_and_quantum(16 * 1024, 1);
    assert!(matches!(
        df.stage_cell_writes_funded(&[w(0, &rows, Column::str(vec![String::new()]))], &tight),
        Err(VolasError::Memory(_))
    ));
}

#[test]
fn text_write_refusal_preserves_packed_and_prefix_missing_cells() {
    let n = 128;
    for mask in [
        Validity::from_valid_iter(n, (0..n).map(|row| row != 100)).unwrap(),
        Validity::missing_prefix(n, 1),
    ] {
        let old = Column::str_masked(vec![String::new(); n], mask);
        let mut df = DataFrame::new(vec!["s".into()], vec![old.clone()], None).unwrap();
        let writes = [w(0, &[0], Column::str(vec!["a".into()]))];
        let tight = crate::MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(df.stage_cell_writes_funded(&writes, &tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(df.columns()[0].equals(&old));
        df.stage_cell_writes_funded(&writes, &crate::MemoryBudget::tracked()).unwrap().land();
        assert_eq!(df.columns()[0].str_at(0), Some("a"));
        assert_eq!(df.columns()[0].is_valid(100), old.is_valid(100));
    }
}

#[test]
fn text_staging_funds_the_final_values_and_leaves_the_original_visible() {
    let make = || DataFrame::new(
        vec!["s".into()], vec![Column::str(vec![String::new(); 1000])], None,
    ).unwrap();
    let big = "A".repeat(100_000);
    let mut df = make();
    let writes = [
        w(0, &[0], Column::str(vec![big.clone()])),
        w(0, &[1], Column::str(vec!["B".into()])),
    ];
    let budget = crate::MemoryBudget::with_cap_and_quantum(64_000, 1);
    assert!(matches!(df.stage_cell_writes_funded(&writes, &budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, 0);
    let second = [w(0, &[0], Column::str(vec![big])), w(0, &[0], Column::str(vec!["B".into()]))];
    let staged = df.stage_cell_writes_funded(&second, &budget).unwrap();
    assert_eq!(staged.frame().columns()[0].str_at(0), Some(""));
    staged.land();
    assert_eq!(df.columns()[0].str_at(0), Some("B"));
    assert_eq!(df.columns()[0].str_at(1), Some(""));
    drop(df);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn staged_writes_release_transient_cross_dtype_conversion_budget() {
    let n = 1000;
    let mut df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![0.0; n])], None).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let too_small = crate::MemoryBudget::with_cap_and_quantum(4_000, 1);
    let writes = |value| [w(0, &rows, Column::i64(vec![value; n]))];
    assert!(matches!(df.stage_cell_writes_funded(&writes(1), &too_small), Err(VolasError::Memory(_))));
    assert_eq!(too_small.report().reserved_bytes, 0);
    let budget = crate::MemoryBudget::with_cap_and_quantum(64_000, 1);
    for value in 1..=3 {
        df.stage_cell_writes_funded(&writes(value), &budget).unwrap().land();
        assert_eq!(budget.report().reserved_bytes, 0);
    }
    assert_eq!(df.columns()[0].get_f64(0), 3.0);
}

#[test]
fn column_and_frame_text_scatter_share_payload_and_validity_rules() {
    let rows = [0, 2, 0];
    let build_b = crate::MemoryBudget::tracked();
    let mut build_res = build_b.try_reserve(0, "str").unwrap();
    let values = Column::str_from_options_funded(
        [Some("replaced"), None, Some("winner")].into_iter(),
        &mut build_res,
    )
    .unwrap();
    drop(build_res);
    let source = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let mut column = source.clone();
    let mut frame = DataFrame::new(vec!["x".into()], vec![source.clone()], None).unwrap();
    let tight = crate::MemoryBudget::with_cap_and_quantum(16, 1);
    assert!(matches!(column.scatter_funded(&rows, &values, &tight), Err(VolasError::Memory(_))));
    assert!(column.equals(&source));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(matches!(frame.stage_cell_writes_funded(&[w(0, &rows, values.clone())], &tight), Err(VolasError::Memory(_))));
    assert!(frame.columns()[0].equals(&source));
    assert_eq!(tight.report().reserved_bytes, 0);

    let budget = crate::MemoryBudget::tracked();
    column.scatter_funded(&rows, &values, &budget).unwrap();
    frame.stage_cell_writes_funded(&[w(0, &rows, values)], &budget).unwrap().land();
    for actual in [&column, &frame.columns()[0]] {
        assert_eq!(actual.validity_mask(true).unwrap(), [true, true, false]);
        assert_eq!(actual.str_at(0), Some("winner"));
        assert_eq!(actual.str_at(1), Some("b"));
        assert_eq!(actual.str_at(2), Some(""));
    }
    assert_eq!(source.str_at(0), Some("a"));
    assert_eq!(source.str_at(2), Some("c"));
}
