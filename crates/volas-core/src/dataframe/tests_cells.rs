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
fn a_uniquely_owned_column_is_written_where_it_lies() {
    let mut df = frame();
    let before = df.column("x").unwrap().as_f64().unwrap().as_ptr();
    df.check_writes(vec![w(0, &[2], Column::f64(vec![9.0]))], &mut crate::MemoryBudget::host_default()).unwrap().land();
    assert_eq!(df.column("x").unwrap().as_f64().unwrap().as_ptr(), before, "no copy");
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
    let r = df.check_writes(vec![w(0, &[1], Column::f64(vec![9.0])), w(1, &[1], Column::f64(vec![2.5]))], &mut crate::MemoryBudget::host_default());
    assert!(matches!(r, Err(VolasError::PrecisionLoss(_))));
    assert!(df.equals(&snapshot));
    // each check, in order: the column, the value count, the rows, the dtype
    let check_index = |df: &mut DataFrame, writes, says: &str| {
        matches!(df.check_writes(writes, &mut crate::MemoryBudget::host_default()), Err(VolasError::Index(m)) if m.contains(says))
    };
    let check_shape = |df: &mut DataFrame, writes, says: &str| {
        matches!(df.check_writes(writes, &mut crate::MemoryBudget::host_default()), Err(VolasError::Shape(m)) if m.contains(says))
    };
    assert!(check_index(&mut df, vec![w(7, &[0], Column::f64(vec![1.0]))], "column position 7"));
    assert!(check_shape(&mut df, vec![w(0, &[0, 1], Column::f64(vec![1.0, 2.0, 3.0]))], "3 values to 2"));
    assert!(check_index(&mut df, vec![w(0, &[4], Column::f64(vec![1.0]))], "row position 4"));
    let mut dt = DataFrame::new(vec!["t".into()], vec![Column::datetime(vec![1, 2]).unwrap()], None).unwrap();
    let r = dt.write_one(0, &[0], &Column::f64(vec![1.0]));
    assert!(matches!(r, Err(VolasError::DType(m)) if m.starts_with("cannot select a ") && m.ends_with(" column as datetime")));
}

#[test]
fn a_write_selecting_no_row_is_dropped_unchecked() {
    let mut df = frame();
    let snapshot = df.clone();
    // an out-of-range column and a lossy value: no row selected, nothing checked
    df.check_writes(vec![w(9, &[], Column::f64(vec![1.0])), w(1, &[], Column::f64(vec![2.5]))], &mut crate::MemoryBudget::host_default())
        .unwrap()
        .land();
    assert!(df.equals(&snapshot));
}

#[test]
fn landing_writes_updates_validity_and_last_repeat_wins() {
    let mut df = frame();
    df.check_writes(vec![w(1, &[0, 3], crate::column::nullable_f64([Some(1.0), None])), w(2, &[1, 1], Column::i64(vec![60, 61]))], &mut crate::MemoryBudget::host_default())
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
        .check_writes(vec![
            w(0, &[3, 0, 3], Column::f64(vec![10.0, 11.0, 12.0])),
            w(1, &[3], crate::column::nullable_f64([None])),
            w(2, &[0], Column::f64(vec![99.0])),
        ], &mut crate::MemoryBudget::host_default())
        .unwrap();
    writes.land();
    let row = candidate.slice_rows_in_budget(3, 4, super::SliceMode::ReadOnly, &mut crate::MemoryBudget::host_default()).unwrap();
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
        (df.slice_rows_in_budget(4, 4, super::SliceMode::ReadOnly, &mut crate::MemoryBudget::host_default()).unwrap().height(), df.slice_rows_in_budget(4, 4, super::SliceMode::ReadOnly, &mut crate::MemoryBudget::host_default()).unwrap().names()),
        (0, &["x".to_string(), "n".to_string(), "c".to_string()][..])
    );
    let row = df.slice_rows_in_budget(2, 3, super::SliceMode::ReadOnly, &mut crate::MemoryBudget::host_default()).unwrap();
    assert_eq!(row.names(), ["x", "n", "c"]);
    assert_eq!(row.index().label_at(0), Label::I64(2));
    assert_eq!(f64s(&row, "x"), [3.0]);
}

#[test]
fn a_checked_batch_only_changes_the_rows_it_writes() {
    for (rows, expected) in [([0, 1], 4.0), ([1, 3], 9.0)] {
        let mut df = frame();
        df.check_writes(
            vec![w(0, &rows, Column::f64(vec![9.0]))],
            &mut crate::MemoryBudget::host_default(),
        ).unwrap().land();
        assert_eq!(df.column("x").unwrap().as_f64().unwrap()[3], expected);
    }
}

#[test]
fn unsorted_str_check_writes_respects_tight_budget() {
    let n = 2000;
    let mut df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![String::new(); n])],
        None,
    ).unwrap();
    let rows: Vec<usize> = (0..n).rev().collect();
    let mut tight = crate::MemoryBudget::with_cap(Some(16 * 1024));
    assert!(matches!(
        df.check_writes(vec![w(0, &rows, Column::str(vec![String::new()]))], &mut tight),
        Err(VolasError::Memory(_))
    ));
}

fn text_write_directory_bytes(writes: usize) -> u64 {
    (writes * (std::mem::size_of::<CellWrite>()
        + std::mem::size_of::<(usize, usize)>()
        + std::mem::size_of::<(&[usize], &Column)>())
        + std::mem::size_of::<(usize, super::cells::ScatterPlan)>()
        + std::mem::size_of::<(usize, super::cells::StagedColumn)>()) as u64
}

#[test]
fn utf8_check_writes_prices_transient_cell_slots_against_budget() {
    let n = 4096;
    let mut df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![String::new(); n])],
        None,
    ).unwrap();
    let rebuilt_bytes = ((n + 1) * std::mem::size_of::<i64>() + 1) as u64;
    let slots_bytes = (n * std::mem::size_of::<&str>()) as u64;
    let mut tight = crate::MemoryBudget::with_cap(Some(rebuilt_bytes + slots_bytes - 1));
    assert!(matches!(
        df.check_writes(vec![w(0, &[0], Column::str(vec!["a".into()]))], &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    let mut exact = crate::MemoryBudget::with_cap(Some(rebuilt_bytes + slots_bytes + text_write_directory_bytes(1)));
    df.check_writes(vec![w(0, &[0], Column::str(vec!["a".into()]))], &mut exact).unwrap().land();
    assert_eq!(exact.committed(), u128::from(rebuilt_bytes));
    assert_eq!(df.column("s").unwrap().str_at(0), Some("a"));
}

#[test]
fn utf8_check_writes_prices_existing_missing_bitmap_cow_and_prefix() {
    let n = 4096;
    let rebuilt_bytes = ((n + 1) * std::mem::size_of::<i64>() + 1) as u64;
    let slots_bytes = (n * std::mem::size_of::<&str>()) as u64;

    // Packed(Arc<Bitmap>) target: writing row 0 with a non-missing value still forces COW.
    let mut packed_valid = vec![true; n];
    packed_valid[100] = false;
    let packed_col = Column::str_masked(
        vec![String::new(); n],
        Validity::from_valid_iter(n, packed_valid).unwrap(),
    );
    let mut df_packed = DataFrame::new(vec!["s".into()], vec![packed_col], None).unwrap();
    let mut tight = crate::MemoryBudget::with_cap(Some(rebuilt_bytes + slots_bytes));
    assert!(matches!(
        df_packed.check_writes(vec![w(0, &[0], Column::str(vec!["a".into()]))], &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    // Inline Prefix missing target: writing row 0 materializes a full bitmap.
    let prefix_col = Column::str_masked(
        vec![String::new(); n],
        Validity::missing_prefix(n, 1),
    );
    let mut df_prefix = DataFrame::new(vec!["s".into()], vec![prefix_col], None).unwrap();
    let mut tight_prefix = crate::MemoryBudget::with_cap(Some(rebuilt_bytes + slots_bytes));
    assert!(matches!(
        df_prefix.check_writes(vec![w(0, &[0], Column::str(vec!["a".into()]))], &mut tight_prefix),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_prefix.committed(), 0);
}

#[test]
fn utf8_check_writes_merges_repeated_writes_to_same_column() {
    let n = 1000;
    let mut df = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![String::new(); n])],
        None,
    ).unwrap();
    let big = "A".repeat(100_000);
    let rebuilt_bytes = ((n + 1) * std::mem::size_of::<i64>() + 100_001) as u64;
    let slots_bytes = (n * std::mem::size_of::<&str>()) as u64;

    let mut tight = crate::MemoryBudget::with_cap(Some(rebuilt_bytes + slots_bytes - 1));
    assert!(matches!(
        df.check_writes(
            vec![
                w(0, &[0], Column::str(vec![big.clone()])),
                w(0, &[1], Column::str(vec!["B".into()])),
            ],
            &mut tight,
        ),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.committed(), 0);

    let mut exact = crate::MemoryBudget::with_cap(Some(rebuilt_bytes + slots_bytes + text_write_directory_bytes(2)));
    let batch = df.check_writes(
        vec![
            w(0, &[0], Column::str(vec![big.clone()])),
            w(0, &[1], Column::str(vec!["B".into()])),
        ],
        &mut exact,
    ).unwrap();
    let held_bytes = 2 * std::mem::size_of::<CellWrite>()
        + std::mem::size_of::<(usize, super::cells::StagedColumn)>();
    assert_eq!(exact.committed(), u128::from(rebuilt_bytes) + held_bytes as u128);
    let tail = batch.frame().column("s").unwrap().str_at(2).map(str::to_owned);
    batch.land();
    assert_eq!(exact.committed(), u128::from(rebuilt_bytes));
    assert_eq!(df.column("s").unwrap().str_at(2), tail.as_deref());
    let selected = df.slice_rows_in_budget(0, 2, super::SliceMode::ReadOnly, &mut crate::MemoryBudget::host_default()).unwrap();
    assert_eq!(selected.column("s").unwrap().str_at(0), Some(big.as_str()));
    assert_eq!(selected.column("s").unwrap().str_at(1), Some("B"));
    assert_eq!(df.column("s").unwrap().str_at(0), Some(big.as_str()));
    assert_eq!(df.column("s").unwrap().str_at(1), Some("B"));

    // Overwriting the same row in a second write uses the final payload size, not the first.
    let mut df2 = DataFrame::new(
        vec!["s".into()],
        vec![Column::str(vec![String::new(); n])],
        None,
    ).unwrap();
    let final_rebuilt = ((n + 1) * std::mem::size_of::<i64>() + 1) as u64;
    let mut tight2 = crate::MemoryBudget::with_cap(Some(final_rebuilt + slots_bytes + text_write_directory_bytes(2)));
    df2.check_writes(
        vec![
            w(0, &[0], Column::str(vec![big])),
            w(0, &[0], Column::str(vec!["B".into()])),
        ],
        &mut tight2,
    ).unwrap().land();
    assert_eq!(tight2.committed(), u128::from(final_rebuilt));
    assert_eq!(df2.column("s").unwrap().str_at(0), Some("B"));
}

#[test]
fn check_writes_releases_transient_cross_dtype_conversion_budget() {
    let n = 1000;
    let mut df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![0.0; n])],
        None,
    ).unwrap();
    let rows: Vec<usize> = (0..n).collect();

    // Tight budget below the 8000-byte transient conversion must refuse and leave committed at 0.
    let mut too_small = crate::MemoryBudget::with_cap(Some(4_000));
    let err = df
        .check_writes(
            vec![CellWrite { col: 0, rows: rows.clone(), values: Column::i64(vec![1; n]) }],
            &mut too_small,
        )
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory, got {err}");
    assert_eq!(too_small.committed(), 0);

    // Budget fits one 8000-byte transient conversion; repeated writes must not leak into committed().
    let mut budget = crate::MemoryBudget::with_cap(Some(12_000));
    for v in 1..=3 {
        df.check_writes(
            vec![CellWrite { col: 0, rows: rows.clone(), values: Column::i64(vec![v; n]) }],
            &mut budget,
        )
        .unwrap()
        .land();
        assert_eq!(budget.committed(), 0, "transient conversion bytes leaked on write {v}");
    }
    assert_eq!(df.column("x").unwrap().as_f64().unwrap()[0], 3.0);
}

#[test]
fn column_and_frame_text_scatter_share_payload_and_validity_rules() {
    let rows = [0, 2, 0];
    let values = Column::str_from_options([Some("replaced".into()), None, Some("winner".into())]);
    let source = Column::str(vec!["a".into(), "b".into(), "c".into()]);
    let mut column = source.clone();
    let mut frame = DataFrame::new(vec!["x".into()], vec![source.clone()], None).unwrap();
    let identity = source.storage_identity();
    let mut tight = crate::MemoryBudget::with_cap(Some(16));
    assert!(matches!(column.scatter_assignable(&rows, &values, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(column.storage_identity(), identity);
    assert_eq!(tight.committed(), 0);
    assert!(matches!(frame.check_writes(vec![w(0, &rows, values.clone())], &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(frame.columns()[0].storage_identity(), identity);
    assert_eq!(tight.committed(), 0);

    let mut budget = crate::MemoryBudget::host_default();
    column.scatter_assignable(&rows, &values, &mut budget).unwrap();
    frame.check_writes(vec![w(0, &rows, values)], &mut budget).unwrap().land();
    for actual in [&column, &frame.columns()[0]] {
        assert_eq!(actual.validity_mask(true).unwrap(), [true, true, false]);
        assert_eq!(actual.str_at(0), Some("winner"));
        assert_eq!(actual.str_at(1), Some("b"));
        assert_eq!(actual.str_at(2), Some(""));
    }
    assert_eq!(source.str_at(0), Some("a"));
    assert_eq!(source.str_at(2), Some("c"));
}
