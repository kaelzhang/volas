//! Host-memory admission tests for append, replacement, single-column padding,
//! joint column+index growth, and forming-row fold COW.

use volas_core::{
    host_memory, BudgetLedgerHandle, CellWrite, Column, DataFrame, Index, IndexKind, VolasError,
    MAX_ROWS,
};

fn shared_wide_frame(nrows: usize, ncols: usize) -> DataFrame {
    let base = Column::f64(vec![1.0; nrows]);
    let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let cols = vec![base; ncols];
    DataFrame::new(names, cols, None).unwrap()
}

#[test]
fn single_column_padding_checks_host_memory_in_both_append_routes() {
    let huge_rows = usize::try_from(host_memory() / 8)
        .unwrap_or(MAX_ROWS - 2)
        .saturating_add(2)
        .min(MAX_ROWS - 1);
    let empty_cols = DataFrame::from_columns(vec![], vec![], huge_rows).unwrap();
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    let before = target.clone();

    let err = target.admit_data_rows_in_budget(&empty_cols, &mut volas_core::MemoryBudget::tracked()).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("physical memory")), "{err:?}");
    assert!(target.equals(&before));

    let err = target.append_in_window(&empty_cols, 0, 0, &mut volas_core::MemoryBudget::tracked()).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("physical memory")), "{err:?}");
    assert!(target.equals(&before));
}

#[test]
fn joint_column_and_index_growth_admits_combined_bytes_against_host_memory() {
    // Each side alone is ~0.60 * host_memory (would fit separately); combined is ~1.20 * host_memory.
    let rows = usize::try_from((u128::from(host_memory()) * 60 / 100) / 8).unwrap_or(1);
    let incoming = DataFrame::from_columns(vec![], vec![], rows).unwrap();
    let mut target = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, IndexKind::Int64(vec![0].into())).unwrap()),
    )
    .unwrap();
    let before = target.clone();

    let err = target.append_in_window(&incoming, 0, 0, &mut volas_core::MemoryBudget::tracked()).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("physical memory")), "{err:?}");
    assert!(target.equals(&before));
}

#[test]
fn append_and_replace_admit_cumulative_cross_column_growth() {
    let nrows = 1024;
    let ncols = 8;
    let budget_h = BudgetLedgerHandle::with_cap(32_000);
    let mut budget = budget_h.open_budget();

    // 1. Empty target + shared tail of identical dtype (pad_count == 0, convert == false).
    let tail = shared_wide_frame(nrows, ncols);
    let empty_col = Column::f64(vec![]);
    let mut empty_target = DataFrame::new(
        tail.names().to_vec(),
        vec![empty_col; ncols],
        None,
    )
    .unwrap();
    let before = empty_target.clone();
    let err = empty_target.append_in_window(&tail, 0, 0, &mut budget).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("memory budget")), "{err:?}");
    assert!(empty_target.equals(&before));
    assert_eq!(budget_h.committed(), 0);

    // 2. Shared wide frame + 1-row append COW.
    let mut wide = tail.clone();
    let one = DataFrame::new(
        wide.names().to_vec(),
        vec![Column::f64(vec![2.0]); ncols],
        None,
    )
    .unwrap();
    let err = wide.append_in_window(&one, 0, 0, &mut budget).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("memory budget")), "{err:?}");
    assert_eq!(wide.height(), nrows);

    // 3. Shared wide frame + 1-row same-label replacement COW (both append and replace_last_row).
    let same_label = DataFrame::new(
        wide.names().to_vec(),
        vec![Column::f64(vec![3.0]); ncols],
        Some(Index::new(None, IndexKind::Int64(vec![(nrows - 1) as i64].into())).unwrap()),
    )
    .unwrap();
    let err = wide.append_in_window(&same_label, 0, 0, &mut budget).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("memory budget")), "{err:?}");
    assert_eq!(wide.column("c0").unwrap().get_f64(nrows - 1), 1.0);


    // 4. Cell writes on dense nullable shared wide frame account for COW + validity bitmap bytes.
    let base_i64 = Column::i64(vec![1; nrows]);
    let mut wide_i64 = DataFrame::new(
        (0..ncols).map(|i| format!("i{i}")).collect(),
        vec![base_i64; ncols],
        None,
    )
    .unwrap();
    let writes: Vec<CellWrite> = (0..ncols)
        .map(|col| CellWrite { col, rows: vec![0], values: Column::i64_from_options([None]) })
        .collect();
    let err = wide_i64.stage_cell_writes(&writes, &mut budget).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.message.contains("memory budget")), "{err:?}");
    assert!(wide_i64.column("i0").unwrap().is_valid(0));
}

#[test]
fn empty_scatter_leaves_cells_unchanged() {
    let mut col = Column::i64(vec![1, 2, 3]);
    col.scatter_in_budget(&[], &Column::i64(vec![9]), &mut volas_core::MemoryBudget::tracked()).unwrap();
    assert_eq!(col.as_i64().unwrap(), &[1, 2, 3]);

}

#[test]
fn a_batch_can_write_missing_text_and_repeat_a_fixed_width_column() {
    let mut df = DataFrame::new(
        vec!["i".into(), "s".into()],
        vec![Column::i64(vec![10, 20, 30]), Column::str(vec!["a".into(), "b".into(), "c".into()])],
        None,
    )
    .unwrap();
    df.stage_cell_writes(&[
        CellWrite { col: 0, rows: vec![2], values: Column::i64(vec![99]) },
        CellWrite { col: 0, rows: vec![0], values: Column::i64_from_options([None]) },
        CellWrite { col: 1, rows: vec![1], values: Column::str_from_options_in_budget([None], &mut volas_core::MemoryBudget::tracked()).unwrap() },
    ], &mut volas_core::MemoryBudget::tracked())
    .unwrap()
    .land();
    assert!(!df.column("i").unwrap().is_valid(0));
    assert_eq!(df.column("i").unwrap().as_i64().unwrap()[2], 99);
    assert!(!df.column("s").unwrap().is_valid(1));

}

#[test]
fn appending_empty_positional_rows_leaves_the_height_unchanged() {
    let mut range_df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    let empty_range = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], None).unwrap();
    range_df.append_in_window(&empty_range, 0, 0, &mut volas_core::MemoryBudget::tracked()).unwrap();
    assert_eq!(range_df.height(), 1);
}

#[test]
fn append_new_extends_a_negative_start_positional_index() {
    let mut neg_range = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, IndexKind::Range { start: -1, len: 1 }).unwrap()),
    )
    .unwrap();
    let more_range = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    let mut budget = volas_core::MemoryBudget::tracked();
    neg_range.append_new_with_budget(&more_range, &mut budget).unwrap();
    assert_eq!(neg_range.height(), 2);

}

#[test]
fn appending_empty_explicit_integer_rows_leaves_the_height_unchanged() {
    let mut int_df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, IndexKind::Int64(vec![5].into())).unwrap()),
    )
    .unwrap();
    let empty_int = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, IndexKind::Int64(vec![].into())).unwrap()),
    )
    .unwrap();
    int_df.append_in_window(&empty_int, 0, 0, &mut volas_core::MemoryBudget::tracked()).unwrap();
    assert_eq!(int_df.height(), 1);

}

#[test]
fn extending_datetime_and_text_indexes_with_no_labels_preserves_their_length() {
    let mut dt = Index::new(None, IndexKind::Datetime(vec![1].into(), volas_core::Tz::Utc)).unwrap();
    let empty_dt = Index::new(None, IndexKind::Datetime(vec![].into(), volas_core::Tz::Utc)).unwrap();
    dt.extend(&empty_dt).unwrap();
    assert_eq!(dt.len(), 1);

    let mut strs = Index::new(None, IndexKind::Str(["a"].into_iter().collect())).unwrap();
    let empty_strs = Index::new(None, IndexKind::Str(Vec::<String>::new().into())).unwrap();
    strs.extend(&empty_strs).unwrap();
    assert_eq!(strs.len(), 1);
}

#[test]
fn omitted_integer_and_boolean_cells_are_padded_with_na() {
    let mut frame = DataFrame::new(
        vec!["value".into(), "count".into(), "flag".into()],
        vec![Column::f64(vec![1.0]), Column::i64(vec![7]), Column::bool(vec![true])],
        None,
    ).unwrap();
    let narrow = DataFrame::new(vec!["value".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    frame.append_in_window(&narrow, 0, 0, &mut volas_core::MemoryBudget::tracked()).unwrap();
    assert_eq!(frame.columns()[1].dtype(), volas_core::DType::I64);
    assert_eq!(frame.columns()[2].dtype(), volas_core::DType::Bool);
    for column in [&frame.columns()[1], &frame.columns()[2]] {
        assert!(column.is_valid(0));
        assert!(!column.is_valid(1));
        assert_eq!(column.null_count(), 1);
    }
    let extra = DataFrame::new(vec!["extra".into()], vec![Column::bool(vec![false])], None).unwrap();
    assert!(matches!(frame.append_in_window(&extra, 0, 0, &mut volas_core::MemoryBudget::tracked()), Err(VolasError::Value(message)) if message.contains("NA-padded")));
}
