//! Host-memory admission tests for append, replacement, single-column padding,
//! joint column+index growth, and forming-row fold COW.

use std::sync::Arc;
use volas_core::{
    host_memory, CellWrite, Column, CombineOp, DataFrame, Index, IndexKind, VolasError, MAX_ROWS,
};

fn shared_wide_frame(nrows: usize, ncols: usize) -> DataFrame {
    let base = Column::f64(vec![1.0; nrows]);
    let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let cols = vec![base; ncols];
    DataFrame::new(names, cols, None).unwrap()
}

#[test]
fn single_column_padding_admits_host_memory_in_append_and_admit_data_rows() {
    let huge_rows = usize::try_from(host_memory() / 8)
        .unwrap_or(MAX_ROWS - 2)
        .saturating_add(2)
        .min(MAX_ROWS - 1);
    let empty_cols = DataFrame::from_columns(vec![], vec![], huge_rows).unwrap();
    let mut target = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    let before = target.clone();

    let err = target.admit_data_rows(&empty_cols).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));

    let err = target.append(&empty_cols).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));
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

    let err = target.append(&incoming).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert!(target.equals(&before));
    assert!(Arc::ptr_eq(target.index(), before.index()));
}

#[test]
fn append_and_replace_admit_cumulative_cross_column_growth_against_host_memory() {
    let nrows = 1_000_000usize;
    let ncols = usize::try_from(u128::from(host_memory()) / ((nrows as u128) * 8)).unwrap() + 2;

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
    let err = empty_target.append(&tail).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert!(empty_target.equals(&before));
    assert!(Arc::ptr_eq(empty_target.index(), before.index()));

    // 2. Shared wide frame + 1-row append COW.
    let mut wide = tail.clone();
    let one = DataFrame::new(
        wide.names().to_vec(),
        vec![Column::f64(vec![2.0]); ncols],
        None,
    )
    .unwrap();
    let err = wide.append(&one).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert_eq!(wide.height(), nrows);

    // 3. Shared wide frame + 1-row same-label replacement COW (both append and replace_last_row).
    let same_label = DataFrame::new(
        wide.names().to_vec(),
        vec![Column::f64(vec![3.0]); ncols],
        Some(Index::new(None, IndexKind::Int64(vec![(nrows - 1) as i64].into())).unwrap()),
    )
    .unwrap();
    let err = wide.append(&same_label).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert_eq!(wide.column("c0").unwrap().get_f64(nrows - 1), 1.0);

    let err = wide.replace_last_row(&one, 0).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert_eq!(wide.column("c0").unwrap().get_f64(nrows - 1), 1.0);

    // 4. Shared wide frame forming-row fold / write_folded_row / refold_forming_row COW.
    let ops: Vec<(usize, usize, CombineOp)> = (0..ncols).map(|i| (i, i, CombineOp::Sum)).collect();
    let seed = wide.slice_data(nrows - 1, nrows).unwrap();
    let layout = volas_core::FoldLayout::new(&seed, |_| CombineOp::Sum, Default::default()).unwrap();
    let mut fold = layout.seed_checkpoint(&seed, &[0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let err = wide.check_forming_fold(nrows - 1, &one, 0, &ops, Default::default(), &mut fold).unwrap().land().unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert_eq!(wide.column("c0").unwrap().get_f64(nrows - 1), 1.0);

    let err = wide.check_folded_row(&one, &ops).unwrap().land().unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert_eq!(wide.column("c0").unwrap().get_f64(nrows - 1), 1.0);

    let err = wide.check_refold_forming_row(nrows - 1, &one, &ops, Default::default()).unwrap().land().unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert_eq!(wide.column("c0").unwrap().get_f64(nrows - 1), 1.0);

    // 5. Cell writes on dense nullable shared wide frame account for COW + validity bitmap bytes.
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
    let err = wide_i64.check_writes(writes).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(m) if m.contains("physical memory")), "{err:?}");
    assert!(wide_i64.column("i0").unwrap().is_valid(0));
}

#[test]
fn empty_append_multi_write_scatter_and_keep_fold_edge_cases() {
    // Empty scatter positions leave the column unchanged.
    let mut col = Column::i64(vec![1, 2, 3]);
    col.scatter(&[], &Column::i64(vec![9])).unwrap();
    assert_eq!(col.as_i64().unwrap(), &[1, 2, 3]);

    // Dense string cell write introducing NA and duplicate fixed-width column writes in one batch.
    let mut df = DataFrame::new(
        vec!["i".into(), "s".into()],
        vec![Column::i64(vec![10, 20, 30]), Column::str(vec!["a".into(), "b".into(), "c".into()])],
        None,
    )
    .unwrap();
    df.check_writes(vec![
        CellWrite { col: 0, rows: vec![2], values: Column::i64(vec![99]) },
        CellWrite { col: 0, rows: vec![0], values: Column::i64_from_options([None]) },
        CellWrite { col: 1, rows: vec![1], values: Column::str_from_options([None]) },
    ])
    .unwrap()
    .land();
    assert!(!df.column("i").unwrap().is_valid(0));
    assert_eq!(df.column("i").unwrap().as_i64().unwrap()[2], 99);
    assert!(!df.column("s").unwrap().is_valid(1));

    // Forming-row fold with CombineOp::Keep on a string column keeps the first value.
    let mut str_df = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["keep".into()])], None).unwrap();
    let incoming = DataFrame::new(vec!["s".into()], vec![Column::str(vec!["ignored".into()])], None).unwrap();
    let layout = volas_core::FoldLayout::new(&str_df, |_| CombineOp::Keep, Default::default()).unwrap();
    let mut fold = layout.seed_checkpoint(&str_df, &[0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    str_df
        .check_forming_fold(0, &incoming, 0, &[(0, 0, CombineOp::Keep)], Default::default(), &mut fold)
        .unwrap()
        .land()
        .unwrap();
    assert_eq!(str_df.column("s").unwrap().str_at(0).unwrap(), "keep");

    // Empty Range, empty Int64, Range append_new, and empty Datetime / Str index extensions.
    let mut range_df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    let empty_range = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], None).unwrap();
    range_df.append(&empty_range).unwrap();
    assert_eq!(range_df.height(), 1);
    let mut neg_range = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.0])],
        Some(Index::new(None, IndexKind::Range { start: -1, len: 1 }).unwrap()),
    )
    .unwrap();
    let more_range = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    neg_range.append_new(&more_range).unwrap();
    assert_eq!(neg_range.height(), 2);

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
    int_df.append(&empty_int).unwrap();
    assert_eq!(int_df.height(), 1);

    let mut dt = Index::new(None, IndexKind::Datetime(vec![1].into(), volas_core::Tz::Utc)).unwrap();
    let empty_dt = Index::new(None, IndexKind::Datetime(vec![].into(), volas_core::Tz::Utc)).unwrap();
    dt.extend(&empty_dt).unwrap();
    assert_eq!(dt.len(), 1);

    let mut strs = Index::new(None, IndexKind::Str(["a"].into_iter().collect())).unwrap();
    let empty_strs = Index::new(None, IndexKind::Str(Vec::<String>::new().into())).unwrap();
    strs.extend(&empty_strs).unwrap();
    assert_eq!(strs.len(), 1);
}
