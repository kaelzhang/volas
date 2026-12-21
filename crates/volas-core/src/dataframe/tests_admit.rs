//! Rows entering a frame (`admit` / `append` / `replace_last_row` / the forming-row
//! folds): a row appended under the last row's label replaces it, cell by cell, for
//! every dtype; every rejected row set leaves the frame exactly as it was.

use crate::dataframe::replacement_row::append_replacement;

use super::*;
use crate::tz::Tz;
use crate::{Column, DType, Index};

fn every_dtype(n: usize, at: i64) -> DataFrame {
    let f = |k: usize| (k as i64 + at) as f64;
    DataFrame::new(
        ["f64", "f32", "i64", "i32", "bool", "str", "dt"]
            .map(String::from)
            .to_vec(),
        vec![
            Column::f64((0..n).map(f).collect()),
            Column::f32((0..n).map(|k| f(k) as f32).collect()),
            Column::i64((0..n).map(|k| k as i64 + at).collect()),
            Column::i32((0..n).map(|k| (k as i64 + at) as i32).collect()),
            Column::bool((0..n).map(|k| k % 2 == 0).collect()),
            Column::str((0..n).map(|k| format!("s{}", k as i64 + at)).collect()),
            Column::datetime((0..n).map(|k| k as i64 + at).collect()).unwrap(),
        ],
        Some(Index::new(None, crate::IndexKind::Int64((0..n as i64).map(|k| 10 * k).collect())).unwrap()),
    )
    .unwrap()
}

/// Everything a rejected mutation must leave as it was.
fn snapshot(df: &DataFrame) -> (Vec<String>, String, Index, usize) {
    (
        df.names().to_vec(),
        format!("{:?}", df.columns()),
        (**df.index()).clone(),
        df.height(),
    )
}

fn frame(names: &[&str], cols: Vec<Column>, index: Index) -> DataFrame {
    DataFrame::new(
        names.iter().map(|s| s.to_string()).collect(),
        cols,
        Some(index),
    )
    .unwrap()
}

#[test]
fn every_dtype_replaces_its_last_cell() {
    let mut df = every_dtype(3, 0);
    let src = every_dtype(1, 100);
    append_replacement(&mut df, &src, 0).unwrap();
    assert_eq!(df.height(), 3);
    for (name, col) in df.names().iter().zip(df.columns()) {
        let want = &src.columns()[src.column_pos(name).unwrap()];
        assert!(col.slice_in_budget(2, 3, &mut crate::MemoryBudget::tracked()).unwrap().equals(want), "{name}");
    }
    // the rows before are untouched
    assert!(df
        .column("str")
        .unwrap()
        .slice_in_budget(0, 2, &mut crate::MemoryBudget::tracked())
        .unwrap()
        .equals(&Column::str(vec!["s0".into(), "s1".into()])));
}

#[test]
fn a_missing_column_becomes_missing_and_a_mistyped_one_is_rejected_whole() {
    let mut df = every_dtype(2, 0);
    let src = DataFrame::new(vec!["f64".into()], vec![Column::f64(vec![7.0])], None).unwrap();
    append_replacement(&mut df, &src, 0).unwrap();
    assert_eq!(df.column("f64").unwrap().get_f64(1), 7.0);
    for name in ["f32", "i64", "i32", "bool", "str", "dt"] {
        assert!(!df.column(name).unwrap().is_valid(1), "{name}");
        assert!(df.column(name).unwrap().is_valid(0), "{name}");
    }
    // a value of another dtype converts losslessly (as an append does); a lossy one
    // raises before the first write, even when a column before it fits
    let before = snapshot(&df);
    let bad = DataFrame::new(
        vec!["f64".into(), "i64".into()],
        vec![Column::f64(vec![9.0]), Column::f64(vec![2.5])],
        None,
    )
    .unwrap();
    let err = append_replacement(&mut df, &bad, 0).unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "{err}");
    assert_eq!(snapshot(&df), before);
}

#[test]
fn replacing_needs_a_last_row_and_a_source_row() {
    let mut empty = every_dtype(0, 0);
    let src = every_dtype(1, 0);
    assert!(append_replacement(&mut empty, &src, 0).is_err());
    let mut df = every_dtype(2, 0);
    assert!(append_replacement(&mut df, &src, 1).is_err());
    // The column-level primitive still accepts an explicit source position.
    let mut budget = crate::MemoryBudget::tracked();
    let source = Column::f64(vec![1.0]);
    let mut col = Column::f64(vec![]);
    assert!(matches!(col.set_last_from_in_budget(&source, 0, &mut budget), Err(VolasError::Shape(_))));
    col.set_last_na().unwrap(); // no-op

    let unchanged = Column::f64(vec![-0.0, 2.0]);
    let mut col = unchanged.clone();
    for row in [source.len(), source.len() + 1, usize::MAX] {
        assert!(matches!(col.set_last_from_in_budget(&source, row, &mut budget), Err(VolasError::Index(_))));
        assert_eq!(col, unchanged);
    }
    // another dtype converts losslessly (as an append does); a lossy value raises
    let mut f = Column::f64(vec![1.0]);
    f.set_last_from_in_budget(&Column::i64(vec![7]), 0, &mut budget).unwrap();
    assert_eq!(f, Column::f64(vec![7.0]));
    let mut i = Column::i64(vec![1]);
    let err = i.set_last_from_in_budget(&Column::f64(vec![1.5]), 0, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::PrecisionLoss(_)), "{err}");
    assert_eq!(i, Column::i64(vec![1]), "unchanged");
    let mut s = crate::strbuf::StrBuffer::from_vec(vec![]);
    s.set_last("x"); // no-op
    assert_eq!(s.len(), 0);
}

#[test]
fn set_last_na_marks_each_dtype_missing() {
    let mut df = every_dtype(2, 0);
    for col in [0, 1, 6] {
        let mut c = df.columns()[col].clone();
        c.set_last_na().unwrap();
        assert!(!c.is_valid(1) || c.get_f64(1).is_nan(), "{col}");
    }
    let src = DataFrame::new(vec!["other".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    append_replacement(&mut df, &src, 0).unwrap();
    assert!(!df.column("f64").unwrap().is_valid(1));
    assert!(!df.column("f32").unwrap().is_valid(1));
    assert!(!df.column("dt").unwrap().is_valid(1));
    assert_eq!(df.column("dt").unwrap().dtype(), DType::Datetime);
}

fn labelled(labels: Index, v: f64) -> DataFrame {
    let n = labels.len();
    DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![v; n])],
        Some(labels),
    )
    .unwrap()
}

fn append_df(df: &mut DataFrame, rows: &DataFrame) -> Result<()> {
    df.append_in_window(rows, 0, 0, &mut crate::MemoryBudget::tracked())
}

#[test]
fn string_labels_follow_the_same_rule() {
    let mut df = labelled(Index::new(None, crate::IndexKind::Str(["b", "d"].into_iter().collect())).unwrap(), 1.0);
    append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Str(["d"].into_iter().collect())).unwrap(), 2.0))
        .unwrap();
    assert_eq!((df.height(), df.column("x").unwrap().get_f64(1)), (2, 2.0));
    // a label before the last that no row has is appended; one an earlier row has raises
    append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Str(["c"].into_iter().collect())).unwrap(), 3.0))
        .unwrap();
    assert_eq!(df.height(), 3);
    let err = append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Str(["b"].into_iter().collect())).unwrap(), 4.0))
        .unwrap_err();
    assert!(err.to_string().contains("\"b\""), "{err}");
    // a batch whose row precedes the one before it without repeating a label is appended
    append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Str(["z", "y"].into_iter().collect())).unwrap(), 5.0))
        .unwrap();
    assert_eq!(df.height(), 5);
}

#[test]
fn a_datetime_index_only_increases() {
    let mut df = labelled(Index::new(None, crate::IndexKind::Datetime(vec![10, 20].into(), Tz::Naive)).unwrap(), 1.0);
    assert!(Index::new(None, crate::IndexKind::Datetime(vec![50, 45].into(), Tz::Naive)).is_err());
    assert!(Index::new(None, crate::IndexKind::Datetime(vec![20, 30, 30, 40].into(), Tz::Naive)).is_err());
    let batch = labelled(Index::new(None, crate::IndexKind::Datetime(vec![20, 30, 40].into(), Tz::Naive)).unwrap(), 2.0);
    append_df(&mut df, &batch).unwrap();
    assert_eq!(df.height(), 4); // 20 replaced, 30 appended then replaced, 40 appended
                                // earlier than the last: an error, a new label or not, single or in a batch
    for labels in [vec![15], vec![20]] {
        let err = append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Datetime(labels.into(), Tz::Naive)).unwrap(), 3.0))
            .unwrap_err();
        assert!(err.to_string().contains("only increases"), "{err}");
        assert_eq!(df.height(), 4);
    }
}

#[test]
fn integer_batches_replace_and_raise_atomically() {
    let mut df = labelled(Index::new(None, crate::IndexKind::Int64(vec![10, 20].into())).unwrap(), 1.0);
    assert!(Index::new(None, crate::IndexKind::Int64(vec![20, 30, 30, 25].into())).is_err());
    let batch = labelled(Index::new(None, crate::IndexKind::Int64(vec![20, 30, 25].into())).unwrap(), 2.0);
    append_df(&mut df, &batch).unwrap();
    assert_eq!(df.height(), 4); // 20 replaced, 30 appended then replaced, 25 appended
    let before = df.height();
    let bad = labelled(Index::new(None, crate::IndexKind::Int64(vec![40, 10].into())).unwrap(), 3.0);
    let err = append_df(&mut df, &bad).unwrap_err();
    assert!(err.to_string().contains("10"), "{err}");
    assert_eq!(df.height(), before);
    // after a smaller label, a label above the last can still be an earlier row's:
    // the index stays unique, singly and in a batch
    append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Int64(vec![5].into())).unwrap(), 4.0)).unwrap(); // [10, 20, 30, 25, 5]
    for labels in [vec![20], vec![7, 30]] {
        let err = append_df(&mut df, &labelled(Index::new(None, crate::IndexKind::Int64(labels.into())).unwrap(), 5.0)).unwrap_err();
        assert!(err.to_string().contains("earlier row"), "{err}");
        assert_eq!(df.height(), before + 1);
    }
    // an empty frame takes the rows as they come; a mismatched label kind never compares
    let mut empty = labelled(Index::new(None, crate::IndexKind::Int64(vec![].into())).unwrap(), 0.0);
    append_df(&mut empty, &labelled(Index::new(None, crate::IndexKind::Int64(vec![5].into())).unwrap(), 1.0)).unwrap();
    assert_eq!(empty.height(), 1);
    let wrong = labelled(Index::new(None, crate::IndexKind::Str(["a"].into_iter().collect())).unwrap(), 1.0);
    assert!(append_df(&mut empty, &wrong).is_err());
}

#[test]
fn a_rejected_column_leaves_every_column_and_the_index_as_they_were() {
    // the last column cannot take the value: nothing before it may grow
    let mut df = every_dtype(2, 0);
    let before = snapshot(&df);
    let mut bad = every_dtype(1, 5);
    bad.set_column_in_budget("dt", Column::i64(vec![1]), &mut crate::MemoryBudget::tracked()).unwrap();
    let bad = DataFrame::new(
        bad.names().to_vec(),
        bad.columns().to_vec(),
        Some(Index::new(None, crate::IndexKind::Int64(vec![99].into())).unwrap()),
    )
    .unwrap();
    let err = append_df(&mut df, &bad).unwrap_err();
    assert!(err.to_string().contains("column \"dt\""), "{err}");
    assert_eq!(snapshot(&df), before);
    // a lossy value raises, a lossless one of another dtype is converted
    let lossy = frame(
        &["i64"],
        vec![Column::f64(vec![2.5])],
        Index::new(None, crate::IndexKind::Int64(vec![99].into())).unwrap(),
    );
    assert!(matches!(append_df(&mut df, &lossy), Err(VolasError::PrecisionLoss(_))));
    let big = frame(
        &["i32"],
        vec![Column::i64(vec![1 << 40])],
        Index::new(None, crate::IndexKind::Int64(vec![99].into())).unwrap(),
    );
    assert!(matches!(append_df(&mut df, &big), Err(VolasError::Overflow(_))));
    assert_eq!(snapshot(&df), before);
    let exact = frame(
        &["i64", "f64"],
        vec![Column::f64(vec![3.0]), Column::i64(vec![4])],
        Index::new(None, crate::IndexKind::Int64(vec![99].into())).unwrap(),
    );
    append_df(&mut df, &exact).unwrap();
    assert_eq!(
        (
            df.column("i64").unwrap().get_i64(2),
            df.column("f64").unwrap().get_f64(2)
        ),
        (3, 4.0)
    );
}

#[test]
fn a_rejected_index_leaves_the_columns_unchanged() {
    // the index check runs before any column grows
    let mut df = frame(
        &["x"],
        vec![Column::f64(vec![1.0, 2.0])],
        Index::new(None, crate::IndexKind::Datetime(vec![1, 2].into(), Tz::Utc)).unwrap(),
    );
    let before = snapshot(&df);
    for bad in [
        labelled(Index::new(None, crate::IndexKind::Str(["x"].into_iter().collect())).unwrap(), 3.0),
        labelled(Index::new(None, crate::IndexKind::Range { start: 0, len: 1 }).unwrap(), 3.0),
        labelled(Index::new(None, crate::IndexKind::Int64(vec![3].into())).unwrap(), 3.0),
        labelled(Index::new(None, crate::IndexKind::Datetime(vec![3].into(), Tz::Naive)).unwrap(), 3.0),

        labelled(Index::new(None, crate::IndexKind::Range { start: 0, len: 0 }).unwrap(), 3.0), // zero rows, but still the wrong kind
    ] {
        assert!(append_df(&mut df, &bad).is_err());
        assert_eq!(snapshot(&df), before);
    }
    // the same-label replacement checks the index kind too
    let mut ints = labelled(Index::new(None, crate::IndexKind::Int64(vec![1, 2, 3].into())).unwrap(), 1.0);
    let before = snapshot(&ints);
    assert!(append_df(&mut ints, &labelled(Index::new(None, crate::IndexKind::Datetime(vec![3].into(), Tz::Naive)).unwrap(), 9.0))
        .is_err());
    assert_eq!(snapshot(&ints), before);
    let mut naive = labelled(Index::new(None, crate::IndexKind::Datetime(vec![1, 2].into(), Tz::Naive)).unwrap(), 1.0);
    assert!(append_df(&mut naive, &labelled(Index::new(None, crate::IndexKind::Datetime(vec![2].into(), Tz::Utc)).unwrap(), 9.0))
        .is_err());
    assert_eq!(naive.column("x").unwrap().get_f64(1), 1.0);
    // unlabelled rows continue the labels, never onto an existing one
    let mut unsorted = labelled(Index::new(None, crate::IndexKind::Int64(vec![1, 0].into())).unwrap(), 1.0);
    let err = append_df(&mut unsorted, &labelled(Index::new(None, crate::IndexKind::Range { start: 0, len: 1 }).unwrap(), 2.0))
        .unwrap_err();
    assert!(matches!(err, VolasError::DuplicateIndexLabel { ref label, position: 0 } if label == "1"), "{err}");
    assert_eq!(unsorted.height(), 2);
    // an empty positional frame is still positional: timestamps are another index kind
    let mut empty = labelled(Index::new(None, crate::IndexKind::Range { start: 0, len: 0 }).unwrap(), 0.0);
    assert!(append_df(&mut empty, &labelled(Index::new(None, crate::IndexKind::Datetime(vec![5].into(), Tz::Utc)).unwrap(), 1.0))
        .is_err());
    assert_eq!(empty.height(), 0);
}

#[test]
fn a_rejected_batch_writes_no_row() {
    // [last label, new label] where the second row's value is lossy: the replacement of
    // the first row must not have happened either
    let mut df = frame(
        &["s", "x"],
        vec![
            Column::str(vec!["a".into(), "b".into()]),
            Column::f64(vec![1.0, 2.0]),
        ],
        Index::new(None, crate::IndexKind::Int64(vec![1, 2].into())).unwrap(),
    );
    let before = snapshot(&df);
    let batch = frame(
        &["s", "x"],
        vec![Column::i64(vec![7, 8]), Column::f64(vec![9.0, 10.0])],
        Index::new(None, crate::IndexKind::Int64(vec![2, 3].into())).unwrap(),
    );
    assert!(append_df(&mut df, &batch).is_err());
    assert_eq!(snapshot(&df), before);
}

#[test]
fn an_extra_column_is_rejected() {
    let mut df = labelled(Index::new(None, crate::IndexKind::Range { start: 0, len: 1 }).unwrap(), 1.0);
    let err = append_df(&mut df, &frame(
            &["y"],
            vec![Column::f64(vec![2.0])],
            Index::new(None, crate::IndexKind::Range { start: 0, len: 1 }).unwrap(),
        ))
        .unwrap_err();
    assert!(
        err.to_string().contains("\"y\" is not in the target frame"),
        "{err}"
    );
}

#[test]
fn a_new_row_never_replaces_or_precedes_the_last() {
    let mut df = labelled(Index::new(None, crate::IndexKind::Datetime(vec![10, 20].into(), Tz::Utc)).unwrap(), 1.0);
    let before = snapshot(&df);
    let mut budget = crate::MemoryBudget::tracked();
    for label in [20, 15] {
        let err = df
            .append_new_with_budget(
                &labelled(Index::new(None, crate::IndexKind::Datetime(vec![label].into(), Tz::Utc)).unwrap(), 9.0),
                &mut budget,
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("does not follow the last row"),
            "{err}"
        );
        assert_eq!(snapshot(&df), before);
    }
    assert!(Index::new(None, crate::IndexKind::Datetime(vec![30, 30].into(), Tz::Utc)).is_err());
    df.append_new_with_budget(
        &labelled(Index::new(None, crate::IndexKind::Datetime(vec![30, 40].into(), Tz::Utc)).unwrap(), 9.0),
        &mut budget,
    )
    .unwrap();
    assert_eq!(df.height(), 4);
    let mut empty = labelled(Index::new(None, crate::IndexKind::Datetime(vec![].into(), Tz::Utc)).unwrap(), 0.0);
    empty
        .append_new_with_budget(
            &labelled(Index::new(None, crate::IndexKind::Datetime(vec![5].into(), Tz::Utc)).unwrap(), 1.0),
            &mut budget,
        )
        .unwrap();
    assert_eq!(empty.height(), 1);
}

#[test]
fn zero_rows_pad_the_columns_they_lack_with_canonical_empty_columns() {
    // An empty row set naming only some columns: every column it lacks is padded
    // with no cell, so no padded column may claim a missing value.
    let target = every_dtype(2, 0);
    let rows = DataFrame::new(
        vec!["f64".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, crate::IndexKind::Int64(Vec::new().into())).unwrap()),
    )
    .unwrap();
    let admitted = target.admit_data_rows_in_budget(&rows, &mut crate::MemoryBudget::tracked()).unwrap();
    assert_eq!(admitted.names(), target.names());
    for (name, col) in admitted.names().iter().zip(admitted.columns()) {
        assert_eq!(col.len(), 0, "{name}");
        assert!(!col.has_missing(), "{name}: an empty column has no missing value");
        assert_eq!(col, &Column::na_of_in_budget(col.dtype(), 0, &mut crate::MemoryBudget::tracked()).unwrap(), "{name}");
    }
}

#[test]
fn cross_dtype_append_releases_transient_conversion_from_budget() {
    let owner = crate::Buffer::<f64>::VEC_OWNER_BYTES as u128;
    // Column::append_in_budget: peak covers converted + growth, committed drops back to retained.
    let mut col = Column::f64(vec![]);
    let mut budget = crate::MemoryBudget::with_cap(28_000 + 3 * owner as u64);
    col.append_in_budget(&Column::i64(vec![1; 1000]), &mut budget).unwrap();
    assert_eq!(budget.ledger().committed(), 8_000 + owner);
    col.append_in_budget(&Column::i64(vec![2; 500]), &mut budget).unwrap();
    assert_eq!(col.len(), 1500);
    drop(col);
    assert_eq!(budget.ledger().committed(), 0);

    // DataFrame::append_in_window: committed must not retain dropped converted column.
    use crate::materialization::{
        AdmissionsLayout, AllocLayout, BufferLayout, LedgerEntryLayout, ServingLeasesLayout,
        VecLayout,
    };
    let mut df = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], None).unwrap();
    let first_rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1; 1000])], None).unwrap();
    let second_rows = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![2; 500])], None).unwrap();
    let col_500 = BufferLayout::<f64>::new(500).exact_bytes().unwrap();
    let col_1000 = BufferLayout::<f64>::new(1000).exact_bytes().unwrap();
    let col_2000 = BufferLayout::<f64>::new(2000).exact_bytes().unwrap();
    let cols_dir = VecLayout::<Column>::new(1).exact_bytes().unwrap();
    let staged_dir = VecLayout::<(usize, Column)>::new(1).exact_bytes().unwrap();
    let schema_bytes = DataFrame::schema_storage_bytes(1, 1);
    let shared_index = crate::index::SharedIndex::BYTES;
    let book_retained = AdmissionsLayout::new().exact_bytes().unwrap()
        + LedgerEntryLayout::new().exact_bytes().unwrap();
    // Converted frame owns its 1-column Vec + f64 Buffer on the serving ledger and
    // leases 4 foreign owners (names_vec, names, directory, SharedIndex).
    let converted_second_bytes = cols_dir
        + col_500
        + schema_bytes
        + shared_index
        + 4 * book_retained
        + ServingLeasesLayout::new(4).exact_bytes().unwrap();
    let exact_df_cap = col_1000 + converted_second_bytes + col_2000 + staged_dir;
    let mut df_budget = crate::MemoryBudget::with_cap(exact_df_cap as u64);
    df.append_in_window(&first_rows, 0, 0, &mut df_budget).unwrap();
    assert_eq!(df_budget.ledger().committed(), col_1000);
    df.append_in_window(&second_rows, 0, 0, &mut df_budget).unwrap();
    assert_eq!(df.height(), 1500);
    assert_eq!(df_budget.ledger().committed(), col_2000);
    drop(df);
    assert_eq!(df_budget.ledger().committed(), 0);

    // DataFrame::append_new_with_budget: committed must not retain dropped converted column.
    let mut df_new = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![])],
        Some(Index::new(None, crate::IndexKind::Int64(Vec::new().into())).unwrap()),
    ).unwrap();
    let new1 = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![1; 1000])],
        Some(Index::new(None, crate::IndexKind::Int64((0..1000).collect::<Vec<i64>>().into())).unwrap()),
    ).unwrap();
    let new2 = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![2; 500])],
        Some(Index::new(None, crate::IndexKind::Int64((1000..1500).collect::<Vec<i64>>().into())).unwrap()),
    ).unwrap();
    let idx_500 = BufferLayout::<i64>::new(500).exact_bytes().unwrap();
    let idx_1000 = BufferLayout::<i64>::new(1000).exact_bytes().unwrap();
    let idx_2000 = BufferLayout::<i64>::new(2000).exact_bytes().unwrap();
    let retained_1000 = col_1000 + idx_1000 + shared_index;
    let retained_2000 = col_2000 + idx_2000 + shared_index;
    // Converted frame additionally leases the 500-row Int64 index buffer, which has
    // 2 foreign owners (`buffer owner` header + `buffer values` backing vec):
    // 6 foreign owners total (names_vec, names, directory, SharedIndex, buffer owner, buffer values).
    let converted_new2_bytes = cols_dir
        + col_500
        + schema_bytes
        + shared_index
        + idx_500
        + 6 * book_retained
        + ServingLeasesLayout::new(6).exact_bytes().unwrap();
    let exact_new_cap = retained_1000 + converted_new2_bytes + retained_2000 + staged_dir;
    let mut new_budget = crate::MemoryBudget::with_cap(exact_new_cap as u64);
    df_new.append_new_with_budget(&new1, &mut new_budget).unwrap();
    assert_eq!(new_budget.ledger().committed(), retained_1000);
    df_new.append_new_with_budget(&new2, &mut new_budget).unwrap();
    assert_eq!(df_new.height(), 1500);
    assert_eq!(new_budget.ledger().committed(), retained_2000);
    drop(df_new);
    assert_eq!(new_budget.ledger().committed(), 0);
}
