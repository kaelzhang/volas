//! Columnar fold, last-row replacement, range step, and timed-append admission tests.

#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[allow(dead_code)]
#[path = "support/allocation.rs"]
mod allocation;

use volas_core::{
    Column, ColumnView, CombineOp, DType, DataFrame, Index, IndexKind, Label,
    MemoryBudget, ReductionOptions, RowGroups, Tz, VolasError, MAX_ROWS,
};

fn frame(values: Vec<f64>) -> DataFrame {
    let n = values.len();
    DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(values)],
        Some(Index::new(None, IndexKind::Datetime((0..n as i64).collect(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn independent_prefix_admission_retains_its_full_checks() {
    use volas_core::column::fold::ColumnFold;

    let target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![i64::MAX])], None).unwrap();
    let source = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut overflow = ColumnFold::<String>::new(
        DType::I64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &mut budget,
    )
    .unwrap();
    overflow
        .push(target.columns()[0].fold_value_at(0), &mut budget, |s, _| Ok(s.to_string()))
        .unwrap();
    overflow
        .push(source.columns()[0].fold_value_at(0), &mut budget, |s, _| Ok(s.to_string()))
        .unwrap();
    assert!(matches!(overflow.finish_in_budget(&budget), Err(VolasError::Overflow(_))));

    let mut restarted = ColumnFold::<String>::new(
        DType::I64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &mut budget,
    )
    .unwrap();
    restarted
        .push(source.columns()[0].fold_value_at(0), &mut budget, |s, _| Ok(s.to_string()))
        .unwrap();
    restarted.finish_in_budget(&budget).unwrap();

    let floats = frame(vec![1.]);
    let floats_next = frame(vec![2.]);
    let mut ffold = ColumnFold::<String>::new(
        DType::F64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &mut budget,
    )
    .unwrap();
    ffold
        .push(floats.columns()[0].fold_value_at(0), &mut budget, |s, _| Ok(s.to_string()))
        .unwrap();
    ffold
        .push(floats_next.columns()[0].fold_value_at(0), &mut budget, |s, _| Ok(s.to_string()))
        .unwrap();
    ffold.finish_in_budget(&budget).unwrap();
}

#[test]
fn range_step_rejects_capacity_before_publishing_the_index() {
    for (start, held, added, message) in [
        (0, MAX_ROWS, 1, "a frame holds at most"),
        (i64::MAX, 1, 1, "range index labels overflow int64"),
    ] {
        let mut target = DataFrame::new(
            vec![],
            vec![],
            Some(Index::new(None, IndexKind::Range { start, len: held }).unwrap()),
        )
        .unwrap();
        let rows = DataFrame::new(vec![], vec![], Some(Index::positional(added).unwrap())).unwrap();
        let index = target.index().clone();
        assert!(target
            .append(&rows)
            .unwrap_err()
            .to_string()
            .contains(message));
        assert_eq!(target.height(), held);
        assert_eq!(target.index(), &index);
        assert!(target
            .append_in_window(&rows, 0, 0, &mut volas_core::MemoryBudget::host_default())
            .unwrap_err()
            .to_string()
            .contains(message));
        assert_eq!(target.index(), &index);
    }
}

#[test]
fn virtual_range_replacement_needs_no_label_materialization() {
    let held = MAX_ROWS;
    let mut target = DataFrame::new(
        vec![],
        vec![],
        Some(
            Index::new(
                None,
                IndexKind::Range {
                    start: 0,
                    len: held,
                },
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let last = i64::try_from(held - 1).unwrap();
    let row = DataFrame::new(
        vec![],
        vec![],
        Some(Index::new(None, IndexKind::Int64(vec![last].into())).unwrap()),
    )
    .unwrap();
    let index = target.index().clone();
    target.append(&row).unwrap();
    assert_eq!(target.height(), held);
    assert!(target.index().ptr_eq(&index));
}

#[test]
fn checked_replacement_lands_converted_cells_once_and_keeps_missing_payloads() {
    let mut target = DataFrame::new(
        vec!["y".into(), "x".into(), "z".into()],
        vec![
            Column::f64(vec![1.]),
            Column::i64(vec![2]),
            Column::bool(vec![false]),
        ],
        Some(Index::new(None, IndexKind::Datetime(vec![17].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let source = DataFrame::new(
        vec!["extra".into(), "z".into(), "y".into(), "x".into()],
        vec![
            Column::str(vec!["a".into(), "b".into()]),
            Column::bool(vec![false, true]),
            Column::i64(vec![7, 8]),
            Column::f64(vec![3., 4.]),
        ],
        Some(
            Index::new(
                None,
                IndexKind::Str(vec!["a".to_string(), "b".into()].into()),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let index = target.index().clone();
    append_replacement(&mut target, &source, 1).unwrap();
    assert_eq!(target.columns()[0].get_f64(0), 8.);
    assert_eq!(target.columns()[1].as_i64().unwrap(), &[4]);
    assert_eq!(target.columns()[2].as_bool().unwrap(), &[true]);
    assert!(target.index().ptr_eq(&index));

    let before = target.clone();
    let bad = DataFrame::new(
        vec!["y".into(), "x".into()],
        vec![Column::i64(vec![9]), Column::f64(vec![4.5])],
        None,
    )
    .unwrap();
    assert!(append_replacement(&mut target, &bad, 0).is_err());
    assert!(target.equals(&before));

    let absent = DataFrame::new(vec!["extra".into()], vec![Column::i64(vec![0])], None).unwrap();
    append_replacement(&mut target, &absent, 0).unwrap();
    assert!(!target.columns()[0].is_valid(0));
    assert!(!target.columns()[1].is_valid(0));
    assert_eq!(target.columns()[1].as_i64().unwrap(), &[4]);
    assert!(!target.columns()[2].is_valid(0));
    assert_eq!(target.columns()[2].as_bool().unwrap(), &[true]);
    assert!(target.index().ptr_eq(&index));
}

#[test]
fn standalone_last_cell_admission_keeps_prefix_and_na_bits() {
    let mut target = Column::i64(vec![1, 2]);
    let source = Column::i64(vec![9]);
    target.set_last_from(&source, 0).unwrap();
    assert_eq!(target.as_i64().unwrap(), &[1, 9]);
    let before = target.clone();
    assert!(target.set_last_from(&source, 1).is_err());
    assert_eq!(target, before);
    assert!(Column::i64(vec![]).set_last_from(&source, 0).is_err());
    let missing = Column::na_of(DType::I64, 1).unwrap();
    target.set_last_from(&missing, 0).unwrap();
    assert!(target.is_valid(0));
    assert!(!target.is_valid(1));
    assert_eq!(target.as_i64().unwrap()[0], 1);
    assert_eq!(target.as_i64().unwrap()[1], missing.as_i64().unwrap()[0]);
}

#[test]
fn single_selection_keeps_its_empty_and_out_of_bounds_errors() {
    let column = Column::i64(vec![1]);
    let empty = column
        .reduce_selection(CombineOp::Keep, &[], Default::default())
        .unwrap();
    assert_eq!(empty, Column::i64_from_options([None]));
    assert!(matches!(
        column.reduce_selection(CombineOp::Keep, &[1], Default::default()),
        Err(VolasError::Index(error)) if error.contains("out of bounds")
    ));
}

#[test]
fn missing_string_fold_fits_only_offsets_and_validity() {
    // The "last" endpoint is missing whenever any input is absent. Its two
    // offsets and one bitmap word are the entire allocation.
    let col = Column::str_from_options([Some("masked payload".into()), None]);
    let groups = RowGroups::single(&[0, 1], 2).unwrap();
    assert!(groups
        .prefix(0)
        .reduce(&col, CombineOp::Keep)
        .unwrap()
        .is_empty());
    let groups = groups.prefix(1);
    let fold = groups
        .plan_fold(
            &col,
            CombineOp::Replace,
            ReductionOptions {
                skipna: false,
                ..Default::default()
            },
            0,
            0,
        )
        .unwrap();
    let mut budget = MemoryBudget::host_default();
    let output = fold.execute(&mut budget).unwrap();
    let ColumnView::Str(buf, _) = output.view() else {
        unreachable!()
    };
    assert!(buf.buffers().1.as_slice().is_empty());
    assert!(!output.is_valid(0));
}

#[test]
fn missing_string_endpoint_writes_empty_payload_not_first_cell() {
    let col =
        Column::str_from_options([Some("TOP_SECRET_PAYLOAD".into()), None, Some("ok".into())]);

    // Single-selection endpoint reduction (first & last)
    for op in [CombineOp::Keep, CombineOp::Replace] {
        let reduced = col
            .reduce_selection(
                op,
                &[0, 1],
                ReductionOptions {
                    skipna: false,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!reduced.is_valid(0));
        let ColumnView::Str(buf, _) = reduced.view() else {
            unreachable!()
        };
        assert_eq!(buf.buffers().1.as_slice(), b"");
    }

    // Grouped endpoint reduction with spare capacity (flat and nested group proofs)
    let groups = RowGroups::from_offsets(&[0, 1, 2], &[0, 2, 3], 3).unwrap();
    let nested_vecs = vec![vec![0, 1], vec![2]];
    let nested = RowGroups::new(&nested_vecs, 3).unwrap();
    for op in [CombineOp::Keep, CombineOp::Replace] {
        let fold = groups
            .plan_fold(
                &col,
                op,
                ReductionOptions {
                    skipna: false,
                    ..Default::default()
                },
                2,
                4,
            )
            .unwrap();
        let mut budget = MemoryBudget::host_default();
        let reduced = fold.execute(&mut budget).unwrap();
        assert!(!reduced.is_valid(0));
        assert!(reduced.is_valid(1));
        let ColumnView::Str(buf, _) = reduced.view() else {
            unreachable!()
        };
        assert_eq!(buf.buffers().1.as_slice(), b"ok");
        let mut nested_budget = MemoryBudget::host_default();
        let nested_out = nested
            .plan_fold(
                &col,
                op,
                ReductionOptions {
                    skipna: false,
                    ..Default::default()
                },
                2,
                4,
            )
            .unwrap()
            .execute(&mut nested_budget)
            .unwrap();
        assert!(nested_out.equals(&reduced));
        assert_eq!(nested_budget.committed(), budget.committed());
    }
    assert!(matches!(
        nested.plan_fold(
            &col,
            CombineOp::Keep,
            ReductionOptions {
                skipna: false,
                ..Default::default()
            },
            usize::MAX,
            0
        ),
        Err((0, VolasError::Overflow(_)))
    ));
}

#[test]
fn a_shared_timed_append_admits_index_and_values_against_one_budget() {
    let make = |ts, v| {
        let index = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![v])], Some(index)).unwrap()
    };
    let mut target = make(10, 3.0);
    let snapshot = target.clone();
    let incoming = make(20, 5.0);
    // Each shared buffer copies to a capacity of four eight-byte words.
    let mut tight = MemoryBudget::with_cap(Some(63));
    let rejected = target.append_new_with_budget(&incoming, &mut tight);
    assert!(matches!(
        rejected,
        Err(VolasError::Memory(ref m))
            if m.message == "cannot reserve 2 column growth: 64 bytes exceed the memory budget of 63 bytes"
    ));
    assert!(target.equals(&snapshot));
    assert_eq!(tight.committed(), 0);

    let mut probe_target = snapshot.clone();
    let mut probe = MemoryBudget::host_default();
    probe_target
        .append_new_with_budget(&incoming, &mut probe)
        .unwrap();
    let peak = probe.report().peak_committed_bytes;
    let committed = probe.committed();
    assert!(peak >= committed);
    drop(probe_target);
    assert_eq!(probe.committed(), 0);

    let mut just_short = MemoryBudget::with_cap(Some(u64::try_from(peak - 1).unwrap()));
    let short_err = target
        .append_new_with_budget(&incoming, &mut just_short)
        .unwrap_err();
    assert!(just_short.is_explicit_cap_refusal(&short_err));
    assert!(target.equals(&snapshot));
    assert_eq!(just_short.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(u64::try_from(peak).unwrap()));
    target
        .append_new_with_budget(&incoming, &mut exact)
        .unwrap();
    assert_eq!(exact.committed(), committed);
    let index_bytes = target.index().slice_bytes(0, target.index().len());
    let value_bytes = target.column("x").unwrap().storage_bytes();
    let alloc_bytes =
        target.index().allocated_bytes() + target.column("x").unwrap().allocated_bytes();
    assert!(exact.committed() >= index_bytes + value_bytes);
    assert!(exact.committed() >= alloc_bytes);

    let make_rows = |start: i64, count: usize| {
        let ts: Vec<i64> = (0..count).map(|i| start + i as i64).collect();
        let vals: Vec<f64> = (0..count).map(|i| i as f64).collect();
        let index = Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vals)], Some(index)).unwrap()
    };
    let k = 16usize;
    let mut base_target = snapshot.clone();
    let mut base_budget = MemoryBudget::host_default();
    base_target
        .append_new_with_budget(&make_rows(20, 3), &mut base_budget)
        .unwrap();
    let mut wider_target = snapshot.clone();
    let mut wider_budget = MemoryBudget::host_default();
    wider_target
        .append_new_with_budget(&make_rows(20, 3 + k), &mut wider_budget)
        .unwrap();
    let row_bytes =
        incoming.index().slice_bytes(0, 1) + incoming.column("x").unwrap().storage_bytes();
    assert_eq!(
        wider_budget.committed() - base_budget.committed(),
        k as u128 * row_bytes,
    );
    drop(base_target);
    drop(wider_target);
    assert_eq!(base_budget.committed(), 0);
    assert_eq!(wider_budget.committed(), 0);

    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[3.0, 5.0]);
    assert_eq!(target.index().label_at(1), Label::I64(20));
    assert_eq!(snapshot.column("x").unwrap().as_f64().unwrap(), &[3.0]);
    assert_eq!(snapshot.index().len(), 1);
    drop(target);
    assert_eq!(exact.committed(), 0);
}

#[test]
fn timed_append_releases_its_budget_when_column_growth_is_refused() {
    let make = |ts, v| {
        let index = Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![v])], Some(index)).unwrap()
    };
    let mut target = make(10, 3.0);
    let snapshot = target.clone();
    let incoming = make(20, 5.0);
    let mut budget = MemoryBudget::with_cap(Some(64));
    // The first four-word reservation belongs to the shared value column.
    let (result, fired) = allocation::refuse_next_layout(32, 8, || {
        target.append_new_with_budget(&incoming, &mut budget)
    });
    assert!(fired);
    assert!(
        matches!(
            &result,
            Err(VolasError::Memory(message))
                if message.message.contains("cannot reserve") && message.message.contains("column growth")
        ),
        "got {result:?}"
    );
    assert_eq!(budget.committed(), 0);
    assert!(target.equals(&snapshot));
    assert!(target.index().ptr_eq(snapshot.index()));
}

#[test]
fn count_uses_validity_for_native_values_in_batch_and_incremental_folds() {
    use volas_core::column::fold::{ColumnFold, FoldValue};
    use volas_core::{NanPolicy, Scalar};

    let options = ReductionOptions { skipna: false, min_count: 4, nan_policy: NanPolicy::Raise };
    let sources = [
        Column::f64_with(
            vec![f64::NAN, 0.0, f64::INFINITY, -0.0],
            volas_core::Validity::from_valid_iter(4, [true, false, true, true]).unwrap(),
        ).unwrap(),
        Column::bool_from_options([Some(false), None, Some(true), Some(false)]),
        Column::str_from_options([Some("".into()), None, Some("abc".into()), Some("".into())]),
    ];
    let mut budget = MemoryBudget::with_cap(Some(0));
    for source in sources {
        let result = source.reduce_selection(CombineOp::Count, &[0, 1, 2, 3], options).unwrap();
        assert_eq!(result.as_i64().unwrap(), [3]);
        let empty = source.reduce_selection(CombineOp::Count, &[], options).unwrap();
        assert_eq!(empty.as_i64().unwrap(), [0]);
        let mut fold = ColumnFold::<&str>::new(source.dtype(), CombineOp::Count, options, &mut budget).unwrap();
        for (row, expected) in [1, 1, 2, 3].into_iter().enumerate() {
            fold.push(source.fold_value_at(row), &mut budget, |text, _| Ok(text)).unwrap();
            assert!(matches!(
                fold.finish_in_budget(&budget).unwrap(),
                FoldValue::Number(Scalar::I64(count)) if count == expected
            ));
        }
    }
    assert_eq!(budget.committed(), 0);
}
