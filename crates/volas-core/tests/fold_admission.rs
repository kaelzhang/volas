//! Columnar fold, last-row replacement, range step, and timed-append admission tests.

#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[allow(dead_code)]
#[path = "support/allocation.rs"]
mod allocation;

use volas_core::materialization::{AllocLayout, BufferLayout, VecLayout};
use volas_core::{
    Column, ColumnView, CombineOp, DType, DataFrame, Index, IndexKind, Label,
    MemoryBudget, ReductionOptions, RowGroups, Tz, VolasError, MAX_ROWS,
};

fn buf_bytes<T: volas_core::Element>(n: usize) -> u128 {
    BufferLayout::<T>::new(n).exact_bytes().unwrap()
}

fn vec_bytes_of<T>(n: usize) -> u128 {
    VecLayout::<T>::new(n).exact_bytes().unwrap()
}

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
    let mut budget = MemoryBudget::tracked();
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
    assert!(matches!(overflow.finish_in_budget(&mut budget), Err(VolasError::Overflow(_))));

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
    restarted.finish_in_budget(&mut budget).unwrap();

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
    ffold.finish_in_budget(&mut budget).unwrap();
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
            .append_in_window(&rows, 0, 0, &mut MemoryBudget::tracked())
            .unwrap_err()
            .to_string()
            .contains(message));
        assert_eq!(target.height(), held);
        assert_eq!(target.index(), &index);
        assert!(target
            .append_in_window(&rows, 0, 0, &mut volas_core::MemoryBudget::tracked())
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
    target
        .append_in_window(&row, 0, 0, &mut MemoryBudget::tracked())
        .unwrap();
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
    let mut budget = MemoryBudget::tracked();
    target.set_last_from_in_budget(&source, 0, &mut budget).unwrap();
    assert_eq!(target.as_i64().unwrap(), &[1, 9]);
    let before = target.clone();
    assert!(target.set_last_from_in_budget(&source, 1, &mut budget).is_err());
    assert_eq!(target, before);
    assert!(Column::i64(vec![]).set_last_from_in_budget(&source, 0, &mut budget).is_err());
    let missing = Column::na_of_in_budget(DType::I64, 1, &mut budget).unwrap();
    target.set_last_from_in_budget(&missing, 0, &mut budget).unwrap();
    assert!(target.is_valid(0));
    assert!(!target.is_valid(1));
    assert_eq!(target.as_i64().unwrap()[0], 1);
    assert_eq!(target.as_i64().unwrap()[1], missing.as_i64().unwrap()[0]);
}

#[test]
fn single_selection_keeps_its_empty_and_out_of_bounds_errors() {
    let column = Column::i64(vec![1]);
    let mut budget = MemoryBudget::tracked();
    let empty = column
        .reduce_selection_in_budget(CombineOp::Keep, &[], Default::default(), &mut budget)
        .unwrap();
    assert_eq!(empty, Column::i64_from_options([None]));
    assert!(matches!(
        column.reduce_selection_in_budget(CombineOp::Keep, &[1], Default::default(), &mut budget),
        Err(VolasError::Index(error)) if error.contains("out of bounds")
    ));
}

#[test]
fn missing_string_fold_fits_only_offsets_and_validity() {
    // The "last" endpoint is missing whenever any input is absent. Its two
    // offsets and one bitmap word are the entire allocation.
    let mut budget = MemoryBudget::tracked();
    let col = Column::str_from_options_in_budget([Some("masked payload".into()), None], &mut budget).unwrap();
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
    let output = fold.execute(&mut budget).unwrap();
    let ColumnView::Str(buf, _) = output.view() else {
        unreachable!()
    };
    assert!(buf.buffers().1.as_slice().is_empty());
    assert!(!output.is_valid(0));
}

#[test]
fn missing_string_endpoint_writes_empty_payload_not_first_cell() {
    let mut budget = MemoryBudget::tracked();
    let col = Column::str_from_options_in_budget(
        [Some("TOP_SECRET_PAYLOAD".into()), None, Some("ok".into())],
        &mut budget,
    )
    .unwrap();

    // Single-selection endpoint reduction (first & last)
    for op in [CombineOp::Keep, CombineOp::Replace] {
        let reduced = col
            .reduce_selection_in_budget(
                op,
                &[0, 1],
                ReductionOptions {
                    skipna: false,
                    ..Default::default()
                },
                &mut budget,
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
        let budget_h = volas_core::BudgetLedgerHandle::tracked();
        let mut budget = budget_h.open_budget();
        let reduced = fold.execute(&mut budget).unwrap();
        assert!(!reduced.is_valid(0));
        assert!(reduced.is_valid(1));
        let ColumnView::Str(buf, _) = reduced.view() else {
            unreachable!()
        };
        assert_eq!(buf.buffers().1.as_slice(), b"ok");
        let nested_h = volas_core::BudgetLedgerHandle::tracked();
        let mut nested_budget = nested_h.open_budget();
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
        assert_eq!(nested_h.committed(), budget_h.committed());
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
    // Each shared buffer copies to a capacity of four eight-byte words plus its buffer owner.
    let needed = buf_bytes::<i64>(4) + buf_bytes::<f64>(4);
    let staged_dir = vec_bytes_of::<(usize, Column)>(1);
    let shared_index = volas_core::index::SharedIndex::BYTES;
    let peak = needed + staged_dir + shared_index;
    let committed = needed + shared_index;

    let cap = needed - 1;
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(cap as u64);
    let mut tight = tight_h.open_budget();
    let rejected = target.append_new_with_budget(&incoming, &mut tight);
    let expected_msg = format!(
        "cannot reserve 2 column growth: {peak} bytes exceed the memory budget of {cap} bytes"
    );
    assert!(
        matches!(
            &rejected,
            Err(VolasError::Memory(f))
                if f.explicit_cap
                    && f.limit_bytes == cap
                    && f.requested_bytes == peak
                    && f.message == expected_msg
        ) && tight_h.is_explicit_cap_refusal(rejected.as_ref().unwrap_err()),
        "got {rejected:?}"
    );
    assert!(target.equals(&snapshot));
    assert_eq!(tight_h.committed(), 0);

    let mut short_target = snapshot.clone();
    let just_short_h = volas_core::BudgetLedgerHandle::with_cap(u64::try_from(peak - 1).unwrap());
    let mut just_short = just_short_h.open_budget();
    let short_err = short_target
        .append_new_with_budget(&incoming, &mut just_short)
        .unwrap_err();
    assert!(just_short.is_explicit_cap_refusal(&short_err));
    assert!(short_target.equals(&snapshot));
    assert_eq!(just_short_h.committed(), 0);

    let exact_h = volas_core::BudgetLedgerHandle::with_cap(u64::try_from(peak).unwrap());
    let mut exact = exact_h.open_budget();
    target
        .append_new_with_budget(&incoming, &mut exact)
        .unwrap();
    assert_eq!(exact_h.committed(), committed);
    assert_eq!(exact_h.report().peak_committed_bytes, peak);
    let index_bytes = target.index().slice_bytes(0, target.index().len());
    let value_bytes = target.column("x").unwrap().storage_bytes();
    let alloc_bytes =
        target.index().allocated_bytes() + target.column("x").unwrap().allocated_bytes();
    assert!(exact_h.committed() >= index_bytes + value_bytes);
    assert!(exact_h.committed() >= alloc_bytes);

    let make_rows = |start: i64, count: usize| {
        let ts: Vec<i64> = (0..count).map(|i| start + i as i64).collect();
        let vals: Vec<f64> = (0..count).map(|i| i as f64).collect();
        let index = Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vals)], Some(index)).unwrap()
    };
    let k = 16usize;
    let mut base_target = snapshot.clone();
    let base_h = volas_core::BudgetLedgerHandle::tracked();
    let mut base_budget = base_h.open_budget();
    base_target
        .append_new_with_budget(&make_rows(20, 3), &mut base_budget)
        .unwrap();
    let mut wider_target = snapshot.clone();
    let wider_h = volas_core::BudgetLedgerHandle::tracked();
    let mut wider_budget = wider_h.open_budget();
    wider_target
        .append_new_with_budget(&make_rows(20, 3 + k), &mut wider_budget)
        .unwrap();
    let row_bytes =
        incoming.index().slice_bytes(0, 1) + incoming.column("x").unwrap().storage_bytes();
    assert_eq!(
        wider_h.committed() - base_h.committed(),
        k as u128 * row_bytes,
    );
    drop(base_target);
    drop(wider_target);
    assert_eq!(base_h.committed(), 0);
    assert_eq!(wider_h.committed(), 0);

    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[3.0, 5.0]);
    assert_eq!(target.index().label_at(1), Label::I64(20));
    assert_eq!(snapshot.column("x").unwrap().as_f64().unwrap(), &[3.0]);
    assert_eq!(snapshot.index().len(), 1);
    drop(target);
    assert_eq!(exact_h.committed(), 0);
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
    let needed = buf_bytes::<i64>(4) + buf_bytes::<f64>(4);
    let staged_dir = vec_bytes_of::<(usize, Column)>(1);
    let shared_index = volas_core::index::SharedIndex::BYTES;
    let budget_h = volas_core::BudgetLedgerHandle::with_cap((needed + staged_dir + shared_index) as u64);
    let mut budget = budget_h.open_budget();
    // The first four-word reservation belongs to the shared value column.
    let (result, fired) = allocation::refuse_next_layout(32, 8, || {
        target.append_new_with_budget(&incoming, &mut budget)
    });
    assert!(fired);
    assert!(
        matches!(
            &result,
            Err(VolasError::Memory(f))
                if !f.explicit_cap
                    && f.message.contains("cannot reserve")
                    && f.message.contains("column growth")
        ),
        "got {result:?}"
    );
    assert_eq!(budget_h.committed(), 0);
    assert!(target.equals(&snapshot));
    assert!(target.index().ptr_eq(snapshot.index()));
}

#[test]
fn count_uses_validity_for_native_values_in_batch_and_incremental_folds() {
    use volas_core::column::fold::{ColumnFold, FoldValue};
    use volas_core::{NanPolicy, Scalar};

    let options = ReductionOptions { skipna: false, min_count: 4, nan_policy: NanPolicy::Raise };
    let mut build_budget = MemoryBudget::tracked();
    let sources = [
        Column::f64_with(
            vec![f64::NAN, 0.0, f64::INFINITY, -0.0],
            volas_core::Validity::from_valid_iter(4, [true, false, true, true]).unwrap(),
        ).unwrap(),
        Column::bool_from_options([Some(false), None, Some(true), Some(false)]),
        Column::str_from_options_in_budget(
            [Some("".into()), None, Some("abc".into()), Some("".into())],
            &mut build_budget,
        )
        .unwrap(),
    ];
    let budget_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut budget = budget_h.open_budget();
    for source in sources {
        let result = source
            .reduce_selection_in_budget(CombineOp::Count, &[0, 1, 2, 3], options, &mut build_budget)
            .unwrap();
        assert_eq!(result.as_i64().unwrap(), [3]);
        let empty = source
            .reduce_selection_in_budget(CombineOp::Count, &[], options, &mut build_budget)
            .unwrap();
        assert_eq!(empty.as_i64().unwrap(), [0]);
        let mut fold = ColumnFold::<&str>::new(source.dtype(), CombineOp::Count, options, &mut budget).unwrap();
        for (row, expected) in [1, 1, 2, 3].into_iter().enumerate() {
            fold.push(source.fold_value_at(row), &mut budget, |text, _| Ok(text)).unwrap();
            assert!(matches!(
                fold.finish_in_budget(&mut budget).unwrap(),
                FoldValue::Number(Scalar::I64(count)) if count == expected
            ));
        }
    }
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn fold_plan_execute_in_funds_from_passed_sink_and_reclaims_on_drop() {
    use volas_core::column::fold::ColumnFold;

    let f64_col = Column::f64(vec![1.5, 2.5, 3.0, 4.0]);
    let str_col = Column::str(vec![
        "alpha".into(),
        "beta".into(),
        "gamma".into(),
        "delta".into(),
    ]);
    let groups = RowGroups::from_offsets(&[0, 1, 2, 3], &[0, 2, 4], 4).unwrap();

    // Capped sink refuses both numeric and UTF-8 fold execution.
    let cap_h = volas_core::BudgetLedgerHandle::with_cap(8);
    let mut cap_budget = cap_h.open_budget();
    {
        let mut scope = cap_budget.scope();
        let mut sink = scope.sink("fold execute_in cap");
        let f64_err = groups
            .plan_fold(&f64_col, CombineOp::Sum, ReductionOptions::default(), 0, 0)
            .unwrap()
            .execute_in(&mut sink)
            .unwrap_err()
            .1;
        assert!(cap_h.is_explicit_cap_refusal(&f64_err), "got {f64_err:?}");

        let str_err = groups
            .plan_fold(&str_col, CombineOp::Replace, ReductionOptions::default(), 0, 0)
            .unwrap()
            .execute_in(&mut sink)
            .unwrap_err()
            .1;
        assert!(cap_h.is_explicit_cap_refusal(&str_err), "got {str_err:?}");
    }
    assert_eq!(cap_h.committed(), 0);

    // Bounded sink funds both sequential plans from exact independently derived layouts
    // and reclaims on drop.
    use volas_core::materialization::{AllocLayout, BufferLayout, Utf8BufferLayout};
    let f64_out_bytes = BufferLayout::<f64>::new(2).exact_bytes().unwrap();
    let str_out_bytes = Utf8BufferLayout::new(2, "beta".len() + "delta".len())
        .exact_bytes()
        .unwrap();
    let f64_heap = ColumnFold::<&str>::heap_bytes(DType::F64, CombineOp::Sum);
    let expected_retained = f64_out_bytes + str_out_bytes;
    // Sequential execution: f64_heap drops before str_out allocates.
    let expected_peak = (f64_out_bytes + f64_heap).max(expected_retained);
    let track_h = volas_core::BudgetLedgerHandle::with_cap(expected_peak as u64);
    let mut track_budget = track_h.open_budget();
    let f64_plan = groups
        .plan_fold(&f64_col, CombineOp::Sum, ReductionOptions::default(), 0, 0)
        .unwrap();
    let str_plan = groups
        .plan_fold(&str_col, CombineOp::Replace, ReductionOptions::default(), 0, 0)
        .unwrap();
    let (f64_out, str_out) = {
        let mut scope = track_budget.scope();
        let out = {
            let mut sink = scope.sink("fold execute_in bounded");
            let f64_out = f64_plan.execute_in(&mut sink).unwrap();
            assert_eq!(track_h.committed(), f64_out_bytes);
            let str_out = str_plan.execute_in(&mut sink).unwrap();
            assert_eq!(track_h.committed(), expected_retained);
            (f64_out, str_out)
        };
        scope.commit();
        out
    };
    assert_eq!(f64_out.as_f64().unwrap(), &[4.0, 7.0]);
    assert_eq!(str_out.str_at(0), Some("beta"));
    assert_eq!(str_out.str_at(1), Some("delta"));
    assert_eq!(track_h.committed(), expected_retained);
    assert_eq!(track_h.report().peak_committed_bytes, expected_peak);
    drop((f64_out, str_out));
    assert_eq!(track_h.committed(), 0);
}

#[test]
fn column_fold_sink_helpers_fund_from_passed_sink_and_reclaim_on_drop() {
    use volas_core::column::fold::{ColumnFold, FoldCellValue};
    use volas_core::materialization::AdmittedString;
    use volas_core::Scalar;

    let heap = ColumnFold::<String>::heap_bytes(DType::F64, CombineOp::Sum);
    assert!(heap > 0);

    // 1. new_in refuses when capped below the exact-sum accumulator workspace.
    let cap_new_h = volas_core::BudgetLedgerHandle::with_cap((heap - 1) as u64);
    let mut cap_new_b = cap_new_h.open_budget();
    {
        let mut scope = cap_new_b.scope();
        let mut sink = scope.sink("fold new_in cap");
        let err = ColumnFold::<String>::new_in(
            DType::F64,
            CombineOp::Sum,
            ReductionOptions::default(),
            &mut sink,
        )
        .err()
        .unwrap();
        assert!(cap_new_h.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(cap_new_h.committed(), 0);

    // 2. try_clone_in_sink refuses when a second accumulator does not fit.
    let cap_clone_h = volas_core::BudgetLedgerHandle::with_cap((heap * 2 - 1) as u64);
    let mut cap_clone_b = cap_clone_h.open_budget();
    {
        let mut scope = cap_clone_b.scope();
        let mut sink = scope.sink("fold clone cap");
        let mut fold = ColumnFold::<String>::new_in(
            DType::F64,
            CombineOp::Sum,
            ReductionOptions::default(),
            &mut sink,
        )
        .unwrap();
        fold.push_in(
            FoldCellValue::Number(Scalar::F64(1.25)),
            &mut sink,
            |s: &str, _| Ok(s.to_owned()),
        )
        .unwrap();
        let err = fold.try_clone_in_sink(&mut sink).err().unwrap();
        assert!(cap_clone_h.is_explicit_cap_refusal(&err), "got {err:?}");
        drop(fold);
    }
    assert_eq!(cap_clone_h.committed(), 0);

    // 3. push_in routes text conversion through the passed sink and refuses when capped.
    let cap_push_h = volas_core::BudgetLedgerHandle::with_cap(4);
    let mut cap_push_b = cap_push_h.open_budget();
    {
        let mut scope = cap_push_b.scope();
        let mut sink = scope.sink("fold push_in cap");
        let mut text_fold = ColumnFold::<AdmittedString>::new_in(
            DType::Utf8,
            CombineOp::Replace,
            ReductionOptions::default(),
            &mut sink,
        )
        .unwrap();
        let err = text_fold
            .push_in(FoldCellValue::Text("0123456789"), &mut sink, |s, sink| {
                let mut out = sink.string(s.len())?;
                out.try_push_str(s, sink)?;
                Ok(out)
            })
            .unwrap_err();
        assert!(cap_push_h.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(cap_push_h.committed(), 0);

    // 4. Bounded exact-cap sink funds new_in, push_in, try_clone_in_sink, and finish_in,
    //    consumes exactly heap * 2 bytes, and reclaims all committed bytes on drop.
    let track_h = volas_core::BudgetLedgerHandle::with_cap((heap * 2) as u64);
    let mut track_b = track_h.open_budget();
    let (fold, cloned, orig_val, cloned_val) = {
        let mut scope = track_b.scope();
        let res = {
            let mut sink = scope.sink("fold helpers bounded");
            let mut fold = ColumnFold::<String>::new_in(
                DType::F64,
                CombineOp::Sum,
                ReductionOptions::default(),
                &mut sink,
            )
            .unwrap();
            assert_eq!(track_h.committed(), heap);
            fold.push_in(
                FoldCellValue::Number(Scalar::F64(1.25)),
                &mut sink,
                |s: &str, _| Ok(s.to_owned()),
            )
            .unwrap();
            let mut cloned = fold.try_clone_in_sink(&mut sink).unwrap();
            assert_eq!(track_h.committed(), heap * 2);
            cloned
                .push_in(
                    FoldCellValue::Number(Scalar::F64(2.75)),
                    &mut sink,
                    |s: &str, _| Ok(s.to_owned()),
                )
                .unwrap();
            let orig_val = fold.finish_in(&mut sink).unwrap();
            let cloned_val = cloned.finish_in(&mut sink).unwrap();
            (fold, cloned, orig_val, cloned_val)
        };
        scope.commit();
        res
    };
    assert!(matches!(orig_val, FoldCellValue::Number(Scalar::F64(v)) if v == 1.25));
    assert!(matches!(cloned_val, FoldCellValue::Number(Scalar::F64(v)) if v == 4.0));
    assert_eq!(track_h.committed(), heap * 2);
    drop((fold, cloned));
    assert_eq!(track_h.committed(), 0);
    assert_eq!(track_h.report().peak_committed_bytes, heap * 2);
}
