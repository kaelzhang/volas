//! Columnar fold, last-row replacement, range step, and timed-append admission tests.

#[path = "support/replacement_row.rs"]
mod replacement_row;
use replacement_row::append_replacement;

#[allow(dead_code)]
#[path = "support/allocation.rs"]
mod allocation;

use volas_core::budget::try_alloc_exact_string;
use volas_core::{
    Column, ColumnView, CombineOp, DType, DataFrame, HeldString, Index, IndexKind, Label,
    MemoryBudget, MemoryRefusalOrigin, ReductionOptions, RowGroups, Tz, VolasError, MAX_ROWS,
};

fn buf_bytes<T: volas_core::Element>(n: usize) -> u64 {
    (n * size_of::<T>()) as u64
}

fn vec_bytes_of<T>(n: usize) -> u64 {
    (n * size_of::<T>()) as u64
}

fn utf8_bytes(rows: usize, payload: usize) -> u64 {
    ((rows + 1) * size_of::<i64>() + payload) as u64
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
    let budget = MemoryBudget::tracked();
    let mut overflow = ColumnFold::<String>::new_funded(
        DType::I64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &budget,
    )
    .unwrap();
    overflow
        .push_funded(target.columns()[0].fold_value_at(0), &budget, |s, _| Ok(s.to_string()))
        .unwrap();
    overflow
        .push_funded(source.columns()[0].fold_value_at(0), &budget, |s, _| Ok(s.to_string()))
        .unwrap();
    assert!(matches!(overflow.finish_funded(&budget), Err(VolasError::Overflow(_))));

    let mut restarted = ColumnFold::<String>::new_funded(
        DType::I64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &budget,
    )
    .unwrap();
    restarted
        .push_funded(source.columns()[0].fold_value_at(0), &budget, |s, _| Ok(s.to_string()))
        .unwrap();
    restarted.finish_funded(&budget).unwrap();

    let floats = frame(vec![1.]);
    let floats_next = frame(vec![2.]);
    let mut ffold = ColumnFold::<String>::new_funded(
        DType::F64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &budget,
    )
    .unwrap();
    ffold
        .push_funded(floats.columns()[0].fold_value_at(0), &budget, |s, _| Ok(s.to_string()))
        .unwrap();
    ffold
        .push_funded(floats_next.columns()[0].fold_value_at(0), &budget, |s, _| Ok(s.to_string()))
        .unwrap();
    ffold.finish_funded(&budget).unwrap();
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
        let budget = MemoryBudget::tracked();
        assert!(target
            .append_in_window_funded(&rows, 0, 0, &budget)
            .unwrap_err()
            .to_string()
            .contains(message));
        assert_eq!(target.height(), held);
        assert_eq!(target.index(), &index);
        assert!(target
            .append_in_window_funded(&rows, 0, 0, &budget)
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
        .append_in_window_funded(&row, 0, 0, &MemoryBudget::tracked())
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
    let budget = MemoryBudget::tracked();
    target.set_last_from_funded(&source, 0, &budget).unwrap();
    assert_eq!(target.as_i64().unwrap(), &[1, 9]);
    let before = target.clone();
    assert!(target.set_last_from_funded(&source, 1, &budget).is_err());
    assert_eq!(target, before);
    assert!(Column::i64(vec![]).set_last_from_funded(&source, 0, &budget).is_err());
    let mut res = budget.try_reserve(0, "na").unwrap();
    let missing = Column::na_of_funded(DType::I64, 1, &mut res).unwrap();
    drop(res);
    target.set_last_from_funded(&missing, 0, &budget).unwrap();
    assert!(target.is_valid(0));
    assert!(!target.is_valid(1));
    assert_eq!(target.as_i64().unwrap()[0], 1);
    assert_eq!(target.as_i64().unwrap()[1], missing.as_i64().unwrap()[0]);
}

#[test]
fn single_selection_keeps_its_empty_and_out_of_bounds_errors() {
    let column = Column::i64(vec![1]);
    let budget = MemoryBudget::tracked();
    let empty = column
        .reduce_selection_funded(CombineOp::Keep, &[], Default::default(), &budget)
        .unwrap();
    assert_eq!(empty, Column::i64_from_options([None]));
    assert!(matches!(
        column.reduce_selection_funded(CombineOp::Keep, &[1], Default::default(), &budget),
        Err(VolasError::Index(error)) if error.contains("out of bounds")
    ));
}

#[test]
fn missing_string_fold_fits_only_offsets_and_validity() {
    // The "last" endpoint is missing whenever any input is absent. Its two
    // offsets and one bitmap word are the entire allocation.
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "str").unwrap();
    let col = Column::str_from_options_funded([Some("masked payload"), None].into_iter(), &mut res).unwrap();
    drop(res);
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
    let output = fold.execute_funded(&budget).unwrap();
    let ColumnView::Str(buf, _) = output.view() else {
        unreachable!()
    };
    assert!(buf.buffers().1.as_slice().is_empty());
    assert!(!output.is_valid(0));
}

#[test]
fn missing_string_endpoint_writes_empty_payload_not_first_cell() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "str").unwrap();
    let col = Column::str_from_options_funded(
        [Some("TOP_SECRET_PAYLOAD"), None, Some("ok")].into_iter(),
        &mut res,
    )
    .unwrap();
    drop(res);

    // Single-selection endpoint reduction (first & last)
    for op in [CombineOp::Keep, CombineOp::Replace] {
        let reduced = col
            .reduce_selection_funded(
                op,
                &[0, 1],
                ReductionOptions {
                    skipna: false,
                    ..Default::default()
                },
                &budget,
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
        let flat_budget = MemoryBudget::tracked_with_quantum(1);
        let reduced = fold.execute_funded(&flat_budget).unwrap();
        assert!(!reduced.is_valid(0));
        assert!(reduced.is_valid(1));
        let ColumnView::Str(buf, _) = reduced.view() else {
            unreachable!()
        };
        assert_eq!(buf.buffers().1.as_slice(), b"ok");
        let nested_budget = MemoryBudget::tracked_with_quantum(1);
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
            .execute_funded(&nested_budget)
            .unwrap();
        assert!(nested_out.equals(&reduced));
        assert_eq!(nested_budget.report().reserved_bytes, flat_budget.report().reserved_bytes);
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
    let needed = buf_bytes::<i64>(4) + buf_bytes::<f64>(4);
    let staged_dir = vec_bytes_of::<(usize, Column)>(1);
    let peak = needed + staged_dir;
    let committed = needed;

    let cap = needed - 1;
    let tight = MemoryBudget::with_cap_and_quantum(cap, 1);
    let rejected = target.append_new_funded(&incoming, &tight);
    assert!(
        matches!(
            &rejected,
            Err(VolasError::Memory(f))
                if f.origin == MemoryRefusalOrigin::ExplicitCap
                    && f.limit_bytes == u128::from(cap)
                    && f.requested_bytes == u128::from(peak)
                    && f.message.contains("column growth")
                    && f.message.contains(&format!("{cap} bytes"))
        ) && tight.is_explicit_cap_refusal(rejected.as_ref().unwrap_err()),
        "got {rejected:?}"
    );
    assert!(target.equals(&snapshot));
    assert_eq!(tight.report().reserved_bytes, 0);

    let mut short_target = snapshot.clone();
    let just_short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    let short_err = short_target
        .append_new_funded(&incoming, &just_short)
        .unwrap_err();
    assert!(just_short.is_explicit_cap_refusal(&short_err));
    assert!(short_target.equals(&snapshot));
    assert_eq!(just_short.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    target.append_new_funded(&incoming, &exact).unwrap();
    assert_eq!(exact.report().reserved_bytes, committed);
    assert_eq!(exact.report().peak_reserved_bytes, peak);
    let index_bytes = target.index().slice_bytes(0, target.index().len());
    let value_bytes = target.column("x").unwrap().storage_bytes();
    let alloc_bytes =
        target.index().allocated_bytes() + target.column("x").unwrap().allocated_bytes();
    assert!(u128::from(exact.report().reserved_bytes) >= index_bytes + value_bytes);
    assert!(u128::from(exact.report().reserved_bytes) >= alloc_bytes);

    let make_rows = |start: i64, count: usize| {
        let ts: Vec<i64> = (0..count).map(|i| start + i as i64).collect();
        let vals: Vec<f64> = (0..count).map(|i| i as f64).collect();
        let index = Index::new(None, IndexKind::Datetime(ts.into(), Tz::Utc)).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(vals)], Some(index)).unwrap()
    };
    let k = 16usize;
    let mut base_target = snapshot.clone();
    let base_budget = MemoryBudget::tracked_with_quantum(1);
    base_target
        .append_new_funded(&make_rows(20, 3), &base_budget)
        .unwrap();
    let mut wider_target = snapshot.clone();
    let wider_budget = MemoryBudget::tracked_with_quantum(1);
    wider_target
        .append_new_funded(&make_rows(20, 3 + k), &wider_budget)
        .unwrap();
    let row_bytes =
        incoming.index().slice_bytes(0, 1) + incoming.column("x").unwrap().storage_bytes();
    assert_eq!(
        u128::from(wider_budget.report().reserved_bytes - base_budget.report().reserved_bytes),
        k as u128 * row_bytes,
    );
    drop(base_target);
    drop(wider_target);
    assert_eq!(base_budget.report().reserved_bytes, 0);
    assert_eq!(wider_budget.report().reserved_bytes, 0);

    assert_eq!(target.column("x").unwrap().as_f64().unwrap(), &[3.0, 5.0]);
    assert_eq!(target.index().label_at(1), Label::I64(20));
    assert_eq!(snapshot.column("x").unwrap().as_f64().unwrap(), &[3.0]);
    assert_eq!(snapshot.index().len(), 1);
    drop(target);
    assert_eq!(exact.report().reserved_bytes, 0);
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
    let budget = MemoryBudget::with_cap_and_quantum(needed + staged_dir, 1);
    // The first four-word reservation belongs to the shared value column.
    let (result, fired) = allocation::refuse_next_layout(32, 8, || {
        target.append_new_funded(&incoming, &budget)
    });
    assert!(fired);
    assert!(
        matches!(
            &result,
            Err(VolasError::Memory(f))
                if f.origin == MemoryRefusalOrigin::Allocator
                    && f.message.contains("cannot reserve")
                    && f.message.contains("column growth")
        ),
        "got {result:?}"
    );
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(target.equals(&snapshot));
    assert!(target.index().ptr_eq(snapshot.index()));
}

#[test]
fn count_uses_validity_for_native_values_in_batch_and_incremental_folds() {
    use volas_core::column::fold::{ColumnFold, FoldValue};
    use volas_core::{NanPolicy, Scalar};

    let options = ReductionOptions { skipna: false, min_count: 4, nan_policy: NanPolicy::Raise };
    let build_budget = MemoryBudget::tracked();
    let mut res = build_budget.try_reserve(0, "str").unwrap();
    let str_col = Column::str_from_options_funded(
        [Some(""), None, Some("abc"), Some("")].into_iter(),
        &mut res,
    )
    .unwrap();
    drop(res);
    let sources = [
        Column::f64_with(
            vec![f64::NAN, 0.0, f64::INFINITY, -0.0],
            volas_core::Validity::from_valid_iter(4, [true, false, true, true]).unwrap(),
        ).unwrap(),
        Column::bool_from_options([Some(false), None, Some(true), Some(false)]),
        str_col,
    ];
    let budget = MemoryBudget::with_cap_and_quantum(0, 1);
    for source in sources {
        let result = source
            .reduce_selection_funded(CombineOp::Count, &[0, 1, 2, 3], options, &build_budget)
            .unwrap();
        assert_eq!(result.as_i64().unwrap(), [3]);
        let empty = source
            .reduce_selection_funded(CombineOp::Count, &[], options, &build_budget)
            .unwrap();
        assert_eq!(empty.as_i64().unwrap(), [0]);
        let mut fold = ColumnFold::<&str>::new_funded(source.dtype(), CombineOp::Count, options, &budget).unwrap();
        for (row, expected) in [1, 1, 2, 3].into_iter().enumerate() {
            fold.push_funded(source.fold_value_at(row), &budget, |text, _| Ok(text)).unwrap();
            assert!(matches!(
                fold.finish_funded(&budget).unwrap(),
                FoldValue::Number(Scalar::I64(count)) if count == expected
            ));
        }
    }
    assert_eq!(budget.report().reserved_bytes, 0);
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

    // Capped reservation refuses both numeric and UTF-8 fold execution.
    let cap_budget = MemoryBudget::with_cap_and_quantum(8, 1);
    {
        let mut res = cap_budget.try_reserve(0, "fold execute_in cap").unwrap();
        let f64_err = groups
            .plan_fold(&f64_col, CombineOp::Sum, ReductionOptions::default(), 0, 0)
            .unwrap()
            .execute_funded_in(&mut res, &cap_budget)
            .unwrap_err();
        assert!(cap_budget.is_explicit_cap_refusal(&f64_err), "got {f64_err:?}");

        let str_err = groups
            .plan_fold(&str_col, CombineOp::Replace, ReductionOptions::default(), 0, 0)
            .unwrap()
            .execute_funded_in(&mut res, &cap_budget)
            .unwrap_err();
        assert!(cap_budget.is_explicit_cap_refusal(&str_err), "got {str_err:?}");
    }
    assert_eq!(cap_budget.report().reserved_bytes, 0);

    // Bounded reservation funds both sequential plans from exact independently derived layouts
    // and reclaims on drop.
    let f64_out_bytes = buf_bytes::<f64>(2);
    let str_out_bytes = utf8_bytes(2, "beta".len() + "delta".len());
    let f64_heap = ColumnFold::<&str>::heap_bytes(DType::F64, CombineOp::Sum) as u64;
    let expected_retained = f64_out_bytes + str_out_bytes;
    // Sequential execution: f64_heap drops before str_out allocates.
    let expected_peak = (f64_out_bytes + f64_heap).max(expected_retained);
    let track_budget = MemoryBudget::with_cap_and_quantum(expected_peak, 1);
    let f64_plan = groups
        .plan_fold(&f64_col, CombineOp::Sum, ReductionOptions::default(), 0, 0)
        .unwrap();
    let str_plan = groups
        .plan_fold(&str_col, CombineOp::Replace, ReductionOptions::default(), 0, 0)
        .unwrap();
    let (f64_out, str_out) = {
        let mut res = track_budget.try_reserve(0, "fold execute_in bounded").unwrap();
        let f64_out = f64_plan.execute_funded_in(&mut res, &track_budget).unwrap();
        assert_eq!(track_budget.report().reserved_bytes, f64_out_bytes);
        let str_out = str_plan.execute_funded_in(&mut res, &track_budget).unwrap();
        assert_eq!(track_budget.report().reserved_bytes, expected_retained);
        (f64_out, str_out)
    };
    assert_eq!(f64_out.as_f64().unwrap(), &[4.0, 7.0]);
    assert_eq!(str_out.str_at(0), Some("beta"));
    assert_eq!(str_out.str_at(1), Some("delta"));
    assert_eq!(track_budget.report().reserved_bytes, expected_retained);
    assert_eq!(track_budget.report().peak_reserved_bytes, expected_peak);
    drop((f64_out, str_out));
    assert_eq!(track_budget.report().reserved_bytes, 0);
}

#[test]
fn column_fold_sink_helpers_fund_from_passed_sink_and_reclaim_on_drop() {
    use volas_core::column::fold::{ColumnFold, FoldCellValue};
    use volas_core::Scalar;

    let heap = ColumnFold::<String>::heap_bytes(DType::F64, CombineOp::Sum) as u64;
    assert!(heap > 0);

    // 1. new_funded refuses when capped below the exact-sum accumulator workspace.
    let cap_new_b = MemoryBudget::with_cap_and_quantum(heap - 1, 1);
    let err = ColumnFold::<String>::new_funded(
        DType::F64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &cap_new_b,
    )
    .err()
    .unwrap();
    assert!(cap_new_b.is_explicit_cap_refusal(&err), "got {err:?}");
    assert_eq!(cap_new_b.report().reserved_bytes, 0);

    // 2. try_clone_funded refuses when a second accumulator does not fit.
    let cap_clone_b = MemoryBudget::with_cap_and_quantum(heap * 2 - 1, 1);
    {
        let mut fold = ColumnFold::<String>::new_funded(
            DType::F64,
            CombineOp::Sum,
            ReductionOptions::default(),
            &cap_clone_b,
        )
        .unwrap();
        fold.push_funded(
            FoldCellValue::Number(Scalar::F64(1.25)),
            &cap_clone_b,
            |s: &str, _| Ok(s.to_owned()),
        )
        .unwrap();
        let err = fold.try_clone_funded(&cap_clone_b).err().unwrap();
        assert!(cap_clone_b.is_explicit_cap_refusal(&err), "got {err:?}");
        drop(fold);
    }
    assert_eq!(cap_clone_b.report().reserved_bytes, 0);

    // 3. push_funded routes text conversion through the passed budget and refuses when capped.
    let cap_push_b = MemoryBudget::with_cap_and_quantum(4, 1);
    {
        let mut text_fold = ColumnFold::<HeldString>::new_funded(
            DType::Utf8,
            CombineOp::Replace,
            ReductionOptions::default(),
            &cap_push_b,
        )
        .unwrap();
        let err = text_fold
            .push_funded(FoldCellValue::Text("0123456789"), &cap_push_b, |s, b| {
                let mut res = b.try_reserve(0, "fold text")?;
                let mut out = try_alloc_exact_string(s.len(), &mut res, "fold text")?;
                out.push_str(s);
                HeldString::try_from_reservation(out, res)
            })
            .unwrap_err();
        assert!(cap_push_b.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(cap_push_b.report().reserved_bytes, 0);

    // 4. Bounded exact-cap budget funds new_funded, push_funded, try_clone_funded, and finish_funded,
    //    consumes exactly heap * 2 bytes, and reclaims all reserved bytes on drop.
    let track_b = MemoryBudget::with_cap_and_quantum(heap * 2, 1);
    let (fold, cloned, orig_val, cloned_val) = {
        let mut fold = ColumnFold::<String>::new_funded(
            DType::F64,
            CombineOp::Sum,
            ReductionOptions::default(),
            &track_b,
        )
        .unwrap();
        assert_eq!(track_b.report().reserved_bytes, heap);
        fold.push_funded(
            FoldCellValue::Number(Scalar::F64(1.25)),
            &track_b,
            |s: &str, _| Ok(s.to_owned()),
        )
        .unwrap();
        let mut cloned = fold.try_clone_funded(&track_b).unwrap();
        assert_eq!(track_b.report().reserved_bytes, heap * 2);
        cloned
            .push_funded(
                FoldCellValue::Number(Scalar::F64(2.75)),
                &track_b,
                |s: &str, _| Ok(s.to_owned()),
            )
            .unwrap();
        let orig_val = fold.finish_funded(&track_b).unwrap();
        let cloned_val = cloned.finish_funded(&track_b).unwrap();
        (fold, cloned, orig_val, cloned_val)
    };
    assert!(matches!(orig_val, FoldCellValue::Number(Scalar::F64(v)) if v == 1.25));
    assert!(matches!(cloned_val, FoldCellValue::Number(Scalar::F64(v)) if v == 4.0));
    assert_eq!(track_b.report().reserved_bytes, heap * 2);
    drop((fold, cloned));
    assert_eq!(track_b.report().reserved_bytes, 0);
    assert_eq!(track_b.report().peak_reserved_bytes, heap * 2);
}
