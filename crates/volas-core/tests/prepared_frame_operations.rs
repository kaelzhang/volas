//! Prepared appends validate their actual frame and publish with observed indexes.

mod support;

use support::{assert_reclaimed, capped_budget, tracked_budget, unbounded_budget};
use volas_core::{
    CastTarget, Column, DType, DataFrame, DuplicateKeep, Index, IndexKind, Scalar, Tz, VolasError,
};

#[test]
fn weak_index_observers_cannot_block_range_or_datetime_appends() {
    for datetime in [false, true] {
        let frame = |mut labels: Vec<i64>, values| {
            let index = datetime.then(|| {
                let mut stamps = Vec::with_capacity(16);
                stamps.append(&mut labels);
                Index::new(None, IndexKind::Datetime(stamps.into(), Tz::Utc)).unwrap()
            });
            DataFrame::new(vec!["value".into()], vec![Column::i64(values)], index).unwrap()
        };
        let mut target = frame(vec![10, 20], vec![1, 2]);
        let incoming = frame(vec![30], vec![3]);
        let held = target.index().clone();
        let (tight_h, mut tight) = capped_budget(0);
        assert!(matches!(target.append_in_window(&incoming, 0, 0, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight_h.committed(), 0);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2]);
        assert_eq!(held.len(), 2);

        let (_budget_h, mut budget) = capped_budget(4096);
        target.append_in_window(&incoming, 0, 0, &mut budget).unwrap();
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2, 3]);
        assert_eq!(target.index().len(), 3);
        assert_eq!(held.len(), 2);
        assert!(!target.index().ptr_eq(&held));
    }
}

fn frame(values: Vec<i64>, index: Option<Index>) -> DataFrame {
    DataFrame::new(vec!["value".into()], vec![Column::i64(values)], index).unwrap()
}

#[test]
fn a_plan_for_one_row_cannot_land_on_a_five_row_target() {
    let initial = frame(vec![10], None);
    let incoming = frame(vec![20], None);
    let mut wrong = frame(vec![1, 2, 3, 4, 5], None);
    let (budget_h, mut budget) = capped_budget(4096);
    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 0, 0, &mut budget).unwrap();
    assert!(matches!(
        wrong.prepare_row_append(&rows, leads, plan, &mut budget),
        Err(VolasError::Shape(message)) if message == "row append plan does not match the target or rows",
    ));
    assert_eq!(budget_h.committed(), 0);
    assert_eq!(wrong.height(), 5);
    assert_eq!(wrong.index().to_i64_labels().unwrap(), [0, 1, 2, 3, 4]);
    assert_eq!(wrong.columns()[0].as_i64().unwrap(), [1, 2, 3, 4, 5]);

    let mut staged = frame(vec![10], None);
    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 0, 0, &mut budget).unwrap();
    staged.prepare_row_append(&rows, leads, plan, &mut budget).unwrap().land();
    assert_eq!(staged.height(), 2);
    assert_eq!(staged.index().to_i64_labels().unwrap(), [0, 1]);
    assert_eq!(staged.columns()[0].as_i64().unwrap(), [10, 20]);
}

#[test]
fn a_compacted_target_still_checks_retained_label_overlap() {
    let labelled = |labels: Vec<i64>, values| {
        frame(values, Some(Index::new(None, IndexKind::Int64(labels.into())).unwrap()))
    };
    let initial = labelled(vec![30, 10, 20], vec![3, 1, 2]);
    let incoming = labelled(vec![30], vec![4]);
    let (budget_h, mut budget) = capped_budget(4096);
    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 1, 1, &mut budget).unwrap();
    assert_eq!(plan.compact_from(), 1);
    let mut overlapping = labelled(vec![10, 30], vec![1, 3]);
    assert!(matches!(
        overlapping.prepare_row_append(&rows, leads, plan, &mut budget),
        Err(VolasError::DuplicateIndexLabel { .. }),
    ));
    assert_eq!(budget_h.committed(), 0);
    assert_eq!(overlapping.index().to_i64_labels().unwrap(), [10, 30]);
    assert_eq!(overlapping.columns()[0].as_i64().unwrap(), [1, 3]);

    let (rows, leads, plan) = initial.plan_append_in_window(&incoming, 1, 1, &mut budget).unwrap();
    let mut suffix = labelled(vec![10, 20], vec![1, 2]);
    suffix.prepare_row_append(&rows, leads, plan, &mut budget).unwrap().land();
    assert_eq!(suffix.height(), 3);
    assert_eq!(suffix.index().to_i64_labels().unwrap(), [10, 20, 30]);
    assert_eq!(suffix.columns()[0].as_i64().unwrap(), [1, 2, 4]);
}

#[test]
fn upgraded_index_observers_keep_old_labels_during_refusal_and_landing() {
    for datetime in [false, true] {
        let make = |labels: Vec<i64>, values| {
            let index = datetime.then(|| Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap());
            frame(values, index)
        };
        let mut target = make(vec![10, 20], vec![1, 2]);
        let incoming = make(vec![30], vec![3]);
        let held = target.index().clone();
        let old_labels = if datetime { vec![10, 20] } else { vec![0, 1] };
        let expected = if datetime { vec![10, 20, 30] } else { vec![0, 1, 2] };
        let (tight_h, mut tight) = capped_budget(0);
        assert!(matches!(target.append_in_window(&incoming, 0, 0, &mut tight), Err(VolasError::Memory(_))));
        assert_eq!(tight_h.committed(), 0);
        assert_eq!(target.index().to_i64_labels().unwrap(), old_labels);
        target.append(&incoming).unwrap();
        assert_eq!(target.index().to_i64_labels().unwrap(), expected);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2, 3]);
        assert_eq!(held.to_i64_labels().unwrap(), old_labels);
        assert!(!target.index().ptr_eq(&held));
        drop(held);
    }
}

#[test]
fn staged_cells_bind_coordinates_and_refund_conversion_on_drop() {
    use volas_core::CellWrite;
    let mut frame = DataFrame::new(
        vec!["x".into()], vec![Column::f64(vec![1., 2., 3.])], None,
    ).unwrap();
    let writes = [CellWrite { col: 0, rows: vec![2, 0], values: Column::i64(vec![9, 8]) }];
    let (budget_h, mut budget) = tracked_budget();
    let token = frame.stage_cell_writes(&writes, &mut budget).unwrap();
    assert_eq!(token.frame().columns()[0].as_f64().unwrap(), [1., 2., 3.]);
    assert!(budget_h.committed() > 0);
    drop(token);
    assert_eq!(budget_h.committed(), 0);

    let mut candidate = frame.try_clone().unwrap();
    let staged = candidate.stage_cell_writes(&writes, &mut budget).unwrap();
    assert_eq!(staged.frame().index().to_i64_labels().unwrap(), [0, 1, 2]);
    staged.land();
    assert_eq!(candidate.columns()[0].as_f64().unwrap(), [8., 2., 9.]);
    assert_eq!(frame.columns()[0].as_f64().unwrap(), [1., 2., 3.]);
}

#[test]
fn same_schema_rejects_mismatched_width_and_column_height() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::i64(vec![1, 2, 3]), Column::i64(vec![4, 5, 6])],
        None,
    )
    .unwrap();

    let make_cols = |cols: Vec<Column>| {
        let mut budget = unbounded_budget();
        let mut scope = budget.scope();
        let out = {
            let mut sink = scope.sink("cols");
            let mut v = sink.vec::<Column>(cols.len()).unwrap();
            for c in cols {
                v.try_push(c, &mut sink).unwrap();
            }
            v
        };
        scope.commit();
        out
    };

    // Mismatched width (1 column for a 2-column schema) must fail with Shape.
    let err_width = df
        .same_schema_admitted(make_cols(vec![Column::i64(vec![1, 2, 3])]), df.index().clone())
        .unwrap_err();
    assert!(matches!(err_width, VolasError::Shape(_)), "{err_width:?}");

    // Mismatched column height (2 rows vs 3-row index) must fail with Shape.
    let err_height = df
        .same_schema_admitted(
            make_cols(vec![Column::i64(vec![1, 2, 3]), Column::i64(vec![4, 5])]),
            df.index().clone(),
        )
        .unwrap_err();
    assert!(matches!(err_height, VolasError::Shape(_)), "{err_height:?}");

    // Matching width and height succeeds and supports column lookup cleanly.
    let ok = df
        .same_schema_admitted(
            make_cols(vec![Column::i64(vec![10, 20, 30]), Column::i64(vec![40, 50, 60])]),
            df.index().clone(),
        )
        .unwrap();
    assert_eq!(ok.column("b").unwrap().as_i64().unwrap(), [40, 50, 60]);
}

#[test]
fn dataframe_scalar_update_and_compact_preserve_height_invariant() {
    // Critical test (V-12): try_set_scalar_in_place and compact_tail_in_budget
    // preserve `col.len() == height` and `row_duplicated` never panics.
    let mut df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::i64(vec![1, 2, 3, 2]), Column::f64(vec![10.0, 20.0, 30.0, 20.0])],
        None,
    )
    .unwrap();

    // Out-of-bounds col_pos or row returns false without mutating.
    assert!(!df.try_set_scalar_in_place(9, 0, Scalar::I64(99)));
    assert!(!df.try_set_scalar_in_place(0, 9, Scalar::I64(99)));
    // Mismatched scalar dtype returns false without mutating.
    assert!(!df.try_set_scalar_in_place(0, 1, Scalar::F64(99.0)));
    // Valid in-place scalar update succeeds and preserves height.
    assert!(df.try_set_scalar_in_place(0, 2, Scalar::I64(2)));
    assert!(df.try_set_scalar_in_place(1, 2, Scalar::F64(20.0)));
    assert_eq!(df.height(), 4);
    assert!(df.columns().iter().all(|c| c.len() == df.height()));

    // Mismatched index length in compact_tail_in_budget is rejected before mutation.
    let bad_index = Index::positional(1).unwrap();
    let (h, mut budget) = tracked_budget();
    assert!(matches!(
        df.compact_tail_in_budget(1, 4, bad_index, &mut budget),
        Err(VolasError::Shape(_))
    ));
    assert_eq!(df.height(), 4);

    // Valid compact_tail_in_budget updates height and every column length atomically.
    let good_index = Index::positional(3).unwrap();
    df.compact_tail_in_budget(1, 4, good_index, &mut budget).unwrap();
    assert_eq!(df.height(), 3);
    assert!(df.columns().iter().all(|c| c.len() == 3));

    // row_duplicated runs cleanly without panicking on the compacted frame.
    let dup = df.row_duplicated(None, DuplicateKeep::First, &mut budget).unwrap();
    assert_eq!(dup.as_bool().unwrap(), &[false, true, true]);
    drop((dup, df));
    assert_reclaimed(&h, 1);
}

#[test]
fn derived_views_and_from_admitted_parts_refund_on_drop_while_source_lives() {
    // V-07 + AR4 gate regression: derived views sharing source owners (schema,
    // columns, or index) must refund their view budget to 0 when the view drops
    // even while the source DataFrame stays alive.
    let source = DataFrame::new(
        vec!["price".into(), "volume".into()],
        vec![
            Column::f64((0..64).map(|i| i as f64).collect()),
            Column::i64((0..64).collect()),
        ],
        None,
    )
    .unwrap();

    // 1. take_in_budget (shares schema with `source`)
    let (take_h, mut take_b) = tracked_budget();
    let rows: Vec<usize> = (0..64).step_by(2).collect();
    let taken = source.take_in_budget(&rows, &mut take_b).unwrap();
    let take_peak = take_h.report().peak_committed_bytes;
    assert!(take_h.committed() > 0);
    drop(taken);
    assert_reclaimed(&take_h, take_peak);

    // 2. try_clone_in_budget (shares schema, columns, and index with `source`)
    let (clone_h, mut clone_b) = tracked_budget();
    let cloned = source.try_clone_in_budget(&mut clone_b).unwrap();
    let clone_peak = clone_h.report().peak_committed_bytes;
    assert!(clone_h.committed() > 0);
    drop(cloned);
    assert_reclaimed(&clone_h, clone_peak);

    // 3. cast_columns (replaces column 0, shares column 1 + schema + index)
    let (cast_h, mut cast_b) = tracked_budget();
    let cast = source
        .cast_columns(&[(0, CastTarget::DType(DType::I64))], &mut cast_b)
        .unwrap();
    let cast_peak = cast_h.report().peak_committed_bytes;
    assert!(cast_h.committed() > 0);
    drop(cast);
    assert_reclaimed(&cast_h, cast_peak);

    // 4. from_admitted_parts sharing source's columns
    let (parts_h, mut parts_b) = tracked_budget();
    let single = {
        let mut scope = parts_b.scope();
        let (names, cols) = {
            let mut sink = scope.sink("single row parts");
            let mut names = sink.vec::<String>(2).unwrap();
            names.try_push("price".into(), &mut sink).unwrap();
            names.try_push("volume".into(), &mut sink).unwrap();
            let mut cols = sink.vec::<Column>(2).unwrap();
            cols.try_push(source.columns()[0].slice(0, 1).unwrap(), &mut sink)
                .unwrap();
            cols.try_push(source.columns()[1].slice(0, 1).unwrap(), &mut sink)
                .unwrap();
            (names, cols)
        };
        let index = Index::positional(1).unwrap();
        let frame = DataFrame::from_admitted_parts(names, cols, index, &mut scope).unwrap();
        scope.commit();
        frame
    };
    let parts_peak = parts_h.report().peak_committed_bytes;
    assert!(parts_h.committed() > 0);
    drop(single);
    assert_reclaimed(&parts_h, parts_peak);

    // Source is still alive and intact.
    assert_eq!(source.height(), 64);
}

#[test]
fn index_new_in_funds_from_passed_sink_and_reclaims_on_drop() {
    // 1. Capped sink refuses uniqueness validation for non-monotonic int64 labels.
    let (cap_h, mut cap_b) = capped_budget(16);
    {
        let mut scope = cap_b.scope();
        let mut sink = scope.sink("index new_in cap");
        let err = Index::new_in(None, IndexKind::Int64(vec![3, 1, 2, 0].into()), &mut sink)
            .unwrap_err();
        assert!(cap_h.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(cap_h.committed(), 0);

    // 2. Tracked pre-reserved sink funds index validation + storage without double-charging
    //    and reclaims all committed bytes on drop.
    let (track_h, mut track_b) = tracked_budget();
    let (dt_index, int_index) = {
        let mut scope = track_b.scope();
        let indexes = {
            let mut sink = scope.pre_reserve("index new_in tracked", 4, 4096).unwrap();

            let mut ts = sink.vec::<i64>(4).unwrap();
            ts.try_extend_from_slice(&[10, 20, 30, 40], &mut sink).unwrap();
            let ts_buf = sink.buffer(ts).unwrap();
            let dt_index = Index::new_in(
                Some("ts".into()),
                IndexKind::Datetime(ts_buf, Tz::Utc),
                &mut sink,
            )
            .unwrap();

            let mut raw = sink.vec::<i64>(4).unwrap();
            raw.try_extend_from_slice(&[3, 1, 2, 0], &mut sink).unwrap();
            let raw_buf = sink.buffer(raw).unwrap();
            let before_check_credit = sink.remaining_credit().unwrap();
            let int_index = Index::new_in(None, IndexKind::Int64(raw_buf), &mut sink).unwrap();
            assert!(sink.remaining_credit().unwrap() < before_check_credit);

            (dt_index, int_index)
        };
        scope.commit();
        indexes
    };

    assert_eq!(dt_index.len(), 4);
    assert_eq!(dt_index.name(), Some("ts"));
    assert_eq!(int_index.len(), 4);
    let peak = track_h.report().peak_committed_bytes;
    assert!(track_h.committed() > 0);
    drop((dt_index, int_index));
    assert_reclaimed(&track_h, peak);
}
