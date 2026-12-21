//! Prepared appends validate their actual frame and publish with observed indexes.

use volas_core::budget::try_alloc_exact_vec;
use volas_core::index::SharedIndex;
use volas_core::test_support::assert_ar7_reclaimed;
use volas_core::{
    Buffer, CastTarget, CellWrite, Column, DType, DataFrame, DuplicateKeep, Index, IndexKind,
    MemoryBudget, Scalar, Tz, VolasError,
};

fn index_i64_labels(idx: &Index) -> Vec<i64> {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "test index labels").unwrap();
    idx.to_i64_labels_funded(&mut res).unwrap()
}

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
        let tight = MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(target.append_in_window_funded(&incoming, 0, 0, &tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2]);
        assert_eq!(held.len(), 2);

        let budget = MemoryBudget::with_cap_and_quantum(4096, 1);
        target.append_in_window_funded(&incoming, 0, 0, &budget).unwrap();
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
    let budget = MemoryBudget::with_cap_and_quantum(4096, 1);
    let rows = initial.admit_data_rows_funded(&incoming, &budget).unwrap();
    let plan = initial.index().admit_input(rows.index()).unwrap().row_plan(0, 0).unwrap();
    assert!(matches!(
        wrong.prepare_row_append_funded(&rows, true, plan, &budget),
        Err(VolasError::Shape(message)) if message == "row append plan does not match the target or rows",
    ));
    drop(rows);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(wrong.height(), 5);
    assert_eq!(index_i64_labels(wrong.index()), [0, 1, 2, 3, 4]);
    assert_eq!(wrong.columns()[0].as_i64().unwrap(), [1, 2, 3, 4, 5]);

    let mut staged = frame(vec![10], None);
    let rows = initial.admit_data_rows_funded(&incoming, &budget).unwrap();
    let plan = initial.index().admit_input(rows.index()).unwrap().row_plan(0, 0).unwrap();
    staged.prepare_row_append_funded(&rows, true, plan, &budget).unwrap().land();
    assert_eq!(staged.height(), 2);
    assert_eq!(index_i64_labels(staged.index()), [0, 1]);
    assert_eq!(staged.columns()[0].as_i64().unwrap(), [10, 20]);
}

#[test]
fn a_compacted_target_still_checks_retained_label_overlap() {
    let labelled = |labels: Vec<i64>, values| {
        frame(values, Some(Index::new(None, IndexKind::Int64(labels.into())).unwrap()))
    };
    let initial = labelled(vec![30, 10, 20], vec![3, 1, 2]);
    let incoming = labelled(vec![30], vec![4]);
    let budget = MemoryBudget::with_cap_and_quantum(4096, 1);
    let rows = initial.admit_data_rows_funded(&incoming, &budget).unwrap();
    let plan = initial.index().admit_input(rows.index()).unwrap().row_plan(1, 1).unwrap();
    assert_eq!(plan.compact_from(), 1);
    let mut overlapping = labelled(vec![10, 30], vec![1, 3]);
    assert!(matches!(
        overlapping.prepare_row_append_funded(&rows, true, plan, &budget),
        Err(VolasError::DuplicateIndexLabel { .. }),
    ));
    drop(rows);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(index_i64_labels(overlapping.index()), [10, 30]);
    assert_eq!(overlapping.columns()[0].as_i64().unwrap(), [1, 3]);

    let rows = initial.admit_data_rows_funded(&incoming, &budget).unwrap();
    let plan = initial.index().admit_input(rows.index()).unwrap().row_plan(1, 1).unwrap();
    let mut suffix = labelled(vec![10, 20], vec![1, 2]);
    suffix.prepare_row_append_funded(&rows, true, plan, &budget).unwrap().land();
    assert_eq!(suffix.height(), 3);
    assert_eq!(index_i64_labels(suffix.index()), [10, 20, 30]);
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
        let tight = MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(target.append_in_window_funded(&incoming, 0, 0, &tight), Err(VolasError::Memory(_))));
        assert_eq!(tight.report().reserved_bytes, 0);
        assert!(tight.report().refusal_count >= 1);
        assert_eq!(index_i64_labels(target.index()), old_labels);
        let append_budget = MemoryBudget::tracked_with_quantum(1);
        target.append_in_window_funded(&incoming, 0, 0, &append_budget).unwrap();
        assert_eq!(index_i64_labels(target.index()), expected);
        assert_eq!(target.columns()[0].as_i64().unwrap(), [1, 2, 3]);
        assert_eq!(index_i64_labels(&held), old_labels);
        assert!(!target.index().ptr_eq(&held));
        drop(held);
    }
}

#[test]
fn staged_cells_bind_coordinates_and_refund_conversion_on_drop() {
    let mut frame = DataFrame::new(
        vec!["x".into()], vec![Column::f64(vec![1., 2., 3.])], None,
    ).unwrap();
    let writes = [CellWrite { col: 0, rows: vec![2, 0], values: Column::i64(vec![9, 8]) }];
    let budget = MemoryBudget::tracked_with_quantum(1);
    let token = frame.stage_cell_writes_funded(&writes, &budget).unwrap();
    assert_eq!(token.frame().columns()[0].as_f64().unwrap(), [1., 2., 3.]);
    assert!(budget.report().reserved_bytes > 0);
    drop(token);
    assert_eq!(budget.report().reserved_bytes, 0);

    let mut candidate = frame.try_clone().unwrap();
    let staged = candidate.stage_cell_writes_funded(&writes, &budget).unwrap();
    assert_eq!(index_i64_labels(staged.frame().index()), [0, 1, 2]);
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

    let make_cols = |cols: Vec<Column>, budget: &MemoryBudget| {
        let mut res = budget.try_reserve(0, "cols").unwrap();
        let mut v = try_alloc_exact_vec::<Column>(cols.len(), &mut res, "cols").unwrap();
        for c in cols {
            v.push(c);
        }
        (v, res.into_hold().unwrap())
    };

    let budget = MemoryBudget::tracked_with_quantum(1);
    // Mismatched width (1 column for a 2-column schema) must fail with Shape.
    {
        let (cols, cols_hold) = make_cols(vec![Column::i64(vec![1, 2, 3])], &budget);
        let err_width = df
            .same_schema_funded(cols, cols_hold, df.index().clone(), &budget)
            .unwrap_err();
        assert!(matches!(err_width, VolasError::Shape(_)), "{err_width:?}");
    }

    // Mismatched column height (2 rows vs 3-row index) must fail with Shape.
    {
        let (cols, cols_hold) = make_cols(
            vec![Column::i64(vec![1, 2, 3]), Column::i64(vec![4, 5])],
            &budget,
        );
        let err_height = df
            .same_schema_funded(cols, cols_hold, df.index().clone(), &budget)
            .unwrap_err();
        assert!(matches!(err_height, VolasError::Shape(_)), "{err_height:?}");
    }

    // Matching width and height succeeds and supports column lookup cleanly.
    let (cols, cols_hold) = make_cols(
        vec![Column::i64(vec![10, 20, 30]), Column::i64(vec![40, 50, 60])],
        &budget,
    );
    let ok = df
        .same_schema_funded(cols, cols_hold, df.index().clone(), &budget)
        .unwrap();
    assert_eq!(ok.column("b").unwrap().as_i64().unwrap(), [40, 50, 60]);
}

#[test]
fn dataframe_scalar_update_and_compact_preserve_height_invariant() {
    // Critical test (V-12): try_set_scalar_in_place and compact_tail_funded
    // preserve `col.len() == height` and `row_duplicated_funded` never panics.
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

    // Mismatched index length in compact_tail_funded is rejected before mutation.
    let bad_index = Index::positional(1).unwrap();
    let budget = MemoryBudget::tracked_with_quantum(1);
    assert!(matches!(
        df.compact_tail_funded(1, 4, bad_index, &budget),
        Err(VolasError::Shape(_))
    ));
    assert_eq!(df.height(), 4);

    // Valid compact_tail_funded updates height and every column length atomically.
    let good_index = Index::positional(3).unwrap();
    df.compact_tail_funded(1, 4, good_index, &budget).unwrap();
    assert_eq!(df.height(), 3);
    assert!(df.columns().iter().all(|c| c.len() == 3));

    // row_duplicated_funded runs cleanly without panicking on the compacted frame.
    let dup = df.row_duplicated_funded(None, DuplicateKeep::First, &budget).unwrap();
    assert_eq!(dup.as_bool().unwrap(), &[false, true, true]);
    drop((dup, df));
    assert_ar7_reclaimed(&budget, 1);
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

    // 1. take_funded (shares schema with `source`)
    let take_b = MemoryBudget::tracked_with_quantum(1);
    let rows: Vec<usize> = (0..64).step_by(2).collect();
    let taken = source.take_funded(&rows, &take_b).unwrap();
    let take_peak = take_b.report().peak_reserved_bytes;
    assert!(take_b.report().reserved_bytes > 0);
    drop(taken);
    assert_ar7_reclaimed(&take_b, take_peak);

    // 2. try_clone_funded (shares schema, columns, and index with `source`)
    let clone_b = MemoryBudget::tracked_with_quantum(1);
    let cloned = source.try_clone_funded(&clone_b).unwrap();
    let clone_peak = clone_b.report().peak_reserved_bytes;
    assert!(clone_b.report().reserved_bytes > 0);
    drop(cloned);
    assert_ar7_reclaimed(&clone_b, clone_peak);

    // 3. cast_columns_funded (replaces column 0, shares column 1 + schema + index)
    let cast_b = MemoryBudget::tracked_with_quantum(1);
    let cast = source
        .cast_columns_funded(&[(0, CastTarget::DType(DType::I64))], &cast_b)
        .unwrap();
    let cast_peak = cast_b.report().peak_reserved_bytes;
    assert!(cast_b.report().reserved_bytes > 0);
    drop(cast);
    assert_ar7_reclaimed(&cast_b, cast_peak);

    // 4. try_from_funded_parts sharing source's columns
    let parts_b = MemoryBudget::tracked_with_quantum(1);
    let single = {
        let mut res = parts_b.try_reserve(0, "single row parts").unwrap();
        let mut cols = try_alloc_exact_vec::<Column>(2, &mut res, "single row parts").unwrap();
        cols.push(source.columns()[0].slice_funded(0, 1, 0, &mut res).unwrap());
        cols.push(source.columns()[1].slice_funded(0, 1, 0, &mut res).unwrap());
        let cols_bytes = (cols.capacity() * std::mem::size_of::<Column>()) as u64;
        let cols_hold = res
            .carve_retained(cols_bytes, "single row parts")
            .unwrap()
            .into_hold()
            .unwrap();
        let index = SharedIndex::try_new_funded(Index::positional(1).unwrap()).unwrap();
        let frame = DataFrame::try_from_funded_parts(
            vec!["price".into(), "volume".into()],
            cols,
            cols_hold,
            index,
            None,
            &mut res,
            &parts_b,
        )
        .unwrap();
        drop(res);
        frame
    };
    let parts_peak = parts_b.report().peak_reserved_bytes;
    assert!(parts_b.report().reserved_bytes > 0);
    drop(single);
    assert_ar7_reclaimed(&parts_b, parts_peak);

    // Source is still alive and intact.
    assert_eq!(source.height(), 64);
}

#[test]
fn index_new_in_funds_from_passed_sink_and_reclaims_on_drop() {
    // weaken-guard: allow AR7-19 M20 excludes buffer headers; exact payload + name + hash validation peak verified
    // 1. Capped budget refuses uniqueness validation for non-monotonic int64 labels.
    let cap_b = MemoryBudget::with_cap_and_quantum(16, 1);
    let err = Index::new_funded(None, IndexKind::Int64(vec![3, 1, 2, 0].into()), &cap_b)
        .unwrap_err();
    assert!(cap_b.is_explicit_cap_refusal(&err), "got {err:?}");
    assert_eq!(cap_b.report().reserved_bytes, 0);
    assert!(cap_b.report().refusal_count >= 1);

    // 2. Bounded 4,096-byte budget funds index validation + storage without double-charging,
    //    directly charges unordered integer-index validation, and reclaims on drop.
    let buf_cost = (4 * std::mem::size_of::<i64>()) as u64;
    let name_cost = "ts".len() as u64;
    let track_b = MemoryBudget::with_cap_and_quantum(4_096, 1);
    let (dt_index, int_index) = {
        // weaken-guard: allow AR7-19 HashMapLayout deleted under AR7-03; verify unordered index hash-set peak > payload
        let mut res = track_b.try_reserve(0, "index new_funded bounded").unwrap();

        let mut ts = try_alloc_exact_vec::<i64>(4, &mut res, "ts").unwrap();
        ts.extend_from_slice(&[10, 20, 30, 40]);
        let ts_carved = res.carve_retained(buf_cost, "ts").unwrap();
        let ts_buf = Buffer::try_from_vec_with_reservation(ts, ts_carved).unwrap();
        let dt_index = Index::new_funded(
            Some("ts".into()),
            IndexKind::Datetime(ts_buf, Tz::Utc),
            &track_b,
        )
        .unwrap();
        assert_eq!(track_b.report().reserved_bytes, buf_cost + name_cost);

        let mut raw = try_alloc_exact_vec::<i64>(4, &mut res, "raw").unwrap();
        raw.extend_from_slice(&[3, 1, 2, 0]);
        let raw_carved = res.carve_retained(buf_cost, "raw").unwrap();
        let raw_buf = Buffer::try_from_vec_with_reservation(raw, raw_carved).unwrap();
        assert_eq!(track_b.report().reserved_bytes, 2 * buf_cost + name_cost);
        track_b.reset_peak();
        let int_index = Index::new_funded(None, IndexKind::Int64(raw_buf), &track_b).unwrap();
        assert!(
            track_b.report().peak_reserved_bytes > 2 * buf_cost + name_cost,
            "unordered integer-index validation must charge hash-set peak"
        );
        drop(res);
        (dt_index, int_index)
    };

    assert_eq!(dt_index.len(), 4);
    assert_eq!(dt_index.name(), Some("ts"));
    assert_eq!(int_index.len(), 4);
    assert_eq!(track_b.report().reserved_bytes, 2 * buf_cost + name_cost);
    let peak = track_b.report().peak_reserved_bytes;
    drop((dt_index, int_index));
    assert_ar7_reclaimed(&track_b, peak);
}

#[test]
fn scalar_write_rejects_oob_and_tracks_cow_without_raw_validity() {
    // Critical regression test (V-01):
    // - OOB col pos, OOB row, and wrong dtype fail cleanly without mutating;
    // - shared column scalar writes debit the caller's ledger via funded COW
    //   and refuse under a 0-byte cap without untracked unshare().
    let mut df = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![10, 20, 30, 40])],
        None,
    )
    .unwrap();
    let snapshot = df.try_clone().unwrap();

    // OOB pos, OOB row, and wrong dtype fail cleanly.
    let check_b = MemoryBudget::tracked_with_quantum(1);
    assert!(matches!(
        df.stage_cell_writes_funded(
            &[CellWrite { col: 1, rows: vec![0], values: Column::i64(vec![99]) }],
            &check_b,
        ),
        Err(VolasError::Index(_))
    ));
    assert!(matches!(
        df.stage_cell_writes_funded(
            &[CellWrite { col: 0, rows: vec![4], values: Column::i64(vec![99]) }],
            &check_b,
        ),
        Err(VolasError::Index(_))
    ));
    assert!(matches!(
        df.stage_cell_writes_funded(
            &[CellWrite { col: 0, rows: vec![1], values: Column::str(vec!["bad".into()]) }],
            &check_b,
        ),
        Err(VolasError::DType(_))
    ));
    assert_eq!(check_b.report().reserved_bytes, 0);
    assert_eq!(df.columns()[0].as_i64().unwrap(), [10, 20, 30, 40]);

    // Shared column write under 0-byte cap refuses COW without mutating df or snapshot.
    let tight_b = MemoryBudget::with_cap_and_quantum(0, 1);
    let err = df
        .stage_cell_writes_funded(
            &[CellWrite { col: 0, rows: vec![1], values: Column::i64(vec![99]) }],
            &tight_b,
        )
        .unwrap_err();
    assert!(tight_b.is_explicit_cap_refusal(&err), "got {err:?}");
    assert_eq!(tight_b.report().reserved_bytes, 0);
    assert!(tight_b.report().refusal_count >= 1);
    assert_eq!(df.columns()[0].as_i64().unwrap(), [10, 20, 30, 40]);
    assert_eq!(snapshot.columns()[0].as_i64().unwrap(), [10, 20, 30, 40]);

    // Shared column write on a tracked budget debits the COW copy on the caller ledger.
    let cow_b = MemoryBudget::tracked_with_quantum(1);
    df.stage_cell_writes_funded(
        &[
            CellWrite { col: 0, rows: vec![1], values: Column::i64(vec![99]) },
            CellWrite { col: 0, rows: vec![2], values: Column::i64_from_options([None]) },
        ],
        &cow_b,
    )
    .unwrap()
    .land();
    let cow_peak = cow_b.report().peak_reserved_bytes;
    assert!(cow_b.report().reserved_bytes > 0, "COW value + validity allocation must be debited");
    assert_eq!(df.columns()[0].as_i64().unwrap()[1], 99);
    assert!(!df.columns()[0].is_valid(2));
    assert_eq!(snapshot.columns()[0].as_i64().unwrap(), [10, 20, 30, 40]);
    assert!(snapshot.columns()[0].is_valid(2));
    drop(df);
    assert_ar7_reclaimed(&cow_b, cow_peak);
}
