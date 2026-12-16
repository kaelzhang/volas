//! Bounded-window compaction, schema identity, budget rollback, and
//! language-neutral error wording tests for `volas-directive::live`.

use volas_compute::IndicatorOptions;
use volas_core::index::Label;
use volas_core::materialization::MemoryReservation;
use volas_core::{CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, VolasError};
use volas_directive::live::{
    BoundRejectionKind, CachePublication, CacheStates, Checkpoint, ServiceError,
    ANCHOR_CHUNK_POINTS, ANCHOR_SPACING,
};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame, PreparedCache, WindowState};

fn close_df(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn col_opt_f64(col: &Column) -> Vec<Option<f64>> {
    (0..col.len())
        .map(|i| col.is_valid(i).then(|| col.get_f64(i)))
        .collect()
}

#[test]
fn bounded_append_rows_and_append_folded_auto_compact_and_warm_up() {
    let options = IndicatorOptions::default();

    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::bounded(
        close_df(&[10.0, 20.0]),
        3,
        &["ema:4@close"],
        options,
        &mut budget,
    )
    .unwrap();
    assert!(!live.is_warmed(), "2-row frame cannot warm ema:4 yet");

    let mut all_values = vec![10.0, 20.0];
    for step in 0..14 {
        let v = 30.0 + step as f64 * 5.0;
        all_values.push(v);
        live.append_rows(&close_df(&[v]), &mut budget).unwrap();
    }
    assert!(live.is_warmed(), "bounded append_rows must observe warmup automatically");
    assert!(
        live.origin() > 0 && live.height() < all_values.len(),
        "bounded append_rows must compact automatically once past drop_bound (origin={}, height={})",
        live.origin(),
        live.height()
    );
    live.refresh_cached(None, &mut budget).unwrap();
    let expected = execute(&close_df(&all_values), &parse("ema:4").unwrap(), options).unwrap();
    let (start, len) = live.logical_range();
    assert_eq!(len, 3);
    let vis_origin = live.origin() + start;
    assert_eq!(
        col_opt_f64(&live.frame().column("ema:4").unwrap().slice(start, start + len).unwrap()),
        col_opt_f64(&expected)[vis_origin..vis_origin + len].to_vec()
    );

    let indexed_close_df = |labels: &[i64], values: &[f64]| {
        DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(values.to_vec())],
            Some(volas_core::Index::from_column(&Column::i64(labels.to_vec())).unwrap()),
        )
        .unwrap()
    };
    let mut folded_live = LiveFrame::bounded(
        indexed_close_df(&[0, 1], &[10.0, 20.0]),
        3,
        &["ema:4@close"],
        options,
        &mut budget,
    )
    .unwrap();
    assert!(!folded_live.is_warmed());

    let folded_labels: Vec<i64> = (1..=15).collect();
    let folded_batch: Vec<f64> = (0..15).map(|i| 25.0 + i as f64 * 5.0).collect();
    folded_live
        .append_folded(&indexed_close_df(&folded_labels, &folded_batch), true, &mut budget)
        .unwrap();
    assert!(folded_live.is_warmed(), "bounded append_folded must observe warmup automatically");
    assert!(
        folded_live.origin() > 0 && folded_live.height() < 16,
        "bounded append_folded must compact automatically once past drop_bound (origin={}, height={})",
        folded_live.origin(),
        folded_live.height()
    );
    folded_live.refresh_cached(None, &mut budget).unwrap();
    let mut expected_inputs = vec![10.0];
    expected_inputs.extend_from_slice(&folded_batch);
    let expected_folded =
        execute(&close_df(&expected_inputs), &parse("ema:4").unwrap(), options).unwrap();
    let (f_start, f_len) = folded_live.logical_range();
    assert_eq!(f_len, 3);
    let f_vis_origin = folded_live.origin() + f_start;
    assert_eq!(
        col_opt_f64(
            &folded_live
                .frame()
                .column("ema:4")
                .unwrap()
                .slice(f_start, f_start + f_len)
                .unwrap()
        ),
        col_opt_f64(&expected_folded)[f_vis_origin..f_vis_origin + f_len].to_vec()
    );
}

#[test]
fn live_frame_new_rejects_conflicting_column_identities() {
    let df_alias = DataFrame::new(
        vec!["close".into(), "ma:5".into(), "MA:05".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0]),
            Column::f64(vec![4.0, 5.0, 6.0]),
            Column::f64(vec![7.0, 8.0, 9.0]),
        ],
        None,
    )
    .unwrap();
    let err = LiveFrame::new(df_alias)
        .err()
        .expect("LiveFrame::new must reject columns sharing directive identity");
    assert!(
        matches!(err, VolasError::Value(ref msg) if msg.contains("conflicting data columns")),
        "unexpected error: {err:?}"
    );

    let df_case = DataFrame::new(
        vec!["OBV".into(), "obv".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![3.0, 4.0])],
        None,
    )
    .unwrap();
    let err = LiveFrame::new(df_case)
        .err()
        .expect("LiveFrame::new must reject case-conflicting directive identities");
    assert!(matches!(err, VolasError::Value(_)), "unexpected error: {err:?}");
}

#[test]
fn try_clone_mid_flight_oom_rolls_back_budget() {
    let rows = ANCHOR_SPACING * (ANCHOR_CHUNK_POINTS + 2);
    let values: Vec<f64> = (1..=rows).map(|i| i as f64).collect();
    let make_live = || {
        let mut live = LiveFrame::new(close_df(&values)).unwrap();
        let mut host = MemoryBudget::host_default();
        for expr in ["ema:3", "ema:5"] {
            let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
            live.install_computed(expr, ast, IndicatorOptions::default(), &mut host)
                .unwrap();
        }
        live
    };

    let mut lo = 0_u64;
    let mut hi = 512 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let live = make_live();
        let mut probe = MemoryBudget::with_cap(Some(mid));
        if live.try_clone(&mut probe).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let min_cap = lo;
    assert!(min_cap > 1, "expected positive try_clone budget, got {min_cap}");

    let live = make_live();
    let mut fail_budget = MemoryBudget::with_cap(Some(min_cap - 1));
    let err = live
        .try_clone(&mut fail_budget)
        .err()
        .expect("try_clone at min_cap - 1 must fail");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(fail_budget.committed(), 0, "mid-flight try_clone OOM must roll back committed bytes to 0");
}

#[test]
fn bounded_and_anchor_publish_enforce_tight_budget_with_real_cap() {
    let cap = 64_u64;
    let mut tight = MemoryBudget::with_cap(Some(cap));
    let vals: Vec<f64> = (1..=32).map(|i| i as f64).collect();
    let err = LiveFrame::bounded(
        close_df(&vals),
        4,
        &["ema:5"],
        IndicatorOptions::default(),
        &mut tight,
    )
    .err()
    .expect("LiveFrame::bounded under 64-byte cap must fail");
    match err {
        VolasError::Memory(msg) => {
            assert!(
                msg.contains(&format!("memory budget of {cap} bytes")),
                "bounded OOM must report real caller cap {cap}, got: {msg}"
            );
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(tight.committed(), 0);

    let options = IndicatorOptions::default();
    let base_vals: Vec<f64> = (1..=600).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_df(&base_vals)).unwrap();
    let node = bind_live_frame(&live, &parse("ema:2").unwrap()).unwrap();
    let mut host = MemoryBudget::host_default();
    live.install_computed("ema:2", node, options, &mut host).unwrap();
    let installed = host.committed();
    let derived = live.drop_columns(&[], &mut host).unwrap();
    assert_eq!(host.committed() - installed, derived.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
    drop(derived);
    assert_eq!(host.committed(), installed);
    live.compact_to(550, &mut host).unwrap();

    let fresh_df = DataFrame::new(vec!["close".into()],
        vec![live.frame().column("close").unwrap().clone()], None).unwrap();
    let mut fresh_live = LiveFrame::new(fresh_df).unwrap();
    let fresh_node = bind_live_frame(&fresh_live, &parse("ema:2").unwrap()).unwrap();
    PreparedCache::prepare_in(&fresh_live, &fresh_node, "ema:2", 0, options, &mut host)
        .unwrap()
        .publish_in(&mut fresh_live, &mut host)
        .unwrap();
    let tail = fresh_live.frame().column("ema:2").unwrap().clone();
    let anchor = fresh_live
        .computed_anchors_ref("ema:2")
        .unwrap()
        .nearest(550)
        .expect("freshly cached 550-row ema:2 records a periodic anchor");
    let binding_key = live.computed_binding_key("ema:2").unwrap().to_owned();
    let anchor_binding = live
        .checkpoint_binding(binding_key.clone().into(), options, 50, 50 + anchor.at + 1)
        .unwrap();
    let anchor_cp = Checkpoint::with_state_in(anchor_binding, anchor.state.clone().unwrap(), &mut host).unwrap();
    let source_binding = Some(live.checkpoint_binding(binding_key.into(), options, 50, 600).unwrap());

    let publish_cap = tail.allocated_bytes() as u64 + 16;
    let mut publish_budget = MemoryBudget::with_cap(Some(publish_cap));
    let err = live
        .publish_computed_in(
            "ema:2",
            CachePublication::Rows {
                from: 0,
                tail: &tail,
                continues: false,
                states: CacheStates::Endpoints([None, None]),
                anchors: vec![anchor_cp],
                pending: None,
                source_binding,
            },
            &mut publish_budget,
        )
        .expect_err("tight budget must reject anchor publication");
    match err {
        VolasError::Memory(msg) => {
            assert!(
                msg.contains(&format!("memory budget of {publish_cap} bytes")),
                "anchor publish OOM must report real caller cap {publish_cap}, got: {msg}"
            );
            assert!(
                !msg.contains("memory budget of 16 bytes")
                    && !msg.contains("memory budget of 0 bytes"),
                "anchor publish OOM must not report forged local remainder: {msg}"
            );
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(publish_budget.committed(), 0);
}

#[test]
fn non_float_slab_slice_rows_tight_budget_no_double_charge() {
    let rows = ANCHOR_SPACING * 2 + 20;
    let close = Column::f64((1..=rows).map(|i| i as f64).collect());
    let tag = Column::i64((1..=rows).map(|i| i as i64).collect());
    let df = DataFrame::new(vec!["close".into(), "tag".into()], vec![close, tag], None).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let mut host = MemoryBudget::host_default();
    let ast = bind_live_frame(&live, &parse("ema:3").unwrap()).unwrap();
    live.install_computed("ema:3", ast, IndicatorOptions::default(), &mut host)
        .unwrap();

    let start = ANCHOR_SPACING + 10;
    let mut lo = 0_u64;
    let mut hi = 512 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut probe = MemoryBudget::with_cap(Some(mid));
        if live.slice_rows(start, rows, &mut probe).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let min_cap = lo;

    let mut fail_budget = MemoryBudget::with_cap(Some(min_cap - 1));
    assert!(matches!(
        live.slice_rows(start, rows, &mut fail_budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(fail_budget.committed(), 0);

    let mut ok_budget = MemoryBudget::with_cap(Some(min_cap));
    let sliced = live.slice_rows(start, rows, &mut ok_budget).unwrap();
    assert_eq!(sliced.origin(), start);
    assert_eq!(sliced.height(), rows - start);
    assert!(ok_budget.committed() <= u128::from(min_cap));
}

#[test]
fn rust_bounded_errors_are_language_neutral() {
    let assert_neutral = |err: VolasError| {
        let msg = err.to_string();
        for forbidden in ["max_lookback=", "(max_lookback)", "df.rename", "df[", "DataFrame("] {
            assert!(
                !msg.contains(forbidden),
                "volas-directive error leaked Python wording {forbidden:?}: {msg}"
            );
        }
    };

    assert_neutral(WindowState::new(usize::MAX, usize::MAX).unwrap_err());

    let mut budget = MemoryBudget::host_default();
    assert_neutral(
        LiveFrame::bounded(
            close_df(&[1.0, 2.0, 3.0]),
            4,
            &[],
            IndicatorOptions::default(),
            &mut budget,
        )
        .err()
        .unwrap(),
    );

    let df_exact = DataFrame::new(
        vec!["close".into(), "1".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![3.0, 4.0])],
        None,
    )
    .unwrap();
    assert_neutral(
        LiveFrame::bounded(df_exact, 2, &["1.0"], IndicatorOptions::default(), &mut budget)
            .err()
            .unwrap(),
    );

    let df_shared = DataFrame::new(
        vec!["close".into(), "1.0".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![3.0, 4.0])],
        None,
    )
    .unwrap();
    assert_neutral(
        LiveFrame::bounded(df_shared, 2, &["1"], IndicatorOptions::default(), &mut budget)
            .err()
            .unwrap(),
    );

    let mut live = LiveFrame::bounded(
        close_df(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        3,
        &["mom:2"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    let ma8 = bind_live_frame(&live, &parse("ma:8").unwrap()).unwrap();
    assert_neutral(live.check_kept(&ma8, "ma:8").unwrap_err());

    match live.materialize_refresh_with(
        "ema:5", &mut budget, |_, cached, _| Ok(cached), |error| error,
    ).err().unwrap() {
        ServiceError::Bound(rej) => {
            assert_eq!(rej.text, "ema:5");
            assert!(matches!(rej.kind, BoundRejectionKind::Recursive { .. }));
            assert_neutral(VolasError::from(rej));
        }
        other => panic!("expected ServiceError::Bound, got {other:?}"),
    }

    match live
        .project_columns(&["close".into(), "mom:9".into()], None, &mut budget)
        .err()
        .unwrap()
    {
        ServiceError::Bound(rej) => {
            assert_eq!(rej.text, "mom:9");
            assert!(matches!(
                rej.kind,
                BoundRejectionKind::WindowLookback {
                    required: 9,
                    kept: 2
                }
            ));
            assert_neutral(VolasError::from(rej));
        }
        other => panic!("expected ServiceError::Bound, got {other:?}"),
    }

    let df_lossy = DataFrame::new(
        vec!["lossy".into()],
        vec![Column::f64(vec![0.1, 2.0, 3.0, 4.0, 5.0])],
        None,
    )
    .unwrap();
    let live_lossy = LiveFrame::with_window(df_lossy, WindowState::new(2, 3).unwrap()).unwrap();
    assert_neutral(
        live_lossy
            .prepare_whole_column_in("lossy", Column::f32(vec![10.0, 20.0]), &mut MemoryBudget::host_default())
            .unwrap_err(),
    );
}

#[test]
fn append_folded_tail_failure_leaves_last_row_unchanged() {
    let base_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![0, 1, 2, 3].into())).unwrap();
    let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], Some(base_idx)).unwrap();
    let mut live = LiveFrame::new(base.clone()).unwrap();
    let _shared = base;
    let incoming_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64((3..104).collect::<Vec<i64>>().into())).unwrap();
    let mut incoming_vals = vec![99.0];
    incoming_vals.extend((0..100).map(|i| 100.0 + i as f64));
    let incoming = DataFrame::new(vec!["close".into()], vec![Column::f64(incoming_vals)], Some(incoming_idx)).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(256));
    let err = live.append_folded(&incoming, true, &mut tight).expect_err("tight budget must refuse tail append");
    assert!(matches!(err, VolasError::Memory(_)), "unexpected error: {err:?}");
    assert_eq!(live.frame().height(), 4);
    assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
}

#[test]
fn column_assignment_rejects_mismatched_length_without_panic_or_mutation() {
    let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], None).unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let mut host = MemoryBudget::host_default();
    let err = live.assign_column_with_tf("close", Column::f64(vec![2.0, 4.0]), None, &mut host).expect_err("short data column must be rejected");
    assert!(matches!(err, VolasError::Shape(_)), "expected Shape, got {err:?}");
    assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
    let ast = (*parse("ema:3").unwrap()).clone();
    live.install_computed("ema:3", ast, IndicatorOptions::default(), &mut host).unwrap();
    assert!(live.is_computed("ema:3"));
    let err = live.assign_column_with_tf("ema:3", Column::f64(vec![1.0, 2.0]), None, &mut host).expect_err("short replacement of computed column must be rejected");
    assert!(matches!(err, VolasError::Shape(_)), "expected Shape, got {err:?}");
    assert!(live.is_computed("ema:3"));
}

#[test]
fn append_folded_in_without_replace_respects_caller_budget() {
    let base_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![0, 1, 2, 3].into())).unwrap();
    let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], Some(base_idx)).unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let incoming_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![4, 5].into())).unwrap();
    let incoming = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![10.0, 12.0])], Some(incoming_idx)).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(1));
    let err = live.append_folded(&incoming, false, &mut tight).expect_err("tight budget must refuse non-replacing folded append");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(live.frame().height(), 4);
}

#[test]
fn apply_cell_writes_respects_caller_budget() {
    let base = DataFrame::new(vec!["tag".into()], vec![Column::str(vec!["alpha".to_string(); 512])], None).unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(512));
    let err = live
        .apply_cell_writes(vec![volas_core::CellWrite { col: 0, rows: vec![0], values: Column::str(vec!["beta".to_string()]) }], &mut tight)
        .expect_err("tight budget must refuse cell write allocation");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0);
    match live.frame().column("tag").unwrap().view() {
        volas_core::ColumnView::Str(s, _) => assert_eq!(s.get(0), "alpha"),
        other => panic!("expected Utf8 column, got {other:?}"),
    }
}

#[test]
fn append_rows_in_enforces_budget_on_lossless_conversion() {
    let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])], None).unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let incoming = DataFrame::new(vec!["close".into()], vec![Column::i64((10..1034).collect())], None).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(10_240));
    let err = live.append_rows(&incoming, &mut tight).expect_err("lossless conversion in append_rows must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0, "refused append_rows must not leak budget");
    assert_eq!(live.frame().height(), 4, "frame height must stay unchanged");
    assert_eq!(live.frame().column("close").unwrap().get_f64(3), 4.0);
}

#[test]
fn append_folded_in_enforces_budget_on_tail_lossless_conversion() {
    let labelled = |labels: std::ops::Range<i64>, col| DataFrame::new(vec!["close".into()], vec![col],
        Some(Index::new(None, IndexKind::Int64(labels.collect::<Vec<_>>().into())).unwrap())).unwrap();
    let mut live = LiveFrame::new(labelled(0..4, Column::f64(vec![2.0, 4.0, 6.0, 8.0]))).unwrap();
    let incoming = labelled(3..1028, Column::i64((10..1035).collect()));
    let same_dtype = labelled(3..1028, Column::f64((10..1035).map(|v| v as f64).collect()));
    let cap = (2 * 1028 * size_of::<i64>() + 4096) as u64;
    let mut measure = MemoryBudget::with_cap(Some(cap));
    let mut probe = live.try_clone(&mut MemoryBudget::host_default()).unwrap();
    probe.append_folded(&same_dtype, true, &mut measure).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(cap));
    let err = live.append_folded(&incoming, true, &mut tight).expect_err("tail lossless conversion in append_folded must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0, "refused append_folded must not leak budget");
    assert_eq!(live.frame().height(), 4, "frame height must stay unchanged");
    assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
}

fn leave_headroom(budget: &mut MemoryBudget, bytes: u128) -> MemoryReservation {
    let held = budget.remaining() - bytes;
    MemoryReservation::try_reserve(budget, 1, held, "held buffer").unwrap()
}

#[test]
fn spare_float_capacity_admits_appends_without_reserving_the_column_again() {
    let mut values = Vec::with_capacity(4098);
    values.resize(4096, 1.0);
    let mut live = LiveFrame::new(DataFrame::new(
        vec!["close".into()], vec![Column::f64(values)], None,
    ).unwrap()).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(100_000));
    let expected = (4098 * size_of::<f64>()) as u128;
    live.append_rows(&close_df(&[]), &mut budget).unwrap();
    assert_eq!(budget.committed(), expected);
    live.append_rows_with_tf(&close_df(&[2.0]), None, &mut budget).unwrap();
    let ballast = leave_headroom(&mut budget, 0);
    live.append_rows(&close_df(&[3.0]), &mut budget).unwrap();
    assert_eq!(budget.committed(), expected + ballast.bytes());
    assert_eq!(&live.frame().column("close").unwrap().as_f64().unwrap()[4095..], &[1.0, 2.0, 3.0]);
}

#[test]
fn fulfilled_write_does_not_label_the_next_append_as_a_write() {
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(close_df(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    let ast = bind_live_frame(&live, &parse("ma:2").unwrap()).unwrap();
    live.install_computed("ma:2", ast, IndicatorOptions::default(), &mut budget).unwrap();
    live.apply_cell_writes(vec![CellWrite { col: 0, rows: vec![1], values: Column::f64(vec![8.0]) }], &mut budget).unwrap();
    assert_eq!(live.stale_cause(), Some("a column write"));
    live.refresh_cached(None, &mut budget).unwrap();
    assert_eq!(live.frame().column("ma:2").unwrap().get_f64(2), 5.5);
    assert_eq!(live.stale_cause(), None);
    live.append_rows(&close_df(&[5.0]), &mut budget).unwrap();
    assert_eq!(live.stale_cause(), Some("an append"));
}

#[test]
fn duplicate_install_updates_metadata_through_the_install_path() {
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(close_df(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    let options = IndicatorOptions::default();
    let ast = bind_live_frame(&live, &parse("ma:2").unwrap()).unwrap();
    live.install_computed("ma:2", ast.clone(), options, &mut budget).unwrap();
    let key: std::sync::Arc<str> = live.computed_binding_key("ma:2").unwrap().into();
    let mut reach = volas_directive::lookback::reach(&ast);
    reach.lookback += 1;
    let values = live.frame().column("ma:2").unwrap().clone();
    let source = live.checkpoint_binding(key.clone(), options, 0, 4).unwrap();
    live.publish_computed_in("ma:2", CachePublication::Install {
        values, directive: ast, reach, states: [None, None], anchors: Vec::new(),
        options, binding_key: key.clone(), source_binding: Some(source.clone()),
    }, &mut budget).unwrap();
    assert_eq!(live.computed_binding_key("ma:2"), Some(key.as_ref()));
    assert!(live.proves_checkpoint(&source));
    live.append_rows(&close_df(&[5.0]), &mut budget).unwrap();
    assert_eq!(live.shared_stale_computed_columns(Some("ma:2")).next().unwrap().reach.lookback, reach.lookback);
}

#[test]
fn cell_writes_admit_the_source_directory_and_preserve_refused_batches() {
    use volas_directive::live::GenerationSpan;

    let rows = |start: usize, end: usize| DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64((start..end).map(|i| 100.0 + (i % 7) as f64).collect()),
             Column::f64((start..end).map(|i| 1000.0 + i as f64).collect())],
        None,
    ).unwrap();
    // Both rewrites reserve three span slots plus the shared vector owner.
    let directory = (3 * size_of::<GenerationSpan>() + size_of::<Vec<GenerationSpan>>()
        + 2 * size_of::<usize>()) as u128;
    for bounded in [false, true] {
        let mut refused = false;
        let mut accepted = false;
        for free in (0..=4096_u128).step_by(8) {
            let mut budget = MemoryBudget::with_cap(Some(16_384));
            let (mut live, col, row) = if bounded {
                let mut live = LiveFrame::bounded(rows(0, 16), 3, &["ma:5"],
                    IndicatorOptions::default(), &mut budget).unwrap();
                for row in 16..19 {
                    live.append_rows(&rows(row, row + 1), &mut budget).unwrap();
                }
                assert!(live.has_stale_computed());
                let (start, visible) = live.logical_range();
                (live, 1, start + visible - 2)
            } else {
                let mut live = LiveFrame::new(close_df(&(0..50).map(f64::from).collect::<Vec<_>>())).unwrap();
                live.append_rows(&close_df(&[]), &mut budget).unwrap();
                live.compact_to(36, &mut budget).unwrap();
                live.append_rows(&close_df(&[0.0]), &mut budget).unwrap();
                (live, 0, 18)
            };
            let start = live.logical_range().0;
            let before_values = col_opt_f64(&live.frame().columns()[col]);
            let before_data = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            live.frame().columns(), Some(live.frame().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
            let before = live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
            assert_eq!(budget.committed(), before);
            let ballast = leave_headroom(&mut budget, free);
            let result = if bounded {
                live.write_cells_with_tf(vec![(col, vec![row - start], Column::f64(vec![777.0]))], None, &mut budget).map(drop)
            } else {
                live.apply_cell_writes(vec![CellWrite { col, rows: vec![row], values: Column::f64(vec![777.0]) }], &mut budget)
            };
            match result {
                Err(VolasError::Memory(_)) => {
                    refused = true;
                    assert_eq!(col_opt_f64(&live.frame().columns()[col]), before_values);
                    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            live.frame().columns(), Some(live.frame().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), before_data);
                    assert_eq!(live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
                    assert_eq!(budget.committed(), before + ballast.bytes());
                }
                Ok(()) => {
                    accepted = true;
                    let mut expected = before_values;
                    expected[row] = Some(777.0);
                    assert_eq!(col_opt_f64(&live.frame().columns()[col]), expected);
                    let bytes = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            live.frame().columns(), Some(live.frame().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap() + (before - before_data) + directory;
                    assert_eq!(live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap(), bytes);
                    assert_eq!(budget.committed(), bytes + ballast.bytes());
                    break;
                }
                Err(err) => panic!("unexpected cell-write error at {free} bytes of headroom: {err}"),
            }
        }
        assert!(refused && accepted, "bounded={bounded}");
    }
}

#[test]
fn tracked_growth_and_assignment_charge_only_coexisting_new_buffers() {
    const N: usize = 4096;
    let input = |from: usize, len: usize| DataFrame::new(
        ["close", "open", "high", "low", "volume"].map(str::to_owned).to_vec(),
        (0..5).map(|col| Column::f64((from..from + len).map(|row| (row + col) as f64).collect())).collect(),
        Some(Index::new(None, IndexKind::Int64((from as i64..(from + len) as i64).collect::<Vec<_>>().into())).unwrap()),
    ).unwrap();
    for directives in [&[][..], &["ma:5", "ema:10", "mom:3"][..]] {
        let mut budget = MemoryBudget::with_cap(Some(2_000_000));
        let mut live = LiveFrame::new(input(0, N)).unwrap();
        for &expr in directives {
            let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
            live.install_computed(expr, ast, IndicatorOptions::default(), &mut budget).unwrap();
        }
        live.append_rows(&input(N, 0), &mut budget).unwrap();
        // Full buffers double. The new allocation coexists with the old one.
        // Each cached output may also need a bitmap for its new missing row.
        let words = (2 * N * size_of::<f64>()) as u128;
        let mask = (2 * N / 8) as u128 + volas_core::BUFFER_OWNER_BYTES
            + volas_core::materialization::VALIDITY_OWNER_BYTES;
        let headroom = (6 + directives.len() as u128) * words + directives.len() as u128 * mask;
        let ballast = leave_headroom(&mut budget, headroom);
        live.append_rows(&input(N, 1), &mut budget).unwrap();
        assert_eq!(live.frame().index().allocated_bytes(), words);
        for (i, col) in live.frame().columns()[..5].iter().enumerate() {
            assert_eq!(col.allocated_bytes(), words);
            assert_eq!(col.get_f64(N), (N + i) as f64);
        }
        assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap() + ballast.bytes());
        drop(ballast);
        let before = budget.committed();
        let assignment_bytes = ((N + 1) * size_of::<f64>()) as u128;
        let values = Column::f64(vec![42.0; N + 1]);
        let ballast = leave_headroom(&mut budget, assignment_bytes);
        assert!(matches!(
            live.assign_column_with_tf("tag", values.clone(), None, &mut budget),
            Err(VolasError::Memory(message)) if message.contains("frame column names")
        ));
        assert_eq!(budget.committed(), before + ballast.bytes());
        assert!(!live.frame().has_column("tag"));
        drop(ballast);

        let width = live.width() + 1;
        let name_bytes = live.frame().names().iter().map(String::len).sum::<usize>() + 3;
        let buckets = if width == 6 { 8 } else { 16 };
        let schema_bytes = (width * (size_of::<String>() + size_of::<Column>()) + 2 * name_bytes
            + buckets * (size_of::<(String, usize)>() + 1) + 16) as u128
            + volas_core::materialization::state::share_bytes::<Vec<String>>() as u128
            + volas_core::materialization::state::share_bytes::<volas_core::SeededHashMap<String, usize>>() as u128;
        let ballast = leave_headroom(&mut budget, assignment_bytes + schema_bytes - 1);
        assert!(matches!(
            live.assign_column_with_tf("tag", values.clone(), None, &mut budget),
            Err(VolasError::Memory(_))
        ));
        assert!(!live.frame().has_column("tag"));
        assert_eq!(budget.committed(), before + ballast.bytes());
        drop(ballast);

        let ballast = leave_headroom(&mut budget, assignment_bytes + schema_bytes);
        live.assign_column_with_tf("tag", values, None, &mut budget).unwrap();
        assert_eq!(budget.committed(), before + ballast.bytes() + assignment_bytes);
        assert_eq!(live.frame().column("tag").unwrap().as_f64().unwrap(), &[42.0; N + 1]);
    }
}

#[test]
fn unlabelled_folded_tails_continue_positionally_and_keep_the_folded_value() {
    let mut budget = MemoryBudget::host_default();
    for (seed, batch, expected) in [
        (&[0.0, 1.0, 2.0][..], &[20.0, 3.0, 4.0][..], &[0.0, 1.0, 20.0, 3.0, 4.0][..]),
        (&[0.0, 1.0][..], &[10.0, 2.0][..], &[0.0, 10.0, 2.0][..]),
    ] {
        let mut live = LiveFrame::new(close_df(seed)).unwrap();
        live.append_folded(&close_df(batch), true, &mut budget).unwrap();
        assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), expected);
        assert_eq!(live.height(), expected.len());
        for i in 0..live.height() {
            assert_eq!(live.frame().index().label_at(i), Label::I64(i as i64));
        }
    }
    for (index, mismatch) in [
        (IndexKind::Int64(vec![4, 8].into()), IndexKind::Int64(vec![7, 9].into())),
        (IndexKind::Datetime(vec![4, 8].into(), volas_core::Tz::Utc), IndexKind::Datetime(vec![7, 9].into(), volas_core::Tz::Utc)),
        (IndexKind::Str(volas_core::StrBuffer::from_vec(vec!["a".into(), "c".into()])),
         IndexKind::Str(volas_core::StrBuffer::from_vec(vec!["b".into(), "d".into()]))),
    ] {
        let labelled = |kind| DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])],
            Some(Index::new(None, kind).unwrap())).unwrap();
        let mut live = LiveFrame::new(labelled(index)).unwrap();
        assert!(matches!(live.append_folded(&labelled(mismatch), true, &mut budget), Err(VolasError::Index(_))));
        assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[1.0, 2.0]);
    }
    let seed: Vec<_> = (0..61).map(f64::from).collect();
    for compact in [false, true] {
        let mut live = LiveFrame::bounded(close_df(&seed), 24, &["ma:5", "ema:10"],
            IndicatorOptions::default(), &mut budget).unwrap();
        if compact {
            let keep = live.window().unwrap().capacity();
            live.compact_to(keep, &mut budget).unwrap();
            assert!(live.origin() > 0, "the positional tail must exercise a compacted Range index");
        }
        let before = live.height();
        live.append_folded(&close_df(&[600.0, 610.0, 620.0, 630.0, 640.0]), true, &mut budget).unwrap();
        assert_eq!(live.height(), before + 4);
        assert_eq!(&live.frame().column("close").unwrap().as_f64().unwrap()[before - 1..],
            &[600.0, 610.0, 620.0, 630.0, 640.0]);
        for i in 0..live.height() {
            assert_eq!(live.frame().index().label_at(i), Label::I64((live.origin() + i) as i64));
        }
    }
}

#[test]
fn unlabelled_single_fold_replaces_the_last_range_row_before_and_after_compaction() {
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::bounded(
        close_df(&[10.0, 20.0, 30.0, 40.0]), 3, &["ma:2"],
        IndicatorOptions::default(), &mut budget,
    ).unwrap();
    let replacement = close_df(&[80.0]);
    live.append_folded(&replacement, true, &mut budget).unwrap();
    let expected = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![10.0, 20.0, 30.0, 80.0])],
        Some(Index::new(None, IndexKind::Range { start: 0, len: 4 }).unwrap()),
    ).unwrap();
    assert!(live.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap().equals(&expected));

    let mut compacted = LiveFrame::bounded(
        close_df(&[10.0, 20.0, 30.0, 40.0]), 3, &["ma:2"],
        IndicatorOptions::default(), &mut budget,
    ).unwrap();
    compacted.compact_to(3, &mut budget).unwrap();
    assert_eq!(compacted.origin(), 1);
    assert_eq!(compacted.frame().index().kind(), &IndexKind::Range { start: 1, len: 3 });
    compacted.append_folded(&replacement, true, &mut budget).unwrap();
    let expected = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![20.0, 30.0, 80.0])],
        Some(Index::new(None, IndexKind::Range { start: 1, len: 3 }).unwrap()),
    ).unwrap();
    assert!(compacted.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap().equals(&expected));
}

#[test]
fn slicing_after_a_repair_keeps_a_checkpoint_without_the_superseded_loss() {
    use volas_core::{CellWrite, MemoryReservation, VolasError};

    let frame = |values: Vec<i64>| {
        DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap()
    };
    // The nested window makes compaction read row 10 to seal its new checkpoint.
    let name = "rsi:3@(midpoint:4)";
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(frame((1..=10).collect())).unwrap();
    live.install_computed(name, parse(name).unwrap().as_ref().clone(), Default::default(), &mut budget).unwrap();
    live.append_rows(&frame([vec![(1_i64 << 53) + 1], (12..=700).collect()].concat()), &mut budget).unwrap();
    live.compact_to(692, &mut budget).unwrap();
    assert_eq!(live.origin(), 8);
    let loss = live.computed_history_lost(name);
    assert!(matches!(loss, Some(VolasError::PrecisionLoss(message)) if message.ends_with("row 10")),
        "loss {loss:?}, checkpoint {:?}", live.computed_checkpoint(name).map(|point| point.at));
    assert!(live.computed_checkpoint(name).is_none());
    live.apply_cell_writes(vec![CellWrite { col: 0, rows: vec![2], values: Column::i64(vec![11]) }], &mut budget).unwrap();

    let selected = live.slice_rows(532, 552, &mut budget).unwrap();
    let image = budget.transient(|scope| selected.continuation(scope)).unwrap();
    assert_eq!(image.origin, 540);
    assert_eq!(image.computed[0].checkpoint.as_ref().unwrap().at, 539);
    assert_eq!(image.computed[0].lost, None);
    let node = selected.computed_directive(name).unwrap();
    let mut restored = LiveFrame::new(selected.frame().try_clone().unwrap()).unwrap().with_continuation(
        image,
        |_| Ok((node.clone(), volas_directive::lookback::reach(node))),
        |_, _| true,
        MemoryReservation::untracked(),
        &mut budget,
    ).unwrap();
    restored.refresh_cached(Some(name), &mut budget).unwrap();
    let output = restored.frame().column(name).unwrap();
    assert_eq!(output.len(), 20);
    for row in 0..output.len() {
        assert!(output.is_valid(row));
        assert_eq!(output.get_f64(row).to_bits(), 100.0_f64.to_bits());
    }
}

#[test]
fn compacted_refusal_preserves_the_original_absolute_input_row() {
    use volas_core::{CellWrite, VolasError};

    let name = "ema:3@(midpoint:3@close)";
    let options = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..Default::default() };
    let frame = DataFrame::new(vec!["close".into()], vec![Column::i64((1..=100).collect())], None).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(frame).unwrap();
    live.install_computed(name, parse(name).unwrap().as_ref().clone(), options, &mut budget).unwrap();
    live.compact_to(80, &mut budget).unwrap();
    assert_eq!(live.origin(), 20);
    live.apply_cell_writes(vec![CellWrite {
        col: 0, rows: vec![1], values: Column::i64(vec![(1_i64 << 53) + 1]),
    }], &mut budget).unwrap();
    live.compact_to(78, &mut budget).unwrap();
    assert_eq!(live.origin(), 22);
    let Some(VolasError::PrecisionLoss(message)) = live.computed_history_lost(name) else {
        panic!("expected loss evidence from the removed input row");
    };
    assert!(message.ends_with("row 21"), "{message}");
    assert!(matches!(live.refresh_cached(Some(name), &mut budget),
        Err(VolasError::PrecisionLoss(message)) if message.ends_with("row 21")));
}
