//! Bounded-window compaction, schema identity, budget rollback, and
//! language-neutral error wording tests for `volas-directive::live`.

use volas_compute::IndicatorOptions;
use volas_core::{Column, DataFrame, MemoryBudget, VolasError};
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
    live.compact_to(550, &mut host).unwrap();

    let fresh_df = DataFrame::new(
        vec!["close".into()],
        vec![live.frame().column("close").unwrap().clone()],
        None,
    )
    .unwrap();
    let mut fresh_live = LiveFrame::new(fresh_df).unwrap();
    let fresh_node = bind_live_frame(&fresh_live, &parse("ema:2").unwrap()).unwrap();
    PreparedCache::prepare(&fresh_live, &fresh_node, "ema:2", 0, options)
        .unwrap()
        .publish(&mut fresh_live)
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
    let anchor_cp = Checkpoint::with_state(anchor_binding, anchor.state.clone().unwrap()).unwrap();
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

    match live.materialize_refresh("ema:5", &mut budget).err().unwrap() {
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
fn bounded_live_frame_ten_thousand_appends_and_refreshes_track_resident_bytes() {
    let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let seed: Vec<f64> = (1..=30).map(|i| i as f64).collect();
    let mut live = LiveFrame::bounded(
        close_df(&seed),
        50,
        &["ma:20"],
        IndicatorOptions::default(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), live.retained_bytes());

    let mut max_committed = budget.committed();
    let mut saw_refund = false;
    for step in 1..=10_000_usize {
        let before = budget.committed();
        let row = close_df(&[(30 + step) as f64]);
        live.append_rows(&row, &mut budget).unwrap();
        assert_eq!(budget.committed(), live.retained_bytes());
        if budget.committed() < before {
            saw_refund = true;
        }
        live.refresh_cached(None, &mut budget).unwrap();
        assert_eq!(budget.committed(), live.retained_bytes());
        max_committed = max_committed.max(budget.committed());
    }
    assert!(saw_refund, "bounded compaction must refund dropped rows");
    assert!(
        max_committed <= 64 * 1024,
        "10_000 bounded appends+refreshes must stay bounded under 64 KiB, peaked at {max_committed}"
    );

    let committed_before_err = budget.committed();
    let bad_row = DataFrame::new(vec!["other".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    assert!(live.append_rows(&bad_row, &mut budget).is_err());
    assert_eq!(budget.committed(), committed_before_err);
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn append_rows_fast_path_tracks_cached_columns_bitmap_index_and_widening_with_zero_shortfall() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let base_idx = volas_core::Index::integer_range(None, 0, 2, 64).unwrap();
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((1..=64).map(|i| i as f64).collect())],
        Some(base_idx),
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    assert!(matches!(live.frame().index().kind(), volas_core::IndexKind::IntRange(_)));
    for expr in ["ema:10", "ma:5", "mom:3", "ma:7", "ema:4"] {
        let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
        live.install_computed(expr, ast, options, &mut budget).unwrap();
    }
    assert_eq!(budget.committed(), live.retained_bytes());

    // 1. Append 1000 rows with i32 -> f64 widening, NA-bitmap materialization,
    //    IntRange -> Int64 index materialization, and 5 cached columns.
    let mut labels = Vec::with_capacity(1000);
    for i in 0..1000_i64 {
        labels.push(200 + i * 3 + if i == 0 { 1 } else { 0 });
    }
    let incoming_idx = volas_core::Index::from_column(&Column::i64(labels)).unwrap();
    let validity = volas_core::Validity::from_valid_iter(1000, (0..1000).map(|i| i != 10)).unwrap();
    let incoming_col = Column::i32_with((1..=1000).collect(), validity).unwrap();
    let incoming = DataFrame::new(vec!["close".into()], vec![incoming_col], Some(incoming_idx)).unwrap();

    live.append_rows(&incoming, &mut budget).unwrap();
    assert!(matches!(live.frame().index().kind(), volas_core::IndexKind::Int64(_)));
    assert_eq!(
        budget.committed(),
        live.retained_bytes(),
        "append_rows fast path must have zero reservation shortfall"
    );
    // Independent lower-bound oracle: 6 f64 columns (1 data + 5 cached) * 1064 * 8 + 1064 * 8 index.
    let min_expected_bytes = (6u128 * 1064 * 8) + (1064 * 8);
    assert!(
        budget.committed() >= min_expected_bytes,
        "committed {} must cover at least {} bytes of 6 columns + Int64 index",
        budget.committed(),
        min_expected_bytes
    );
    drop(live);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn append_folded_tight_budget_cow_split_and_cross_budget_rollback() {
    // 1. Tight-budget test (< 2.1x retained, no false refusal) + zero-slack behavioral gate
    //    proving zero +128 fudge constant in estimate_append_retained_upper.
    let n = 100_001_usize;
    let idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((0..n as i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..n).map(|i| i as f64).collect())],
        Some(idx),
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let exact_retained = live.retained_bytes();
    let cap = exact_retained as u64;
    let mut exact_budget = MemoryBudget::with_cap(Some(cap));
    let fold_idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64(vec![(n - 1) as i64].into()),
    )
    .unwrap();
    let fold_row = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![999_999.0])],
        Some(fold_idx),
    )
    .unwrap();
    // Sole-owner in-place last-row fold needs 0 extra bytes; any +128 fudge would fail at cap == retained.
    live.append_folded(&fold_row, true, &mut exact_budget).unwrap();
    assert_eq!(exact_budget.committed(), live.retained_bytes());
    assert_eq!(live.frame().column("close").unwrap().get_f64(n - 1), 999_999.0);
    drop(live);
    assert_eq!(exact_budget.committed(), 0);

    // 2. 4-shared-Arc-column CoW split (0 shortfall).
    let shared_col = Column::f64((0..256).map(|i| i as f64).collect());
    let shared_idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((0..256_i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let shared_df = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![shared_col.clone(), shared_col.clone(), shared_col.clone(), shared_col],
        Some(shared_idx),
    )
    .unwrap();
    let mut cow_budget = MemoryBudget::with_cap(Some(256 * 1024));
    let mut cow_live = LiveFrame::new(shared_df).unwrap();
    cow_live.append_rows(&DataFrame::new(vec!["a".into(), "b".into(), "c".into(), "d".into()], vec![Column::f64(vec![]); 4], None).unwrap(), &mut cow_budget).unwrap();
    let before_split = cow_budget.committed();
    let fold_4_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![255].into())).unwrap();
    let fold_4 = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![Column::f64(vec![1.5]), Column::f64(vec![2.5]), Column::f64(vec![3.5]), Column::f64(vec![4.5])],
        Some(fold_4_idx),
    )
    .unwrap();
    cow_live.append_folded(&fold_4, true, &mut cow_budget).unwrap();
    assert_eq!(cow_budget.committed(), cow_live.retained_bytes(), "4-column CoW split must have 0 shortfall");
    assert!(
        cow_budget.committed() >= before_split + 3 * 256 * 8,
        "4 split f64 columns must charge at least 3 newly split buffers"
    );

    // 3. Cross-budget rollback preserves B1.committed().
    let b1_before = cow_budget.committed();
    let mut b2 = MemoryBudget::with_cap(Some(256));
    let big_tail_idx = volas_core::Index::new(
        None,
        volas_core::IndexKind::Int64((255..400_i64).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let big_tail = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec![Column::f64(vec![7.0; 145]); 4],
        Some(big_tail_idx),
    )
    .unwrap();
    let err = cow_live
        .append_folded(&big_tail, true, &mut b2)
        .expect_err("tight B2 must refuse cross-budget append_folded");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(cow_budget.committed(), b1_before, "cross-budget failure must preserve B1.committed()");
    assert_eq!(b2.committed(), 0, "failed B2 must remain at 0");
    assert_eq!(cow_live.height(), 256);
    assert_eq!(cow_live.frame().column("a").unwrap().get_f64(255), 1.5);
    drop(cow_live);
    assert_eq!(cow_budget.committed(), 0);
}

#[test]
fn unbounded_and_sliced_recursive_install_rebind_preserves_proofs_and_siblings() {
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let i64_vals: Vec<i64> = (1..=12).collect();
    let f64_vals: Vec<f64> = i64_vals.iter().map(|&v| v as f64).collect();
    let df_i64 = DataFrame::new(vec!["close".into()], vec![Column::i64(i64_vals)], None).unwrap();
    let mut live = LiveFrame::new(df_i64).unwrap();
    for expr in ["ema:3", "ma:3"] {
        let ast = bind_live_frame(&live, &parse(expr).unwrap()).unwrap();
        live.install_computed(expr, ast, options, &mut budget).unwrap();
    }

    // Also test a slice (meta.since < origin) before modifying the source frame.
    let mut sliced = live.slice_rows(7, 12, &mut budget).unwrap();
    sliced
        .set_data_column_in("close", Column::f64(f64_vals[7..12].to_vec()), 0, &mut budget)
        .unwrap();
    sliced.refresh_cached(None, &mut budget).unwrap();
    assert!(!sliced.has_stale_computed(), "single refresh on sliced frame must leave 0 stale columns");
    assert!(sliced.continuation().is_ok(), "sliced continuation() must succeed after Install rebind");

    // Unbounded frame with both ema:3 and ma:3 after close i64 -> f64.
    live.set_data_column_in("close", Column::f64(f64_vals.clone()), 0, &mut budget)
        .unwrap();
    live.refresh_cached(None, &mut budget).unwrap();
    assert!(!live.has_stale_computed(), "single refresh_cached(None) must leave 0 stale columns");
    assert!(
        live.stale_computed_columns(None).is_empty(),
        "sibling columns must not be invalidated by Install rebind"
    );
    live.continuation()
        .expect("continuation() must succeed after Install rebind (no missing source proof)");

    let oracle_df = close_df(&f64_vals);
    for expr in ["ema:3", "ma:3"] {
        let expected = execute(&oracle_df, &parse(expr).unwrap(), options).unwrap();
        assert_eq!(col_opt_f64(live.frame().column(expr).unwrap()), col_opt_f64(&expected));
        assert_eq!(
            col_opt_f64(sliced.frame().column(expr).unwrap()),
            col_opt_f64(&expected)[7..12].to_vec()
        );
    }
}

#[test]
fn set_data_column_apply_cell_writes_and_drop_columns_are_budget_atomic() {
    let base = DataFrame::new(
        vec!["close".into(), "aux".into()],
        vec![Column::f64((1..=64).map(|i| i as f64).collect()), Column::f64(vec![1.0; 64])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let mut zero = MemoryBudget::with_cap(Some(0));

    let err = live
        .set_data_column_in("tag", Column::f64(vec![9.0; 64]), 0, &mut zero)
        .expect_err("zero cap must refuse set_data_column_in on untracked frame");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(zero.committed(), 0);
    assert!(!live.frame().has_column("tag"));

    let err = live
        .apply_cell_writes(
            vec![volas_core::CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![999.0]) }],
            &mut zero,
        )
        .expect_err("zero cap must refuse apply_cell_writes on untracked frame");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(zero.committed(), 0);
    assert_eq!(live.frame().column("close").unwrap().get_f64(0), 1.0);

    let err = live
        .drop_columns(&["aux"], &mut zero)
        .err()
        .expect("zero cap must refuse drop_columns");
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(zero.committed(), 0);

    let mut budget = MemoryBudget::with_cap(Some(64 * 1024));
    let dropped = live.drop_columns(&["aux"], &mut budget).unwrap();
    assert_eq!(budget.committed(), dropped.retained_bytes());
    assert!(!dropped.frame().has_column("aux"));
    drop(dropped);
    assert_eq!(budget.committed(), 0);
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
fn set_data_column_rejects_mismatched_length_without_panic_or_mutation() {
    let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], None).unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let mut host = MemoryBudget::host_default();
    let err = live.set_data_column_in("close", Column::f64(vec![2.0, 4.0]), 0, &mut host).expect_err("short data column must be rejected");
    assert!(matches!(err, VolasError::Shape(_)), "expected Shape, got {err:?}");
    assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
    let ast = (*parse("ema:3").unwrap()).clone();
    live.install_computed("ema:3", ast, IndicatorOptions::default(), &mut host).unwrap();
    assert!(live.is_computed("ema:3"));
    let err = live.set_data_column_in("ema:3", Column::f64(vec![1.0, 2.0]), 0, &mut host).expect_err("short replacement of computed column must be rejected");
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
    let base_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64(vec![0, 1, 2, 3].into())).unwrap();
    let base = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 4.0, 6.0, 8.0])], Some(base_idx)).unwrap();
    let mut live = LiveFrame::new(base).unwrap();
    let incoming_idx = volas_core::Index::new(None, volas_core::IndexKind::Int64((3..1028).collect::<Vec<i64>>().into())).unwrap();
    let incoming = DataFrame::new(vec!["close".into()], vec![Column::i64((10..1035).collect())], Some(incoming_idx)).unwrap();
    let same_dtype = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((10..1035).map(|v| v as f64).collect())],
        Some(incoming.index().as_ref().clone()),
    )
    .unwrap();
    let mut measure = MemoryBudget::host_default();
    let mut probe = live.try_clone(&mut MemoryBudget::host_default()).unwrap();
    probe.append_folded(&same_dtype, true, &mut measure).unwrap();
    let cap = (measure.committed() as u64).saturating_add(4096);
    let mut tight = MemoryBudget::with_cap(Some(cap));
    let err = live.append_folded(&incoming, true, &mut tight).expect_err("tail lossless conversion in append_folded must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.committed(), 0, "refused append_folded must not leak budget");
    assert_eq!(live.frame().height(), 4, "frame height must stay unchanged");
    assert_eq!(live.frame().column("close").unwrap().get_f64(3), 8.0);
}
