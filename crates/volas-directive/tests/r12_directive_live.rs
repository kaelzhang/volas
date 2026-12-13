//! Round-12 regression tests for `volas-directive::live` (L6-directive-live):
//! Bounded-window, schema identity, budget rollback, and wording regression tests.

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
fn r12_33_bounded_append_rows_and_append_folded_auto_compact_and_warm_up() {
    let options = IndicatorOptions::default();

    // Part A: append_rows observes warmup and compacts automatically without hidden calls.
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
    assert!(
        live.is_warmed(),
        "bounded append_rows must observe warmup automatically"
    );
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

    // Part B: append_folded (replaces_forming = true) also observes warmup and compacts automatically.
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
    assert!(
        folded_live.is_warmed(),
        "bounded append_folded must observe warmup automatically"
    );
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
fn r12_35_live_frame_new_rejects_conflicting_column_identities() {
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
    assert!(
        matches!(err, VolasError::Value(_)),
        "unexpected error: {err:?}"
    );
}

#[test]
fn r12_38_try_clone_mid_flight_oom_rolls_back_budget() {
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

    // Binary search exact minimum cap so min_cap - 1 fails mid-flight after the first column forks.
    let mut lo = 0_u64;
    let mut hi = 64 * 1024_u64;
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
    assert!(
        matches!(err, VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(
        fail_budget.committed(),
        0,
        "mid-flight try_clone OOM must roll back committed bytes to 0"
    );
}

#[test]
fn r12_39_r12_40_bounded_and_anchor_publish_enforce_tight_budget_with_real_cap() {
    // Part A: LiveFrame::bounded honors tight caller budget and reports the real caller cap.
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

    // Part B: anchor publish via publish_computed_in under tight cap reports real cap, not forged local remaining.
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

    // Cap slightly above tail.allocated_bytes() so sub_budget succeeds with small remaining headroom,
    // then anchor publication overflows and MUST report the real caller cap, not the 16-byte remainder.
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
fn r12_41_non_float_slab_slice_rows_tight_budget_no_double_charge() {
    // Mixed F64 + I64 frame disables the float-slab fast path in slice_rows_with_updates.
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
fn r12_42_rust_bounded_errors_are_language_neutral() {
    let assert_neutral = |err: VolasError| {
        let msg = err.to_string();
        for forbidden in ["max_lookback=", "(max_lookback)", "df.rename", "df[", "DataFrame("] {
            assert!(
                !msg.contains(forbidden),
                "volas-directive error leaked Python wording {forbidden:?}: {msg}"
            );
        }
    };

    // WindowState::new overflow
    assert_neutral(WindowState::new(usize::MAX, usize::MAX).unwrap_err());

    // Empty declarations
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

    // Declarable conflicts (exact name and shared identity)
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

    // Kept margin exceeded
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

    // Bound admission enforced inside materialize_refresh & project_columns
    match live.materialize_refresh("ema:5").err().unwrap() {
        ServiceError::Bound(rej) => {
            assert_eq!(rej.text, "ema:5");
            assert!(matches!(rej.kind, BoundRejectionKind::Recursive { .. }));
            assert_neutral(VolasError::from(rej));
        }
        other => panic!("expected ServiceError::Bound, got {other:?}"),
    }

    match live
        .project_columns(&["close".into(), "mom:9".into()], None)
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

    // Hidden margin narrowing precision error
    let df_lossy = DataFrame::new(
        vec!["lossy".into()],
        vec![Column::f64(vec![0.1, 2.0, 3.0, 4.0, 5.0])],
        None,
    )
    .unwrap();
    let live_lossy = LiveFrame::with_window(df_lossy, WindowState::new(2, 3).unwrap()).unwrap();
    assert_neutral(
        live_lossy
            .prepare_whole_column("lossy", Column::f32(vec![10.0, 20.0]))
            .unwrap_err(),
    );
}

#[test]
fn p1_bounded_live_frame_ten_thousand_appends_and_refreshes_track_resident_bytes() {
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
    assert_eq!(
        budget.committed(),
        live.retained_bytes(),
        "initial bounded LiveFrame committed() must equal retained_bytes()"
    );

    let mut max_committed = budget.committed();
    let mut saw_refund = false;
    for step in 1..=10_000_usize {
        let before = budget.committed();
        let row = close_df(&[(30 + step) as f64]);
        live.append_rows(&row, &mut budget)
            .unwrap_or_else(|e| panic!("append_rows step {step} failed (committed={}): {e:?}", budget.committed()));
        assert_eq!(
            budget.committed(),
            live.retained_bytes(),
            "step {step} after append_rows: committed() must equal retained_bytes()"
        );
        if budget.committed() < before {
            saw_refund = true;
        }
        live.refresh_cached(None, &mut budget)
            .unwrap_or_else(|e| panic!("refresh_cached step {step} failed (committed={}): {e:?}", budget.committed()));
        assert_eq!(
            budget.committed(),
            live.retained_bytes(),
            "step {step} after refresh_cached: committed() must equal retained_bytes()"
        );
        max_committed = max_committed.max(budget.committed());
    }
    assert!(saw_refund, "bounded compaction must refund dropped rows");
    assert!(
        max_committed <= 64 * 1024,
        "10_000 bounded appends+refreshes must stay bounded well under 64 KiB, peaked at {max_committed}"
    );

    // Failed operation leaves committed() unchanged.
    let committed_before_err = budget.committed();
    let bad_row = DataFrame::new(
        vec!["other".into()],
        vec![Column::f64(vec![1.0])],
        None,
    )
    .unwrap();
    assert!(live.append_rows(&bad_row, &mut budget).is_err());
    assert_eq!(
        budget.committed(),
        committed_before_err,
        "failed append_rows must leave committed() unchanged"
    );
}
