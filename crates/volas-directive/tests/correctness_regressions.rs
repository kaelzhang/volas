#[path = "support/checkpoints.rs"]
mod checkpoints;

use volas_core::{Column, DataFrame, MemoryBudget, NanPolicy, Validity, VolasError};
use volas_compute::{Clock, IndicatorOptions};
use volas_directive::live::{CachePublication, CacheStates};
use volas_directive::{
    bind_frame, execute, parse, LiveFrame, PreparedCache, WindowState,
};

fn f64_frame(values: &[Option<f64>]) -> DataFrame {
    let data: Vec<f64> = values.iter().map(|v| v.unwrap_or(0.0)).collect();
    let valid = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64_with(data, valid).unwrap()],
        None,
    )
    .unwrap()
}

fn i64_frame(values: &[i64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn col_opt_f64(col: &Column) -> Vec<Option<f64>> {
    (0..col.len())
        .map(|i| col.is_valid(i).then(|| col.get_f64(i)))
        .collect()
}

fn bind(df: &LiveFrame, text: &str) -> volas_directive::Ast {
    let parsed = parse(text).unwrap();
    bind_frame(&parsed, &|name| df.frame().has_column(name)).unwrap()
}

#[test]
fn retained_cache_preserves_origin_and_f64_position_limit() {
    let bad = (1i64 << 53) + 1;
    let df = i64_frame(&[bad, 10, 20, 30, 40]);

    let live0 = LiveFrame::new(df.clone()).unwrap();
    let node0 = bind(&live0, "maxindex:2");
    let (_, col0) = PreparedCache::prepare(&live0, &node0, "maxindex:2", 1, IndicatorOptions::default())
        .unwrap()
        .into_values();
    assert_eq!(col_opt_f64(&col0), vec![None, None, Some(2.0), Some(3.0), Some(4.0)]);

    let live100 = checkpoints::with_origin(df.clone(), 100);
    let node100 = bind(&live100, "maxindex:2");
    let (_, col100) =
        PreparedCache::prepare(&live100, &node100, "maxindex:2", 1, IndicatorOptions::default())
            .unwrap()
            .into_values();
    assert_eq!(col_opt_f64(&col100), vec![None, None, Some(102.0), Some(103.0), Some(104.0)]);

    let over = checkpoints::with_origin(df, (1usize << 53) - 2);
    let node_over = bind(&over, "maxindex:2");
    let err = PreparedCache::prepare(&over, &node_over, "maxindex:2", 1, IndicatorOptions::default())
        .err()
        .expect("origin + height > 2^53 must raise Overflow");
    assert!(matches!(err, VolasError::Overflow(_)), "got {err:?}");
}

#[test]
fn admit_restored_agrees_with_kept_margin_for_accumulating_columns() {
    let df = f64_frame(&(1..=10).map(|i| Some(i as f64)).collect::<Vec<_>>());
    let mut live = LiveFrame::new(df).unwrap();
    let node = bind(&live, "ma:8");
    live.install_computed(
        "ma:8",
        node.clone(),
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let ws = WindowState::new(3, 7).unwrap();
    live.install_window(ws.clone(), &mut MemoryBudget::host_default())
        .unwrap();
    ws.admit_restored(live.frame().height(), [("ma:8", &node)], |n| live.is_computed(n))
        .unwrap();
}

#[test]
fn history_restart_keeps_newly_published_periodic_anchors() {
    let df = f64_frame(&(1..=600).map(|i| Some(i as f64)).collect::<Vec<_>>());
    let mut live = LiveFrame::new(df).unwrap();
    let node = bind(&live, "ema:2");
    let options = IndicatorOptions::default();
    live.install_computed("ema:2", node.clone(), options, &mut MemoryBudget::host_default())
        .unwrap();
    live.compact_to(550, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(live.origin(), 50);
    assert_eq!(live.computed_since("ema:2"), Some(0));

    let fresh_df = DataFrame::new(
        vec!["close".into()],
        vec![live.frame().column("close").unwrap().clone()],
        None,
    )
    .unwrap();
    let mut fresh_live = checkpoints::with_origin(fresh_df, 50);
    let fresh_node = bind(&fresh_live, "ema:2");
    let prepared = PreparedCache::prepare(&fresh_live, &fresh_node, "ema:2", 0, options).unwrap();
    prepared.publish(&mut fresh_live).unwrap();
    let tail = fresh_live.frame().column("ema:2").unwrap().clone();
    let anchor = fresh_live
        .computed_anchors_ref("ema:2")
        .unwrap()
        .nearest(600)
        .expect("freshly cached 550-row ema:2 records a periodic anchor");
    let binding_key = live.computed_binding_key("ema:2").unwrap().to_owned();
    let anchor_binding = live
        .checkpoint_binding(binding_key.clone().into(), options, 50, anchor.at + 1)
        .unwrap();
    let anchor_cp = volas_directive::live::Checkpoint::with_state(
        anchor_binding,
        anchor.state.clone().unwrap(),
    )
    .unwrap();
    let source_binding = Some(
        live.checkpoint_binding(binding_key.into(), options, 50, 600)
            .unwrap(),
    );
    live.publish_computed_in(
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
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert_eq!(live.computed_since("ema:2"), Some(50));
    assert!(
        live.computed_anchors_ref("ema:2").unwrap().nearest(600).is_some(),
        "restarted history must retain newly published periodic anchors"
    );
}

#[test]
fn publish_valid_prefix_preserves_history_start_on_truncated_cold_column() {
    let seed = Column::i64_with(
        vec![10, 20, 30, 0, 0, 0, 0, 0, 0, 0],
        Validity::from_valid_iter(10, [true, true, true, false, false, false, false, false, false, false])
            .unwrap(),
    )
    .unwrap();
    let df = DataFrame::new(vec!["close".into()], vec![seed], None).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let node = bind(&live, "ema:5");
    live.install_computed("ema:5", node, IndicatorOptions::default(), &mut MemoryBudget::host_default())
        .unwrap();
    live.install_window(WindowState::new(4, 4).unwrap(), &mut MemoryBudget::host_default())
        .unwrap();
    live.compact_to(0, &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(live.origin(), 10);
    assert_eq!(live.computed_since("ema:5"), Some(0));

    let bad = (1i64 << 53) + 1;
    let more = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10, 20, 30, bad])],
        None,
    )
    .unwrap();
    // Bounded append_rows automatically observes warmup for cold columns.
    live.append_rows(&more, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        live.computed_since("ema:5"),
        Some(0),
        "observing a valid prefix must not overwrite meta.since with origin"
    );
    assert!(
        live.computed_checkpoint("ema:5").is_some(),
        "observing a valid prefix must preserve the raw warm-up checkpoint"
    );
}

#[test]
fn append_after_widening_write_preserves_schema_rebind() {
    let df = i64_frame(&[10, 20, 30, 40]);
    let mut live = LiveFrame::new(df).unwrap();
    let node = bind(&live, "ma:3");
    live.install_computed("ma:3", node, IndicatorOptions::default(), &mut MemoryBudget::host_default())
        .unwrap();
    let key_before = live.computed_binding_key("ma:3").unwrap().to_owned();
    assert!(key_before.contains("int64"));

    live.set_data_column("close", Column::f64(vec![10.0, 20.0, 30.0, 40.0]), 3)
        .unwrap();
    let update = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![45.0])],
        None,
    )
    .unwrap();
    live.append_folded(&update, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let (published, res) = live.refresh_cached_reporting(None, &mut MemoryBudget::host_default());
    res.unwrap();
    assert!(published);
    let key_after = live.computed_binding_key("ma:3").unwrap().to_owned();
    assert!(
        key_after.contains("float64"),
        "expected float64 binding key after widen + append, got {key_after}"
    );
}

#[test]
fn statistical_window_directives_follow_window_clock() {
    let df = f64_frame(&[Some(1.0), Some(2.0), None, Some(4.0), Some(5.0), Some(6.0)]);
    let obs = IndicatorOptions::default();
    let pos = IndicatorOptions {
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };

    for (text, obs_idx, pos_valid_at_obs_idx) in [
        ("median:2", 3, false),
        ("quantile:2,0.5", 3, false),
        ("rank:2", 3, false),
        ("skew:3", 4, false),
        ("kurt:4", 5, false),
        ("sem:2", 3, false),
        ("dev:2", 3, false),
        ("mode:2", 3, false),
    ] {
        let node = parse(text).unwrap();
        let obs_col = execute(&df, &node, obs).unwrap();
        let pos_col = execute(&df, &node, pos).unwrap();
        assert!(!obs_col.is_valid(2), "{text} gap row must be NA");
        assert!(obs_col.is_valid(obs_idx), "{text} observation clock must produce a value at row {obs_idx}");
        assert_eq!(pos_col.is_valid(obs_idx), pos_valid_at_obs_idx, "{text} position clock at row {obs_idx}");
    }

    let med_obs = execute(&df, &parse("median:2").unwrap(), obs).unwrap();
    assert_eq!(
        col_opt_f64(&med_obs),
        vec![None, Some(1.5), None, Some(3.0), Some(4.5), Some(5.5)]
    );
    let med_pos = execute(&df, &parse("median:2").unwrap(), pos).unwrap();
    assert_eq!(
        col_opt_f64(&med_pos),
        vec![None, Some(1.5), None, None, Some(4.5), Some(5.5)]
    );
}

#[test]
fn nan_policy_raise_allows_cold_retained_restart_and_accumulating_prepare_matches() {
    let bad = (1i64 << 53) + 1;

    // Part A: NanPolicy::Raise must not block cold restart on PrecisionLoss in expired rows.
    let mut live = LiveFrame::new(i64_frame(&[10, 20])).unwrap();
    let node = bind(&live, "hhv:3@close");
    let opts = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        ..IndicatorOptions::default()
    };
    live.install_computed("hhv:3@close", node, opts, &mut MemoryBudget::host_default())
        .unwrap();
    live.set_data_column("close", Column::i64(vec![bad, 20]), 0).unwrap();
    live.append_rows(&i64_frame(&[30, 40, 50, 60, 70]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    live.install_window(WindowState::new(4, 2).unwrap(), &mut MemoryBudget::host_default())
        .unwrap();
    let w = live.window().unwrap();
    assert_eq!((live.retained_start(), live.logical_range().0, w.capacity()), (1, 3, 6));
    let (published, res) = live.refresh_cached_reporting(None, &mut MemoryBudget::host_default());
    res.expect("NanPolicy::Raise must not block retained restart on PrecisionLoss");
    assert!(published);

    // Part B: PreparedCache::prepare admits History::Accumulating for retained restart.
    let live_acc = LiveFrame::new(i64_frame(&[bad, 10, 20, 30, 40, 50])).unwrap();
    let ma_node = bind(&live_acc, "ma:3");
    let prepared = PreparedCache::prepare(&live_acc, &ma_node, "ma:3", 1, IndicatorOptions::default())
        .expect("History::Accumulating should restart at retained rows like History::Window");
    let (_, col) = prepared.into_values();
    assert_eq!(col_opt_f64(&col), vec![None, None, None, Some(20.0), Some(30.0), Some(40.0)]);
}

#[test]
fn install_window_and_column_replacement_are_atomic_on_failure() {
    // Part A: replace_column_role rejects layout error without mutating frame metadata.
    let df = f64_frame(&[Some(1.0), Some(2.0), Some(3.0)]);
    let mut live = LiveFrame::new(df).unwrap();
    let node = bind(&live, "ma:2");
    live.install_computed("ma:2", node, IndicatorOptions::default(), &mut MemoryBudget::host_default())
        .unwrap();
    let schema_before = std::sync::Arc::as_ptr(live.frame().names_arc());
    let wrong_len = Column::f64(vec![1.0, 2.0]);
    assert!(live.set_data_column("close", wrong_len, 0).is_err());
    assert_eq!(std::sync::Arc::as_ptr(live.frame().names_arc()), schema_before);

    // Part B: install_window succeeds when carried states can be checkpointed and leaves
    // window unset when any column exceeds max_lookback.
    let mut live_w = LiveFrame::new(f64_frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0)])).unwrap();
    let ema = bind(&live_w, "ema:5");
    live_w
        .install_computed("ema:5", ema, IndicatorOptions::default(), &mut MemoryBudget::host_default())
        .unwrap();
    assert!(live_w
        .install_window(WindowState::new(2, 1).unwrap(), &mut MemoryBudget::host_default())
        .is_err());
    assert!(live_w.window().is_none());
    live_w
        .install_window(WindowState::new(2, 4).unwrap(), &mut MemoryBudget::host_default())
        .unwrap();
    assert!(live_w.window().is_some());
}

#[test]
fn refresh_cached_enforces_caller_capped_budget() {
    let base: Vec<Option<f64>> = (0..32).map(|i| Some(10.0 + (i % 13) as f64)).collect();
    for append in [
        vec![Some(25.0)],
        (0..16).map(|i| Some(30.0 + i as f64)).collect(),
    ] {
        let mut live = LiveFrame::new(f64_frame(&base)).unwrap();
        let node = bind(&live, "ema:5");
        live.install_computed(
            "ema:5",
            node,
            IndicatorOptions::default(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        live.append_rows(&f64_frame(&append), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(live.has_stale_computed());

        let cap = 1_u64;
        let mut tight = MemoryBudget::with_cap(Some(cap));
        let (published, res) = live.refresh_cached_reporting(Some("ema:5"), &mut tight);
        assert!(!published, "over-cap refresh must not publish");
        match res {
            Err(VolasError::Memory(msg)) => assert!(
                msg.contains(&format!("memory budget of {cap} bytes")),
                "budget error must name the caller cap ({cap}), got: {msg}"
            ),
            other => panic!("expected VolasError::Memory naming cap {cap}, got {other:?}"),
        }
        assert_eq!(tight.committed(), 0, "failed refresh must not leak budget");
        assert!(live.has_stale_computed(), "frame must remain cleanly stale");

        let mut ample = MemoryBudget::with_cap(Some(1024 * 1024));
        let (published, res) = live.refresh_cached_reporting(Some("ema:5"), &mut ample);
        assert!(published, "ample budget must publish");
        res.expect("refresh must succeed under ample budget");
        assert!(!live.has_stale_computed());
    }
}
