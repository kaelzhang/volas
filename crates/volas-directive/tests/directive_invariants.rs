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
    let (_, col0) = PreparedCache::prepare_in(&live0, &node0, "maxindex:2", 1, IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .into_values();
    assert_eq!(col_opt_f64(&col0), vec![None, None, Some(2.0), Some(3.0), Some(4.0)]);

    let live100 = checkpoints::with_origin(df.clone(), 100);
    let node100 = bind(&live100, "maxindex:2");
    let (_, col100) =
        PreparedCache::prepare_in(&live100, &node100, "maxindex:2", 1, IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default())
            .unwrap()
            .into_values();
    assert_eq!(col_opt_f64(&col100), vec![None, None, Some(102.0), Some(103.0), Some(104.0)]);

    let over = checkpoints::with_origin(df, (1usize << 53) - 2);
    let node_over = bind(&over, "maxindex:2");
    let err = PreparedCache::prepare_in(&over, &node_over, "maxindex:2", 1, IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default())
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
    let prepared = PreparedCache::prepare_in(&fresh_live, &fresh_node, "ema:2", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap();
    prepared.publish_in(&mut fresh_live, &mut volas_core::MemoryBudget::host_default()).unwrap();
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
    let anchor_cp = volas_directive::live::Checkpoint::with_state_in(
        anchor_binding,
        anchor.state.clone().unwrap(), &mut volas_core::MemoryBudget::host_default())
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

    live.set_data_column_in(
        "close",
        Column::f64(vec![10.0, 20.0, 30.0, 40.0]),
        3,
        &mut MemoryBudget::host_default(),
    )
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
    live.set_data_column_in("close", Column::i64(vec![bad, 20]), 0, &mut MemoryBudget::host_default())
        .unwrap();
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
    let prepared = PreparedCache::prepare_in(&live_acc, &ma_node, "ma:3", 1, IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default())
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
    assert!(live.set_data_column_in("close", wrong_len, 0, &mut MemoryBudget::host_default()).is_err());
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

fn assert_column_bits_equal(actual: &Column, expected: &Column, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}: dtype");
    for row in 0..actual.len() {
        assert_eq!(actual.is_valid(row), expected.is_valid(row), "{label}: validity at {row}");
        if actual.is_valid(row) {
            match actual.dtype() {
                volas_core::DType::Bool => {
                    assert_eq!(actual.as_bool().unwrap()[row], expected.as_bool().unwrap()[row], "{label}: row {row}");
                }
                _ => {
                    assert_eq!(actual.get_f64(row).to_bits(), expected.get_f64(row).to_bits(), "{label}: row {row}");
                }
            }
        }
    }
}

fn typed_close_col(vals: &[i32], kind: &str) -> Column {
    match kind {
        "i32" => Column::i32(vals.to_vec()),
        "i64" => Column::i64(vals.iter().map(|&v| i64::from(v)).collect()),
        "f32" => Column::f32(vals.iter().map(|&v| v as f32).collect()),
        "f64" => Column::f64(vals.iter().map(|&v| f64::from(v)).collect()),
        _ => unreachable!(),
    }
}

#[test]
fn dtype_rebind_matrix_matches_full_history_oracle() {
    let mut budget = MemoryBudget::host_default();
    let opts = IndicatorOptions::default();
    let vals: Vec<i32> = (0..24).map(|i| 50 + (i % 7) * 4 + (i / 6) * 2).collect();
    let pairs = [
        ("i64", "f64"),
        ("f32", "f64"),
        ("i32", "i64"),
        ("i32", "f64"),
        ("f64", "i64"),
    ];
    let exprs = [
        "ema:3",
        "rsi:3",
        "kama:3",
        "macd:2,4",
        "rsi:3@(ema:2)",
        "ema:3 > ma:3",
    ];
    for (src, dst) in pairs {
        let full_src = DataFrame::new(vec!["close".into()], vec![typed_close_col(&vals, src)], None).unwrap();
        let full_dst = DataFrame::new(vec!["close".into()], vec![typed_close_col(&vals, dst)], None).unwrap();
        for expr in exprs {
            let parsed = parse(expr).unwrap();
            let oracle = execute(&full_dst, &parsed, opts).unwrap();
            for lazy in [false, true] {
                // 1. Unbounded
                let mut u = LiveFrame::new(full_src.slice_data(0, 14).unwrap()).unwrap();
                let ast = bind(&u, expr);
                u.install_computed(expr, ast, opts, &mut budget).unwrap();
                u.append_rows(&full_src.slice_data(14, vals.len()).unwrap(), &mut budget).unwrap();
                if !lazy {
                    u.refresh_cached(None, &mut budget).unwrap();
                }
                u.assign_column_with_tf("close", typed_close_col(&vals, dst), None, &mut budget).unwrap();
                u.refresh_cached(None, &mut budget).unwrap();
                assert_column_bits_equal(u.frame().column(expr).unwrap(), &oracle, &format!("unbounded {src}->{dst} {expr} lazy={lazy}"));

                // 2. Unbounded slice
                let mut p = LiveFrame::new(full_src.slice_data(0, 18).unwrap()).unwrap();
                let ast = bind(&p, expr);
                p.install_computed(expr, ast, opts, &mut budget).unwrap();
                let mut s = p.slice_rows(10, 18, &mut budget).unwrap();
                s.append_rows(&full_src.slice_data(18, vals.len()).unwrap(), &mut budget).unwrap();
                if !lazy {
                    s.refresh_cached(None, &mut budget).unwrap();
                }
                s.assign_column_with_tf("close", typed_close_col(&vals[10..], dst), None, &mut budget).unwrap();
                s.refresh_cached(None, &mut budget).unwrap();
                assert_column_bits_equal(s.frame().column(expr).unwrap(), &oracle.slice(10, vals.len()).unwrap(), &format!("slice {src}->{dst} {expr} lazy={lazy}"));

                // 3. Bounded
                let mut b = LiveFrame::bounded(full_src.slice_data(0, 8).unwrap(), 3, &[expr], opts, &mut budget).unwrap();
                for i in 8..vals.len() {
                    b.append_rows(&full_src.slice_data(i, i + 1).unwrap(), &mut budget).unwrap();
                    if !lazy {
                        b.refresh_cached(None, &mut budget).unwrap();
                    }
                }
                assert!(b.origin() > 0);
                let vis_start = b.logical_range().0;
                let (o, h) = (b.origin(), b.height());
                b.assign_column_with_tf("close", typed_close_col(&vals[o + vis_start..o + h], dst), None, &mut budget).unwrap();
                b.refresh_cached(None, &mut budget)
                    .unwrap_or_else(|e| panic!("bounded {src}->{dst} {expr} lazy={lazy} o={o} h={h} vis_start={vis_start}: {e}"));
                assert_column_bits_equal(
                    &b.frame().columns().last().unwrap().slice(vis_start, h).unwrap(),
                    &oracle.slice(o + vis_start, o + h).unwrap(),
                    &format!("bounded {src}->{dst} {expr} lazy={lazy}"),
                );
            }
        }
    }
}

#[test]
fn retention_over_na_and_nan_gaps_slice_and_bounded_lazy_matches_batch() {
    let mut budget = MemoryBudget::host_default();
    let n = 60;
    let opt_col = |vals: &[Option<f64>]| -> Column {
        let data: Vec<f64> = vals.iter().map(|v| v.unwrap_or(0.0)).collect();
        let mask = Validity::from_valid_iter(vals.len(), vals.iter().map(Option::is_some)).unwrap();
        Column::f64_with(data, mask).unwrap()
    };
    let make_ohlcv = |gap: usize, use_nan: bool| -> DataFrame {
        let mut o = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut l = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let in_gap = (i % (gap + 3)) >= 3;
            let base = 100.0 + (i as f64) * 0.5 + ((i % 5) as f64);
            if in_gap {
                if use_nan {
                    o.push(Some(f64::NAN));
                    h.push(Some(f64::NAN));
                    l.push(Some(f64::NAN));
                    c.push(Some(f64::NAN));
                    v.push(Some(3.0));
                } else {
                    o.push(None);
                    h.push(None);
                    l.push(None);
                    c.push(None);
                    v.push(Some(3.0));
                }
            } else {
                o.push(Some(base));
                h.push(Some(base + 2.0));
                l.push(Some(base - 2.0));
                c.push(Some(base + 0.5));
                v.push(Some(if i % 2 == 0 { 2.0 } else { 4.0 }));
            }
        }
        DataFrame::new(
            vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
            vec![opt_col(&o), opt_col(&h), opt_col(&l), opt_col(&c), opt_col(&v)],
            None,
        ).unwrap()
    };

    let obs_opts = IndicatorOptions { window_clock: Clock::Observations, nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let obs_exprs = [
        "alma:5", "aroon.up:4", "aroon.down:4", "aroonosc:4",
        "brar.ar:5", "brar.br:5", "chop:5", "donchian:4",
        "ichimoku.kijun:3,5,8", "ichimoku.senkou_a:3,5,8", "ichimoku.senkou_b:3,5,8",
        "midpoint:4", "midprice:4", "mike.strongr:4", "mike.weakr:4",
        "minmax.max:4", "minmax.min:4", "pivothigh:2,2", "pivotlow:2,2",
        "psy:5", "rsv:5", "stochf.k:4,3,0", "style.doji", "style.morningstar",
        "swma", "ttm_squeeze:5", "ttm_squeeze.on:5", "vortex.plus:4", "vortex.minus:4",
    ];
    for gap in [2, 6] {
        let df = make_ohlcv(gap, false);
        for expr in obs_exprs {
            let parsed = parse(expr).unwrap();
            let oracle = execute(&df, &parsed, obs_opts).unwrap();
            // Slice + append + refresh
            let mut parent = LiveFrame::new(df.slice_data(0, 48).unwrap()).unwrap();
            let ast = bind(&parent, expr);
            parent.install_computed(expr, ast, obs_opts, &mut budget).unwrap();
            let mut sliced = parent.slice_rows(45, 48, &mut budget).unwrap();
            sliced.append_rows(&df.slice_data(48, n).unwrap(), &mut budget).unwrap();
            sliced.refresh_cached(None, &mut budget).unwrap();
            assert_column_bits_equal(sliced.frame().column(expr).unwrap(), &oracle.slice(45, n).unwrap(), &format!("slice {expr} gap={gap}"));
            // Bounded lazy multi-append
            let mut bounded = LiveFrame::bounded(df.slice_data(0, 12).unwrap(), 4, &[expr], obs_opts, &mut budget).unwrap();
            for chunk in (12..n).step_by(4) {
                bounded.append_rows(&df.slice_data(chunk, (chunk + 4).min(n)).unwrap(), &mut budget).unwrap();
            }
            bounded.refresh_cached(None, &mut budget).unwrap();
            let vis = bounded.logical_range().0;
            let (o, h) = (bounded.origin(), bounded.height());
            let col_name = bounded.frame().names().last().unwrap().as_str();
            assert_column_bits_equal(
                &bounded.frame().column(col_name).unwrap().slice(vis, h).unwrap(),
                &oracle.slice(o + vis, o + h).unwrap(),
                &format!("bounded lazy {expr} gap={gap}"),
            );
        }
    }

    // NaN gaps under NanPolicy::Omit for cdp, pivot_points, tr.
    let nan_df = make_ohlcv(4, true);
    for expr in ["cdp", "cdp.ah", "pivot_points", "pivot_points.r2", "tr"] {
        let oracle = execute(&nan_df, &parse(expr).unwrap(), obs_opts).unwrap();
        let mut bounded = LiveFrame::bounded(nan_df.slice_data(0, 10).unwrap(), 4, &[expr], obs_opts, &mut budget).unwrap();
        for chunk in (10..n).step_by(5) {
            bounded.append_rows(&nan_df.slice_data(chunk, (chunk + 5).min(n)).unwrap(), &mut budget).unwrap();
        }
        bounded.refresh_cached(None, &mut budget).unwrap();
        let vis = bounded.logical_range().0;
        let (o, h) = (bounded.origin(), bounded.height());
        assert_column_bits_equal(
            &bounded.frame().column(expr).unwrap().slice(vis, h).unwrap(),
            &oracle.slice(o + vis, o + h).unwrap(),
            &format!("bounded lazy NaN {expr}"),
        );
    }

    // mavp under Clock::Positions with NA gaps.
    let pos_opts = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let gap_df = make_ohlcv(3, false);
    let expr = "mavp:2,6,0@close,volume";
    let oracle = execute(&gap_df, &parse(expr).unwrap(), pos_opts).unwrap();
    let mut bounded = LiveFrame::bounded(gap_df.slice_data(0, 10).unwrap(), 4, &[expr], pos_opts, &mut budget).unwrap();
    for chunk in (10..n).step_by(5) {
        bounded.append_rows(&gap_df.slice_data(chunk, (chunk + 5).min(n)).unwrap(), &mut budget).unwrap();
    }
    bounded.refresh_cached(None, &mut budget).unwrap();
    let vis = bounded.logical_range().0;
    let (o, h) = (bounded.origin(), bounded.height());
    let col_name = bounded.frame().names().last().unwrap().as_str();
    assert_column_bits_equal(
        &bounded.frame().column(col_name).unwrap().slice(vis, h).unwrap(),
        &oracle.slice(o + vis, o + h).unwrap(),
        "bounded lazy mavp Positions",
    );
}

#[test]
fn sliding_minmax_exact_int_admission_matches_across_batch_install_refresh() {
    let mut budget = MemoryBudget::host_default();
    let inexact = (1i64 << 53) + 1;
    // Value at row 5 is inexact and never becomes the min (positive > others) or max (negative < others).
    let pos_vals = vec![10, 20, 30, 40, 50, inexact, 60, 70];
    let neg_vals = vec![10, 20, 30, 40, 50, -inexact, 60, 70];
    for clock in [Clock::Observations, Clock::Positions] {
        let opts = IndicatorOptions { window_clock: clock, ..IndicatorOptions::default() };
        for (expr, vals) in [
            ("llv:4", &pos_vals),
            ("donchian.lower:4", &pos_vals),
            ("minmax.min:4", &pos_vals),
            ("hhv:4", &neg_vals),
            ("donchian.upper:4", &neg_vals),
            ("minmax.max:4", &neg_vals),
        ] {
            let df = DataFrame::new(
                vec!["high".into(), "low".into(), "close".into()],
                vec![Column::i64(vals.clone()), Column::i64(vals.clone()), Column::i64(vals.clone())],
                None,
            ).unwrap();
            let parsed = parse(expr).unwrap();
            let batch_err = execute(&df, &parsed, opts).unwrap_err();
            assert!(matches!(batch_err, VolasError::PrecisionLoss(_)), "{expr}: {batch_err:?}");
            assert!(batch_err.to_string().contains("row 5"), "{expr}: {batch_err}");

            // Unbounded install_computed
            let mut live = LiveFrame::new(df.clone()).unwrap();
            let ast = bind(&live, expr);
            let install_err = live.install_computed(expr, ast, opts, &mut budget).unwrap_err();
            assert_eq!(install_err.to_string(), batch_err.to_string(), "install {expr} {clock:?}");

            // Unbounded refresh_cached
            let mut inc = LiveFrame::new(df.slice_data(0, 5).unwrap()).unwrap();
            let ast = bind(&inc, expr);
            inc.install_computed(expr, ast, opts, &mut budget).unwrap();
            inc.append_rows(&df.slice_data(5, vals.len()).unwrap(), &mut budget).unwrap();
            let refresh_err = inc.refresh_cached(None, &mut budget).unwrap_err();
            assert_eq!(refresh_err.to_string(), batch_err.to_string(), "refresh {expr} {clock:?}");

            // Bounded refresh_cached
            let mut b = LiveFrame::bounded(df.slice_data(0, 5).unwrap(), 2, &[expr], opts, &mut budget).unwrap();
            b.append_rows(&df.slice_data(5, vals.len()).unwrap(), &mut budget).unwrap();
            let bounded_err = b.refresh_cached(None, &mut budget).unwrap_err();
            assert_eq!(bounded_err.to_string(), batch_err.to_string(), "bounded {expr} {clock:?}");
        }
    }
}

#[test]
fn stateless_median_keeps_bounded_observation_history() {
    const ROWS: usize = 10_000;
    const WINDOW: usize = 50;
    let expression = "median:4";
    let options = IndicatorOptions::default();
    let participates = |row: usize| !matches!(row % 13, 1 | 2);
    let frame = |start, end, unrelated_gap: bool| {
        let close = (start..end).map(|row: usize| participates(row).then_some(row as f64)).collect::<Vec<_>>();
        let open = Column::f64_with(
            vec![1.0; end - start],
            Validity::from_valid_iter(end - start, (start..end).map(|row| !unrelated_gap || row % 2 == 0)).unwrap(),
        ).unwrap();
        DataFrame::new(vec!["close".into(), "open".into()], vec![f64_frame(&close).columns()[0].clone(), open], None).unwrap()
    };
    let mut budget = MemoryBudget::with_cap(Some(128 * 1024));
    let mut live = LiveFrame::bounded(frame(0, WINDOW, true), WINDOW, &[expression], options, &mut budget).unwrap();
    let mut saw_raw = false;
    for end in WINDOW + 1..=ROWS {
        live.append_rows(&frame(end - 1, end, true), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
        if let Some(point) = live.computed_checkpoint(expression) {
            saw_raw = true;
            assert!(point.raw_rows <= 6, "raw rows at {end}: {}", point.raw_rows);
            assert!(point.binding().history_start >= point.binding().covered.end.saturating_sub(6));
        }
        assert!(live.retained_bytes() <= 32 * 1024, "retained at {end}");
        assert_eq!(budget.committed(), live.retained_bytes());
    }

    assert!(saw_raw);

    // Monotone data has a median of the two middle participating rows.
    let (start, len) = live.logical_range();
    let output = live.frame().column(expression).unwrap();
    for row in start..start + len {
        let absolute = live.origin() + row;
        let expected = participates(absolute).then(|| {
            let mut observations = (0..=absolute).rev().filter(|&row| participates(row)).skip(1);
            let upper = observations.next().unwrap();
            let lower = observations.next().unwrap();
            (upper + lower) as f64 / 2.0
        });
        assert_eq!(output.is_valid(row).then(|| output.get_f64(row)), expected, "row {absolute}");
    }

    let dense_with_unrelated_gaps = |start: usize, end: usize| {
        let open = frame(start, end, true).column("open").unwrap().clone();
        DataFrame::new(
            vec!["close".into(), "open".into()],
            vec![Column::f64((start..end).map(|row| row as f64).collect()), open],
            None,
        ).unwrap()
    };
    drop(live);
    let mut live = LiveFrame::bounded(dense_with_unrelated_gaps(0, 12), 3, &[expression], options, &mut budget).unwrap();
    for end in [15, 18, 21] {
        live.append_rows(&dense_with_unrelated_gaps(end - 3, end), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
        assert!(live.computed_checkpoint(expression).is_none());
    }
}

#[test]
fn prior_bar_indicators_cross_independent_input_gaps() {
    for (policy, gap) in [
        (NanPolicy::Propagate, None),
        (NanPolicy::Propagate, Some(f64::NAN)),
        (NanPolicy::Omit, None),
        (NanPolicy::Omit, Some(f64::NAN)),
    ] {
        let options = IndicatorOptions { nan_policy: policy, ..IndicatorOptions::default() };
        let column = |vals: Vec<Option<f64>>| f64_frame(&vals).columns()[0].clone();
        let high = (0..15).map(|row| Some(f64::from(102 + row % 5))).collect();
        let low = (0..15).map(|row| if [11, 13].contains(&row) { gap } else { Some(f64::from(98 + row % 5)) }).collect();
        let close = (0..15).map(|row| if row == 10 { gap } else { Some(f64::from(100 + row % 5)) }).collect();
        let data = DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![column(high), column(low), column(close)], None).unwrap();
        for expression in ["tr", "cdp", "pivot_points"] {
            let expected = execute(&data, &parse(expression).unwrap(), options).unwrap();
            let mut budget = MemoryBudget::with_cap(Some(128 * 1024));
            let mut live = LiveFrame::bounded(data.slice_data(0, 6).unwrap(), 1, &[expression], options, &mut budget).unwrap();
            for (from, end) in [(6, 12), (12, 15)] {
                live.append_rows(&data.slice_data(from, end).unwrap(), &mut budget).unwrap();
                live.refresh_cached(None, &mut budget).unwrap_or_else(|error| panic!("{expression} {policy:?}, {from}..{end}: {error}"));
                assert_visible_bits(&live, expression, &expected);
                assert!(live.height() <= 5);
                assert!(live.retained_bytes() <= 16 * 1024);
            }
        }
    }
}

fn assert_visible_bits(live: &LiveFrame, expression: &str, expected: &Column) {
    let (start, len) = live.logical_range();
    let node = volas_directive::live::bind_live_frame(live, &parse(expression).unwrap()).unwrap();
    let actual = live.frame().column(expression)
        .or_else(|_| live.frame().column(&volas_directive::stringify(&node)))
        .unwrap().slice(start, start + len).unwrap();
    let absolute = live.origin() + start;
    assert_column_bits_equal(&actual, &expected.slice(absolute, absolute + len).unwrap(), expression);
}

#[test]
fn finite_minmax_subcommands_resume_through_the_extrema_kernel() {
    let values = [Some(4.0), Some(1.0), None, Some(3.0), Some(5.0), Some(2.0), Some(6.0)];
    let data = f64_frame(&values);
    for (expression, sibling, expected) in [
        ("minmax.min:3", "llv:3@close", [None, None, None, Some(1.0), Some(1.0), Some(2.0), Some(2.0)]),
        ("minmax.max:3", "hhv:3@close", [None, None, None, Some(4.0), Some(5.0), Some(5.0), Some(6.0)]),
    ] {
        let mut budget = MemoryBudget::host_default();
        let options = IndicatorOptions::default();
        let mut live = LiveFrame::new(data.slice_data(0, 5).unwrap()).unwrap();
        let node = bind(&live, expression);
        assert!(matches!(node.continuation(), volas_directive::Continuation::Own(_)));
        live.install_computed(expression, node, options, &mut budget).unwrap();
        live.append_rows(&data.slice_data(5, 7).unwrap(), &mut budget).unwrap();
        live.refresh_cached(None, &mut budget).unwrap();
        let actual = live.frame().column(expression).unwrap();
        assert_eq!(col_opt_f64(actual), expected);
        assert_column_bits_equal(actual, &execute(&data, &parse(sibling).unwrap(), options).unwrap(), expression);
    }
}

fn rebind_data(kind: &str, gaps: bool, changed: &str, end: usize) -> DataFrame {
    let values = (0..end).map(|row| 100 + ((row * 37) % 23) as i32).collect::<Vec<_>>();
    let mut close = typed_close_col(&values, if changed == "close" { kind } else { "f64" });
    let volume = values.iter().map(|row| row % 7 + 1).collect::<Vec<_>>();
    if gaps {
        let present = Validity::from_valid_iter(end, (0..end).map(|row| row % 3 != 1)).unwrap();
        close = match close.dtype() {
            volas_core::DType::F64 => Column::f64_with(close.as_f64().unwrap().to_vec(), present).unwrap(),
            volas_core::DType::I64 => Column::i64_with(values.iter().copied().map(i64::from).collect(), present).unwrap(),
            _ => unreachable!("gapped cast cases use f64 and i64"),
        };
    }
    DataFrame::new(
        vec!["close".into(), "volume".into(), "open".into(), "high".into()],
        vec![close, typed_close_col(&volume, if changed == "volume" { kind } else { "f64" }),
            typed_close_col(&values, if changed == "open" { kind } else { "f64" }),
            typed_close_col(&values, "f64")],
        None,
    ).unwrap()
}

fn assign_visible_dtype(live: &mut LiveFrame, data: &DataFrame, name: &str, budget: &mut MemoryBudget) {
    let (start, len) = live.logical_range();
    let start = live.origin() + start;
    live.assign_column_with_tf(name, data.column(name).unwrap().slice(start, start + len).unwrap(), None, budget).unwrap();
}

#[test]
fn exact_dtype_rebind_survives_window_siblings_and_repeated_compaction() {
    let options = IndicatorOptions::default();
    for (from, to) in [("i64", "f64"), ("i64", "i32"), ("f64", "i32"), ("f32", "i32"), ("f32", "i64")] {
        let original = rebind_data(from, false, "close", 40);
        let target = rebind_data(to, false, "close", 64);
        for expressions in [
            &["ema:5", "ma:4"][..], &["ema:5", "median:4"], &["ema:5", "hhv:4@close"],
            &["ema:5", "change:3"], &["ma:3@(pivothigh:1,1)"], &["ma:2@(ema:3)"], &["ema:3 > ma:3"],
        ] {
            let mut budget = MemoryBudget::host_default();
            let mut live = LiveFrame::bounded(original.clone(), 6, expressions, options, &mut budget).unwrap();
            assign_visible_dtype(&mut live, &target, "close", &mut budget);
            let initial_origin = live.origin();
            for row in 40..64 {
                live.append_rows(&target.slice_data(row, row + 1).unwrap(), &mut budget).unwrap();
            }
            assert!(live.origin() > initial_origin + 6);
            live.refresh_cached(None, &mut budget)
                .unwrap_or_else(|error| panic!("{from}->{to} {expressions:?}: {error}"));
            for expression in expressions {
                assert_visible_bits(&live, expression, &execute(&target, &parse(expression).unwrap(), options).unwrap());
            }
        }
    }
    for changed in ["volume", "open"] {
        let expression = "obv";
        let mut budget = MemoryBudget::host_default();
        let seed = rebind_data("f64", false, changed, 30);
        let target = rebind_data("i32", false, changed, 54);
        let mut live = LiveFrame::bounded(seed, 6, &[expression], options, &mut budget).unwrap();
        let key = live.computed_binding_key(expression).unwrap().to_owned();
        assign_visible_dtype(&mut live, &target, changed, &mut budget);
        for row in 30..54 {
            live.append_rows(&target.slice_data(row, row + 1).unwrap(), &mut budget).unwrap();
        }
        live.refresh_cached(None, &mut budget).unwrap();
        assert_eq!(live.computed_binding_key(expression) == Some(key.as_str()), changed == "open");
        assert_visible_bits(&live, expression, &execute(&target, &parse(expression).unwrap(), options).unwrap());
    }
}

#[test]
fn exact_dtype_rebind_survives_slicing_before_and_after_assignment() {
    let options = IndicatorOptions::default();
    for (expression, gaps) in [
        ("ema:5", false), ("obv@close,volume", false), ("ma:5", false),
        ("ma:5", true), ("llv:4@close", true), ("sum:4", true),
    ] {
        let node = parse(expression).unwrap();
        let changed = if expression.starts_with("obv") { "volume" } else { "close" };
        for target_kind in ["f64", "i64"] {
            let source = rebind_data("f64", gaps, changed, 22);
            let target = rebind_data(target_kind, gaps, changed, 26);
            let expected = execute(&target, &node, options).unwrap();
            for (cut, append) in [(1, 1), (14, 1), (14, 4), (20, 4)] {
                for assign_before_slice in [false, true] {
                    let mut budget = MemoryBudget::host_default();
                    let mut source = LiveFrame::new(source.clone()).unwrap();
                    source.install_computed(expression, (*node).clone(), options, &mut budget).unwrap();
                    if assign_before_slice {
                        assign_visible_dtype(&mut source, &target, changed, &mut budget);
                    }
                    let mut sliced = source.slice_rows(cut, 22, &mut budget).unwrap();
                    if !assign_before_slice {
                        assign_visible_dtype(&mut sliced, &target, changed, &mut budget);
                    }
                    sliced.refresh_cached(None, &mut budget).unwrap();
                    assert_visible_bits(&sliced, expression, &expected);
                    sliced.append_rows(&target.slice_data(22, 22 + append).unwrap(), &mut budget).unwrap();
                    sliced.refresh_cached(None, &mut budget).unwrap();
                    assert_visible_bits(&sliced, expression, &expected);
                }
            }
        }
    }
}

#[test]
fn gapped_composite_refresh_accounts_for_copy_and_history_before_publishing() {
    use volas_core::materialization::MemoryReservation;
    let options = IndicatorOptions::default();
    let data = DataFrame::new(
        ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        [0.0, 1.5, -2.0, 0.5, 0.0].into_iter().enumerate().map(|(column, offset)| {
            let values = (0..48).map(|row| {
                (row % 2 == 0).then_some(if column == 4 { 2.0 } else { 100.0 + f64::from(row * 7 % 11) + offset })
            }).collect::<Vec<_>>();
            f64_frame(&values).columns()[0].clone()
        }).collect(),
        None,
    ).unwrap();
    for expression in ["hma:6", "dkx.ma:3"] {
        let mut budget = MemoryBudget::with_cap(Some(512 * 1024));
        let mut live = LiveFrame::bounded(data.slice_data(0, 1).unwrap(), 3, &[expression], options, &mut budget).unwrap();
        let expected = execute(&data, &parse(expression).unwrap(), options).unwrap();
        let mut denied = false;
        for end in 2..=48 {
            live.append_rows(&data.slice_data(end - 1, end).unwrap(), &mut budget).unwrap();
            if live.has_stale_computed() {
                let retained = live.retained_bytes();
                let old = live.frame().column(expression).unwrap().clone();
                let input = live.frame().column("close").unwrap().clone();
                let origin = live.origin();
                let free = budget.remaining();
                let hold = MemoryReservation::try_reserve(&mut budget, 1, free, "reserve test headroom").unwrap();
                let committed = budget.committed();
                let result = live.refresh_cached(Some(expression), &mut budget);
                assert!(matches!(result, Err(VolasError::Memory(_))), "{expression} row {end}: {result:?}");
                assert_eq!(budget.committed(), committed);
                assert_eq!(live.retained_bytes(), retained);
                assert_eq!(live.origin(), origin);
                assert!(live.has_stale_computed());
                assert_column_bits_equal(live.frame().column(expression).unwrap(), &old, expression);
                assert_column_bits_equal(live.frame().column("close").unwrap(), &input, "close");
                drop(hold);
                denied = true;
            }
            live.refresh_cached(None, &mut budget).unwrap();
            assert_visible_bits(&live, expression, &expected);
            assert_eq!(budget.committed(), live.retained_bytes());
        }
        assert!(denied, "{expression}");
        drop(live);
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn refresh_keeps_an_earlier_column_commit_when_a_later_column_fails() {
    let names = vec!["close".to_owned(), "volume".to_owned()];
    let seed = DataFrame::new(names.clone(), vec![Column::f64(vec![1.0; 5]); 2], None).unwrap();
    let mut live = LiveFrame::new(seed).unwrap();
    let mut budget = MemoryBudget::host_default();
    let options = IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() };
    for expression in ["ema:2@close", "ema:2@volume"] {
        live.install_computed(expression, (*parse(expression).unwrap()).clone(), options, &mut budget).unwrap();
    }
    let order = live.computed_columns().into_iter().map(|(name, _)| name).collect::<Vec<_>>();
    let first = order[0].as_str();
    let second = order[1].as_str();
    let values = if first.ends_with("close") { [4.0, f64::NAN] } else { [f64::NAN, 4.0] };
    let tail = DataFrame::new(names, values.map(|value| Column::f64(vec![value])).to_vec(), None).unwrap();
    live.append_rows(&tail, &mut budget).unwrap();

    let (published, result) = live.refresh_cached_reporting(None, &mut budget);
    assert!(published);
    assert!(matches!(result, Err(VolasError::Value(_))), "{result:?}");
    let succeeded = live.frame().column(first).unwrap();
    assert!(succeeded.is_valid(5));
    assert_eq!(succeeded.get_f64(5), 3.0);
    assert!(!live.frame().column(second).unwrap().is_valid(5));
    assert!(live.has_stale_computed());
    assert_eq!(budget.committed(), live.retained_bytes());
}

#[test]
fn style_comparison_keeps_the_first_arithmetic_nan_present() {
    let data = DataFrame::new(
        vec!["open".into(), "high".into(), "close".into()],
        vec![
            Column::f64(vec![0.0, 0.0, 0.0]),
            Column::f64(vec![1.0, f64::INFINITY, 4.0]),
            Column::f64(vec![2.0, f64::INFINITY, 5.0]),
        ],
        None,
    ).unwrap();
    let node = parse("style.bullish@open,(close-high)").unwrap();
    let options = IndicatorOptions {
        nan_policy: volas_core::NanPolicy::Propagate,
        ..Default::default()
    };
    let output = execute(&data, &node, options).unwrap();
    for (row, expected) in [true, false, true].into_iter().enumerate() {
        assert!(output.is_valid(row), "row {row}");
        assert_eq!(output.as_bool().unwrap()[row], expected, "row {row}");
    }
}
