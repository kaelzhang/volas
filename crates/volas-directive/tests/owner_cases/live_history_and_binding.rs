//! Regression tests for live frame history restarts, compaction, binding, and service operations.

use crate::session_fixtures as session;

use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DataFrame, DType, MemoryBudget, NanPolicy, Validity};
use volas_directive::{
    bind_frame, execute, live::CachePublication, parse, LiveFrame, PreparedCache, WindowState,
};

fn close_df(values: &[f64]) -> DataFrame {
    DataFrame::new(vec!["close".into()], vec![Column::f64(values.to_vec())], None).unwrap()
}

fn col_opts(col: &Column) -> Vec<Option<f64>> {
    let vals = col.as_f64().unwrap();
    (0..col.len()).map(|i| col.is_valid(i).then_some(vals[i])).collect()
}

#[test]
fn linearreg_family_and_tsf_reject_period_below_two() {
    let df = close_df(&[10.0, 20.0, 30.0]);
    let options = IndicatorOptions::default();

    for name in ["linearreg", "linearreg_intercept", "tsf", "linearreg_slope", "linearreg_angle"] {
        for period in [0usize, 1] {
            let expr = format!("{name}:{period}");
            assert!(parse(&expr).is_err(), "{expr} should be rejected at parse");
        }
        let expr2 = format!("{name}:2");
        let ast = parse(&expr2).unwrap_or_else(|e| panic!("{expr2} should parse: {e}"));
        let out = execute(&df, &ast, options).unwrap_or_else(|e| panic!("{expr2} should execute: {e}"));
        assert_eq!(out.len(), 3, "{expr2}");
    }
}

#[test]
fn restart_history_clears_stale_first_present_before_origin() {
    let values: Vec<f64> = (1..=20).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_df(&values)).unwrap();
    let options = IndicatorOptions::default();
    let ast = bind_frame(&parse("ema:5").unwrap(), &|c| live.frame().has_column(c)).unwrap();
    PreparedCache::prepare_in(&live, &ast, "ema:5", 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut live, &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    let mut budget = MemoryBudget::host_default();
    live.compact_to(10, &mut budget).unwrap();
    assert_eq!(live.origin(), 10);
    assert_eq!(live.computed_since("ema:5"), Some(0));
    assert!(live.computed_warmed_at("ema:5", 10));

    let all_na = Column::na_of(DType::F64, 10).unwrap();
    let key = live.computed_binding_key("ema:5").unwrap();
    let sb = live
        .checkpoint_binding(key.into(), options, 10, 20)
        .unwrap();
    live.publish_computed_in(
        "ema:5",
        CachePublication::Rows {
            from: 0,
            tail: &all_na,
            continues: false,
            states: volas_directive::live::CacheStates::Words([None, None]),
            source_binding: Some(sb),
            pending: None,
            anchors: Vec::new(),
        },
        &mut budget,
    )
    .unwrap();

    assert_eq!(live.computed_since("ema:5"), Some(10));
    assert_eq!(
        crate::checkpoint_fixtures::published_first_present(&live, "ema:5"),
        None,
        "restarting history at origin=10 with an all-NA tail must clear first_present from old history"
    );
    assert!(
        !live.computed_warmed_at("ema:5", 10),
        "all-NA column after history restart must not report warmed"
    );
}

#[test]
fn compact_to_smaller_than_resume_reach_preserves_replay_after_write() {
    let values: Vec<f64> = (1..=20).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_df(&values)).unwrap();
    let options = IndicatorOptions::default();
    let expr = "ema:2@(ma:5)";
    let ast = bind_frame(&parse(expr).unwrap(), &|c| live.frame().has_column(c)).unwrap();
    PreparedCache::prepare_in(&live, &ast, expr, 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut live, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut budget = MemoryBudget::host_default();
    live.install_window(WindowState::new(10, 10).unwrap(), &mut budget)
        .unwrap();

    live.compact_to(10, &mut budget).unwrap();
    assert_eq!(live.origin(), 10);
    assert!(live.computed_checkpoint(expr).is_some());

    // Compact to 3 rows, strictly smaller than reach.resume (5).
    live.compact_to(3, &mut budget).unwrap();
    assert_eq!(live.origin(), 17);
    let cp = live
        .computed_checkpoint(expr)
        .expect("compaction below reach.resume must not drop recursive checkpoint");
    assert!(
        cp.at < live.origin(),
        "sealed checkpoint ({}) must precede new origin ({}) so writes at row 0 can replay",
        cp.at,
        live.origin()
    );

    // Overwrite from row 0 of the 3-row tail and refresh; must match full-history batch.
    let updated_tail = vec![100.0, 105.0, 110.0];
    live.assign_column_with_tf("close", Column::f64(updated_tail.clone()), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    live.refresh_cached(None, &mut volas_core::MemoryBudget::host_default()).unwrap();

    let mut full_values = values;
    full_values[17..20].copy_from_slice(&updated_tail);
    let expected = execute(&close_df(&full_values), &parse(expr).unwrap(), options).unwrap();
    assert_eq!(
        col_opts(live.frame().column(expr).unwrap()),
        col_opts(&expected)[17..20].to_vec()
    );
}

#[test]
fn rank_window_context_follows_nan_policy_under_observations() {
    let raw = Column::f32_with(
        vec![0.0, 0.0, 0.0, 0.0, 2.0, f32::NAN, 3.0],
        Validity::from_valid_iter(7, [false, false, false, false, true, true, true]).unwrap(),
    )
    .unwrap();
    // Under Omit + Observations, NaN is a gap so [2.0, NaN] has only 1 finite observation (< lookback 2).
    let omit = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        window_clock: Clock::Observations,
        ..Default::default()
    };
    let mut live_omit = LiveFrame::new(DataFrame::new(vec!["close".into()], vec![raw.clone()], None).unwrap()).unwrap();
    let ast = bind_frame(&parse("rank:3").unwrap(), &|c| live_omit.frame().has_column(c)).unwrap();
    PreparedCache::prepare_in(&live_omit, &ast, "rank:3", 0, omit, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut live_omit, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut budget = MemoryBudget::host_default();
    live_omit.compact_to(3, &mut budget).unwrap();
    {
        let values = Column::f64(vec![2.0, f64::NAN, 4.0]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        live_omit.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("close", values, 2, scope)
        }).and_then(|(candidate, ())| live_omit.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    live_omit.refresh_cached(None, &mut budget).unwrap();
    // The complete discarded prefix was missing, so it cannot supply the third observation.
    assert_eq!(col_opts(live_omit.frame().column("rank:3").unwrap()), vec![None; 3]);

    // Under Propagate + Observations, NaN counts as an observation so exact recompute succeeds.
    let df = DataFrame::new(vec!["close".into()], vec![raw], None).unwrap();
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Propagate,
        window_clock: Clock::Observations,
        ..Default::default()
    };
    let mut live = LiveFrame::new(df).unwrap();
    let ast = bind_frame(&parse("rank:3").unwrap(), &|c| live.frame().has_column(c)).unwrap();
    PreparedCache::prepare_in(&live, &ast, "rank:3", 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut live, &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    live.compact_to(3, &mut budget).unwrap();
    assert_eq!(live.origin(), 4);

    // Widen close to f64 and modify only row 2 (preserving rows 0..2: [2.0, NaN]).
    {
        let values = Column::f64(vec![2.0, f64::NAN, 4.0]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        live.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("close", values, 2, scope)
        }).and_then(|(candidate, ())| live.commit_staged_candidate(candidate, None, budget))
    }
        .unwrap();
    live.refresh_cached(None, &mut volas_core::MemoryBudget::host_default()).unwrap();

    let full = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64_with(
            vec![0.0, 0.0, 0.0, 0.0, 2.0, f64::NAN, 4.0],
            Validity::from_valid_iter(7, [false, false, false, false, true, true, true]).unwrap(),
        )
        .unwrap()],
        None,
    )
    .unwrap();
    let expected = execute(&full, &parse("rank:3").unwrap(), options).unwrap();
    let got = col_opts(live.frame().column("rank:3").unwrap());
    let exp = col_opts(&expected)[4..7].to_vec();
    assert_eq!(got.len(), exp.len());
    for (g, e) in got.iter().zip(&exp) {
        match (g, e) {
            (Some(a), Some(b)) => assert_eq!(a.to_bits(), b.to_bits()),
            (None, None) => {}
            _ => panic!("mismatch: got={got:?}, exp={exp:?}"),
        }
    }
}

#[test]
fn compact_to_does_not_double_charge_staged_checkpoint_and_rolls_back_on_failure() {
    let values: Vec<f64> = (1..=500).map(|i| i as f64).collect();
    let mut base = LiveFrame::new(close_df(&values)).unwrap();
    let options = IndicatorOptions::default();
    let expr = "ema:2@(ma:200)";
    let ast = bind_frame(&parse(expr).unwrap(), &|c| base.frame().has_column(c)).unwrap();
    let mut budget = MemoryBudget::host_default();
    PreparedCache::prepare_in(&base, &ast, expr, 0, options, &mut budget)
        .unwrap()
        .publish_in(&mut base, &mut budget)
        .unwrap();
    assert!(base.computed_state_binding(expr, false).is_some());
    assert!(base.computed_state_binding(expr, true).is_some());
    assert!(base.computed_resume_buffer(expr).and_then(|state| state.words().map(|words| (words, base.origin()))).is_some());

    assert_compaction_cap_and_rollback(&base, expr);
}

#[test]
fn compact_to_admits_a_checkpoint_staged_without_live_endpoints() {
    let values: Vec<f64> = (1..=500).map(|i| i as f64).collect();
    let mut base = LiveFrame::new(close_df(&values)).unwrap();
    let options = IndicatorOptions::default();
    let expr = "ema:2@(ma:200)";
    let ast = bind_frame(&parse(expr).unwrap(), &|c| base.frame().has_column(c)).unwrap();
    let binding_key = volas_directive::exec::checkpoint_key(&ast, |name| {
        base.frame().column(name).ok().map(Column::dtype)
    }).unwrap();
    let values = execute(base.frame(), &ast, options).unwrap();
    let source_binding = base.checkpoint_binding(binding_key.clone(), options, 0, base.height()).unwrap();
    let reach = volas_directive::lookback::reach(&ast);
    // Compaction must stage the checkpoint itself, with no independent live
    // endpoint consuming part of the replay allowance.
    base.publish_computed_in(expr, CachePublication::Install {
        values, directive: ast, reach, states: [None, None], anchors: Vec::new(),
        options, binding_key, source_binding: Some(source_binding),
    }, &mut MemoryBudget::host_default()).unwrap();

    assert_compaction_cap_and_rollback(&base, expr);
}

fn assert_compaction_cap_and_rollback(base: &LiveFrame, expr: &str) {
    let keep = 250;
    let mut lo = 0_u64;
    let mut hi = 512 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut probe = base.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let mut b = MemoryBudget::with_cap(Some(mid));
        if probe.compact_to(keep, &mut b).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let min_cap = lo;

    // Failure at min_cap - 1 must leave budget.committed() completely unchanged.
    let mut fail_probe = base.try_clone(&mut MemoryBudget::host_default()).unwrap();
    let mut fail_budget = MemoryBudget::with_cap(Some(min_cap - 1));
    let refusal = fail_probe.compact_to(keep, &mut fail_budget).unwrap_err();
    assert_eq!(
        fail_budget.committed(),
        0,
        "failed compact_to must roll back all budget charges"
    );

    // Measure final committed bytes at min_cap.
    let mut ok_probe = base.try_clone(&mut MemoryBudget::host_default()).unwrap();
    let mut ok_budget = MemoryBudget::with_cap(Some(min_cap));
    ok_probe.compact_to(keep, &mut ok_budget).unwrap();
    let committed = ok_budget.committed();
    let cp_bytes = ok_probe
        .computed_checkpoint(expr)
        .unwrap()
        .raw
        .iter()
        .map(|(_, c)| c.allocated_bytes())
        .sum::<u128>();
    // The admitted peak must fit within the replay allowance at this cut.
    assert!(
        min_cap < 72_000,
        "compact_to min_cap ({min_cap}) still reflects double-charged staged checkpoint (committed={committed}, cp_raw={cp_bytes}): {refusal}"
    );
}

#[test]
fn continuation_rejects_first_present_before_since() {
    let values: Vec<f64> = (1..=20).map(|i| i as f64).collect();
    let mut live = LiveFrame::new(close_df(&values)).unwrap();
    let options = IndicatorOptions::default();
    let ast = bind_frame(&parse("ema:5").unwrap(), &|c| live.frame().has_column(c)).unwrap();
    PreparedCache::prepare_in(&live, &ast, "ema:5", 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut live, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut budget = MemoryBudget::host_default();
    live.compact_to(10, &mut budget).unwrap();

    let mut cont = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    cont.computed[0].since = 10;
    cont.computed[0].first_present = Some(4);
    let err = LiveFrame::with_continuation(
        LiveFrame::new(live.frame().clone()).unwrap(),
        cont,
        |name| {
            let parsed = parse(name)?;
            let bound = bind_frame(&parsed, &|c| live.frame().has_column(c))?;
            let r = volas_directive::lookback::reach(&bound);
            Ok((bound, r))
        },
        |_, _| true,
        volas_core::MemoryReservation::untracked(),
        &mut budget,
    );
    assert!(
        err.is_err(),
        "with_continuation must reject first_present < since"
    );
}

#[test]
fn bare_name_binding_resolves_alias_spelled_data_columns_by_identity() {
    let options = IndicatorOptions::default();

    let df_obv = DataFrame::new(
        vec!["OBV".into(), "close".into(), "volume".into()],
        vec![
            Column::f64(vec![7.0, 7.0, 7.0]),
            Column::f64(vec![10.0, 12.0, 11.0]),
            Column::f64(vec![100.0, 200.0, 50.0]),
        ],
        None,
    )
    .unwrap();
    let df_obv_only = DataFrame::new(
        vec!["OBV".into()],
        vec![Column::f64(vec![7.0, 7.0, 7.0])],
        None,
    )
    .unwrap();
    let df_ma = DataFrame::new(
        vec!["ma:05".into(), "close".into()],
        vec![
            Column::f64(vec![99.0; 5]),
            Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
        ],
        None,
    )
    .unwrap();

    let cases: &[(&str, &DataFrame, &str, &[Option<f64>])] = &[
        ("exact alias OBV with close/volume", &df_obv, "OBV", &[Some(7.0), Some(7.0), Some(7.0)]),
        ("canonical obv against OBV column", &df_obv, "obv", &[Some(7.0), Some(7.0), Some(7.0)]),
        ("arithmetic over OBV column", &df_obv, "OBV + 0", &[Some(7.0), Some(7.0), Some(7.0)]),
        ("composed ma:2@OBV", &df_obv, "ma:2@OBV", &[None, Some(7.0), Some(7.0)]),
        ("OBV alone without close/volume", &df_obv_only, "OBV", &[Some(7.0), Some(7.0), Some(7.0)]),
        ("leading-zero ma:05 exact", &df_ma, "ma:05", &[Some(99.0); 5]),
        ("leading-zero ma:5 canonical", &df_ma, "ma:5", &[Some(99.0); 5]),
    ];

    for (label, df, expr, expected) in cases {
        let ast = parse(expr).unwrap();
        let out = execute(df, &ast, options)
            .unwrap_or_else(|e| panic!("{label} ({expr}) failed: {e}"));
        assert_eq!(col_opts(&out), expected.to_vec(), "{label} ({expr})");
    }

    // LiveFrame::install_computed must also bind alias-spelled data columns by identity.
    let mut live = LiveFrame::new(df_obv.clone()).unwrap();
    let ast = parse("OBV + 1").unwrap();
    let mut budget = MemoryBudget::host_default();
    live.install_computed("obv_plus_one", (*ast).clone(), options, &mut budget).unwrap();
    assert_eq!(
        col_opts(live.frame().column("obv_plus_one").unwrap()),
        vec![Some(8.0), Some(8.0), Some(8.0)]
    );
}

#[test]
fn zero_row_resume_cloning_state_checkpoint_obeys_caller_budget() {
    let df = close_df(&[10.0, 12.0, 11.0, 13.0, 14.0, 15.0, 16.0, 17.0]);
    let options = IndicatorOptions::default();
    let node = parse("ema:3").unwrap();
    let cp = session::capture(&df, &node, 8, options)
        .unwrap()
        .unwrap();
    assert!(cp.state.is_some());

    let mut tight = MemoryBudget::with_cap(Some(1));
    let err = {
        let budget = &mut tight;
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&df, &workspace).with_options(options);
        crate::exec_resume::resume::execute_resume_in(frame, &node, &cp, 8..8, 0, budget)
    }
        .expect_err("zero-row resume cloning a state checkpoint must obey tight caller budget");
    assert!(
        matches!(err, volas_core::VolasError::Memory(_)),
        "expected Memory error, got {err:?}"
    );
    assert_eq!(tight.committed(), 0, "failed resume must leave caller budget unchanged");
}

#[test]
fn explicit_budget_errors_report_caller_cap_not_zero_bytes() {
    let df = close_df(&(0..64).map(|i| 100.0 + i as f64).collect::<Vec<_>>());
    let options = IndicatorOptions::default();
    let node = parse("ma:5 + ema:5").unwrap();
    let cap = 256u64;
    let mut tight = MemoryBudget::with_cap(Some(cap));
    let err = crate::owner_cases::PeriodicCapture::new(&df, &node, options).run(&mut tight)
        .expect_err("tight explicit budget must reject");
    let msg = err.to_string();
    assert!(
        !msg.contains("memory budget of 0 bytes"),
        "error message must not fabricate 0-byte budget: {msg}"
    );
    assert_eq!(tight.committed(), 0);
}

#[test]
fn live_frame_service_resolves_caches_projects_and_mutates() {
    let df = close_df(&[10.0, 20.0, 30.0, 40.0, 50.0]);
    let mut live = LiveFrame::new(df).unwrap();
    let mut budget = MemoryBudget::host_default();

    // materialize_refresh installs and caches a new directive
    let (cached, mutated) = live.materialize_refresh_with("ma:3", &mut budget, |_, cached, _| Ok(cached), |error| error).unwrap();
    assert!(mutated);
    assert!(matches!(cached, volas_directive::live::CachedColumn::Frame(ref n) if n == "ma:3"));
    assert!(live.is_computed("ma:3"));

    // project_columns refreshes and projects multiple columns/directives
    let (proj, _) = live
        .project_columns(&["close".into(), "ma:3".into(), "ema:3".into()], None, &mut budget)
        .unwrap();
    assert_eq!(proj.names(), &["close", "ma:3", "ema:3"]);
    assert_eq!(proj.height(), 5);

    // append_rows_with_tf appends and marks cached columns stale; materialize_refresh refreshes
    let changed = live.append_rows_with_tf(&close_df(&[60.0]), None, &mut budget).unwrap();
    assert!(changed);
    assert!(live.has_stale_computed());
    let (_, refreshed) = live.materialize_refresh_with("ma:3", &mut budget, |_, cached, _| Ok(cached), |error| error).unwrap();
    assert!(refreshed);
    assert_eq!(live.frame().column("ma:3").unwrap().get_f64(5), 50.0);

    // assign_column_with_tf writes a new data column
    live.assign_column_with_tf("extra", Column::f64(vec![1.0; 6]), None, &mut budget).unwrap();
    assert!(live.frame().has_column("extra"));

    // write_cells_with_tf updates a cell
    let pos = live.column_position("extra").unwrap();
    let wrote = live
        .write_cells_with_tf(vec![(pos, vec![0], Column::f64(vec![99.0]))], None, &mut budget)
        .unwrap();
    assert!(wrote);
    assert_eq!(live.frame().column("extra").unwrap().get_f64(0), 99.0);
}
