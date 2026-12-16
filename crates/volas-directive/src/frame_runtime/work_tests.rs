use super::*;
use volas_core::DType;

#[test]
fn a_narrowed_window_rebinds_after_an_append_before_refresh() {
    let name = "ma:3";
    let options = IndicatorOptions::default();
    let mut df = LiveFrame::new(DataFrame::new(
        vec!["close".into()], vec![Column::f64(vec![0.5, 1.5, 2.5, 3.5, 4.5])], None,
    ).unwrap()).unwrap();
    let parsed = crate::parse(name).unwrap();
    let node = crate::bind_frame(&parsed, &|name| df.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&df, &node, name, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut df, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let old_key = df.computed_binding_key(name).unwrap().to_owned();
    {
        let values = Column::f32(vec![0.5, 1.5, 2.5, 3.5, 7.5]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        df.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("close", values, 4, scope)
        }).and_then(|(candidate, ())| df.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    df.append_rows(
        &DataFrame::new(vec!["close".into()], vec![Column::f32(vec![8.5])], None).unwrap(),
        &mut volas_core::MemoryBudget::host_default(),
    )
    .unwrap();

    let (published, result) = refresh_cached(&mut df, Some(name), None, &mut MemoryBudget::host_default());
    result.unwrap();
    assert!(published);
    assert_ne!(df.computed_binding_key(name), Some(old_key.as_str()));
    let state = df.computed_state_binding(name, false).unwrap();
    assert_eq!(df.computed_binding_key(name), Some(state.key.as_ref()));
    assert_eq!(state.covered, 0..6);
    assert!(df.frame().column(name).unwrap().equals(&crate::exec::execute(df.frame(), &node, options).unwrap()));
}

#[test]
fn a_narrowed_window_rebinds_when_its_lead_uses_the_old_dtype() {
    let name = "ma:3";
    let options = IndicatorOptions::default();
    let mut df = LiveFrame::new(DataFrame::new(
        vec!["close".into()], vec![Column::f64((0..9).map(|row| f64::from(row) + 0.5).collect())], None,
    ).unwrap()).unwrap();
    let parsed = crate::parse(name).unwrap();
    let node = crate::bind_frame(&parsed, &|name| df.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&df, &node, name, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut df, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let old_key = df.computed_binding_key(name).unwrap().to_owned();
    let mut tail = df
        .slice_rows(6, 9, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(tail.lead_rows() >= 2);
    {
        let values = Column::f32(vec![6.5, 57.5, 58.5]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        tail.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("close", values, 1, scope)
        }).and_then(|(candidate, ())| tail.commit_staged_candidate(candidate, None, budget))
    }.unwrap();

    let (published, result) = refresh_cached(&mut tail, Some(name), None, &mut MemoryBudget::host_default());
    result.unwrap();
    assert!(published);
    assert_ne!(tail.computed_binding_key(name), Some(old_key.as_str()));
    assert!(tail.computed_state_binding(name, false).is_none());
    assert_eq!(tail.frame().column(name).unwrap().as_f64().unwrap(), &[5.5, 69.5 / 3.0, 122.5 / 3.0]);
}

#[test]
fn a_sliced_alma_counts_retained_observations_and_rejects_missing_history() {
    use volas_core::{NanPolicy, Validity};

    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let node = crate::bind_frame(
        &crate::parse("alma:3").unwrap(), &|name| name == "close",
    ).unwrap();
    for kept_observation in [Some(8.0), None] {
        let values = [
            Some(0.0), Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0), Some(6.0), Some(7.0),
            kept_observation, None, Some(f64::NAN), Some(11.0), Some(12.0),
        ];
        let mask = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
        let close = Column::f64_with(values.iter().map(|value| value.unwrap_or_default()).collect(), mask).unwrap();
        let full = DataFrame::new(vec!["close".into()], vec![close], None).unwrap();
        let mut base = LiveFrame::new(full.slice_data(0, 12).unwrap()).unwrap();
        PreparedCache::prepare_in(&base, &node, "alma:3", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut base, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let mut tail = base
            .slice_rows(11, 12, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(tail.lead_rows(), 3);
        tail.append_rows(
            &full.slice_data(12, 13).unwrap(),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap();
        let (published, refreshed) = refresh_cached(&mut tail, Some("alma:3"), None, &mut MemoryBudget::host_default());
        refreshed.unwrap();
        assert!(published);
        let wanted = crate::execute(&full, &node, options).unwrap().slice(11, 13).unwrap();
        assert!(tail.frame().column("alma:3").unwrap().equals(&wanted));
    }
}

#[test]
fn coverage_excludes_a_derived_operands_synthetic_warmup() {
    use volas_core::{NanPolicy, Validity};

    let mask = Validity::from_valid_iter(6, [true, false, true, true, true, true]).unwrap();
    let close = Column::f64_with(vec![5.0, 0.0, 7.0, 8.0, f64::NAN, 10.0], mask).unwrap();
    let df = DataFrame::new(vec!["close".into()], vec![close], None).unwrap();
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let mut budget = MemoryBudget::host_default();
    let nested = crate::parse("close > alma:3@(ma:2)").unwrap();
    assert!(!window_context_is_exact(&df, &nested, (0, 3, 0), options, 0, &mut budget).unwrap());
    assert!(window_context_is_exact(&df, &nested, (0, 4, 0), options, 0, &mut budget).unwrap());
    let direct = crate::parse("increase:3").unwrap();
    assert!(!window_context_is_exact(&df, &direct, (0, 3, 0), options, 0, &mut budget).unwrap());
    assert!(window_context_is_exact(&df, &direct, (0, 4, 0), options, 0, &mut budget).unwrap());
    let positions = IndicatorOptions { window_clock: volas_compute::Clock::Positions, ..options };
    assert!(!window_context_is_exact(&df, &direct, (0, 2, 0), positions, 0, &mut budget).unwrap());
    assert!(window_context_is_exact(&df, &direct, (0, 3, 0), positions, 0, &mut budget).unwrap());
}

fn rows_after_appends(appends: usize) -> usize {
    let missing = || DataFrame::new(vec!["close".into()], vec![Column::na_of(DType::F64, 1).unwrap()], None).unwrap();
    let mut frame = LiveFrame::new(missing()).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close").unwrap();
    PreparedCache::prepare_in(&frame, &node, "ema:3", 0, volas_compute::IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
    REFRESH_ROWS.with(|count| count.set(0));
    for _ in 0..appends {
        frame
            .append_rows(&missing(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert!(observe_cold(&mut frame, None, &mut MemoryBudget::host_default()));
        assert!(!frame.has_stale_computed());
        assert_eq!(crate::checkpoint_fixtures::published_first_present(&frame, "ema:3"), None);
    }
    REFRESH_ROWS.with(std::cell::Cell::get)
}

/// An ema:3 that never sees a close never seeds. Each append continues its unseeded
/// state over the one new row: the work over `n` appends is linear in `n`, never a
/// recompute from the first row per append.
#[test]
fn a_cold_recursion_continues_over_the_appended_rows_only() {
    let counts: Vec<usize> = [16, 32, 64, 128].map(rows_after_appends).to_vec();
    // The typed cursor carries warm-up, so the very first append also reads one row.
    assert_eq!(counts, [16, 32, 64, 128]);
}

/// Staged prefix refreshes over `appends` appends to an ema:3 whose cursor row holds
/// an int64 past 2^53, after `held` more rows.
fn probes_while_failing_at_the_cursor(held: usize, appends: usize) -> usize {
    let ints = |values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap();
    let mut frame = LiveFrame::new(ints(vec![10])).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close").unwrap();
    PreparedCache::prepare_in(&frame, &node, "ema:3", 0, volas_compute::IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
    frame
        .append_rows(
            &ints(vec![(1 << 53) + 1]),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap();
    observe_cold(&mut frame, None, &mut MemoryBudget::host_default());
    frame
        .append_rows(&ints(vec![10; held]), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    observe_cold(&mut frame, None, &mut MemoryBudget::host_default());
    STAGED_PREFIXES.with(|count| count.set(0));
    for _ in 0..appends {
        frame
            .append_rows(&ints(vec![10]), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert!(!observe_cold(&mut frame, None, &mut MemoryBudget::host_default()));
        assert_eq!(crate::checkpoint_fixtures::published_first_present(&frame, "ema:3"), None);
    }
    STAGED_PREFIXES.with(std::cell::Cell::get)
}

/// A cold column that fails at its cursor row probes forward from that row: one
/// staged prefix per append, however many rows the frame holds after it.
#[test]
fn a_cold_column_failing_at_its_cursor_probes_once_per_append() {
    for held in [8, 256, 4096] {
        assert_eq!([1, 16, 64].map(|n| probes_while_failing_at_the_cursor(held, n)), [1, 16, 64], "held {held}");
    }
}

/// A batch whose int64 past 2^53 sits after rows that compute: the probes from the
/// cursor grow until they pass the failing row, the last span is bisected, and the
/// valid prefix is published with its first value.
#[test]
fn a_later_failure_publishes_the_prefix_found_by_growing_probes() {
    let ints = |values: Vec<i64>| DataFrame::new(vec!["close".into()], vec![Column::i64(values)], None).unwrap();
    let mut frame = LiveFrame::new(ints(vec![10])).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close").unwrap();
    PreparedCache::prepare_in(&frame, &node, "ema:3", 0, volas_compute::IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut batch = vec![10; 12];
    batch[9] = (1 << 53) + 1;
    frame
        .append_rows(&ints(batch), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    STAGED_PREFIXES.with(|count| count.set(0));
    assert!(observe_cold(&mut frame, None, &mut MemoryBudget::host_default()));
    // The failing input is frame row 10. Prefixes of 2, 4 and 8 rows refresh, the
    // probe of 12 fails, then the bisection tries 10 (refreshes) and 11 (fails): six.
    assert_eq!(STAGED_PREFIXES.with(std::cell::Cell::get), 6);
    let stale = frame.shared_stale_computed_columns(Some("ema:3")).next().unwrap();
    assert_eq!((stale.valid_rows, crate::checkpoint_fixtures::published_first_present(&frame, "ema:3")), (10, Some(2)));
}

/// A warm column with more than one stale row resumes them in one block from its
/// carried state, bit for bit as a full compute.
#[test]
fn a_warm_block_resumes_from_the_carried_state() {
    let closes = |values: Vec<f64>| DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap();
    let all: Vec<f64> = (0..12).map(|i| 100.0 + f64::from(i % 5)).collect();
    for text in ["ema:3", "rsi:3", "ema:3@(rsi:3)"] {
        let mut frame = LiveFrame::new(closes(all[..9].to_vec())).unwrap();
        let node = crate::bind_frame(&crate::parse(text).unwrap(), &|name| name == "close").unwrap();
        PreparedCache::prepare_in(&frame, &node, text, 0, volas_compute::IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
        frame
            .append_rows(
                &closes(all[9..].to_vec()),
                &mut volas_core::MemoryBudget::host_default(),
            )
            .unwrap();
        REFRESH_ROWS.with(|count| count.set(0));
        let (published, result) = refresh_cached(&mut frame, Some(text), None, &mut MemoryBudget::host_default());
        result.unwrap();
        assert!(published && !frame.has_stale_computed(), "{text}");
        assert_eq!(REFRESH_ROWS.with(std::cell::Cell::get), 3, "{text}: the three stale rows only");
        let expected = crate::execute(&closes(all.clone()), &node, volas_compute::IndicatorOptions::default()).unwrap().to_f64_vec().unwrap();
        let got = frame.frame().column(text).unwrap().to_f64_vec().unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{text}");
    }
}

/// A cold column whose history before the frame is lost never computes again: an
/// append neither refreshes nor probes it, and its read still raises why.
#[test]
fn a_cold_column_with_a_lost_history_is_not_observed() {
    let missing = || DataFrame::new(vec!["close".into()], vec![Column::na_of(DType::F64, 1).unwrap()], None).unwrap();
    let mut frame = LiveFrame::new(missing()).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:3").unwrap(), &|name| name == "close").unwrap();
    PreparedCache::prepare_in(&frame, &node, "ema:3", 0, volas_compute::IndicatorOptions::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut frame, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let why = VolasError::Value("an input past 2^53".into());
    crate::live::active_boundary_fixtures::transition(&mut frame, "ema:3", Some(why.clone()), &mut volas_core::MemoryBudget::host_default()).unwrap();
    REFRESH_ROWS.with(|count| count.set(0));
    STAGED_PREFIXES.with(|count| count.set(0));
    for _ in 0..8 {
        frame
            .append_rows(&missing(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert!(!observe_cold(&mut frame, None, &mut MemoryBudget::host_default()));
    }
    assert!(frame.cold_stale_computed_names().is_empty());
    assert_eq!((REFRESH_ROWS.with(std::cell::Cell::get), STAGED_PREFIXES.with(std::cell::Cell::get)), (0, 0));
    assert_eq!(frame.computed_history_lost("ema:3"), Some(&why));
}

#[test]
fn window_context_reports_missing_input_as_directive_error() {
    let options = IndicatorOptions::default();
    let values: Vec<f64> = (1_i32..=8).map(f64::from).collect();
    for (expr, missing) in [("alma:3", "close"), ("alma:3@price", "price")] {
        let mut df = LiveFrame::new(DataFrame::new(
            vec!["other".into(), missing.into()],
            vec![Column::f64(values.clone()), Column::f64(values.clone())],
            None,
        ).unwrap()).unwrap();
        let parsed = crate::parse(expr).unwrap();
        let node = crate::bind_frame(&parsed, &|name| df.frame().has_column(name)).unwrap();
        PreparedCache::prepare_in(&df, &node, expr, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut df, &mut volas_core::MemoryBudget::host_default()).unwrap();

        let snapshot = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let reach = crate::lookback::reach(&node);
        let reduced = df.frame().select(&["other".to_string(), expr.to_string()]).unwrap();
        let mut df = LiveFrame::new(reduced).unwrap()
            .with_continuation(snapshot, |_| Ok((node.clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        df.append_rows(
            &DataFrame::new(vec!["other".into()], vec![Column::f64(vec![9.0])], None).unwrap(),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap();

        let expected = format!("column \"{missing}\" not found");
        let direct = window_context_is_exact(df.frame(), &node, (0, 6, 0), options, 0, &mut MemoryBudget::host_default());
        assert!(
            matches!(&direct, Err(VolasError::Directive(message)) if message == &expected),
            "{expr}: expected Directive({expected:?}), got {direct:?}"
        );

        let (published, refreshed) = refresh_cached(&mut df, Some(expr), None, &mut MemoryBudget::host_default());
        assert!(!published, "{expr}");
        assert!(
            matches!(&refreshed, Err(VolasError::Directive(message)) if message == &expected),
            "{expr}: expected Directive({expected:?}), got {refreshed:?}"
        );
    }
}

#[test]
fn mike_strong_lines_do_not_read_close_in_window_context() {
    let options = IndicatorOptions::default();
    let high = Column::f64(vec![10.0, 11.0, 12.0, 13.0, 14.0]);
    let low = Column::f64(vec![8.0, 9.0, 10.0, 11.0, 12.0]);
    let close = Column::na_of(DType::F64, 5).unwrap();
    let df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![high, low, close],
        None,
    ).unwrap();

    let mut budget = MemoryBudget::host_default();
    for expr in ["mike.strongr:3", "mike.strongs:3"] {
        let node = crate::parse(expr).unwrap();
        assert!(!window_context_is_exact(&df, &node, (0, 1, 0), options, 0, &mut budget).unwrap(), "{expr} at 1");
        assert!(window_context_is_exact(&df, &node, (0, 2, 0), options, 0, &mut budget).unwrap(), "{expr} at 2");
    }
    for expr in ["mike.weakr:3", "mike.midr:3", "mike.weaks:3", "mike.mids:3"] {
        let node = crate::parse(expr).unwrap();
        assert!(!window_context_is_exact(&df, &node, (0, 2, 0), options, 0, &mut budget).unwrap(), "{expr} at 2");
        assert!(!window_context_is_exact(&df, &node, (0, 4, 0), options, 0, &mut budget).unwrap(), "{expr} at 4");
    }
}

#[test]
fn staged_prefix_rephases_raw_checkpoint_without_changing_its_source() {
    use crate::live::{CachePublication, Checkpoint, CheckpointPhase, History, Reach};
    use std::sync::Arc;

    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap(),
    )
    .unwrap();
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Recursive,
    };
    let source_binding = Some(
        frame
            .checkpoint_binding(key.clone(), options, 0, 2)
            .unwrap(),
    );
    frame
        .publish_computed_in(
            "y",
            CachePublication::Install {
                values: Column::f64(vec![1.0, 2.0]),
                directive: (*crate::parse("x").unwrap()).clone(),
                reach,
                states: [None, None],
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding,
            },
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    let tail = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![3.0, 4.0, 5.0])],
        None,
    )
    .unwrap();
    frame
        .append_rows(&tail, &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    let closed = frame
        .checkpoint_binding(key.clone(), options, 0, 3)
        .unwrap();
    let point = Checkpoint::with_raw_in(
        closed.clone(),
        vec![("x".into(), Column::f64(vec![1.0, 2.0, 3.0]))], &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    {
        let boundary = point.clone();
        crate::live::active_boundary_fixtures::seed(&mut frame, "y", boundary, &mut volas_core::MemoryBudget::host_default())
    }
        .unwrap();
    crate::checkpoint_fixtures::publish_pending(&mut frame, "y", point, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let selected = frame
        .slice_rows(1, 5, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(
        selected.computed_checkpoint("y").unwrap().binding(),
        &closed
    );

    let staged = selected
        .stage_prefix_in("y", 2, &mut MemoryBudget::host_default())
        .unwrap();
    let staged_point = staged
        .computed_checkpoint("y")
        .expect("staged raw checkpoint");
    let forming = staged.checkpoint_binding(key, options, 0, 3).unwrap();
    assert_eq!(forming.phase, CheckpointPhase::Forming);
    assert_eq!(forming.source, closed.source);
    assert_eq!(staged_point.binding(), &forming);
    assert_eq!(staged_point.raw_span(), Some((0, 3)));
    assert_eq!(staged_point.raw[0].1.as_f64().unwrap(), [1.0, 2.0, 3.0]);
    assert_eq!(
        staged
            .computed_pending_checkpoint("y", 2)
            .unwrap()
            .binding(),
        &forming
    );
    assert!(!staged.proves_checkpoint(&closed));
    assert_eq!(
        selected.computed_checkpoint("y").unwrap().binding(),
        &closed
    );
}

#[test]
fn lead_materialization_spends_the_workspace_on_the_retained_directory() {
    use crate::live::{lead_frame_in, CachePublication, History, Reach};
    use volas_core::{Index, IndexKind, MaterializationPlan, MemoryBudget};

    let execution_workspace = |bytes: u128| {
        let mut plan = MaterializationPlan::new("execution workspace", 0);
        let slot = plan.push_workspace(0, bytes);
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();
        workspace
    };
    let make = |start, len| {
        let index = Index::new(None, IndexKind::Range { start, len }).unwrap();
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0; len])],
            Some(index),
        )
        .unwrap()
    };
    let mut fragmented = LiveFrame::new(make(0, 1)).unwrap();
    for start in 1..64 {
        fragmented = fragmented
            .try_clone(&mut volas_core::MemoryBudget::host_default())
            .unwrap();
        fragmented
            .append_rows(&make(start, 1), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
    }
    let keep_lead = |mut frame: LiveFrame| {
        let source_binding = Some(
            frame
                .checkpoint_binding("y".into(), IndicatorOptions::default(), 0, 64)
                .unwrap(),
        );
        frame
            .publish_computed_in(
                "y",
                CachePublication::Install {
                    values: Column::f64(vec![1.0; 64]),
                    directive: (*crate::parse("x").unwrap()).clone(),
                    reach: Reach {
                        lookback: 31,
                        resume: 0,
                        continuation: 0,
                        history: History::Window,
                    },
                    states: [None, None],
                    anchors: Vec::new(),
                    options: IndicatorOptions::default(),
                    binding_key: "y".into(),
                    source_binding,
                },
                &mut MemoryBudget::host_default(),
            )
            .unwrap();
        let retained = frame
            .slice_rows(32, 64, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(retained.lead_rows(), 32);
        retained
    };
    let fragmented = keep_lead(fragmented);
    let contiguous = keep_lead(LiveFrame::new(make(0, 64)).unwrap());
    let expected = fragmented.led_in(&fragmented, 32, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let snapshot = expected.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let directory = (std::mem::size_of_val(snapshot.source_history.spans.as_slice())
        + std::mem::size_of_val(&snapshot.source_history.spans)
        + 2 * std::mem::size_of::<usize>()) as u128;
    assert!(directory > 0);
    let limited = execution_workspace(directory - 1);
    assert!(lead_frame_in(&contiguous, 32, &limited, 0).is_ok());
    assert!(matches!(
        lead_frame_in(&fragmented, 32, &limited, 0),
        Err(VolasError::Memory(_))
    ));

    let ample = execution_workspace(directory * 2);
    let led = lead_frame_in(&fragmented, 32, &ample, 0).unwrap();
    assert!(led.frame().equals(expected.frame()));
    assert_eq!(
        led.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history,
        expected.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history
    );
}

#[test]
fn frozen_words_keep_their_full_charge_until_the_last_owner_drops() {
    use crate::live::StateBuffer;
    use volas_core::MemoryBudget;

    let words = vec![1.0, 2.0];
    let bytes = StateBuffer::FROZEN_HEADER_BYTES as u128 + words.capacity() as u128 * 8;
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let [owner, before] =
        StateBuffer::word_pair_in_budget([Some(words), None], 0, &mut budget).unwrap();
    assert!(before.is_none());
    assert_eq!(budget.committed(), bytes);
    let copy = owner.clone();
    drop(owner);
    assert_eq!(budget.committed(), bytes);
    drop(copy);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn budgeted_endpoint_pair_keeps_both_widths_and_refunds_once() {
    use crate::live::StateBuffer;
    use volas_core::MemoryBudget;

    let words = || [Some(vec![3.0, 4.0]), Some(vec![2.0])];
    let bytes = StateBuffer::FROZEN_HEADER_BYTES as u64 + 24;
    let mut short = MemoryBudget::with_cap(Some(bytes - 1));
    assert!(matches!(
        StateBuffer::word_pair_in_budget(words(), 0, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(bytes));
    let [Some(after), Some(before)] =
        StateBuffer::word_pair_in_budget(words(), 0, &mut exact).unwrap()
    else {
        panic!("both endpoints were admitted");
    };
    assert_eq!(after.words(), Some(&[3.0, 4.0][..]));
    assert_eq!(before.words(), Some(&[2.0][..]));
    assert_eq!(exact.committed(), u128::from(bytes));
    drop(after);
    assert_eq!(exact.committed(), u128::from(bytes));
    drop(before);
    assert_eq!(exact.committed(), 0);
}

#[test]
fn a_shared_raw_checkpoint_admits_its_names_and_slots_together() {
    use crate::live::{
        Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, SourceGeneration,
    };
    use volas_core::MemoryBudget;

    let binding = CheckpointBinding {
        key: "ema".into(),
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..2,
        phase: CheckpointPhase::Closed,
    };
    let raw = Column::f64(vec![2.0, 3.0]);
    let source = CheckpointRef::admit_owned(Checkpoint::with_raw_in(binding, vec![("close".into(), raw)], &mut volas_core::MemoryBudget::host_default()).unwrap(), 0, &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let peak = (std::mem::size_of::<(String, Column)>() + "close".len()) as u64;
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    assert!(matches!(
        source.clone().into_owned_in(&mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);
    assert_eq!(source.raw[0].0, "close");
    let mut exact = MemoryBudget::with_cap(Some(peak));
    let copy = source.clone().into_owned_in(&mut exact).unwrap();
    assert_eq!(copy, *source);
    assert_eq!(
        copy.raw[0].1.as_f64().unwrap().as_ptr(),
        source.raw[0].1.as_f64().unwrap().as_ptr()
    );
    assert_ne!(copy.raw[0].0.as_ptr(), source.raw[0].0.as_ptr());
    assert_eq!(
        source
            .into_owned_in(&mut MemoryBudget::with_cap(Some(0)))
            .unwrap(),
        copy
    );
}

#[test]
fn a_plan_counts_frozen_words_already_charged_to_the_budget() {
    use crate::live::StateBuffer;
    use volas_core::{MaterializationPlan, MemoryBudget};

    let frozen_bytes = StateBuffer::FROZEN_HEADER_BYTES as u64 + 8;
    let mut budget = MemoryBudget::with_cap(Some(frozen_bytes));
    let [state, _] =
        StateBuffer::word_pair_in_budget([Some(vec![2.0]), None], 0, &mut budget).unwrap();
    let make_plan = || {
        let mut plan = MaterializationPlan::new("other work", 1);
        let slot = plan.push_workspace(0, 1);
        (plan, slot)
    };
    {
        let mut scope = budget.scope();
        assert!(matches!(
            make_plan().0.admit(&mut scope),
            Err(VolasError::Memory(_))
        ));
    }
    assert_eq!(budget.committed(), frozen_bytes as u128);
    drop(state);
    let (plan, slot) = make_plan();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
}
