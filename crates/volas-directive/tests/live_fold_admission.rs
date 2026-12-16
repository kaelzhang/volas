//! Fold admission contracts for computed columns and retained history on LiveFrame.

use volas_time::FormingBar;
use volas_core::VolasError;
use volas_compute::IndicatorOptions;
use volas_directive::bind_live_frame;


use volas_core::{CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz};
use volas_directive::live::{
    GenerationSpan, History, LiveContinuation, LiveFrame, Reach, SourceGeneration, SourceHistory,
    WindowState,
};
use volas_directive::{parse, Ast};
use volas_time::{Agg, AggSpec, Cumulator, TimeFrame};

fn reach() -> Reach {
    Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Window,
    }
}

fn dummy_ast() -> Ast {
    (*parse("x").unwrap()).clone()
}

fn projected_frame_with_lead() -> LiveFrame {
    let plain = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.])], None).unwrap();
    let history = LiveContinuation {
        source_history: SourceHistory {
            spans: vec![GenerationSpan {
                rows: 1..3,
                generation: SourceGeneration::from_words([0, 0, 1]).unwrap(),
            }],
        },
        origin: 2,
        stale_by_write: false,
        lead_rows: 1,
        lead: vec![("x".into(), Column::f64(vec![2.]))],
        computed: vec![],
    };
    LiveFrame::new(plain)
        .unwrap()
        .with_continuation(history, |_| unreachable!(), |_, _| unreachable!(), volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap()
}

#[test]
fn dropping_a_computed_cell_retires_its_previous_fold_layout() {
    let mut target = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "cache".into()],
            vec![Column::f64(vec![1.]), Column::f64(vec![2.])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut target, "cache", dummy_ast(), reach()).unwrap();
    let names_before = target.frame().names_owner().clone();
    assert_eq!(target.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap().names(), &["x"]);
    let both = DataFrame::new(
        vec!["x".into(), "cache".into()],
        vec![Column::f64(vec![1.]), Column::f64(vec![2.])],
        None,
    )
    .unwrap();
    assert!(target.check_data_rows(&both).is_err());

    target
        .apply_cell_writes(
            vec![CellWrite {
                col: 1,
                rows: vec![0],
                values: Column::f64(vec![3.]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();

    assert!(!target.is_computed("cache"));
    assert!(names_before.identity() != target.frame().names_owner().identity());
    assert_eq!(target.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap().names(), &["x", "cache"]);
    target.check_data_rows(&both).unwrap();
    assert_eq!(target.frame().columns()[1].get_f64(0), 3.);
}

#[test]
fn incoming_computed_values_become_complete_admitted_data() {
    let source_idx = Index::new(None, IndexKind::Datetime(vec![0, 1].into(), Tz::Utc)).unwrap();
    let mut source = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "y".into()],
            vec![Column::f64(vec![2., 3.]), Column::f64(vec![5., 7.])],
            Some(source_idx),
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut source, "y", dummy_ast(), reach()).unwrap();

    let target_idx = Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap();
    let mut target = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "y".into()],
            vec![Column::f64(vec![0.]), Column::f64(vec![0.])],
            Some(target_idx),
        )
        .unwrap(),
    )
    .unwrap();

    let folded = Cumulator::from_frame(source.frame(), TimeFrame::Min5, AggSpec::new(Agg::Sum, []))
        .unwrap()
        .into_frame(&mut MemoryBudget::host_default())
        .unwrap();
    target.append_folded(&folded, true, &mut volas_core::MemoryBudget::host_default()).unwrap();

    assert!(source.is_computed("y"));
    assert!(!target.is_computed("y"));
    assert_eq!(target.frame().columns()[0].get_f64(0), 5.);
    assert_eq!(target.frame().columns()[1].get_f64(0), 12.);
}

#[test]
fn projected_writes_admit_their_own_retained_history() {
    let mut before = projected_frame_with_lead();
    assert!(before.lead_rows() > 0);
    let mut current = before.try_clone(&mut MemoryBudget::host_default()).unwrap();

    let folded = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![7.])], None).unwrap();
    current.append_folded(&folded, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(current.frame().columns()[0].get_f64(0), 7.);
    assert_eq!(current.lead_rows(), 1);

    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![4.])], None).unwrap();
    before.append_folded(&rows, false, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(before.height(), 2);

    let next = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![4.])],
        Some(Index::new(None, IndexKind::Range { start: 4, len: 1 }).unwrap()),
    )
    .unwrap();
    before.append_folded(&next, false, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(before.height(), 3);
}

#[test]
fn restoring_different_computed_roles_retires_fold_proofs() {
    let plain = DataFrame::new(
        vec!["x".into(), "y".into()],
        vec![Column::f64(vec![2.]), Column::f64(vec![5.])],
        None,
    )
    .unwrap();
    let restore = |name: &str| {
        let mut cached = LiveFrame::new(plain.clone()).unwrap();
        role_fixtures::publish_fixture(&mut cached, name, dummy_ast(), reach()).unwrap();
        LiveFrame::new(plain.clone())
            .unwrap()
            .with_continuation(
                cached.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(),
                |_| Ok((dummy_ast(), reach())),
                |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
            )
            .unwrap()
    };
    let left = restore("y");
    let mut right = restore("x");

    assert!(left.frame().names_owner().identity() != right.frame().names_owner().identity());

    let rows = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.])], None).unwrap();
    left.check_data_rows(&rows).unwrap();
    assert!(right.append_folded(&rows, true, &mut volas_core::MemoryBudget::host_default()).is_err());
    assert_eq!(right.frame().column("x").unwrap().get_f64(0), 2.);
    assert!(right.is_computed("x"));
}

#[test]
fn append_folded_compacts_dropped_prefix_when_tail_reuses_label() {
    let base_idx = Index::new(None, IndexKind::Int64(vec![10, 20, 30].into())).unwrap();
    let base = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0])],
        Some(base_idx),
    )
    .unwrap();
    let mut live = LiveFrame::with_window(base, WindowState::new(2, 0).unwrap()).unwrap();
    let incoming_idx = Index::new(None, IndexKind::Int64(vec![30, 10].into())).unwrap();
    let incoming = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![3.5, 4.0])],
        Some(incoming_idx),
    )
    .unwrap();
    live.append_folded(&incoming, true, &mut volas_core::MemoryBudget::host_default()).unwrap();

    assert_eq!(live.origin(), 1);
    assert_eq!(live.height(), 3);
    assert_eq!(
        live.frame().index().kind(),
        &IndexKind::Int64(vec![20, 30, 10].into())
    );
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[2.0, 3.5, 4.0]);
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;

#[test]
fn folded_replacement_pads_omitted_data_and_rejects_extra_columns() {
    let make = |name: &str, value: f64| {
        DataFrame::new(vec![name.into()], vec![Column::f64(vec![value])], None).unwrap()
    };
    let base = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![10.0, 20.0]), Column::f64(vec![1.0, 2.0])],
        None,
    ).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut live = LiveFrame::new(base).unwrap();
    let node = volas_directive::bind_live_frame(&live, &volas_directive::parse("ema:2").unwrap()).unwrap();
    live.install_computed("ema:2", node, IndicatorOptions::default(), &mut budget).unwrap();
    live.append_folded(&make("close", 25.0), true, &mut budget).unwrap();
    assert_eq!(live.height(), 2);
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[10.0, 25.0]);
    let volume = live.frame().column("volume").unwrap();
    assert!(volume.is_valid(0));
    assert_eq!(volume.get_f64(0), 1.0);
    assert!(!volume.is_valid(1));
    assert_eq!(volume.null_count(), 1);
    assert_eq!(live.stale_computed_names().collect::<Vec<_>>(), vec!["ema:2"]);
    live.refresh_cached(Some("ema:2"), &mut budget).unwrap();
    let cached = live.frame().column("ema:2").unwrap();
    assert!(!cached.is_valid(0));
    assert_eq!(cached.get_f64(1), 17.5);
    let before = budget.committed();
    let extra = make("unknown", 30.0);
    let ordinary = live.append_rows(&extra, &mut budget).unwrap_err();
    let folded = live.append_folded(&extra, true, &mut budget).unwrap_err();
    assert!(matches!(folded, volas_core::VolasError::Value(_)));
    assert_eq!(ordinary, folded);
    let extra_with_later_label = DataFrame::new(
        vec!["unknown".into()], vec![Column::f64(vec![30.0])],
        Some(Index::new(None, IndexKind::Int64(vec![7].into())).unwrap()),
    ).unwrap();
    let ordinary = live.append_rows(&extra_with_later_label, &mut budget).unwrap_err();
    let folded = live.append_folded(&extra_with_later_label, true, &mut budget).unwrap_err();
    assert_eq!(ordinary, folded);
    assert_eq!(live.frame().column("close").unwrap().get_f64(1), 25.0);
    assert_eq!(budget.committed(), before);
}

fn bar_row(timestamp: i64, volume: f64, tag: &str) -> DataFrame {
    DataFrame::new(
        ["volume", "tag", "open", "high", "low"].map(str::to_owned).into(),
        vec![
            Column::f64(vec![volume]),
            Column::str(vec![tag.into()]),
            Column::f64(vec![4.0]),
            Column::f64(vec![5.0]),
            Column::f64(vec![3.0]),
        ],
        Some(Index::new(None, IndexKind::Datetime(vec![timestamp].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn make_forming_frame(budget: &mut MemoryBudget) -> (LiveFrame, FormingBar) {
    let tag = "x".repeat(137);
    let mut live = LiveFrame::new(bar_row(0, 10.0, &tag)).unwrap();
    let ast = bind_live_frame(&live, &parse("ema:1@volume").unwrap()).unwrap();
    live.install_computed("ema:1@volume", ast, IndicatorOptions::default(), budget)
        .unwrap();
    let tf = TimeFrame::from_label("1h").unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("tag", Agg::First);
    let forming = FormingBar::from_bars(bar_row(0, 10.0, &tag), tf, spec, budget).unwrap();
    (live, forming)
}

#[test]
fn refused_batch_probe_leaves_frame_unchanged() {
    let mut host = MemoryBudget::host_default();
    let (mut live, mut tf) = make_forming_frame(&mut host);
    let before = live.frame().try_clone().unwrap();
    let continuation = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut incoming = bar_row(1, 2.0, "");
    incoming.append(&bar_row(2, 3.0, "")).unwrap();
    let err = live
        .append_rows_with_tf(&incoming, Some(&mut tf), &mut MemoryBudget::with_cap(Some(0)))
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)));
    assert!(live.frame().equals(&before));
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), continuation);
    assert_eq!(tf.last_ts(), Some(0));
}

#[test]
fn same_period_append_updates_forming_bar_and_marks_computed_stale() {
    let mut budget = MemoryBudget::host_default();
    let (mut live, mut tf) = make_forming_frame(&mut budget);
    live.append_rows_with_tf(&bar_row(1, 2.0, ""), Some(&mut tf), &mut budget)
        .unwrap();
    assert_eq!(live.frame().column("volume").unwrap().get_f64(0), 12.0);
    assert!(live.has_stale_computed());
    assert_eq!(tf.last_ts(), Some(1));
    assert_eq!(tf.bars().unwrap().height(), 2);
}

#[test]
fn same_period_append_reservation_and_admission_failures_leave_frame_unchanged() {
    let mut host = MemoryBudget::host_default();
    let (mut live, mut tf) = make_forming_frame(&mut host);
    let before = live.frame().try_clone().unwrap();
    let cont_before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let host_before = host.committed();
    let incoming = bar_row(1, 2.0, &"y".repeat(4096));
    let mut saw_oom = false;
    for cap in [0_u64, 128, 512, 1024, 2048, 4096] {
        let mut tight = MemoryBudget::with_cap(Some(cap));
        if let Err(VolasError::Memory(_)) =
            live.append_rows_with_tf(&incoming, Some(&mut tf), &mut tight)
        {
            saw_oom = true;
            assert!(live.frame().equals(&before));
            assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), cont_before);
            assert_eq!(tf.last_ts(), Some(0));
            assert_eq!(tight.committed(), 0);
            assert_eq!(host.committed(), host_before);
        }
    }
    assert!(saw_oom);
}

#[test]
fn fold_append_in_budget_enforces_budget_and_retains_forming_bar_state() {
    let mut host = MemoryBudget::host_default();
    let (mut live, mut tf) = make_forming_frame(&mut host);
    let mut incoming = bar_row(60_000_000_000, 2.0, &"m".repeat(4096));
    for i in 1..50_i64 {
        incoming
            .append(&bar_row(60_000_000_000 * (i + 1), 2.0 + i as f64, &"m".repeat(4096)))
            .unwrap();
    }
    let mut tight = MemoryBudget::with_cap(Some(1024));
    let err = live
        .append_rows_with_tf(&incoming, Some(&mut tf), &mut tight)
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(tight.committed(), 0);
    let mut ok_budget = MemoryBudget::host_default();
    live.append_rows_with_tf(&incoming, Some(&mut tf), &mut ok_budget)
        .unwrap();
    let min_fine_strings = 50_u128 * 4096;
    assert!(
        ok_budget.committed() >= live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap() + min_fine_strings,
        "committed {} must retain live {} + fine strings {min_fine_strings}",
        ok_budget.committed(),
        live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap()
    );
    assert_eq!(ok_budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap() + tf.retained_bytes_in_budget(&mut volas_core::MemoryBudget::host_default()).unwrap());
    drop(tf);
    drop(live);
    assert_eq!(ok_budget.committed(), 0);
}

#[test]
fn fold_append_maps_tz_awareness_mismatch_and_restored_rejects_non_datetime() {
    let mut host = MemoryBudget::host_default();
    let (mut live, mut tf) = make_forming_frame(&mut host);
    let before = live.frame().try_clone().unwrap();
    let empty_naive = DataFrame::new(
        ["volume", "tag", "open", "high", "low"].map(str::to_owned).into(),
        vec![
            Column::f64(vec![]),
            Column::str(vec![]),
            Column::f64(vec![]),
            Column::f64(vec![]),
            Column::f64(vec![]),
        ],
        Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Naive)).unwrap()),
    )
    .unwrap();
    let err = live
        .append_rows_with_tf(&empty_naive, Some(&mut tf), &mut host)
        .unwrap_err();
    assert!(matches!(err, VolasError::Value(_)));
    assert!(live.frame().equals(&before));
    assert_eq!(tf.last_ts(), Some(0));
    let plain = DataFrame::new(
        vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])], None,
    ).unwrap();
    let restored_err = FormingBar::from_restored(
        TimeFrame::from_label("1h").unwrap(), AggSpec::ohlcv(), plain, 0, None, &mut host,
    )
    .err()
    .expect("expected non-datetime FormingBar::from_restored error");
    assert!(matches!(restored_err, VolasError::DType(message)
        if message == "restored period bars need a DatetimeIndex"));
}

#[test]
fn rust_cumulator_propagates_same_period_budget_failure() {
    let seed = bar_row(0, 10.0, &"x".repeat(137));
    let incoming = bar_row(1, 2.0, &"y".repeat(4096));
    let mut spec = AggSpec::ohlcv();
    spec.set("tag", Agg::Last);
    let mut cum = Cumulator::new(TimeFrame::from_label("1h").unwrap(), spec);
    let mut budget = MemoryBudget::host_default();
    cum.append(&seed, &mut budget).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(256));
    let err = cum.append(&incoming, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)));
    assert_eq!(tight.committed(), 0);
    assert!(cum.last(&mut budget).unwrap().unwrap().equals(&seed));
    cum.append(&incoming, &mut budget).unwrap();
    let (output, forming) = cum.into_parts(&mut budget).unwrap();
    assert_eq!(output.height(), 1);
    assert_eq!(forming.unwrap().bars().unwrap().height(), 2);
}

#[test]
fn rejected_folded_range_landing_preserves_buffers_and_retries_by_position() {
    let data = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![10.0, 20.0]), Column::f64(vec![1.0, 2.0])],
        Some(Index::new(None, IndexKind::Range { start: 30, len: 2 }).unwrap()),
    ).unwrap();
    let rows = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![26.0, 38.0])],
        None,
    ).unwrap();
    let mut owner = MemoryBudget::with_cap(Some(1 << 20));
    let mut live = LiveFrame::new(data).unwrap();
    let node = bind_live_frame(&live, &parse("ema:2").unwrap()).unwrap();
    live.install_computed("ema:2", node, Default::default(), &mut owner).unwrap();
    let snapshot = owner.transient(|scope| live.continuation(scope)).unwrap();
    let before = owner.committed();
    let buffers = live.frame().columns().iter().map(Column::storage_identity).collect::<Vec<_>>();
    let mut refused = MemoryBudget::with_cap(Some(0));
    assert!(matches!(live.append_folded(&rows, true, &mut refused), Err(VolasError::Memory(_))));
    assert_eq!(refused.committed(), 0);
    assert_eq!(owner.committed(), before);
    assert_eq!(owner.transient(|scope| live.continuation(scope)).unwrap(), snapshot);
    assert_eq!(live.frame().columns().iter().map(Column::storage_identity).collect::<Vec<_>>(), buffers);
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[10.0, 20.0]);

    live.append_folded(&rows, true, &mut owner).unwrap();
    live.refresh_cached(Some("ema:2"), &mut owner).unwrap();
    assert_eq!(live.frame().column("close").unwrap().as_f64().unwrap(), &[10.0, 26.0, 38.0]);
    assert_eq!(live.frame().column("volume").unwrap().null_count(), 2);
    assert_eq!(live.frame().index().label_at(2), volas_core::index::Label::I64(32));
    let ema = live.frame().column("ema:2").unwrap();
    assert!(ema.is_valid(1) && ema.is_valid(2));
    assert_eq!(ema.get_f64(1), 18.0);
    assert!((ema.get_f64(2) - 94.0 / 3.0).abs() < 1e-14);
    drop(live);
    assert_eq!(owner.committed(), 0);
}

#[test]
fn a_same_value_labelled_fold_keeps_the_forming_generation_and_replaces_only_that_row() {
    let frame = |labels: Vec<i64>, values: Vec<i64>| {
        DataFrame::new(vec!["close".into()], vec![Column::i64(values)],
            Some(Index::new(None, IndexKind::Int64(labels.into())).unwrap()),
        ).unwrap()
    };
    let mut live = LiveFrame::new(frame(vec![13, 14], vec![4, 5])).unwrap();
    let mut budget = MemoryBudget::host_default();
    let original = live.source_generation_at(1).unwrap();
    live.append_folded(&frame(vec![14, 15], vec![5, 50]), true, &mut budget).unwrap();
    assert_eq!(live.frame().column("close").unwrap().as_i64().unwrap(), &[4, 5, 50]);
    assert_eq!(live.source_generation_at(1), Some(original));
    assert!(live.source_generation_at(2).is_some());
    let held = budget.committed();
    let history = budget.transient(|scope| live.continuation(scope)).unwrap();
    let err = live.append_folded(&frame(vec![16], vec![60]), true, &mut budget).unwrap_err();
    assert!(matches!(err, VolasError::Index(_)), "{err:?}");
    assert_eq!(budget.committed(), held);
    assert_eq!(budget.transient(|scope| live.continuation(scope)).unwrap(), history);
    assert_eq!(live.frame().column("close").unwrap().as_i64().unwrap(), &[4, 5, 50]);
}
