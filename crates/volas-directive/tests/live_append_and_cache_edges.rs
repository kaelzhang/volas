//! LiveFrame window append, cache publication, continuation preconditions,
//! and computed-state preservation tests.

use std::sync::Arc;
use volas_core::{Column, DataFrame, Index, IndexKind, Result, Scalar, Tz, VolasError};
use volas_directive::live::{
    CachePublication, CacheStates, GenerationSpan, History, LiveContinuation, LiveFrame, Reach,
    SourceGeneration, SourceHistory, WindowState,
};
use volas_directive::parse;

fn checked_frame(labels: &[i64], strings: bool) -> Result<DataFrame> {
    let kind = if strings {
        IndexKind::Str(labels.iter().map(|n| n.to_string()).collect())
    } else {
        IndexKind::Int64(labels.to_vec().into())
    };
    DataFrame::new(
        vec!["x".into()],
        vec![Column::f64((0..labels.len()).map(|i| i as f64).collect())],
        Some(Index::new(None, kind)?),
    )
}

fn frame(labels: &[i64], strings: bool) -> DataFrame {
    checked_frame(labels, strings).unwrap()
}

fn dummy_ast() -> volas_directive::Ast {
    (*parse("ema:3@x").unwrap()).clone()
}

fn cached(values: Vec<f64>) -> LiveFrame {
    let df = DataFrame::new(vec!["value".into()], vec![Column::f64(values)], None).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "value",
        dummy_ast(),
        Reach {
            lookback: 1,
            resume: 0,
            continuation: 1,
            history: History::Window,
        })
    .unwrap();
    live
}

fn source_binding_for(
    live: &LiveFrame,
    name: &str,
    from: usize,
    len: usize,
    continues: bool,
) -> Option<volas_directive::live::CheckpointBinding> {
    let key = Arc::from(live.computed_binding_key(name)?);
    let options = live.computed_options(name)?;
    let since = if !continues && from == 0 {
        live.origin()
    } else {
        live.computed_since(name)?
    };
    let end = live.origin() + from + len;
    if len == 0 {
        return None;
    }
    live.checkpoint_binding(key, options, since, end).ok()
}

fn publish_rows(
    live: &mut LiveFrame,
    name: &str,
    from: usize,
    tail: &Column,
    continues: bool,
    states: CacheStates<'_>,
) -> Result<()> {
    let binding = source_binding_for(live, name, from, tail.len(), continues);
    live.publish_computed_in(
        name,
        CachePublication::Rows {
            from,
            tail,
            continues,
            states,
            anchors: vec![],
            pending: None,
            source_binding: binding,
        },
     &mut volas_core::MemoryBudget::host_default())
}

fn set_states(live: &mut LiveFrame, name: &str, state: Option<Vec<f64>>, prev: Option<Vec<f64>>) {
    let height = live.height();
    let tail = live
        .frame()
        .column(name)
        .unwrap()
        .slice(height - 1, height)
        .unwrap();
    publish_rows(
        live,
        name,
        height - 1,
        &tail,
        true,
        CacheStates::Words([state, prev]),
    )
    .unwrap();
}

#[test]
fn retained_margin_errors_and_conversion_errors_keep_their_priority() {
    for strings in [false, true] {
        // height=3, window=2, lookback=1 => from=0, shown=1 (hidden margin is row 0, label 1)
        let mut target =
            LiveFrame::with_window(frame(&[1, 2, 3], strings), WindowState::new(2, 1).unwrap())
                .unwrap();
        let before = target.frame().clone();
        let err = target.append_rows(&frame(&[4, 1], strings), &mut volas_core::MemoryBudget::host_default()).unwrap_err();
        assert!(err.to_string().contains("hidden margin"), "{err}");
        assert!(target.frame().equals(&before));
        assert!(checked_frame(&[4, 1, 4], strings).is_err());

        // height=3, window=2, lookback=0 => from=1, shown=1 (row 0 is dropped prefix);
        // bounded append_rows auto-compacts to keep=2.
        let mut target =
            LiveFrame::with_window(frame(&[1, 2, 3], strings), WindowState::new(2, 0).unwrap())
                .unwrap();
        target.append_rows(&frame(&[1, 4], strings), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(target.height(), 2);
        assert_eq!(target.origin(), 3);
    }

    let mut target = LiveFrame::new(frame(&[0, 1], false)).unwrap();
    let rows = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![(1 << 53) + 1, 1])],
        Some(Index::new(None, IndexKind::Int64(vec![2, 3].into())).unwrap()),
    )
    .unwrap();
    let before = target.frame().clone();
    let err = target.append_rows(&rows, &mut volas_core::MemoryBudget::host_default()).unwrap_err();
    assert!(
        err.to_string().contains("not exactly representable"),
        "{err}"
    );
    assert!(target.frame().equals(&before));
}

#[test]
fn incoming_resends_still_count_when_no_old_labels_are_retained() {
    let err = checked_frame(&[2, 3, 2], false).unwrap_err();
    assert!(err.to_string().contains("duplicate labels"));
    let mut target = frame(&[1, 2], false);
    target
        .append_in_window(&frame(&[2, 3], false), 2, 2, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(target.height(), 3);
}

#[test]
fn dropped_prefix_reuse_compacts_only_when_needed() {
    for strings in [false, true] {
        // height=3, window=2, lookback=0 => from=1, shown=1;
        // bounded append_rows auto-compacts to keep=2.
        let mut target =
            LiveFrame::with_window(frame(&[1, 2, 3], strings), WindowState::new(2, 0).unwrap())
                .unwrap();
        target.append_rows(&frame(&[3, 1, 4], strings), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(target
            .frame()
            .index()
            .label_eq(frame(&[1, 4], strings).index()));
        assert_eq!((target.origin(), target.height()), (3, 2));
        assert_eq!(
            target.frame().columns()[0].as_f64().unwrap(),
            &[1., 2.]
        );
    }
}

#[test]
fn dropped_integer_continuation_keeps_the_original_next_label() {
    let mut target = frame(&[1, 0], false);
    let unlabelled = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![9.])], None).unwrap();
    target
        .append_in_window(&unlabelled, 2, 2, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(target.index().to_i64_labels().unwrap(), vec![1]);
    assert_eq!(target.height(), 1);
}

#[test]
fn retention_bounds_are_checked_before_writing() {
    let mut target = frame(&[1, 2], false);
    let before = target.try_clone().unwrap();
    for (from, shown) in [(2, 1), (0, 3)] {
        assert!(target
            .append_in_window(&frame(&[3], false), from, shown, &mut volas_core::MemoryBudget::host_default())
            .is_err());
        assert!(target.equals(&before));
    }
}

#[test]
fn computed_scalar_update_refreshes_valid_rows_and_reports_errors() {
    let mut live = cached(vec![1.0, 2.0, 3.0]);
    publish_rows(
        &mut live,
        "value",
        1,
        &Column::f64(vec![8.0]),
        false,
        CacheStates::Unchanged,
    )
    .unwrap();
    assert_eq!(
        live.frame().column("value").unwrap().as_f64().unwrap(),
        &[1.0, 8.0, 3.0]
    );
    assert_eq!(live.computed_entries().next().unwrap().1.valid_rows, 3);

    // A row past the frame is an error, never a silently dropped write.
    assert!(publish_rows(
        &mut live,
        "value",
        99,
        &Column::f64(vec![9.0]),
        false,
        CacheStates::Unchanged,
    )
    .is_err());
    assert_eq!(
        live.frame().column("value").unwrap().as_f64().unwrap(),
        &[1.0, 8.0, 3.0]
    );

    assert!(publish_rows(
        &mut live,
        "missing",
        0,
        &Column::f64(vec![1.0]),
        false,
        CacheStates::Unchanged,
    )
    .is_err());

    let bool_df = DataFrame::new(
        vec!["flag".into()],
        vec![Column::bool(vec![true, false])],
        None,
    )
    .unwrap();
    let mut bool_live = LiveFrame::new(bool_df).unwrap();
    role_fixtures::publish_fixture(&mut bool_live,
            "flag",
            dummy_ast(),
            Reach {
                lookback: 0,
                resume: 0,
                continuation: 0,
                history: History::Window,
            })
        .unwrap();
    assert!(publish_rows(
        &mut bool_live,
        "flag",
        0,
        &Column::bool(vec![true]),
        false,
        CacheStates::Unchanged,
    )
    .is_ok());
}

#[test]
fn a_cached_int_directive_appends_and_refreshes() {
    let df = DataFrame::new(
        vec!["close".into(), "5".into()],
        vec![Column::f64(vec![1.0, 2.0]), Column::i64(vec![5, 5])],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "5",
        (*parse("5").unwrap()).clone(),
        Reach {
            lookback: 0,
            resume: 0,
            continuation: 0,
            history: History::Window,
        })
    .unwrap();
    let bar = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    live.append_rows(&bar, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(
        !live.frame().column("5").unwrap().is_valid(2),
        "a stale placeholder is missing"
    );
    publish_rows(
        &mut live,
        "5",
        2,
        &Column::i64(vec![5]),
        false,
        CacheStates::Unchanged,
    )
    .unwrap();
    assert_eq!(
        live.frame().column("5").unwrap(),
        &Column::i64(vec![5, 5, 5])
    );
    assert!(publish_rows(
        &mut live,
        "5",
        2,
        &Column::f64(vec![5.0]),
        false,
        CacheStates::Unchanged,
    )
    .is_err());
}

#[test]
fn continuing_a_cached_column_of_an_empty_frame_carries_no_state() {
    let mut live = cached(Vec::new());
    let empty = Column::f64(Vec::new());
    assert!(matches!(
        publish_rows(
            &mut live,
            "value",
            0,
            &empty,
            true,
            CacheStates::Words([Some(vec![1.0]), Some(vec![2.0])]),
        ),
        Err(VolasError::Value(_))
    ));
    publish_rows(
        &mut live,
        "value",
        0,
        &empty,
        true,
        CacheStates::Words([None, None]),
    )
    .unwrap();
    let meta = live.computed_entries().next().unwrap().1;
    assert_eq!(
        (
            meta.valid_rows,
            meta.state.is_some(),
            meta.state_before_last.is_some()
        ),
        (0, false, false)
    );

    // With rows, it keeps both states.
    let mut live = cached(vec![1.0, 2.0, 3.0]);
    publish_rows(
        &mut live,
        "value",
        1,
        &Column::f64(vec![8.0, 9.0]),
        true,
        CacheStates::Words([Some(vec![1.0]), Some(vec![2.0])]),
    )
    .unwrap();
    let meta = live.computed_entries().next().unwrap().1;
    assert_eq!(
        (
            meta.valid_rows,
            meta.state.as_ref().map(|s| s.words().unwrap()),
            meta.state_before_last.as_ref().map(|s| s.words().unwrap()),
        ),
        (3, Some(&[1.0][..]), Some(&[2.0][..]))
    );
}

#[test]
fn a_failed_write_of_a_stepped_row_leaves_the_states_untouched() {
    let mut live = cached(vec![1.0, 2.0, 3.0]);
    set_states(&mut live, "value", Some(vec![10.0]), Some(vec![9.0]));
    // Every row is valid: the row after the last is not a row of the frame, so the
    // continuation is not lent and the step never runs.
    let stepped = live.advance_computed_in("value", &mut volas_core::MemoryBudget::host_default(), |_, _| unreachable!("no row to advance"));
    assert_eq!(stepped.unwrap(), None);
    let meta = live.computed_entries().next().unwrap().1;
    assert_eq!(
        (
            meta.valid_rows,
            meta.state.as_ref().map(|s| s.words().unwrap()),
            meta.state_before_last.as_ref().map(|s| s.words().unwrap()),
        ),
        (3, Some(&[10.0][..]), Some(&[9.0][..]))
    );
    assert_eq!(
        live.frame().column("value").unwrap().as_f64().unwrap(),
        &[1.0, 2.0, 3.0]
    );

    // The same step over a stale row writes it and advances both states.
    let df = DataFrame::new(
        vec!["close".into(), "value".into()],
        vec![
            Column::f64(vec![5.0, 6.0, 7.0]),
            Column::f64(vec![1.0, 2.0, 3.0]),
        ],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "value",
        dummy_ast(),
        Reach {
            lookback: 1,
            resume: 0,
            continuation: 1,
            history: History::Window,
        })
    .unwrap();
    set_states(&mut live, "value", Some(vec![10.0]), Some(vec![9.0]));
    live.append_rows(
        &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0])], None).unwrap(),
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    let stepped = live.advance_computed_in("value", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, |_, prev, _, next| {
            next[0] = prev[0] + 1.0;
            Ok(Some(Scalar::F64(4.0)))
        })?;
        Ok(())
    });
    assert_eq!(stepped.unwrap(), Some(Scalar::F64(4.0)));
    let meta = live.computed_entries().next().unwrap().1;
    assert_eq!(
        (
            meta.valid_rows,
            meta.state.as_ref().map(|s| s.words().unwrap()),
            meta.state_before_last.as_ref().map(|s| s.words().unwrap()),
        ),
        (4, Some(&[11.0][..]), Some(&[10.0][..]))
    );
}

#[test]
fn refold_rejects_an_interior_row_without_disturbing_computed_state() {
    let df = DataFrame::new(
        vec!["x".into(), "ema".into()],
        vec![
            Column::f64(vec![1., 2., 3.]),
            Column::f64(vec![1., 1.5, 2.25]),
        ],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 1, 2].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "ema",
        dummy_ast(),
        Reach {
            lookback: 2,
            resume: 0,
            continuation: 2,
            history: History::Recursive,
        })
    .unwrap();
    set_states(&mut live, "ema", Some(vec![2.25]), Some(vec![1.5]));
    let src = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![9.])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(live.append_folded(&src, false, &mut volas_core::MemoryBudget::host_default()).is_err());
    assert_eq!(
        live.frame().column("x").unwrap().as_f64().unwrap(),
        &[1., 2., 3.]
    );
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
}

#[test]
fn marking_an_unknown_column_computed_preserves_schema_and_metadata() {
    let df = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![1.])],
        Some(Index::new(None, IndexKind::Datetime(vec![0].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let before = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    role_fixtures::publish_fixture(&mut live,
        "absent",
        dummy_ast(),
        Reach {
            lookback: 0,
            resume: 0,
            continuation: 0,
            history: History::Window,
        })
    .unwrap();
    assert!(!live.is_computed("absent"));
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
}

#[test]
fn a_frame_with_only_a_lead_keeps_its_origin() {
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
    let live = LiveFrame::new(plain)
        .unwrap()
        .with_continuation(history, |_| unreachable!(), |_, _| unreachable!(), volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(live.lead_rows(), 1);
    assert!(!live.is_computed("x"));
    assert_eq!(live.origin(), 2);
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;
