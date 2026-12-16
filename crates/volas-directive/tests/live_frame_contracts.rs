#[path = "support/checkpoints.rs"]
mod checkpoints;

use std::collections::HashMap;

use volas_core::{
    CellWrite, Column, DType, DataFrame, Index, IndexKind, Label, MemoryBudget, Scalar, Tz,
    Validity, VolasError, MAX_ROWS,
};
use volas_directive::live::{CachePublication, CacheStates, ComputedMeta, History, LiveFrame, Reach, StateBuffer};
use volas_directive::parse;

fn dummy_ast() -> volas_directive::types::Ast { (*parse("close").unwrap()).clone() }

fn reach(lookback: usize, resume: usize, continuation: usize, history: History) -> Reach {
    Reach { lookback, resume, continuation, history }
}

fn sample_df() -> DataFrame {
    DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0]), Column::i64(vec![10, 20, 30])],
        None,
    ).unwrap()
}

fn ten_rows_lookback(lookback: usize) -> LiveFrame {
    let df = DataFrame::new(
        vec!["x".into(), "close".into()],
        vec![Column::f64((0..10).map(|i| i as f64).collect()), Column::f64((0..10).map(|i| i as f64).collect())],
        None,
    ).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    checkpoints::publish_fixture(&mut live, "close", dummy_ast(), reach(lookback, 0, lookback, History::Window)).unwrap();
    live
}

fn ten_rows() -> LiveFrame { ten_rows_lookback(2) }

fn binding_for(live: &LiveFrame, name: &str, end: usize) -> Option<volas_directive::live::CheckpointBinding> {
    let key = live.computed_binding_key(name)?;
    let since = live.computed_since(name)?;
    let opts = live.computed_options(name)?;
    live.checkpoint_binding(key.into(), opts, since, end).ok()
}

fn set_states(
    live: &mut LiveFrame,
    name: &str,
    last: Option<Vec<f64>>,
    prev: Option<Vec<f64>>,
) -> volas_core::Result<()> {
    let col = live.frame().column(name)?.clone();
    let end = live.origin() + live.height();
    let source_binding = binding_for(live, name, end);
    live.publish_computed_in(
        name,
        CachePublication::Rows {
            from: 0,
            tail: &col,
            continues: true,
            states: CacheStates::Words([last, prev]),
            anchors: Vec::new(),
            pending: None,
            source_binding,
        },
     &mut volas_core::MemoryBudget::host_default())
}

fn meta_of(live: &LiveFrame, name: &str) -> ComputedMeta {
    live.computed_entries().find(|(n, _)| *n == name).unwrap().1.clone()
}

fn stale_last_row() -> LiveFrame {
    let mut live = ten_rows();
    set_states(&mut live, "close", Some(vec![9.0]), Some(vec![8.0])).unwrap();
    // Replace the last row via append_folded(replaces_forming = true) to invalidate row 9
    // and restore state_before_last = [8.0] as the active state at row 8.
    let bar = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![99.0])],
        Some(Index::new(None, IndexKind::Range { start: 9, len: 1 }).unwrap()),
    ).unwrap();
    live.append_folded(&bar, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    live
}

fn state_words(buf: &Option<StateBuffer>) -> Option<Vec<f64>> { buf.as_ref().map(|w| w.words().unwrap().to_vec()) }

#[test]
fn a_replaced_last_row_restores_the_state_before_it() {
    let mut df = ten_rows();
    set_states(&mut df, "close", Some(vec![9.0]), Some(vec![8.0])).unwrap();
    let bar = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![99.0])],
        Some(Index::new(None, IndexKind::Range { start: 9, len: 1 }).unwrap()),
    ).unwrap();
    df.append_folded(&bar, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(meta_of(&df, "close").valid_rows, 9);
    assert_eq!(
        (state_words(&meta_of(&df, "close").state), state_words(&meta_of(&df, "close").state_before_last)),
        (Some(vec![8.0]), None)
    );
    assert_eq!(df.computed_resume_buffer("close").and_then(|state| state.words().map(|words| (words, df.origin()))), Some((&[8.0][..], 0)));
    // Already stale at row 9: replacing again leaves state unchanged.
    df.append_folded(&bar, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(state_words(&meta_of(&df, "close").state), Some(vec![8.0]));

    // The step after replacement advances and records both endpoints.
    df.advance_computed_in("close", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        let got = session.step_words(frame, |_, _, _, next| { next[0] = 9.5; Ok(Some(Scalar::F64(9.5))) })?;
        assert_eq!(got, Some(Scalar::F64(9.5)));
        Ok(())
    }).unwrap();
    assert_eq!(
        (state_words(&meta_of(&df, "close").state), state_words(&meta_of(&df, "close").state_before_last)),
        (Some(vec![9.5]), Some(vec![8.0]))
    );

    // A replacement without a state before it leaves none.
    set_states(&mut df, "close", Some(vec![9.5]), None).unwrap();
    let bar2 = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![99.5])],
        Some(Index::new(None, IndexKind::Range { start: 9, len: 1 }).unwrap()),
    ).unwrap();
    df.append_folded(&bar2, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(state_words(&meta_of(&df, "close").state), None);

    // Writing to a data column invalidates computed states completely.
    checkpoints::write_changed_input(&mut df, "x").unwrap();
    assert_eq!(
        (state_words(&meta_of(&df, "close").state), state_words(&meta_of(&df, "close").state_before_last)),
        (None, None)
    );
}

#[test]
fn a_slice_carries_both_states_together() {
    let mut df = ten_rows();
    set_states(&mut df, "close", Some(vec![9.0]), Some(vec![8.0])).unwrap();
    let tail = df.slice_rows(5, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (state_words(&meta_of(&tail, "close").state), state_words(&meta_of(&tail, "close").state_before_last)),
        (Some(vec![9.0]), Some(vec![8.0]))
    );
    assert_eq!(tail.computed_resume_buffer("close").and_then(|state| state.words().map(|words| (words, tail.origin()))), Some((&[9.0][..], 5)));
    let last_two = df.slice_rows(8, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(state_words(&meta_of(&last_two, "close").state_before_last), Some(vec![8.0]));
    let last_one = {
        let mut d = ten_rows_lookback(1);
        set_states(&mut d, "close", Some(vec![9.0]), Some(vec![8.0])).unwrap();
        d.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap()
    };
    assert_eq!(
        (state_words(&meta_of(&last_one, "close").state), state_words(&meta_of(&last_one, "close").state_before_last)),
        (Some(vec![9.0]), None)
    );
    let head = df.slice_rows(0, 9, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (state_words(&meta_of(&head, "close").state), state_words(&meta_of(&head, "close").state_before_last)),
        (None, None)
    );
    // A stale frame (valid through row 8) sliced after its last valid row:
    // the state describes a row before the slice, so it is not carried and nothing is valid.
    let mut stale = stale_last_row();
    stale.append_rows(&DataFrame::new(vec!["x".into()], vec![Column::f64(vec![10.0])], None).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let after = stale.slice_rows(9, 11, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let m = meta_of(&after, "close");
    assert_eq!((m.valid_rows, state_words(&m.state), state_words(&m.state_before_last)), (0, None, None));
    // The history behind a carried column is kept: past warm-up from the first row.
    assert_eq!(df.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap().computed_entries().count(), 1);
    assert_eq!(df.slice_rows(9, 10, &mut volas_core::MemoryBudget::host_default()).unwrap().lead_rows(), 3);
    assert!(meta_of(&df.slice_rows(8, 10, &mut volas_core::MemoryBudget::host_default()).unwrap(), "close").warm(8));
}

#[test]
fn a_state_of_another_row_is_never_resumed() {
    let mut df = stale_last_row();
    df.append_rows(&DataFrame::new(vec!["x".into()], vec![Column::f64(vec![10.0])], None).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Write row 9 without advancing state (continues = false): state is dropped because
    // the last valid row advanced to 9 without matching endpoints.
    let sb = binding_for(&df, "close", df.origin() + 10);
    df.publish_computed_in(
        "close",
        CachePublication::Rows {
            from: 9,
            tail: &Column::f64(vec![9.0]),
            continues: false,
            states: CacheStates::Unchanged,
            anchors: Vec::new(),
            pending: None,
            source_binding: sb,
        },
     &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(df.computed_resume_buffer("close").and_then(|state| state.words().map(|words| (words, df.origin()))), None);
    let mut got = None;
    df.advance_computed_in("close", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        got = session.step_words(frame, |_, _, _, _| Ok(Some(Scalar::F64(1.0))))?;
        Ok(())
    }).unwrap();
    assert_eq!(got, None);
    // Endpoints attached with a later write describe the last valid row again.
    let sb2 = binding_for(&df, "close", df.origin() + 11);
    df.publish_computed_in(
        "close",
        CachePublication::Rows {
            from: 10,
            tail: &Column::f64(vec![10.0]),
            continues: true,
            states: CacheStates::Words([Some(vec![10.0]), Some(vec![9.0])]),
            anchors: Vec::new(),
            pending: None,
            source_binding: sb2,
        },
     &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(df.computed_resume_buffer("close").and_then(|state| state.words().map(|words| (words, df.origin()))), Some((&[10.0][..], 0)));
}

#[test]
fn a_step_advances_the_two_states() {
    let mut df = ten_rows();
    // No state attached -> step_words returns Ok(None).
    let mut got = None;
    df.advance_computed_in("close", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        got = session.step_words(frame, |_, _, _, _| Ok(Some(Scalar::F64(1.0))))?;
        Ok(())
    }).unwrap();
    assert_eq!(got, None);
    let missing = df.advance_computed_in("missing", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, |_, _, _, _| Ok(Some(Scalar::F64(1.0))))?;
        Ok(())
    });
    assert!(matches!(missing, Err(VolasError::ColumnNotFound(_))));

    let mut df2 = stale_last_row();
    let mut got = None;
    df2.advance_computed_in("close", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        got = session.step_words(frame, |data, prev, origin, next| {
            assert_eq!((data.height(), prev, origin, next.len()), (10, &[8.0][..], 0, 1));
            next[0] = 9.0;
            Ok(Some(Scalar::F64(9.0)))
        })?;
        Ok(())
    }).unwrap();
    assert_eq!(got, Some(Scalar::F64(9.0)));
    assert_eq!(df2.frame().column("close").unwrap().as_f64().unwrap()[9], 9.0);
    assert_eq!(
        (state_words(&meta_of(&df2, "close").state), state_words(&meta_of(&df2, "close").state_before_last)),
        (Some(vec![9.0]), Some(vec![8.0]))
    );
    // A fresh column has no row to advance: untouched.
    let mut got = None;
    df2.advance_computed_in("close", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        got = session.step_words(frame, |_, _, _, _| Ok(Some(Scalar::F64(1.0))))?;
        Ok(())
    }).unwrap();
    assert_eq!(got, None);
    assert_eq!(
        (state_words(&meta_of(&df2, "close").state), state_words(&meta_of(&df2, "close").state_before_last)),
        (Some(vec![9.0]), Some(vec![8.0]))
    );

    // Declined step: untouched.
    let mut df3 = stale_last_row();
    let mut got = None;
    df3.advance_computed_in("close", &mut volas_core::MemoryBudget::host_default(), |frame, session| { got = session.step_words(frame, |_, _, _, _| Ok(None))?; Ok(()) })
    .unwrap();
    assert_eq!(got, None);
    assert_eq!(state_words(&meta_of(&df3, "close").state), Some(vec![8.0]));
    assert_eq!(meta_of(&df3, "close").valid_rows, 9);

    // Untracked column: publication is refused.
    assert!(matches!(
        df3.publish_computed_in(
            "missing",
            CachePublication::Rows {
                from: 0,
                tail: &Column::f64(vec![]),
                continues: true,
                states: CacheStates::Words([None, None]),
                anchors: Vec::new(),
                pending: None,
                source_binding: None,
            },
         &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::ColumnNotFound(_))
    ));

    // A column with no valid row carries no state.
    checkpoints::write_changed_input(&mut df3, "x").unwrap();
    let empty_tail = Column::f64(vec![]);
    assert!(matches!(
        df3.publish_computed_in(
            "close",
            CachePublication::Rows {
                from: 0,
                tail: &empty_tail,
                continues: true,
                states: CacheStates::Words([Some(vec![1.0]), Some(vec![0.0])]),
                anchors: Vec::new(),
                pending: None,
                source_binding: None,
            },
         &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::Value(_))
    ));
    assert_eq!(
        (state_words(&meta_of(&df3, "close").state), state_words(&meta_of(&df3, "close").state_before_last)),
        (None, None)
    );
}

#[test]
fn append_refuses_to_grow_past_the_last_absolute_position() {
    let mut frame = checkpoints::with_origin(sample_df(), usize::MAX - 3);
    let before = frame.frame().try_clone().unwrap();
    let before_origin = frame.origin();
    assert!(frame.append_rows(&sample_df(), &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(frame.frame().equals(&before));
    assert_eq!(frame.origin(), before_origin);
}

#[test]
fn computed_tail_update_and_dtype_guard() {
    let mut df = LiveFrame::new(sample_df()).unwrap();
    checkpoints::publish_fixture(&mut df, "a", dummy_ast(), reach(1, 0, 1, History::Window)).unwrap();
    assert_eq!(df.computed_entries().count(), 1);
    // Overwrite the tail of the F64 column "a" with an F64 tail.
    let sb = binding_for(&df, "a", df.origin() + 3);
    df.publish_computed_in(
        "a",
        CachePublication::Rows {
            from: 1,
            tail: &Column::f64(vec![8.0, 9.0]),
            continues: false,
            states: CacheStates::Unchanged,
            anchors: Vec::new(),
            pending: None,
            source_binding: sb,
        },
     &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(df.frame().column("a").unwrap().as_f64().unwrap(), &[1.0, 8.0, 9.0]);
    // A non-computed column "b" errors.
    assert!(df.publish_computed_in(
            "b",
            CachePublication::Rows {
                from: 0,
                tail: &Column::f64(vec![1.0]),
                continues: false,
                states: CacheStates::Unchanged,
                anchors: Vec::new(),
                pending: None,
                source_binding: None,
            },
         &mut volas_core::MemoryBudget::host_default()).is_err());
    // An unknown column errors.
    assert!(df.publish_computed_in(
            "nope",
            CachePublication::Rows {
                from: 0,
                tail: &Column::f64(vec![1.0]),
                continues: false,
                states: CacheStates::Unchanged,
                anchors: Vec::new(),
                pending: None,
                source_binding: None,
            },
         &mut volas_core::MemoryBudget::host_default()).is_err());
}

#[test]
fn computed_writes_are_contiguous_and_inside_the_frame() {
    let mut df = stale_last_row();
    let before = df.frame().column("close").unwrap().clone();
    let publish = |df: &mut LiveFrame, name: &str, from: usize, vals: Vec<f64>| {
        let end = df.origin().saturating_add(from).saturating_add(vals.len());
        let sb = binding_for(df, name, end);
        df.publish_computed_in(
            name,
            CachePublication::Rows {
                from,
                tail: &Column::f64(vals),
                continues: false,
                states: CacheStates::Unchanged,
                anchors: Vec::new(),
                pending: None,
                source_binding: sb,
            },
         &mut volas_core::MemoryBudget::host_default())
    };
    assert!(publish(&mut df, "close", 9, vec![1.0, 2.0]).is_err());
    assert!(publish(&mut df, "close", 10, vec![1.0]).is_err());
    assert!(publish(&mut df, "close", usize::MAX, vec![1.0]).is_err());
    checkpoints::write_changed_input(&mut df, "x").unwrap();
    // Preserve the original data while leaving the computation invalidated.
    checkpoints::write_changed_input(&mut df, "x").unwrap();
    assert!(publish(&mut df, "close", 5, vec![1.0]).is_err());
    assert!(df.frame().column("close").unwrap().equals(&before));
    assert_eq!(meta_of(&df, "close").valid_rows, 0);
    // A contiguous write moves the cursor to its end only.
    publish(&mut df, "close", 0, vec![0.0; 4]).unwrap();
    assert_eq!(meta_of(&df, "close").valid_rows, 4);
    // An earlier rewrite keeps the cursor.
    publish(&mut df, "close", 1, vec![7.0]).unwrap();
    assert_eq!(meta_of(&df, "close").valid_rows, 4);
    // A data column is no cache to publish into.
    assert!(matches!(publish(&mut df, "x", 0, vec![5.0]), Err(VolasError::ColumnNotFound(_))));
    assert_eq!(df.frame().column("x").unwrap().get_f64(0), 0.0);
}

#[test]
fn empty_positions_and_masks_continue_from_the_first_row() {
    let raw = DataFrame::new(
        vec!["close".into(), "cached".into()],
        vec![Column::f64(vec![2.0]), Column::f64(vec![2.0])],
        None,
    ).unwrap();
    let mut df = checkpoints::with_origin(raw, 3);
    checkpoints::publish_fixture(&mut df, "cached", dummy_ast(), reach(0, 0, 0, History::Window)).unwrap();
    let empty = df.slice_rows(0, 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((empty.origin(), empty.height(), empty.width()), (3, 0, 2));
    assert!(empty.is_computed("cached"));
}

#[test]
fn first_column_cannot_grow_an_empty_frame_past_the_absolute_limit() {
    let mut frame = checkpoints::with_origin(DataFrame::new(Vec::new(), Vec::new(), None).unwrap(), usize::MAX);
    let result = frame.assign_column_with_tf("x", Column::i64(vec![1]), None, &mut volas_core::MemoryBudget::host_default());
    assert!(matches!(result, Err(VolasError::Overflow(_))), "{result:?}");
    assert_eq!((frame.height(), frame.width(), frame.origin()), (0, 0, usize::MAX));
}

#[test]
fn frame_origin_keeps_the_exclusive_end_representable() {
    let origin = usize::MAX - 2;
    let err = volas_directive::live::WindowState::admit_origin(origin, 3, false).unwrap_err();
    assert_eq!(err, VolasError::Overflow(format!("3 rows at position {origin} exceed the absolute row limit")));
    let frame = checkpoints::with_origin(sample_df(), usize::MAX - 3);
    assert_eq!(frame.origin() + frame.height(), usize::MAX);
    let empty = frame.slice_rows(3, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((empty.origin(), empty.height()), (usize::MAX, 0));
}

#[test]
fn replacement_before_an_unmaterializable_tail_preserves_write_metadata() {
    let len = MAX_ROWS;
    let index = Index::new(None, IndexKind::Range { start: i64::MAX - (len as i64 - 1), len, }).unwrap();
    let target = LiveFrame::new(DataFrame::new(vec![], vec![], Some(index)).unwrap()).unwrap();
    let mut continuation = target.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    continuation.stale_by_write = true;
    let mut target = target.with_continuation(
        continuation,
        |_| unreachable!("frame has no computed columns"),
        |_, _| false, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
    ).unwrap();
    let before_stale = target.is_stale_by_write();
    assert!(before_stale);
    let before_index = target.frame().index().clone();
    let rows = DataFrame::new(
        vec![],
        vec![],
        Some(Index::new(None, IndexKind::Int64(vec![i64::MAX, -1].into())).unwrap()),
    ).unwrap();
    assert!(matches!(target.append_rows(&rows, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Value(m)) if m.contains("a frame holds at most")));
    assert_eq!(target.is_stale_by_write(), before_stale);
    assert!(target.frame().index().ptr_eq(&before_index));
    assert_eq!(target.height(), len);
}

#[test]
fn slice_data_drops_computed_carry() {
    let mut df = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::f64((0..60).map(|i| i as f64).collect())], None).unwrap(),
    ).unwrap();
    checkpoints::publish_fixture(&mut df, "close", dummy_ast(), reach(11, 0, 11, History::Window)).unwrap();
    set_states(&mut df, "close", Some(vec![42.0]), None).unwrap();
    assert_eq!(df.slice_rows(40, 60, &mut volas_core::MemoryBudget::host_default()).unwrap().computed_entries().count(), 1);
    let data = LiveFrame::new(df.frame().slice_data(40, 60).unwrap()).unwrap();
    assert!(data.computed_entries().next().is_none());
    assert_eq!(data.height(), 20);
    assert_eq!(data.frame().column("close").unwrap().get_f64(0), 40.0);
}

#[test]
fn slice_keeps_computed_with_history_before_short_selections() {
    let mut df = LiveFrame::new(
        DataFrame::new(vec!["close".into()], vec![Column::f64((0..60).map(|i| i as f64).collect())], None).unwrap(),
    ).unwrap();
    checkpoints::publish_fixture(&mut df, "close", dummy_ast(), reach(11, 0, 11, History::Window)).unwrap();
    set_states(&mut df, "close", Some(vec![42.0]), None).unwrap();

    let keep = df.slice_rows(40, 60, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(keep.computed_entries().count(), 1);
    assert_eq!(meta_of(&keep, "close").valid_rows, 20);
    assert_eq!(state_words(&meta_of(&keep, "close").state), Some(vec![42.0]));

    let tail = df.slice_rows(0, 50, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(tail.computed_entries().count(), 1);
    assert_eq!(state_words(&meta_of(&tail, "close").state), None);

    let too_short = df.slice_rows(55, 60, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(too_short.computed_entries().count(), 1);
    assert_eq!(too_short.lead_rows(), 12);

    checkpoints::publish_fixture(&mut df, "close", dummy_ast(), reach(11, 0, 12, History::Window)).unwrap();
    assert_eq!(df.slice_rows(49, 60, &mut volas_core::MemoryBudget::host_default()).unwrap().computed_entries().count(), 1);
    assert_eq!(df.slice_rows(49, 60, &mut volas_core::MemoryBudget::host_default()).unwrap().lead_rows(), 12);
    assert_eq!(meta_of(&df.slice_rows(48, 60, &mut volas_core::MemoryBudget::host_default()).unwrap(), "close").reach.continuation, 12);
}

#[test]
fn write_cells_drops_computed_status() {
    let mut df = LiveFrame::new(sample_df()).unwrap();
    checkpoints::publish_fixture(&mut df, "a", dummy_ast(), reach(1, 0, 1, History::Window)).unwrap();
    assert_eq!(df.computed_entries().count(), 1);
    df.apply_cell_writes(
        vec![CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![7.0]), }],
        &mut MemoryBudget::host_default(),
    ).unwrap();
    assert!(df.computed_entries().next().is_none());
}

#[test]
fn cached_directive_columns_are_never_appended() {
    let mk = |names: &[&str], vals: Vec<Column>| {
        DataFrame::new(
            names.iter().map(|s| (*s).to_owned()).collect(),
            vals,
            Some(Index::new(None, IndexKind::Range { start: 0, len: 1 }).unwrap()),
        ).unwrap()
    };
    let mut df = LiveFrame::new(mk(&["open", "close", "ema:12"], vec![Column::f64(vec![1.0]); 3],)).unwrap();
    checkpoints::publish_fixture(&mut df, "ema:12", dummy_ast(), reach(12, 0, 12, History::Window)).unwrap();
    let before = df.frame().try_clone().unwrap();
    let rows = mk(&["close", "ema:12"], vec![Column::f64(vec![2.0]); 2]);
    let err = df.append_rows(&rows, &mut volas_core::MemoryBudget::host_default()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "value error: cannot append columns ['ema:12']: they are cached directives that this \
         DataFrame computes itself. Select the data columns first ('open', 'close')."
    );
    assert!(df.frame().equals(&before));
    df.append_rows(&mk(&["close"], vec![Column::f64(vec![2.0])]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(df.has_stale_computed());

    let mut wide = LiveFrame::new(mk(&["a", "b", "c1", "c2"], vec![Column::f64(vec![1.0]); 4])).unwrap();
    checkpoints::publish_fixture(&mut wide, "c1", dummy_ast(), reach(0, 0, 0, History::Window)).unwrap();
    checkpoints::publish_fixture(&mut wide, "c2", dummy_ast(), reach(0, 0, 0, History::Window)).unwrap();
    wide.append_rows(&mk(&["b"], vec![Column::f64(vec![2.0])]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(wide.append_rows(&mk(&["c2"], vec![Column::f64(vec![2.0])]), &mut volas_core::MemoryBudget::host_default()).is_err());
    assert_eq!(wide.height(), 2);
}

fn cells_frame() -> LiveFrame {
    let valid = Validity::from_valid_iter(4, [false, true, true, true]).unwrap();
    let df = DataFrame::new(
        vec!["x".into(), "n".into(), "c".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
            Column::i64_with(vec![0, 2, 3, 4], valid).unwrap(),
            Column::f64(vec![5.0, 6.0, 7.0, 8.0]),
        ],
        None,
    ).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    checkpoints::publish_fixture(&mut live, "c", dummy_ast(), reach(0, 0, 0, History::Window)).unwrap();
    live
}

#[test]
fn a_batch_may_change_a_data_row_only_through_its_cells_or_a_cached_column() {
    let df = cells_frame();
    let w = |col, rows: &[usize], values| CellWrite { col, rows: rows.to_vec(), values };
    assert!(!df.may_change_data_row(&[w(0, &[0, 1], Column::f64(vec![9.0]))], 3));
    assert!(df.may_change_data_row(&[w(0, &[1, 3], Column::f64(vec![9.0]))], 3));
    // A cached column written anywhere becomes data: the row's data columns change.
    assert!(df.may_change_data_row(&[w(2, &[0], Column::f64(vec![9.0]))], 3));
}

#[test]
fn data_rows_hold_the_data_columns_at_their_labels() {
    let df = cells_frame();
    let empty = df.data_slice_in_budget(4, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((empty.height(), empty.names()), (0, &["x".to_string(), "n".to_string()][..]));
    let row = df.data_slice_in_budget(2, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(row.names(), &["x", "n"]);
    assert_eq!(row.index().label_at(0), Label::I64(2));
    assert_eq!(row.column("x").unwrap().as_f64().unwrap(), &[3.0]);
}

#[test]
fn landing_writes_drops_the_written_cached_column_and_stales_the_rest() {
    let mut df = cells_frame();
    let nullable = Column::f64_with(vec![1.0, 0.0], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap();
    df.apply_cell_writes(
        vec![
            CellWrite { col: 1, rows: vec![0, 3], values: nullable },
            CellWrite { col: 2, rows: vec![1, 1], values: Column::i64(vec![60, 61]) },
        ],
        &mut MemoryBudget::host_default(),
    ).unwrap();
    let n = df.frame().column("n").unwrap();
    assert!(n.is_valid(0) && !n.is_valid(3), "a filled hole and a new one");
    assert_eq!(n.as_i64().unwrap()[0], 1);
    assert_eq!(df.frame().column("c").unwrap().as_f64().unwrap(), &[5.0, 61.0, 7.0, 8.0], "a later repeat wins");
    assert!(!df.is_computed("c"), "a written cached column is data");
}

fn schema_frame(rows: usize) -> LiveFrame {
    let df = DataFrame::new(
        vec!["close".into(), "ma".into(), "ema".into()],
        vec![
            Column::f64((0..rows).map(|i| i as f64).collect()),
            Column::f64((0..rows).map(|i| i as f64).collect()),
            Column::f64((0..rows).map(|i| i as f64).collect()),
        ],
        None,
    ).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    checkpoints::publish_fixture(&mut live, "ma", dummy_ast(), reach(2, 0, 2, History::Window)).unwrap();
    checkpoints::publish_fixture(&mut live, "ema", dummy_ast(), reach(3, 1, 3, History::Recursive)).unwrap();
    live
}

#[test]
fn a_projection_keeps_the_rows_and_the_listed_columns_as_data() {
    let tail = schema_frame(10).slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let p = LiveFrame::new(tail.project(&["ema".into(), "close".into()], 0, tail.height(), &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!((p.is_computed("ema"), p.frame().has_column("ma")), (false, false));
    assert!(p.frame().column("ema").unwrap().equals(tail.frame().column("ema").unwrap()));
    assert!(p.computed_entries().next().is_none() && p.lead_rows() == 0);
    assert!(tail.project(&["nope".into()], 0, tail.height(), &mut volas_core::MemoryBudget::host_default()).is_err());
    let twice = tail.project(&["close".into(), "close".into()], 0, tail.height(), &mut volas_core::MemoryBudget::host_default()).unwrap_err();
    assert!(twice.to_string().contains("duplicate column name \"close\""));
}

#[test]
fn a_time_zone_change_is_a_new_series() {
    let raw = DataFrame::new(
        vec!["close".into(), "ma".into()],
        vec![Column::f64(vec![1.0, 2.0]); 2],
        Some(Index::new(None, IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Naive),).unwrap()),
    ).unwrap();
    let mut df = LiveFrame::new(raw).unwrap();
    checkpoints::publish_fixture(&mut df, "ma", dummy_ast(), reach(1, 0, 1, History::Window)).unwrap();
    let data = df.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let utc = data.tz_localize(Some(Tz::Utc), &mut budget).unwrap();
    assert_eq!((utc.names(), utc.index().tz()), (&["close".to_string()][..], Tz::Utc));
    assert!(data.tz_convert(Tz::Utc).is_err()); // naive
    assert_eq!(utc.tz_convert(Tz::Naive).unwrap().index().tz(), Tz::Naive);
    assert_eq!(data.set_index_tz(Tz::Utc).unwrap().width(), 1);
    assert!(utc.tz_localize(Some(Tz::Utc), &mut budget).is_err()); // already aware
    let plain = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0])], None).unwrap();
    for e in [plain.tz_localize(Some(Tz::Utc), &mut budget), plain.tz_convert(Tz::Utc), plain.set_index_tz(Tz::Utc)] { assert!(matches!(e, Err(VolasError::DType(_)))); }
}

#[test]
fn every_other_derivation_is_a_new_series_of_the_data_columns() {
    let tail = schema_frame(10).slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let data_df = tail.data_frame_in(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let data = ["close".to_string()];
    let renamed = LiveFrame::new(
        data_df.rename_in_budget(&HashMap::from([("close".into(), "px".into()), ("ema".into(), "e".into()),]), &mut volas_core::MemoryBudget::host_default()).unwrap(),
    ).unwrap();
    assert_eq!((renamed.frame().names(), renamed.origin()), (&["px".to_string()][..], 0));
    let cast = LiveFrame::new(data_df.cast_columns(&[(data_df.require_column_pos("close").unwrap(), volas_core::CastTarget::DType(DType::F32))], &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!((cast.frame().names(), cast.frame().columns()[0].dtype()), (&data[..], DType::F32));
    assert!(data_df.require_column_pos("ema").is_err());
    let reset = LiveFrame::new(data_df.reset_index_in_budget(Some("i"), &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!(reset.frame().names(), &["i".to_string(), "close".to_string()]);
    assert_eq!(reset.frame().column("i").unwrap().as_i64().unwrap(), &[7, 8, 9]);
    assert!(data_df.reset_index_in_budget(Some("close"), &mut volas_core::MemoryBudget::host_default()).is_err());
    assert_eq!(data_df.reset_index_in_budget(None, &mut volas_core::MemoryBudget::host_default()).unwrap().names(), &data[..]);
    let indexed = LiveFrame::new(reset.frame().set_index_in_budget("i", &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!((indexed.frame().names(), indexed.frame().index().name()), (&data[..], Some("i")));
    assert!(data_df.set_index_in_budget("ema", &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(data_df.set_index_in_budget("nope", &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(data_df.with_labels(&Column::i64(vec![1, 2]), Tz::Naive, None).is_err());
    for df in [renamed, cast, reset, indexed] { assert!(df.computed_entries().next().is_none() && df.lead_rows() == 0); }
}

#[test]
fn public_projection_owns_coordinates_but_internal_data_view_keeps_them() {
    let tail = schema_frame(10).slice_rows(7, 10, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let names = ["ema".to_string(), "close".to_string()];
    assert_eq!(tail.origin(), 7);
    let public = LiveFrame::new(tail.project(&names, 1, 3, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap();
    assert_eq!(public.origin(), 0);
    assert_eq!(public.frame().index().label_at(0), tail.frame().index().label_at(1));
    assert!(public.computed_entries().next().is_none() && public.lead_rows() == 0);
    assert!(public.frame().column("ema").unwrap().equals(&tail.frame().column("ema").unwrap().slice(1, 3).unwrap()));
    assert_eq!(LiveFrame::new(tail.project(&names, 0, 3, &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap().origin(), 0);
    assert_eq!(tail.project(&names, 20, 1, &mut volas_core::MemoryBudget::host_default()).unwrap().height(), 0);
    assert!(tail.project(&["absent".into()], 0, 3, &mut volas_core::MemoryBudget::host_default()).is_err());
}

fn known_clean_live() -> LiveFrame {
    let df = DataFrame::new(
        vec!["x".into(), "c".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0]), Column::f64(vec![4.0, 5.0, 6.0])],
        None,
    ).unwrap();
    assert!(!df.column("x").unwrap().has_nan());
    assert!(!df.column("c").unwrap().has_nan());
    let mut live = LiveFrame::new(df).unwrap();
    checkpoints::publish_fixture(&mut live, "c", dummy_ast(), reach(0, 1, 0, History::Window)).unwrap();
    live
}

#[test]
fn a_one_row_publication_writing_and_clearing_a_nan() {
    let mut df = known_clean_live();
    set_states(&mut df, "c", Some(vec![6.0]), Some(vec![5.0])).unwrap();
    let bar1 = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![7.0])],
        Some(Index::new(None, IndexKind::Range { start: 2, len: 1 }).unwrap()),
    ).unwrap();
    df.append_folded(&bar1, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.advance_computed_in("c", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, |_, _, _, next| { next[0] = 0.0; Ok(Some(Scalar::F64(f64::NAN))) })?;
        Ok(())
    }).unwrap();
    assert!(df.frame().column("c").unwrap().has_nan());

    let bar2 = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![8.0])],
        Some(Index::new(None, IndexKind::Range { start: 2, len: 1 }).unwrap()),
    ).unwrap();
    df.append_folded(&bar2, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.advance_computed_in("c", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, |_, _, _, next| { next[0] = 0.0; Ok(Some(Scalar::F64(1.0))) })?;
        Ok(())
    }).unwrap();
    assert!(!df.frame().column("c").unwrap().has_nan());
}

#[test]
fn update_computed_tail_writing_a_nan() {
    let mut df = known_clean_live();
    let sb = binding_for(&df, "c", df.origin() + 3);
    df.publish_computed_in(
        "c",
        CachePublication::Rows {
            from: 1,
            tail: &Column::f64(vec![f64::NAN, 1.0]),
            continues: false,
            states: CacheStates::Unchanged,
            anchors: Vec::new(),
            pending: None,
            source_binding: sb,
        },
     &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(df.frame().column("c").unwrap().has_nan());
}

#[test]
fn range_append_column_capacity_error_preserves_frame_and_caches() {
    let rows = DataFrame::from_columns(vec![], vec![], MAX_ROWS - 1).unwrap();
    let mut target = LiveFrame::new(DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0])], None).unwrap())
    .unwrap();
    checkpoints::publish_fixture(&mut target, "x", dummy_ast(), reach(0, 0, 0, History::Window)).unwrap();
    let before = target.frame().try_clone().unwrap();
    let before_stale = target.has_stale_computed();
    let before_since = target.computed_since("x");
    let result = target.append_rows(&rows, &mut volas_core::MemoryBudget::host_default());
    assert!(matches!(result, Err(VolasError::Overflow(_))), "{result:?}");
    assert!(target.frame().equals(&before));
    assert_eq!((target.height(), target.frame().index().len()), (1, 1));
    assert!(target.frame().index().ptr_eq(before.index()));
    assert_eq!(target.has_stale_computed(), before_stale);
    assert_eq!(target.computed_since("x"), before_since);
    assert_eq!(target.frame().series("x").unwrap().len(), 1);
    assert_eq!(target.frame().index().len(), target.frame().series("x").unwrap().len());
}

#[test]
fn append_preflight_prices_a_split_and_leaves_the_shared_prefix_intact() {
    let base = DataFrame::new(vec!["x".into()], vec![Column::f64((0..66).map(|i| i as f64).collect())], None).unwrap();
    let mut original = LiveFrame::new(base).unwrap();
    let mut fork = original
        .try_clone(&mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let old = original.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history.generation_at(65);
    assert!(old.is_some());

    let row66 = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![66.0])], None).unwrap();
    fork.append_rows(&row66, &mut volas_core::MemoryBudget::host_default()).unwrap();
    original.append_rows(&row66, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let orig_hist = original.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    let fork_hist = fork.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    assert_eq!(orig_hist.generation_at(65), fork_hist.generation_at(65));
    assert_ne!(orig_hist.generation_at(66), fork_hist.generation_at(66));

    let generation = fork_hist.generation_at(65);
    let old_66 = fork_hist.generation_at(66);
    let rev_and_67 = DataFrame::new(
        vec!["x".into()],
        vec![Column::f64(vec![66.5, 67.0])],
        Some(Index::new(None, IndexKind::Range { start: 66, len: 2 }).unwrap()),
    ).unwrap();
    fork.append_folded(&rev_and_67, true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let after_hist = fork.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    let revised = after_hist.generation_at(66);
    assert_eq!(after_hist.generation_at(65), generation);
    assert_ne!(revised, old_66);
    assert_ne!(after_hist.generation_at(67), revised);

    let clipped = fork.slice_rows(67, 68, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let retained = clipped.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
    retained.validate(67..68).unwrap();
    assert_eq!(retained.generation_at(66), None);
}

#[test]
fn row_preview_uses_the_last_write_without_landing_the_batch() {
    let raw = DataFrame::new(
        vec!["x".into(), "n".into(), "c".into(), "s".into()],
        vec![
            Column::f64(vec![1.0, 2.0, 3.0, 4.0]),
            Column::f64(vec![2.0; 4]),
            Column::f64(vec![5.0, 6.0, 7.0, 8.0]),
            Column::str(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
        ],
        None,
    ).unwrap();
    let live = LiveFrame::new(raw).unwrap();
    let writes = [
        volas_core::CellWrite { col: 0, rows: vec![3, 0, 3], values: Column::f64(vec![10.0, 11.0, 12.0]) },
        volas_core::CellWrite { col: 1, rows: vec![3], values: Column::na_of(volas_core::DType::F64, 1).unwrap() },
        volas_core::CellWrite { col: 2, rows: vec![0], values: Column::f64(vec![99.0]) },
        volas_core::CellWrite { col: 3, rows: vec![0, 1, 3], values: Column::str(vec!["p".into()]) },
        volas_core::CellWrite { col: 3, rows: vec![1, 3], values: Column::str(vec!["q".into()]) },
    ];
    let mut budget = volas_core::MemoryBudget::host_default();
    let row = live.preview_data_row_after_in(writes.to_vec(), 3, &mut budget).unwrap();
    assert_eq!(row.names(), ["x", "n", "c", "s"]);
    assert_eq!(row.height(), 1);
    assert_eq!(row.column("x").unwrap().as_f64().unwrap(), [12.0]);
    assert!(!row.column("n").unwrap().is_valid(0));
    assert_eq!(row.column("c").unwrap().as_f64().unwrap(), [8.0]);
    assert_eq!(row.column("s").unwrap().str_at(0), Some("q"));
    assert_eq!(live.frame().column("x").unwrap().as_f64().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(live.frame().column("s").unwrap().str_at(3), Some("d"));
    assert!(live.may_change_data_row(&writes, 0));
    assert!(live.may_change_data_row(&writes, 1));
    assert!(!live.may_change_data_row(&writes, 2));
    for row in [4, usize::MAX] {
        assert!(matches!(
            live.preview_data_row_after_in(Vec::new(), row, &mut budget),
            Err(volas_core::VolasError::Index(_))
        ));
    }
}
