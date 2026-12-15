//! Snapshot continuation, role transitions, raw checkpoint validation, and memory guards
//! on `LiveFrame`.

use std::sync::Arc;

use volas_core::{CellWrite, Column, DataFrame, MemoryBudget, Result, Validity, VolasError};
use volas_directive::live::{
    CachePublication, Carried, Checkpoint, CheckpointBinding, CheckpointPhase,
    ComputedContinuation, GenerationSpan, History, LiveContinuation, LiveFrame, Reach,
    SourceGeneration, SourceHistory, StateBuffer,
};
use volas_directive::types::Ast;

fn reach(lookback: usize) -> Reach {
    Reach { lookback, resume: lookback, continuation: lookback, history: History::Window }
}

fn directive() -> Ast { (*volas_directive::parse("x").unwrap()).clone() }

/// Rows `[4, 8)` of an 8-row frame caching `m` (lookback 2): a frame with an origin,
/// a lead, a cursor and carried states.
fn continued() -> LiveFrame {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![Column::f64((0..8).map(f64::from).collect()), Column::f64(vec![f64::NAN; 8])],
            None,
        ).unwrap(),
    ).unwrap();
    let states = StateBuffer::word_pair([Some(vec![1.0, 2.0]), Some(vec![0.5])], 0).unwrap();
    role_fixtures::publish_fixture(&mut df, "m", directive(), reach(2)).unwrap();
    let key: Arc<str> = Arc::from("m");
    let source_binding = df.checkpoint_binding(key.clone(), Default::default(), 0, 8).unwrap();
    df.publish_computed_in(
        "m",
        CachePublication::Install {
            values: Column::f64(vec![f64::NAN; 8]),
            directive: directive(),
            reach: reach(2),
            states,
            anchors: Vec::new(),
            options: Default::default(),
            binding_key: key,
            source_binding: Some(source_binding),
        },
     &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.slice_rows(4, 8, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn full_source(carried: &mut LiveContinuation) { carried.source_history.spans[0].rows.start = 0; }

fn proof(carried: &LiveContinuation, at: usize) -> CheckpointBinding {
    let column = &carried.computed[0];
    let end = at.checked_add(1).unwrap_or(at);
    let held_end = carried.source_history.spans.last().unwrap().rows.end;
    CheckpointBinding {
        key: column.binding_key.clone(),
        options: column.options,
        source: carried.source_history.generation_at(at).unwrap_or(carried.source_history.spans[0].generation),
        history_start: column.since,
        covered: column.since..end,
        phase: if end == held_end && held_end > carried.origin { CheckpointPhase::Forming } else { CheckpointPhase::Closed },
    }
}

fn raw(carried: &LiveContinuation, at: usize, columns: Vec<(String, Column)>) -> Checkpoint {
    Checkpoint::with_raw_in(proof(carried, at), columns, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn state(carried: &LiveContinuation, at: usize, words: Vec<f64>) -> Checkpoint {
    Checkpoint::with_state_in(proof(carried, at), volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn admit(_: &Ast, _: Carried<'_>) -> bool { true }

fn err_of(result: Result<LiveFrame>) -> VolasError { result.err().expect("expected Err") }

fn rebuilt(df: &LiveFrame) -> LiveFrame {
    let inner = df.frame();
    LiveFrame::new(
        DataFrame::new(inner.names().to_vec(), inner.columns().to_vec(), Some((**inner.index()).clone())).unwrap(),
    ).unwrap()
}

fn round_trip_role_change(df: &LiveFrame) -> LiveContinuation {
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let cols = df.computed_columns();
    let bind = |name: &str| {
        let (_, meta) = cols.iter().find(|(n, _)| n == name).unwrap();
        Ok(((*meta.directive).clone(), meta.reach))
    };
    let back = rebuilt(df).with_continuation(carried.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(back.frame().equals(df.frame()));
    assert_eq!(back.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), carried);
    carried
}

fn mark_role_change(df: &mut LiveFrame, install: bool) -> Result<()> {
    if install {
        let key: Arc<str> = Arc::from("x");
        let source_binding = df
            .checkpoint_binding(key.clone(), Default::default(), df.origin(), df.origin() + df.height()).ok();
        df.publish_computed_in(
            "x",
            CachePublication::Install {
                values: Column::f64(vec![10.0, 11.0, 12.0, 13.0]),
                directive: directive(),
                reach: reach(2),
                states: [None, None],
                anchors: Vec::new(),
                options: Default::default(),
                binding_key: key,
                source_binding,
            },
         &mut volas_core::MemoryBudget::host_default())
    } else { role_fixtures::publish_fixture(df, "x", directive(), reach(2)) }
}

/// `continued` with a checkpoint of its history up to `at` holding `raw` rows.
fn with_checkpoint(at: usize, raw_cols: Vec<(String, Column)>) -> LiveContinuation {
    let mut carried = continued().continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    full_source(&mut carried);
    let raw_rows = raw_cols.first().map_or(0, |(_, column)| column.len());
    let mut point = Checkpoint::with_raw_in(proof(&carried, at), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    point.raw_rows = raw_rows;
    point.raw = raw_cols.into_boxed_slice();
    carried.computed[0].checkpoint = Some(point);
    carried
}

fn releases_only_its_raw_lead(install: bool) {
    let mut source = rebuilt(&continued());
    source.set_data_column_in("peer", Column::f64(vec![20.0, 21.0, 22.0, 23.0]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut carried = continued().continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let peer = Column::f64(vec![17.0, 18.0, 19.0]);
    carried.lead.push(("peer".into(), peer.clone()));
    full_source(&mut carried);
    let checkpoint = raw(&carried, 3, vec![("peer".into(), Column::f64(vec![16.0, 17.0, 18.0, 19.0]))]);
    carried.computed[0].checkpoint = Some(checkpoint.clone());
    let mut df = source.with_continuation(carried, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    mark_role_change(&mut df, install).unwrap();
    let saved = round_trip_role_change(&df);
    assert!(df.is_computed("x") && df.is_computed("m"));
    assert_eq!(saved.lead, [("peer".into(), peer.clone())]);
    assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));

    df.set_data_column_in("x", Column::f64(vec![30.0, 31.0, 32.0, 33.0]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let saved = round_trip_role_change(&df);
    assert!(!df.is_computed("x") && df.is_computed("m"));
    assert_eq!(saved.lead, [("peer".into(), peer)]);
    assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));
}

#[test]
fn marking_a_computed_role_releases_only_its_raw_lead() { releases_only_its_raw_lead(false); }

fn refuses_a_retained_raw_operand_atomically(install: bool) {
    let mut carried = with_checkpoint(3, vec![("x".into(), Column::f64(vec![0.0, 1.0, 2.0, 3.0]))]);
    carried.lead_rows = 0;
    carried.lead.clear();
    let source = rebuilt(&continued()).with_continuation(carried.clone(), |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let mut df = source.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let names = Arc::clone(df.frame().names_arc());
    let rejected = mark_role_change(&mut df, install);
    let saved = round_trip_role_change(&df);
    assert!(matches!(rejected, Err(VolasError::Value(_))));
    assert!(df.frame().equals(source.frame()) && Arc::ptr_eq(df.frame().names_arc(), &names));
    assert_eq!(saved, carried);
}

#[test]
fn marking_a_computed_role_refuses_a_retained_raw_operand_atomically() {
    refuses_a_retained_raw_operand_atomically(false);
}

#[test]
fn installing_a_computed_role_refuses_a_retained_raw_operand_atomically() {
    refuses_a_retained_raw_operand_atomically(true);
}

#[test]
fn a_pending_raw_operand_cannot_become_computed_before_its_checkpoint_is_published() {
    let df = continued();
    let mut carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    full_source(&mut carried);
    let point = raw(&carried, 3, vec![("x".into(), Column::f64(vec![0.0, 1.0, 2.0, 3.0]))]);
    let mut df = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    df.set_computed_pending("m", Some(point.clone()), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let rejected = role_fixtures::publish_fixture(&mut df, "x", directive(), reach(2));
    assert_eq!(df.take_computed_pending_in("m", 3, &mut volas_core::MemoryBudget::host_default()).unwrap(), Some(point));
    assert!(matches!(rejected, Err(VolasError::Value(_))));
    round_trip_role_change(&df);
}

fn anchored_role_frame() -> LiveFrame {
    let mut df = rebuilt(&continued());
    role_fixtures::publish_fixture(&mut df, "m", directive(), Reach { history: History::Recursive,..reach(2) }).unwrap();
    df
}

#[test]
fn a_raw_anchor_cannot_become_an_invalid_boundary_after_a_role_change() {
    let mut df = anchored_role_frame();
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let point = raw(&carried, 1, vec![("x".into(), Column::f64(vec![4.0, 5.0]))]);
    df.keep_computed_anchors_in("m", vec![state(&carried, 0, vec![4.0])], &mut MemoryBudget::host_default()).unwrap();
    let first_bank = df.computed_anchors_ref("m").unwrap().nearest(0).unwrap();
    df.keep_computed_anchors_in("m", vec![point.clone()], &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(first_bank.at, 0);
    let rejected = role_fixtures::publish_fixture(&mut df, "x", directive(), reach(2));
    let slice = df.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    round_trip_role_change(&slice);
    assert_eq!(slice.computed_checkpoint("m"), Some(&point));
    assert!(matches!(rejected, Err(VolasError::Value(_))));
}

#[test]
fn a_role_change_detaches_anchors_from_the_old_schema() {
    let mut df = anchored_role_frame();
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let st = state(&carried, 0, vec![4.0]);
    df.keep_computed_anchors_in("m", vec![st.clone()], &mut MemoryBudget::host_default()).unwrap();
    let publisher = df.computed_anchors_ref("m").unwrap().snapshot_in(&mut MemoryBudget::host_default()).unwrap();
    role_fixtures::publish_fixture(&mut df, "x", directive(), reach(2)).unwrap();
    publisher.keep_all_in(vec![raw(&carried, 1, vec![("x".into(), Column::f64(vec![4.0, 5.0]))],)], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!df.proves_checkpoint(st.binding()));
    assert!(df.computed_anchors_ref("m").unwrap().nearest(3).is_none());
    let slice = df.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    round_trip_role_change(&slice);
    assert!(slice.computed_checkpoint("m").is_none());
}

#[test]
fn a_computed_column_made_data_has_no_raw_rows_from_its_computed_lifetime() {
    for write_cells in [false, true] {
        let mut df = continued();
        if write_cells {
            df.apply_cell_writes(
                vec![CellWrite { col: 1, rows: vec![0], values: Column::f64(vec![9.0]), }],
                &mut MemoryBudget::host_default(),
            ).unwrap();
        } else {
            df.set_data_column_in("m", Column::f64(vec![9.0; 4]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        }
        let saved = round_trip_role_change(&df);
        assert!(!df.is_computed("m"));
        assert_eq!(df.frame().column("m").unwrap().as_f64().unwrap()[0], 9.0);
        assert_eq!(saved.lead_rows, 0);
        assert!(saved.computed.is_empty());
    }
}

#[test]
fn dropping_a_directive_or_renaming_its_raw_input_restores_the_resulting_series() {
    let df = continued();
    let dropped = df.drop_columns(&["m"], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let saved = round_trip_role_change(&dropped);
    assert_eq!((dropped.frame().names(), saved.origin, saved.lead_rows), (&["x".to_string()][..], 4, 0));
    assert!(saved.computed.is_empty());

    let renamed = LiveFrame::new(
        df.data_frame().unwrap().rename(&[("x".into(), "m".into())].into_iter().collect()).unwrap(),
    ).unwrap();
    let saved = round_trip_role_change(&renamed);
    assert_eq!((renamed.frame().names(), saved.origin, saved.lead_rows), (&["m".to_string()][..], 0, 0));
    assert!(saved.computed.is_empty());
    assert_eq!(renamed.frame().column("m").unwrap(), df.frame().column("x").unwrap());
}

#[test]
fn a_continuation_restores_the_origin_lead_cursor_and_states() {
    let df = continued();
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        (carried.origin, carried.lead_rows, carried.lead.len(), carried.computed.len()),
        (4, df.lead_rows(), 1, 1)
    );
    assert_eq!(carried.lead[0].1.len(), df.lead_rows());
    let back = rebuilt(&df).with_continuation(carried.clone(), |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(back.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), carried);
    assert_eq!((back.origin(), back.lead_rows()), (df.origin(), df.lead_rows()));
    assert!(back.is_computed("m") && !back.is_computed("x"));
    assert_eq!(back.computed_resume_state("m"), df.computed_resume_state("m"));
    assert_eq!(back.stale_cause(), None);
}

#[test]
fn a_stale_cursor_and_its_cause_are_carried() {
    let mut df = continued();
    df.set_data_column_in("x", Column::f64(vec![9.0; 4]), 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(carried.stale_by_write);
    let back = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(back.stale_cause(), df.stale_cause());
    assert!(back.stale_cause().is_some());
    let mut stateless = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    (stateless.computed[0].state, stateless.computed[0].state_before_last) = (None, None);
    let back = rebuilt(&df).with_continuation(stateless.clone(), |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((back.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), back.computed_resume_state("m")), (stateless, None));
}

#[test]
fn a_continuation_of_another_frame_is_refused() {
    let df = continued();
    let good = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let bind = |_: &str| Ok((directive(), reach(2)));
    let refused = |change: &dyn Fn(&mut LiveContinuation)| {
        let mut bad = good.clone();
        change(&mut bad);
        let error = err_of(rebuilt(&df).with_continuation(bad, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
        assert!(matches!(&error, VolasError::Value(why) if why.contains("not its own")), "{error}");
    };
    refused(&|c| c.computed[0].name = "absent".into());
    refused(&|c| c.computed[0].valid_rows = 5);
    refused(&|c| c.computed[0].since = 5);
    refused(&|c| c.computed[0].state.as_mut().unwrap().binding.covered.end = 99);
    refused(&|c| c.computed[0].state = None);
    refused(&|c| c.computed.push(c.computed[0].clone()));
    refused(&|c| c.lead[0].0 = "m".into());
    refused(&|c| c.lead[0].0 = "absent".into());
    refused(&|c| c.lead.push(("x".into(), Column::f64(vec![0.0]))));
    refused(&|c| c.origin = 1);
    refused(&|c| c.origin = usize::MAX);
    refused(&|c| c.lead.push(c.lead[0].clone()));
    refused(&|c| {
        c.origin = volas_core::numeric::F64_EXACT_INT as usize - 2;
        c.computed[0].since = c.origin;
        c.computed[0].state = None;
        c.computed[0].state_before_last = None;
    });
    refused(&|c| c.computed[0].first_present = Some(8));
    assert!(df.try_clone(&mut volas_core::MemoryBudget::host_default()).unwrap().with_continuation(good.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).is_err());
    let unbound = rebuilt(&df).with_continuation(good.clone(), |name| Err(VolasError::Value(name.into())), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default());
    assert_eq!(err_of(unbound), VolasError::Value("m".into()));
}

#[test]
fn a_lookback_past_every_row_is_never_warm() {
    let df = continued();
    let mut carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.computed[0].since = 3;
    carried.computed[0].first_present = Some(3);
    let st = carried.computed[0].state.as_mut().unwrap();
    st.binding.history_start = 3;
    st.binding.covered.start = 3;
    let before = carried.computed[0].state_before_last.as_mut().unwrap();
    before.binding.history_start = 3;
    before.binding.covered.start = 3;
    let back = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(usize::MAX))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let (_, meta) = &back.computed_columns()[0];
    assert!(!meta.warm(back.origin()));
}

#[test]
fn state_words_the_directive_does_not_admit_name_their_field() {
    let df = continued();
    let bind = |_: &str| Ok((directive(), reach(2)));
    let mut carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.computed[0].checkpoint = Some(state(&carried, 5, vec![3.0]));
    let admits = |_: &Ast, carried: Carried<'_>| match carried {
        Carried::State { words, .. } => !words.contains(&3.0),
        Carried::Checkpoint(point) => point.state.as_deref().is_none_or(|words| !words.contains(&3.0)),
    };
    assert!(rebuilt(&df).with_continuation(carried.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).is_ok());
    for (field, words) in [
        ("state", vec![1.0, 3.0]),
        ("state_before_last", vec![3.0]),
        ("checkpoint.state", vec![1.0]),
    ] {
        let mut bad = carried.clone();
        let column = &mut bad.computed[0];
        match field {
            "state" => column.state.as_mut().unwrap().words = words,
            "state_before_last" => column.state_before_last.as_mut().unwrap().words = words,
            _ => column.state.as_mut().unwrap().words = words,
        }
        let error = err_of(rebuilt(&df).with_continuation(bad, bind, admits, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
        assert!(matches!(&error, VolasError::Value(why) if why.contains(&format!("\"{field}\" of"))), "{error}");
    }
}

#[test]
fn lead_rows_their_column_cannot_follow_are_refused() {
    let df = continued();
    let bind = |_: &str| Ok((directive(), reach(2)));
    let mut carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let rows = carried.lead[0].1.len();
    carried.lead[0].1 = Column::str_with(vec!["a".to_string(); rows], Validity::dense()).unwrap();
    let error = err_of(rebuilt(&df).with_continuation(carried.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&error, VolasError::Value(why) if why.contains("\"lead\" rows of \"x\"")), "{error}");
    carried.lead[0].1 = Column::i64_with(vec![1; rows], Validity::dense()).unwrap();
    assert!(rebuilt(&df).with_continuation(carried, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).is_ok());
}

#[test]
fn checkpoint_and_lost_are_mutually_exclusive_and_checkpoint_admits_runs() {
    let df = continued();
    let bind = |_: &str| Ok((directive(), reach(2)));
    let mut carried = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.computed[0].checkpoint = Some(state(&carried, 5, vec![1.0]));
    carried.computed[0].lost = Some(VolasError::Value("gone".into()));
    let error = err_of(rebuilt(&df).with_continuation(carried.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&error, VolasError::Value(why) if why.contains("\"lost\" of")), "{error}");

    carried.computed[0].lost = None;
    let reject_cp = |_: &Ast, c: Carried<'_>| matches!(c, Carried::State { .. });
    let error = err_of(rebuilt(&df).with_continuation(carried, bind, reject_cp, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.state\" of")), "{error}");
}

#[test]
fn raw_checkpoint_and_lead_are_admitted_together_before_installing_state() {
    let inexact = (1_i64 << 53) + 1;
    let bind = |_: &str| Ok((directive(), reach(2)));
    let base_frame = || {
        LiveFrame::new(
            DataFrame::new(
                vec!["x".into(), "m".into(), "n".into()],
                vec![Column::i64(vec![1, 2, 3, 4]), Column::f64(vec![f64::NAN; 4]), Column::f64(vec![f64::NAN; 4])],
                None,
            ).unwrap(),
        ).unwrap()
    };
    let mut template = continued().continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    full_source(&mut template);
    let mut second = template.computed[0].clone();
    second.name = "n".into();
    template.computed.push(second);

    for (lead_col, raw_col) in [
        (Column::i64(vec![inexact; 2]), Column::f64(vec![1.0; 4])),
        (Column::f64(vec![1.0; 2]), Column::i64(vec![inexact; 4])),
        (Column::f32(vec![1.0; 2]), Column::i64(vec![inexact; 4])),
    ] {
        let mut bad = template.clone();
        bad.lead_rows = 2;
        bad.lead = vec![("x".into(), lead_col)];
        bad.computed[0].checkpoint = Some(raw(&bad, 3, vec![("x".into(), raw_col)]));
        let error = err_of(base_frame().with_continuation(bad, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
        assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.raw\" of")), "{error}");
    }

    for (raw0, raw1) in [
        (Column::i64(vec![inexact; 4]), Column::f64(vec![1.0; 4])),
        (Column::f64(vec![1.0; 4]), Column::i64(vec![inexact; 4])),
    ] {
        let mut bad = template.clone();
        bad.lead_rows = 0;
        bad.lead.clear();
        bad.computed[0].checkpoint = Some(raw(&bad, 3, vec![("x".into(), raw0)]));
        bad.computed[1].checkpoint = Some(raw(&bad, 3, vec![("x".into(), raw1)]));
        let error = err_of(base_frame().with_continuation(bad, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
        assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.raw\" of")), "{error}");
    }

    for (vis, lead_col) in [
        (Column::i64(vec![inexact; 4]), Column::f64(vec![1.0; 2])),
        (Column::f64(vec![1.0; 4]), Column::i64(vec![inexact; 2])),
    ] {
        let mut frame = base_frame();
        frame.set_data_column_in("x", vis, 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let mut bad = template.clone();
        bad.lead_rows = 2;
        bad.lead = vec![("x".into(), lead_col)];
        let error = err_of(frame.with_continuation(bad, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
        assert!(matches!(&error, VolasError::Value(why) if why.contains("\"lead\" rows of \"x\"")), "{error}");
    }

    for (lead_col, raw_col) in [
        (Column::i64(vec![inexact; 2]), Column::i64(vec![inexact; 4])),
        (Column::i64(vec![1, 2]), Column::f64(vec![1.0; 4])),
    ] {
        let mut ok = template.clone();
        ok.lead_rows = 2;
        ok.lead = vec![("x".into(), lead_col)];
        ok.computed[0].checkpoint = Some(raw(&ok, 3, vec![("x".into(), raw_col)]));
        assert!(base_frame().with_continuation(ok, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).is_ok());
    }
}

#[test]
fn zero_data_column_continuation_preserves_lead_row_extent() {
    let mut df = LiveFrame::new(DataFrame::new(vec!["m".into()], vec![Column::f64(vec![1.0; 8])], None).unwrap())
    .unwrap();
    role_fixtures::publish_fixture(&mut df, "m", directive(), reach(2)).unwrap();
    let sliced = df.slice_rows(5, 8, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((sliced.origin(), sliced.lead_rows()), (5, 3));
    let carried = sliced.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(carried.lead_rows, 3);
    assert!(carried.lead.is_empty());
    let restored = rebuilt(&sliced).with_continuation(carried.clone(), |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((restored.origin(), restored.lead_rows()), (5, 3));
    assert_eq!(restored.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), carried);

    let mut over = carried;
    over.lead_rows = 6;
    let err = err_of(rebuilt(&sliced).with_continuation(over, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Value(why) if why.contains("6 rows before row 0, at position 5")), "{err}");

    let with_x = continued();
    let mut zero_with_col = with_x.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    zero_with_col.lead_rows = 0;
    let err = err_of(rebuilt(&with_x).with_continuation(zero_with_col, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Value(why) if why.contains("rows of \"x\" before row 0")), "{err}");

    let mut mismatch = with_x.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    mismatch.lead_rows = 2;
    let err = err_of(rebuilt(&with_x).with_continuation(mismatch, |_| Ok((directive(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Value(why) if why.contains("rows of \"x\" before row 0")), "{err}");
}

#[test]
fn unheld_lead_rows_past_host_memory_are_refused() {
    let host = volas_core::host_memory();
    let over_f64 = usize::try_from(host / 8).unwrap() + 2;
    let bind = |_: &str| Ok((directive(), reach(2)));
    let directory = |end| SourceHistory {
        spans: vec![GenerationSpan { rows: 0..end, generation: SourceGeneration::from_words([17, 72, 1]).unwrap(), }],
    };

    let df = continued();
    let mut unheld = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    unheld.origin = over_f64;
    unheld.source_history = directory(over_f64 + df.height());
    unheld.lead_rows = over_f64;
    unheld.lead.clear();
    unheld.computed[0].valid_rows = 0;
    unheld.computed[0].state = None;
    unheld.computed[0].state_before_last = None;
    unheld.computed[0].first_present = None;
    let err = err_of(rebuilt(&df).with_continuation(unheld, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

    let mut zero_data = LiveFrame::new(DataFrame::new(vec!["m".into()], vec![Column::f64(vec![1.0; 2])], None).unwrap())
    .unwrap();
    role_fixtures::publish_fixture(&mut zero_data, "m", directive(), reach(2)).unwrap();
    let mut zero_cont = zero_data.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    zero_cont.origin = over_f64;
    zero_cont.source_history = directory(over_f64 + zero_data.height());
    zero_cont.lead_rows = over_f64;
    zero_cont.computed[0].valid_rows = 0;
    zero_cont.computed[0].state = None;
    zero_cont.computed[0].state_before_last = None;
    let err = err_of(rebuilt(&zero_data).with_continuation(zero_cont, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

    let plain = LiveFrame::new(DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], None).unwrap()).unwrap();
    let huge_plain = LiveContinuation {
        origin: usize::MAX,
        source_history: directory(usize::MAX),
        stale_by_write: false,
        lead_rows: usize::MAX,
        lead: vec![],
        computed: vec![],
    };
    let err = err_of(plain.with_continuation(huge_plain, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

    let half_plus = usize::try_from(host / 16).unwrap() + 2;
    let two_cols = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "y".into(), "m".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![2.0]), Column::f64(vec![f64::NAN])],
            None,
        ).unwrap(),
    ).unwrap();
    let mut two_cont = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    two_cont.origin = half_plus;
    two_cont.source_history = directory(half_plus + two_cols.height());
    two_cont.lead_rows = half_plus;
    two_cont.lead.clear();
    two_cont.computed[0].valid_rows = 0;
    two_cont.computed[0].state = None;
    two_cont.computed[0].state_before_last = None;
    two_cont.computed[0].first_present = None;
    let err = err_of(two_cols.with_continuation(two_cont, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

    assert_eq!(LiveContinuation::unheld_lead_bytes(0, true, [volas_core::DType::F64], []), 0);
    assert_eq!(LiveContinuation::unheld_lead_bytes(10, true, [], []), 0);
    assert_eq!(LiveContinuation::unheld_lead_bytes(10, false, [], []), 88);
    assert_eq!(
        LiveContinuation::unheld_lead_bytes(10, false, [], [volas_core::DType::F64, volas_core::DType::I64]),
        176
    );
}

// --- Raw checkpoint record tests (originally in dataframe/history.rs) ---

#[test]
fn a_checkpoint_outside_the_history_and_the_rows_or_of_other_raw_rows_is_refused() {
    let df = continued();
    let bind = |_: &str| Ok((directive(), reach(2)));
    let rows = |n: usize| Column::f64(vec![1.0; n]);
    let read = |carried: LiveContinuation| rebuilt(&df).with_continuation(carried, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default());
    for at in [0, 7] { assert!(read(with_checkpoint(at, vec![("x".into(), rows(at + 1))])).is_ok(), "{at}"); }
    for (at, raw_cols, field) in [
        (8, vec![], "checkpoint.at"),
        (usize::MAX, vec![], "checkpoint.at"),
        (3, vec![("x".into(), rows(5))], "checkpoint.raw"),
        (3, vec![("x".into(), rows(2))], "checkpoint.raw"),
        (3, vec![("x".into(), rows(4)), ("x".into(), rows(1))], "checkpoint.raw"),
        (3, vec![("x".into(), rows(4)), ("x".into(), rows(4))], "checkpoint.raw"),
        (3, vec![("m".into(), rows(4))], "checkpoint.raw"),
        (3, vec![("absent".into(), rows(4))], "checkpoint.raw"),
        (
            3,
            vec![("x".into(), Column::str_with(vec!["a".to_string(); 4], Validity::dense()).unwrap(),)],
            "checkpoint.raw",
        ),
    ] {
        let error = err_of(read(with_checkpoint(at, raw_cols)));
        assert!(
            matches!(&error, VolasError::Value(why) if why.contains(&format!("\"{field}\" of the cached column \"m\""))),
            "{error}"
        );
    }
}

#[test]
fn raw_checkpoint_rows_and_visible_rows_share_a_lossless_dtype() {
    let inexact = (1_i64 << 53) + 1;
    let df = continued();
    let bind = |_: &str| Ok((directive(), reach(2)));
    for (raw_col, visible, accepted) in [
        (Column::i64(vec![inexact; 4]), Column::f64(vec![1.; 4]), false),
        (Column::f64(vec![1.; 4]), Column::i64(vec![inexact; 4]), false),
        (Column::i64(vec![inexact; 4]), Column::i64(vec![inexact; 4]), true),
    ] {
        let mut frame = rebuilt(&df);
        frame.set_data_column_in("x", visible, 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let mut carried = with_checkpoint(3, vec![("x".into(), raw_col)]);
        carried.lead_rows = 0;
        carried.lead.clear();
        let result = frame.with_continuation(carried, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default());
        if accepted { assert!(result.is_ok(), "unexpected err: {:?}", result.err()); } else { assert!(matches!(result, Err(VolasError::Value(why)) if why.contains("checkpoint.raw"))); }
    }
}

#[test]
fn zero_column_raw_checkpoint_preserves_and_validates_row_extent() {
    let df = continued();
    let bind = |_: &str| Ok((directive(), reach(2)));
    let mut template = df.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    full_source(&mut template);
    let read = |cp: Checkpoint| {
        let mut carried = template.clone();
        carried.computed[0].checkpoint = Some(cp);
        rebuilt(&df).with_continuation(carried, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
    };
    let current = raw(&template, 3, vec![]);
    let restored = read(current.clone()).unwrap();
    let cp = restored.computed_checkpoint("m").unwrap();
    assert_eq!((cp.at, cp.raw_rows, cp.raw.len()), (3, 4, 0));
    assert_eq!(cp.raw_span(), Some((0, 4)));
    assert!(state(&template, 3, vec![1.0]).raw_span().is_none());
    for rows in [0, 5] {
        let mut bad = current.clone();
        bad.raw_rows = rows;
        assert!(read(bad).is_err());
    }
    let mut bad = state(&template, 3, vec![1.0]);
    bad.raw_rows = 1;
    assert!(read(bad).is_err());
    assert!(Checkpoint::with_raw_in(proof(&template, 3), vec![("x".into(), Column::f64(vec![1.0; 2]))], &mut volas_core::MemoryBudget::host_default()).is_err());
}

#[test]
fn zero_column_raw_checkpoint_exceeding_host_memory_is_refused() {
    let bind = |_: &str| Ok((directive(), reach(2)));
    let host = volas_core::host_memory() as usize;
    let over = host / std::mem::size_of::<f64>() + 1;
    let half = host / (2 * std::mem::size_of::<f64>()) + 1;

    let generation = SourceGeneration::from_words([77, 12, 1]).unwrap();
    let key: Arc<str> = Arc::from("indicator");
    let raw_to = |end| {
        Checkpoint::with_raw_in(
            CheckpointBinding {
                key: key.clone(),
                options: Default::default(),
                source: generation,
                history_start: 0,
                covered: 0..end,
                phase: CheckpointPhase::Closed,
            },
            Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap()
    };
    let directory = |end| SourceHistory { spans: vec![GenerationSpan { rows: 0..end, generation, }] };

    let one = LiveFrame::new(
        DataFrame::new(vec!["x".into(), "m".into()], vec![Column::f64(vec![1.0]), Column::f64(vec![1.0])], None)
        .unwrap(),
    ).unwrap();
    let single = LiveContinuation {
        origin: over,
        source_history: directory(over + 1),
        stale_by_write: false,
        lead_rows: 0,
        lead: vec![],
        computed: vec![ComputedContinuation {
            name: "m".into(),
            options: Default::default(),
            binding_key: key.clone(),
            valid_rows: 1,
            since: 0,
            first_present: None,
            state: None,
            state_before_last: None,
            checkpoint: Some(raw_to(over)),
            lost: None,
        }],
    };
    let err = err_of(one.with_continuation(single, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Memory(msg) if msg.contains("checkpoint raw rows")), "{err}");

    let two = LiveFrame::new(
        DataFrame::new(vec!["x".into(), "m1".into(), "m2".into()], vec![Column::f64(vec![1.0]); 3], None).unwrap(),
    ).unwrap();
    let pair = LiveContinuation {
        origin: half,
        source_history: directory(half + 1),
        stale_by_write: false,
        lead_rows: 0,
        lead: vec![],
        computed: ["m1", "m2"].into_iter().map(|name| ComputedContinuation {
                name: name.into(),
                options: Default::default(),
                binding_key: key.clone(),
                valid_rows: 1,
                since: 0,
                first_present: None,
                state: None,
                state_before_last: None,
                checkpoint: Some(raw_to(half)),
                lost: None,
            }).collect(),
    };
    let err = err_of(two.with_continuation(pair, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()));
    assert!(matches!(&err, VolasError::Memory(msg) if msg.contains("checkpoint raw rows")), "{err}");
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;

#[test]
fn restored_bollinger_refuses_a_forged_narrow_square_sum() {
    let name = "boll.upper:3,2";
    let mut budget = MemoryBudget::with_cap(Some(2 << 20));
    let data = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0, 3.0])], None).unwrap();
    let mut live = LiveFrame::new(data).unwrap();
    let parsed = volas_directive::parse(name).unwrap();
    let node = volas_directive::bind_live_frame(&live, &parsed).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    live.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
    let saved = budget.transient(|scope| live.continuation(scope)).unwrap();
    let mut forged = saved.clone();
    let state = forged.computed[0].state.as_mut().unwrap();
    // Framing word, ring cursor fields, narrow statistics, square sum.
    let square_sum = 1 + 31 + 14 + 3;
    assert_eq!(state.words[square_sum], 14.0);
    state.words[square_sum] = 100.0;
    let bind = |_: &str| Ok((node.clone(), reach));
    let before = budget.committed();
    let rejected = rebuilt(&live).with_continuation(
        forged, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    );
    assert!(matches!(rejected, Err(VolasError::Value(message)) if message.contains("\"state\"")));
    assert_eq!(budget.committed(), before);
    let mut restored = rebuilt(&live).with_continuation(
        saved, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    ).unwrap();
    let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![4.0])], None).unwrap();
    restored.append_rows(&row, &mut budget).unwrap();
    restored.refresh_cached(Some(name), &mut budget).unwrap();
    let col = restored.frame().column(name).unwrap();
    assert!(col.is_valid(3));
    let expected = 3.0 + 2.0 * (2.0_f64 / 3.0).sqrt();
    assert_eq!(col.get_f64(3).to_bits(), expected.to_bits());
}

#[test]
fn continuous_checkpoint_extent_uses_the_same_limit_at_capture_and_restore() {
    let data = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64((2..18).map(f64::from).collect()),
             Column::f64((0..16).map(f64::from).collect()),
             Column::f64((1..17).map(f64::from).collect())],
        None,
    ).unwrap();
    for name in ["ttm_squeeze:3", "sum:3"] {
        let mut budget = MemoryBudget::with_cap(Some(2 << 20));
        let mut live = LiveFrame::new(data.try_clone().unwrap()).unwrap();
        let parsed = volas_directive::parse(name).unwrap();
        let node = volas_directive::bind_live_frame(&live, &parsed).unwrap();
        let reach = volas_directive::lookback::reach(&node);
        live.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
        let recorded = volas_directive::checkpoint_at_in(&live, name, 10, &mut budget).unwrap().unwrap();
        if name == "sum:3" {
            assert!(recorded.state.is_some());
        } else {
            assert_eq!(recorded.raw_rows, 4);
        }
        let bind = |_: &str| Ok((node.clone(), reach));
        let saved = budget.transient(|scope| live.continuation(scope)).unwrap();
        let names = volas_directive::exec::checkpoint_raw_columns(&node, Default::default()).unwrap();
        for (extent, allowed) in [(reach.lead(), true), (reach.lead() + 1, false)] {
            let raw = names.iter().map(|name| (name.clone(), data.column(name).unwrap().slice(0, extent).unwrap())).collect();
            let mut snapshot = saved.clone();
            let binding = live.checkpoint_binding(snapshot.computed[0].binding_key.clone(), Default::default(), 0, extent).unwrap();
            let point = Checkpoint::with_raw_in(binding, raw, &mut budget).unwrap();
            snapshot.computed[0].checkpoint = Some(point);
            let before = budget.committed();
            let result = rebuilt(&live).with_continuation(
                snapshot, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
            );
            if allowed {
                drop(result.unwrap());
            } else {
                assert!(matches!(result, Err(VolasError::Value(message)) if message.contains("checkpoint.raw")));
            }
            assert_eq!(budget.committed(), before);
        }
    }
}

#[test]
fn long_packed_checkpoint_restores_exactly_and_requires_its_source_coordinates() {
    let name = "median:3@(median:3)";
    let mut budget = MemoryBudget::with_cap(Some(4 << 20));
    let length = 5121;
    let valid = Validity::from_valid_iter(length, (0..length).map(|i| i % 1024 == 0)).unwrap();
    let prices = Column::f64_with((0..length).map(|i| (i / 1024) as f64).collect(), valid).unwrap();
    let data = DataFrame::new(vec!["close".into()], vec![prices], None).unwrap();
    let mut live = LiveFrame::new(data).unwrap();
    let node = volas_directive::bind_live_frame(&live, &volas_directive::parse(name).unwrap()).unwrap();
    let reach = volas_directive::lookback::reach(&node);
    live.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
    live.compact_to(1, &mut budget).unwrap();
    let saved = budget.transient(|scope| live.continuation(scope)).unwrap();
    let point = saved.computed[0].checkpoint.as_ref().unwrap();
    let selected = point.observation_positions().unwrap();
    assert_eq!(selected, [1024, 2048, 3072, 4096]);
    assert_eq!(point.stage_history()[0].positions, [3072, 4096]);
    let first = selected[0];
    let forgotten = first + 1;
    assert!(saved.source_history.generation_at(forgotten).is_none());
    let bind = |_: &str| Ok((node.clone(), reach));

    let saved_committed = budget.committed();
    let mut forged = saved.clone();
    forged.source_history.spans.retain(|span| !span.rows.contains(&first));
    let rejected = rebuilt(&live).with_continuation(
        forged, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    );
    assert!(matches!(rejected, Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), saved_committed);

    let mut changed = saved.clone();
    let endpoint = changed.source_history.spans.iter_mut().find(|span| span.rows.contains(&point.at)).unwrap();
    endpoint.generation = SourceGeneration::from_words([19, 0, 2]).unwrap();
    let rejected = rebuilt(&live).with_continuation(
        changed, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    );
    assert!(matches!(rejected, Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), saved_committed);

    let mut changed = saved.clone();
    let slot = changed.source_history.spans.iter_mut().find(|span| span.rows.contains(&first)).unwrap();
    assert!(!slot.rows.contains(&point.at));
    slot.generation = SourceGeneration::from_words([19, 0, 3]).unwrap();
    let rejected = rebuilt(&live).with_continuation(
        changed, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    );
    assert!(matches!(rejected, Err(VolasError::Value(_))));
    assert_eq!(budget.committed(), saved_committed);

    let binding = point.binding().clone();
    let raw = point.raw.to_vec();
    let stages = point.stage_history().to_vec();
    let mut duplicate = selected.to_vec();
    duplicate[1] = duplicate[0];
    let mut future = selected.to_vec();
    future[3] = point.at + 1;
    for bad in [duplicate, future] {
        assert!(matches!(
            Checkpoint::with_window_history_in(
                binding.clone(), raw.clone(), bad, stages.clone(), point.observation_generations().to_vec(), &mut budget,
            ),
            Err(VolasError::Value(_))
        ));
    }
    let mut wrong_width = stages;
    wrong_width[0].input = Column::f64(vec![1.0]);
    assert!(matches!(
        Checkpoint::with_window_history_in(
            binding, raw, selected.to_vec(), wrong_width, point.observation_generations().to_vec(), &mut budget,
        ),
        Err(VolasError::Value(_))
    ));

    let mut updated = saved;
    let generation = SourceGeneration::from_words([19, 0, 1]).unwrap();
    let slot = updated.source_history.spans.partition_point(|span| span.rows.end <= forgotten);
    updated.source_history.spans.insert(slot, GenerationSpan { rows: forgotten..forgotten + 1, generation });
    let mut restored = rebuilt(&live).with_continuation(
        updated, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    ).unwrap();
    let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![6.0])], None).unwrap();
    restored.append_rows(&row, &mut budget).unwrap();
    restored.refresh_cached(Some(name), &mut budget).unwrap();
    let col = restored.frame().column(name).unwrap();
    assert_eq!(col.null_count(), 0);
    assert_eq!(col.as_f64().unwrap(), &[3.0, 4.0]);
}

#[test]
fn sparse_rank_restore_and_refresh_fit_the_packed_workspace() {
    const NAME: &str = "rank:3@(median:512@close)";
    let seed = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64_with(
            (0..2049).map(|row| (row / 2) as f64).collect(),
            Validity::from_valid_iter(2049, (0..2049).map(|row| row % 2 == 0)).unwrap(),
        ).unwrap()],
        None,
    ).unwrap();
    let mut setup = MemoryBudget::with_cap(Some(4 << 20));
    let mut live = LiveFrame::new(seed).unwrap();
    let ast = volas_directive::bind_live_frame(&live, &volas_directive::parse(NAME).unwrap()).unwrap();
    let bind = |_: &str| Ok((ast.clone(), volas_directive::lookback::reach(&ast)));
    live.install_computed(NAME, ast.clone(), Default::default(), &mut setup).unwrap();
    live.compact_to(1, &mut setup).unwrap();
    live.append_rows(
        &DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2049.0])], None).unwrap(),
        &mut setup,
    ).unwrap();
    let saved = setup.transient(|scope| live.continuation(scope)).unwrap();
    let point = saved.computed[0].checkpoint.as_ref().unwrap();
    assert_eq!(point.raw_rows, 513);
    assert_eq!(point.stage_history()[0].positions, [2044, 2046]);
    assert_eq!(point.stage_history()[0].input.as_f64().unwrap(), &[766.5, 767.5]);

    let mut tight = MemoryBudget::with_cap(Some(24 * 1024));
    let result = rebuilt(&live).with_continuation(
        saved.clone(), bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut tight,
    );
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(65_536));
    let mut restored = rebuilt(&live).with_continuation(
        saved, bind, admit, volas_core::materialization::MemoryReservation::untracked(), &mut exact,
    ).unwrap();
    assert!(restored.has_stale_computed());
    restored.refresh_cached(Some(NAME), &mut exact).unwrap();
    let rank = restored.frame().column(NAME).unwrap();
    assert_eq!(rank.null_count(), 0);
    // The final three medians are 767.5, 768.5 and 769.5.
    assert_eq!(rank.as_f64().unwrap(), &[1.0, 1.0]);
    drop(restored);
    assert_eq!(exact.committed(), 0);
}
