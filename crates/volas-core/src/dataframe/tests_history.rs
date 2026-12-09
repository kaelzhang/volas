//! The checkpoint of a cached column's history: where it lives and how it moves.

use crate::column::ColumnData;
use super::*;
use super::test_publish::Publish;
use super::test_anchor_binding::anchor_binding;
use super::test_checkpoints::{binding, state_at};
use super::test_fold::seed_fold;
use super::derive::NoReplay;

fn frame(rows: usize) -> DataFrame {
    let mut df = DataFrame::new(
        vec!["close".into(), "ema".into()],
        vec![Column::f64((0..rows).map(|i| i as f64).collect()); 2],
        None,
    )
    .unwrap();
    let reach = Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried };
    df.set_computed("ema", std::sync::Arc::new(()), reach).unwrap();
    df
}

fn checkpoint(at: usize) -> Checkpoint {
    Checkpoint::with_state(anchor_binding(at), vec![at as f64].try_into().unwrap()).unwrap()
}

#[test]
fn publishing_terminal_states_keeps_the_admitted_allocations() {
    let mut df = frame(4);
    let state = vec![7.0];
    let before = vec![6.0];
    let state_ptr = state.as_ptr();
    let before_ptr = before.as_ptr();
    df.set_computed_states("ema", Some(state), Some(before)).unwrap();
    let meta = &df.computed["ema"];
    assert_eq!(meta.state.as_ref().and_then(StateBuffer::words).unwrap().as_ptr(), state_ptr);
    assert_eq!(meta.state_before_last.as_ref().and_then(StateBuffer::words).unwrap().as_ptr(), before_ptr);
}

#[test]
fn a_recursion_is_any_history_but_a_window() {
    assert!(!History::Window.recursive());
    assert!(History::Carried.recursive());
}

/// A checkpoint is kept per cached column, travels with a bounded window's own drop of
/// its head, and is not carried by a slice (a frame of its own) or kept by a column
/// that is no longer cached.
#[test]
fn a_checkpoint_moves_with_the_window_drop_only() {
    let mut df = frame(10);
    assert_eq!(df.computed_checkpoint("ema"), None);
    let point = state_at(&df, "ema", 5, vec![5.0]);
    df.set_computed_checkpoint("ema", Ok(point.clone())).unwrap();
    df.set_computed_checkpoint("close", Ok(checkpoint(5))).unwrap(); // not cached: no-op
    df.keep_computed_anchors("close", vec![checkpoint(5)]).unwrap(); // likewise
    assert_eq!(df.computed_checkpoint("close"), None);
    assert_eq!(df.computed_checkpoint("ema"), Some(&point));
    assert_eq!(df.retain_tail(4, &NoReplay).unwrap().computed_checkpoint("ema"), Some(&point));
    // any selection holding the row after it keeps it; one starting later keeps it too,
    // with the rows after it in its lead (within ANCHOR_SPACING rows)
    assert_eq!(df.rows(6, 10, &NoReplay).unwrap().computed_checkpoint("ema"), Some(&point));
    let later = df.rows(7, 10, &NoReplay).unwrap();
    assert_eq!(later.computed_checkpoint("ema"), Some(&point));
    assert_eq!(later.lead_rows(), 1); // row 6; the checkpoint owns its kernel tails
    assert_eq!(df.clone().computed_checkpoint("ema"), Some(&point));
    // A write after the covered prefix stales the column and retains its checkpoint.
    df.write_one(0, &[6], &Column::f64(vec![66.0])).unwrap();
    assert_eq!(df.computed_checkpoint("ema"), Some(&point));
    df.set_computed_checkpoint("ema", Err(None)).unwrap();
    assert_eq!((df.computed_checkpoint("ema"), df.computed_history_lost("ema")), (None, None));
    let why = VolasError::Value("an input past 2^53".into());
    df.set_computed_checkpoint("ema", Err(Some(why.clone()))).unwrap();
    assert_eq!(df.retain_tail(4, &NoReplay).unwrap().computed_history_lost("ema"), Some(&why));
    assert_eq!(df.rows(6, 10, &NoReplay).unwrap().computed_history_lost("ema"), Some(&why));
    assert_eq!(df.computed_history_lost("close"), None);
}

/// A replay continues the column: its rows from the checkpoint's next one take the
/// replayed values, it is valid through the last row with both states, and its history
/// still starts where it did.
#[test]
fn a_replay_continues_the_column() {
    let mut df = frame(10).retain_tail(6, &NoReplay).unwrap(); // rows 4..10, origin 4
    df.invalidate_computed_on_write("close").unwrap(); // stale from row 0, no state
    let since = df.computed_columns()[0].1.since;
    df.continue_computed("ema", 2, &Column::f64(vec![7.0, 8.0, 9.0, 10.0]), Some(vec![10.0]), Some(vec![9.0]))
        .unwrap();
    let meta = df.computed_columns().into_iter().find(|(n, _)| n == "ema").unwrap().1;
    assert_eq!((meta.valid_rows, meta.since), (6, since));
    assert_eq!((meta.state.as_ref().map(|words| words.words().unwrap().to_vec()), meta.state_before_last.as_ref().map(|words| words.words().unwrap().to_vec())), (Some(vec![10.0]), Some(vec![9.0])));
    assert_eq!(df.computed_resume_state("ema"), Some((&[10.0][..], 4)));
    assert_eq!(df.column("ema").unwrap().to_f64_vec().unwrap(), vec![4.0, 5.0, 7.0, 8.0, 9.0, 10.0]);
    // a replay ending inside the warm-up carries no state
    assert!(matches!(df.continue_computed("ema", 5, &Column::f64(vec![1.0]), None, Some(vec![0.5])), Err(VolasError::Value(_))));
    df.continue_computed("ema", 5, &Column::f64(vec![1.0]), None, None).unwrap();
    let meta = df.computed_columns().into_iter().find(|(n, _)| n == "ema").unwrap().1;
    assert_eq!((meta.state.as_ref().map(|words| words.words().unwrap().to_vec()), meta.state_before_last.as_ref().map(|words| words.words().unwrap().to_vec())), (None, None));
}

/// A replay must end on the last row of a cached column; anything else writes nothing.
#[test]
fn a_replay_that_does_not_reach_the_last_row_is_refused() {
    let mut df = frame(5);
    let before = df.column("ema").unwrap().clone();
    let tail = Column::f64(vec![1.0, 2.0]);
    assert!(matches!(df.continue_computed("ema", 1, &tail, None, None), Err(VolasError::Shape(_))));
    assert!(matches!(df.continue_computed("ema", usize::MAX, &tail, None, None), Err(VolasError::Shape(_))));
    assert!(matches!(df.continue_computed("close", 3, &tail, None, None), Err(VolasError::ColumnNotFound(_))));
    assert!(matches!(df.continue_computed("nope", 3, &tail, None, None), Err(VolasError::ColumnNotFound(_))));
    assert!(df.continue_computed("ema", 4, &Column::bool(vec![true]), None, None).is_err());
    assert!(df.column("ema").unwrap().equals(&before));
    // a one-row frame keeps no state before its only row
    let mut one = frame(1);
    assert!(matches!(one.continue_computed("ema", 0, &Column::f64(vec![3.0]), Some(vec![3.0]), Some(vec![2.0])), Err(VolasError::Value(_))));
    one.continue_computed("ema", 0, &Column::f64(vec![3.0]), Some(vec![3.0]), None).unwrap();
    let meta = one.computed_columns()[0].1.clone();
    assert_eq!((meta.state.as_ref().map(|words| words.words().unwrap().to_vec()), meta.state_before_last.as_ref().map(|words| words.words().unwrap().to_vec())), (Some(vec![3.0]), None));
}

/// Scalar truth writes preserve the Boolean dtype and move its validity cursor,
/// including a missing value followed by a replacement on the same row.
#[test]
fn computed_boolean_scalars_preserve_nulls_and_copy_on_write() {
    let mut df = DataFrame::new(vec!["signal".into(), "close".into()], vec![Column::bool(vec![false; 3]), Column::f64(vec![0.; 3])], None).unwrap();
    df.set_computed("signal", std::sync::Arc::new(()), Reach {
        lookback: 0, resume: 0, continuation: 0, history: History::Window,
    }).unwrap();
    df.invalidate_computed_on_write("close").unwrap();
    let old = df.clone();
    for (row, value) in [0.0, 1.0, f64::NAN].into_iter().enumerate() {
        df.update_computed_value("signal", row, value).unwrap();
        assert_eq!(df.computed_columns()[0].1.valid_rows, row + 1);
    }
    let signal = df.column("signal").unwrap();
    assert_eq!(signal.dtype(), crate::DType::Bool);
    assert_eq!((signal.truth_at(0), signal.truth_at(1), signal.truth_at(2)), (Some(false), Some(true), None));
    df.update_computed_value("signal", 2, 0.0).unwrap();
    assert_eq!(df.column("signal").unwrap().truth_at(2), Some(false));
    assert_eq!(old.column("signal").unwrap().as_bool().unwrap(), &[false; 3]);
    assert_eq!(old.computed_columns()[0].1.valid_rows, 0);
}

#[test]
fn computed_scalar_rejects_an_integer_column_without_writing_or_advancing() {
    let mut df = DataFrame::new(vec!["integer".into(), "close".into()], vec![Column::i64(vec![42]), Column::f64(vec![0.])], None).unwrap();
    df.set_computed("integer", std::sync::Arc::new(()), Reach {
        lookback: 0, resume: 0, continuation: 0, history: History::Window,
    }).unwrap();
    df.invalidate_computed_on_write("close").unwrap();
    let err = df.update_computed_value("integer", 0, 1.5).unwrap_err();
    assert!(matches!(err, VolasError::DType(_)));
    assert!(err.to_string().contains("computed tail dtype float64 does not match column \"integer\" dtype int64"), "{err}");
    assert_eq!(df.column("integer").unwrap().get_i64(0), 42);
    assert_eq!(df.computed_columns()[0].1.valid_rows, 0);
}

#[test]
fn an_empty_derived_memo_is_lazy_and_shares_later_publication_with_its_copies() {
    let parent = Anchors::default();
    let selected = parent.bounded(0, 2000).unwrap();
    assert_eq!(selected.len(), 0);
    assert!(selected.nearest(1000).is_none());
    // A handle taken before first publication continues to observe this frame's
    // memo, while its parent owns a different lifetime.
    let handle = selected.clone();
    selected.keep(checkpoint(511)).unwrap();
    assert_eq!(handle.nearest(1000).unwrap().at, 511);
    assert!(parent.nearest(1000).is_none());
    let empty = selected.bounded(1000, 1500).unwrap();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.bounded(1000, 1200).unwrap().len(), 0);
    assert_eq!(empty, empty);
    assert_ne!(empty, selected.bounded(1000, 1500).unwrap());
    assert_ne!(empty, handle.bounded(0, 1500).unwrap());
}

#[test]
fn derived_history_shares_checkpoint_and_word_chunks() {
    let anchors = Anchors::default();
    anchors.keep_all((0..32).map(|i| checkpoint((i + 1) * 512 - 1)).collect()).unwrap();
    let original = anchors.nearest(8191).unwrap();
    let selected = anchors.bounded(8000, 9000).unwrap();
    let derived = selected.nearest(8191).unwrap();
    assert!(std::ptr::eq(&*original, &*derived));
    assert_eq!(original.state.as_ref().unwrap().as_ptr(), derived.state.as_ref().unwrap().as_ptr());
}

#[test]
fn chunk_selections_merge_later_publications_without_pinning_the_parent() {
    for sparse in [false, true] {
        let parent = Anchors::default();
        let row = |i: usize| if sparse { i * 513 + 11 } else { (i + 1) * 512 - 1 };
        parent.keep_all((0..80).map(|i| checkpoint(row(i))).collect()).unwrap();
        let selected = parent.bounded(row(8), row(32)).unwrap();
        let original = parent.nearest(row(9)).unwrap();
        assert!(std::ptr::eq(&*original, &*selected.nearest(row(9)).unwrap()));
        selected.keep(checkpoint(row(9))).unwrap(); // a frozen duplicate retains its original
        selected.keep_all(vec![checkpoint(row(8)), checkpoint(row(9))]).unwrap();
        selected.keep(checkpoint(row(9) + 1)).unwrap(); // interleave a sparse publication
        selected.keep_all(vec![checkpoint(row(10)), checkpoint(row(31) + 1)]).unwrap();
        selected.keep(checkpoint(row(7) + 1)).unwrap();
        assert_eq!(selected.nearest(row(7) + 1).unwrap().at, row(7) + 1);
        let nested = selected.bounded(row(8), row(32)).unwrap();
        assert_eq!(nested.nearest(row(31) + 1).unwrap().at, row(31) + 1);
        assert_eq!(nested.nearest(row(9) + 1).unwrap().at, row(9) + 1);
        assert!(std::ptr::eq(&*original, &*nested.nearest(row(9)).unwrap()));
        // Once the parent goes, an append after a clipped bank's logical end must
        // not make its hidden suffix visible again.
        let clipped = parent.bounded(row(0), row(3)).unwrap();
        drop(parent);
        clipped.keep(checkpoint(row(6) + 1)).unwrap();
        assert_eq!(clipped.nearest(row(5)).unwrap().at, row(2));
        assert_eq!(clipped.nearest(row(6) + 1).unwrap().at, row(6) + 1);
        assert_eq!(clipped.bounded(row(0), row(7)).unwrap().nearest(row(6) + 1).unwrap().at, row(6) + 1);
    }
}

#[test]
fn an_anchor_handle_keeps_empty_and_short_frame_metadata_compact() {
    let size = std::mem::size_of::<Anchors>();
    println!("anchor handle: {size} bytes");
    assert!(size <= 48, "cold chunk descriptors inflated every cached column's metadata to {size} bytes");
}

#[test]
fn selection_keeps_the_boundary_and_only_its_rows_from_one_history_snapshot() {
    for sparse in [false, true] {
        let parent = Anchors::default();
        let row = |i: usize| if sparse { i * 513 + 11 } else { (i + 1) * 512 - 1 };
        parent.keep_all((0..300).map(|i| checkpoint(row(i))).collect()).unwrap();
        let selected = parent.bounded(row(8), row(180)).unwrap();
        selected.keep(checkpoint(row(181))).unwrap();
        selected.keep(checkpoint(row(7) + 1)).unwrap();
        for (first, upto) in [(row(9), row(12)), (row(179), row(183)), (row(182), row(184)), (row(0), row(300))] {
            let (range, boundary) = selected.selection(first, upto, Some(first - 1)).unwrap();
            assert_eq!(boundary, selected.nearest(first - 1));
            assert_eq!(range.len(), selected.bounded(first, upto).unwrap().len());
            for at in [first - 1, first, upto - 1, upto] {
                assert_eq!(range.nearest(at), selected.bounded(first, upto).unwrap().nearest(at));
            }
        }
        let (empty, boundary) = selected.selection(0, 1, Some(0)).unwrap();
        assert_eq!(empty.len(), 0);
        assert!(boundary.is_none());
    }
}

#[test]
fn regular_chunk_lookup_survives_clipping_and_irregular_later_publications() {
    for sparse in [false, true] {
        for growing in [false, true] {
            let parent = Anchors::default();
            let row = |i: usize| if sparse { i * 513 + 11 } else { (i + 1) * 512 - 1 };
            let point = |i: usize| {
                let mut cp = checkpoint(row(i));
                cp.state = Some(vec![i as f64; if growing && i >= 128 { 4097 } else { 1 }].try_into().unwrap());
                cp
            };
            parent.keep_all((0..300).map(point).collect()).unwrap();
            // Sharing a partial tail forces a new chunk on the next publication;
            // the row index must still find both old and newly published checkpoints.
            let clipped = parent.bounded(row(64), row(300)).unwrap();
            parent.keep(point(300)).unwrap();
            parent.keep_all((301..310).map(point).collect()).unwrap();
            let nested = clipped.bounded(row(96), row(290)).unwrap();
            for i in 0..310 {
                assert_eq!(parent.nearest(row(i)).unwrap().state.as_ref().unwrap()[0], i as f64);
                let expected = (i >= 96).then_some(i.min(289));
                assert_eq!(nested.nearest(row(i)).map(|cp| cp.state.as_ref().unwrap()[0] as usize), expected);
            }
        }
    }
}

#[test]
fn a_publication_identity_differs_from_an_unopened_independent_owner() {
    let owner = Anchors::default();
    let observer = owner.clone();
    let independent = Anchors::default();
    assert_eq!(owner, observer);
    assert_ne!(owner, independent);
    assert_ne!(independent, owner);
}

#[test]
fn promoting_a_pending_boundary_preserves_its_checkpoint_owner() {
    let mut df = frame(3).rows(1, 3, &NoReplay).unwrap();
    df.set_computed_pending("ema", Some(Checkpoint::with_state(binding(&df, "ema", 0, 0), vec![0.0].try_into().unwrap()).unwrap())).unwrap();
    let before = std::ptr::from_ref(&**df.computed.get("ema").unwrap().pending.as_ref().unwrap());
    assert!(!df.promote_computed_pending("ema", 1));
    assert!(df.has_computed_pending("ema", 0));
    assert!(df.promote_computed_pending("ema", 0));
    let after = std::ptr::from_ref(df.computed_checkpoint("ema").unwrap());
    assert_eq!(before, after, "promotion must transfer the same immutable checkpoint owner");
    assert!(!df.promote_computed_pending("ema", 0));
}

#[test]
fn stale_snapshots_vouch_for_the_exact_carried_cursor_without_owning_its_state() {
    for rows in [0, 5] {
        let mut df = frame(rows);
        let seeded = df.set_computed_states("ema", Some(vec![10.0]), Some(vec![9.0]));
        if rows == 0 {
            assert!(matches!(seeded, Err(VolasError::Value(_))));
        } else {
            seeded.unwrap();
        }
        let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
        df.append(&row).unwrap();
        let snapshot = df.shared_stale_computed_columns(Some("ema")).next().unwrap();
        assert_eq!(snapshot.state_ready, rows > 0);
        assert_eq!(snapshot.state_ready, df.computed_resume_state("ema").is_some());
        assert_eq!(df.stale_computed_columns(Some("ema"))[0].state_ready, snapshot.state_ready);
        if rows > 0 {
            let end = df.origin() + rows;
            df.computed.get_mut("ema").unwrap().displace_state_proof(end);
        }
        assert!(!df.shared_stale_computed_columns(Some("ema")).next().unwrap().state_ready);
        assert!(df.computed_resume_state("ema").is_none());
        assert_eq!(snapshot.state_ready, rows > 0, "a snapshot survives subsequent writes");
        df.set_computed_states("ema", None, None).unwrap();
        assert!(!df.shared_stale_computed_columns(Some("ema")).next().unwrap().state_ready);
        df.invalidate_computed_on_write("close").unwrap();
        assert!(!df.shared_stale_computed_columns(Some("ema")).next().unwrap().state_ready);
    }
}

#[test]
fn a_resumed_value_commits_through_its_already_borrowed_cursor() {
    let mut df = frame(5);
    df.set_computed_states("ema", Some(vec![10.0]), Some(vec![9.0])).unwrap();
    let row = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    df.append(&row).unwrap();
    super::computed::WRITE_CURSOR_LOOKUPS.with(|lookups| lookups.set(0));
    let value = df.resume_computed_value("ema", |_, prev, _, next| {
        next[0] = prev[0] + 1.0;
        Ok(Some(crate::Scalar::F64(next[0])))
    }).unwrap();
    assert_eq!(value, Some(crate::Scalar::F64(11.0)));
    assert_eq!(df.column("ema").unwrap().as_f64().unwrap()[5], 11.0);
    assert!(!df.has_stale_computed());
    super::computed::WRITE_CURSOR_LOOKUPS.with(|lookups| assert_eq!(lookups.get(), 0,
        "committing the stepped row must not look up that same cache cursor again"));
    df.append(&row).unwrap();
    assert_eq!(df.resume_computed_value("ema", |_, _, _, _| Ok(None)).unwrap(), None);
    assert_eq!(df.computed_resume_state("ema").unwrap().0, &[11.0]);
    assert!(!df.column("ema").unwrap().is_valid(6));
    assert!(df.has_stale_computed());
    for name in ["missing", "close"] {
        let refused = df.resume_computed_value(name, |_, _, _, _| panic!("not a cached column"));
        assert!(matches!(refused, Err(VolasError::ColumnNotFound(_))), "{name}");
    }
}

#[test]
fn a_short_live_window_does_not_keep_a_unique_owned_seed_allocation() {
    let (seed, keep) = (65_536, 16);
    let mut df = DataFrame::new(vec!["wide".into(), "narrow".into()], vec![
        Column::f64((0..seed).map(|i| i as f64).collect()),
        Column::f32((0..seed).map(|i| i as f32).collect()),
    ], None).unwrap();
    df.compact_tail(keep, &NoReplay).unwrap();
    assert_eq!(df.height(), keep);
    assert_eq!(df.columns[0].to_f64_vec().unwrap()[0], (seed - keep) as f64);
    assert_eq!(df.columns[1].to_f64_vec().unwrap()[0], (seed - keep) as f64);
    let Column { data: ColumnData::F64(wide, _) } = &mut df.columns[0] else { unreachable!() };
    assert!(!wide.is_borrowed());
    assert!(wide.capacity() <= 2 * keep, "release the unique wide seed capacity");
    let Column { data: ColumnData::F32(narrow, _) } = &mut df.columns[1] else { unreachable!() };
    assert!(!narrow.is_borrowed());
    assert!(narrow.capacity() <= 2 * keep, "release the unique narrow seed capacity");
}

#[test]
fn rewriting_a_cached_column_from_row_zero_keeps_a_first_present_position_before_it() {
    let mut source = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1., 2., 3., 4.])], None).unwrap();
    source.set_computed_column("signal", Column::f64(vec![2.; 4]), std::sync::Arc::new(()), Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window }, std::sync::Arc::from("signal"), Default::default()).unwrap();
    let mut frame = source.rows(2, 4, &NoReplay).unwrap();
    assert_eq!(frame.continuation().unwrap().computed[0].first_present, Some(0));
    frame.update_computed_tail("signal", 0, &crate::column::nullable_f64([None, Some(7.)])).unwrap();
    let continuation = frame.continuation().unwrap();
    assert_eq!(continuation.computed[0].since, 2);
    // The output at row 0 ended the series' warm-up before this frame's rows.
    assert_eq!(continuation.computed[0].first_present, Some(0));
    // A restart with no earlier output records the first one it writes.
    let mut fresh = source.rows(2, 4, &NoReplay).unwrap();
    fresh.computed.get_mut("signal").unwrap().first_present = None;
    fresh.update_computed_tail("signal", 0, &crate::column::nullable_f64([None, Some(7.)])).unwrap();
    assert_eq!(fresh.continuation().unwrap().computed[0].first_present, Some(3));
}

struct StateAt;
impl Replay for StateAt {
    fn boundary(&self, frame: &DataFrame, name: &str, start: usize) -> Result<Option<Checkpoint>> {
        Ok(Some(Checkpoint::with_state(binding(frame, name, frame.computed[name].since, frame.origin() + start - 1), vec![1.0].try_into().unwrap()).unwrap()))
    }
    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> Result<Option<crate::CarriedStates>> { Ok(None) }
}

fn restored_binding(history: &SourceHistory, meta: &ComputedContinuation, at: usize) -> CheckpointBinding {
    CheckpointBinding {
        key: meta.binding_key.clone(),
        options: meta.options,
        source: history.generation_at(at).unwrap(),
        history_start: meta.since,
        covered: meta.since..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

#[test]
fn advancing_past_a_raw_checkpoint_retains_its_prefix_in_the_new_lead() {

    let mut frame = DataFrame::new(
        vec!["close".into(), "short".into(), "extra".into()],
        vec![
            Column::f64((550..1130).map(|i| i as f64).collect()),
            Column::f64((550..1130).map(|i| i as f64).collect()),
            Column::f64((550..1130).map(|i| i as f64).collect()),
        ],
        None,
    ).unwrap().with_origin(550).unwrap();
    let reach = Reach { lookback: 599, resume: 600, continuation: 599, history: History::Carried };
    frame.set_computed_column("full", Column::f64(vec![0.0; 580]), std::sync::Arc::new(()), reach, std::sync::Arc::from("full"), Default::default()).unwrap();
    frame.set_computed_column("part", Column::f64(vec![0.0; 580]), std::sync::Arc::new(()), reach, std::sync::Arc::from("part"), Default::default()).unwrap();
    let mut carried = frame.continuation().unwrap();
    carried.source_history.spans[0].rows.start = 0;
    carried.computed[0].since = 0;
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw(restored_binding(&carried.source_history, &carried.computed[0], 549), vec![("close".into(), Column::i64((0..550).collect()))],
    ).unwrap());
    carried.computed[1].since = 500;
    carried.computed[1].checkpoint = Some(Checkpoint::with_raw(restored_binding(&carried.source_history, &carried.computed[1], 549), vec![("short".into(), Column::i64((500..550).collect()))],
    ).unwrap());
    let base = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
    let frame = base.with_continuation(carried, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true).unwrap();

    // Selecting at start=520 (origin 1070) exceeds ANCHOR_SPACING and needs 600 lead rows [470, 1070):
    // 520 from frame columns + 80 from raw checkpoints (`close` full, `short` partially padded, `extra` NA-padded).
    assert!(StateAt.continuation(&frame, "full", 1).unwrap().is_none());
    let sliced = frame.rows(520, 580, &StateAt).unwrap();
    assert_eq!(sliced.lead_rows(), 600);
    let cont = sliced.continuation().unwrap();
    let lead_col = |name: &str| cont.lead.iter().find(|(n, _)| n == name).unwrap().1.to_f64_vec().unwrap();
    let close_lead = lead_col("close");
    assert_eq!(close_lead[0], 470.0);
    assert_eq!(close_lead[79], 549.0);
    assert_eq!(close_lead[80], 550.0);
    let short_lead = lead_col("short");
    assert!(short_lead[..30].iter().all(|v| v.is_nan()));
    assert_eq!(short_lead[30], 500.0);
    assert_eq!(short_lead[80], 550.0);
    let extra_lead = lead_col("extra");
    assert!(extra_lead[..80].iter().all(|v| v.is_nan()));
    assert_eq!(extra_lead[80], 550.0);
}

#[test]
fn lead_before_and_led_return_errors_instead_of_panicking_on_mismatched_history() {
    let inexact = (1_i64 << 53) + 1;
    let reach = Reach { lookback: 599, resume: 600, continuation: 599, history: History::Carried };
    let mut frame = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![1; 580])],
        None,
    ).unwrap().with_origin(550).unwrap();
    frame.set_computed_column("full", Column::f64(vec![0.0; 580]), std::sync::Arc::new(()), reach, std::sync::Arc::from("full"), Default::default()).unwrap();
    let mut carried = frame.continuation().unwrap();
    carried.source_history.spans[0].rows.start = 0;
    carried.computed[0].since = 0;
    carried.lead_rows = 20;
    carried.lead = vec![("close".into(), Column::i64(vec![inexact; 20]))];
    let base = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
    let mut frame = base.with_continuation(carried, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true).unwrap();
    // Inject a mismatched raw checkpoint directly (bypassing with_continuation): lead_before returns Err, never panics.
    frame.set_computed_checkpoint("full", Ok(Checkpoint::with_raw(
        binding(&frame, "full", 0, 529), vec![("close".into(), Column::f64(vec![1.0; 530]))],
    ).unwrap())).unwrap();
    assert!(matches!(frame.rows(520, 580, &StateAt), Err(VolasError::DType(_))));

    // `led` returns Err on insufficient origin or incompatible column, and preserves height on 0-column frames.
    let zero_origin = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![1])], None).unwrap();
    assert!(matches!(frame.led(&zero_origin, 5), Err(VolasError::Shape(_))));
    let str_frame = DataFrame::new(vec!["close".into()], vec![Column::str(vec!["x".into()])], None)
        .unwrap().with_origin(550).unwrap();
    assert!(matches!(frame.led(&str_frame, 5), Err(VolasError::DType(_))));
    let empty_cols = DataFrame::from_columns(vec![], vec![], 3).unwrap().with_origin(550).unwrap();
    let led_empty = frame.led(&empty_cols, 5).unwrap();
    assert_eq!((led_empty.origin(), led_empty.height(), led_empty.width()), (545, 8, 0));
}

#[test]
fn advancing_past_a_zero_column_raw_checkpoint_retains_its_row_extent() {
    let reach = Reach { lookback: 599, resume: 600, continuation: 599, history: History::Carried };
    let mut frame = DataFrame::new(
        vec!["unused".into()],
        vec![Column::f64((550..1130).map(|i| i as f64).collect())],
        None,
    ).unwrap().with_origin(550).unwrap();
    frame.set_computed_column("const_chain", Column::f64(vec![0.0; 580]), std::sync::Arc::new(()), reach, std::sync::Arc::from("const_chain"), Default::default()).unwrap();
    let mut carried = frame.continuation().unwrap();
    carried.source_history.spans[0].rows.start = 0;
    carried.computed[0].since = 0;
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw(restored_binding(&carried.source_history, &carried.computed[0], 549), vec![]).unwrap());
    let base = DataFrame::new(frame.names().to_vec(), frame.columns().to_vec(), None).unwrap();
    let frame = base.with_continuation(carried, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true).unwrap();

    let sliced = frame.rows(520, 580, &StateAt).unwrap();
    assert_eq!(sliced.lead_rows(), 600);
}

#[test]
fn zero_origin_raw_checkpoint_guards_cell_append_replace_and_fold_writes() {
    let inexact = (1_i64 << 53) + 1;
    let reach = Reach { lookback: 9, resume: 10, continuation: 9, history: History::Carried };
    let mut seed = DataFrame::new(
        vec!["x".into()],
        vec![Column::i64(vec![1, 2, 3])],
        None,
    ).unwrap();
    seed.set_computed_column("ema", Column::f64(vec![f64::NAN; 3]), std::sync::Arc::new(()), reach, std::sync::Arc::from("ema"), Default::default()).unwrap();
    let mut carried = seed.continuation().unwrap();
    carried.computed[0].checkpoint = Some(Checkpoint::with_raw(restored_binding(&carried.source_history, &carried.computed[0], 1), vec![("x".into(), Column::f64(vec![1.0, 2.0]))],
    ).unwrap());
    let base = DataFrame::new(seed.names().to_vec(), seed.columns().to_vec(), None).unwrap();
    let frame = base
        .with_continuation(carried, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true)
        .unwrap();
    assert_eq!((frame.origin(), frame.lead_rows()), (0, 0));

    // Cell write, append, replace_last_row, fold check, and forming_fold_probe all refuse inexact i64.
    let mut f_cell = frame.clone();
    assert!(matches!(
        f_cell.check_writes(vec![crate::CellWrite { col: 0, rows: vec![0], values: Column::i64(vec![inexact]) }]),
        Err(VolasError::DType(_)),
    ));
    let mut f_append = frame.clone();
    let incoming = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![inexact])], None).unwrap();
    assert!(matches!(f_append.append(&incoming), Err(VolasError::DType(_))));
    let mut f_replace = frame.clone();
    assert!(matches!(f_replace.replace_last_row(&incoming, 0), Err(VolasError::DType(_))));
    let mut f_fold = frame.clone();
    let ops = [(0, 0, crate::CombineOp::Sum)];
    let mut fold = seed_fold(&f_fold, 2, &ops);
    let delta = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![(1_i64 << 53) - 2])], None).unwrap();
    assert!(matches!(
        f_fold.check_forming_fold(2, &delta, 0, &ops, Default::default(), &mut fold).unwrap().land(),
        Err(VolasError::DType(_)),
    ));
    let mut probe = frame.forming_fold_probe().unwrap();
    let ops = [(0, 0, crate::CombineOp::Sum)];
    let mut fold = seed_fold(&probe, 0, &ops);
    assert!(matches!(
        probe.check_forming_fold(0, &delta, 0, &ops, Default::default(), &mut fold).unwrap().land(),
        Err(VolasError::DType(_)),
    ));

    // Promoting a state pending checkpoint clears the raw-checkpoint guard; promoting a raw pending enables it.
    let mut f_promote = frame.clone();
    f_promote.set_computed_pending("ema", Some(state_at(&f_promote, "ema", 1, vec![1.0]))).unwrap();
    assert!(f_promote.promote_computed_pending("ema", 1));
    assert!(f_promote.append(&incoming).is_ok());
    f_promote.set_computed_pending("ema", Some(Checkpoint::with_raw(binding(&f_promote, "ema", 0, 1),
        vec![("x".into(), Column::f64(vec![1.0, 2.0]))],
    ).unwrap())).unwrap();
    assert!(f_promote.promote_computed_pending("ema", 1));
    assert!(matches!(f_promote.append(&incoming), Err(VolasError::DType(_))));

    // Restarting history from row 0 on a non-zero-origin frame clears its raw checkpoint guard.
    let mut shifted_seed = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2, 3])], None)
        .unwrap()
        .with_origin(2)
        .unwrap();
    shifted_seed.set_computed_column("ema", Column::f64(vec![f64::NAN; 3]), std::sync::Arc::new(()), reach, std::sync::Arc::from("ema"), Default::default()).unwrap();
    let mut sc = shifted_seed.continuation().unwrap();
    sc.source_history.spans[0].rows.start = 0;
    sc.computed[0].since = 0;
    sc.computed[0].checkpoint = Some(Checkpoint::with_raw(restored_binding(&sc.source_history, &sc.computed[0], 1), vec![("x".into(), Column::f64(vec![1.0, 2.0]))]).unwrap());
    let mut shifted = DataFrame::new(shifted_seed.names().to_vec(), shifted_seed.columns().to_vec(), None)
        .unwrap()
        .with_continuation(sc, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true)
        .unwrap();
    assert!(matches!(shifted.append(&incoming), Err(VolasError::DType(_))));
    shifted.update_computed_tail("ema", 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
    assert!(shifted.append(&incoming).is_ok());
}

#[test]
fn raw_checkpoint_maintenance_scales_linearly_across_compaction_and_updates() {
    let reach = Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried };
    let build_cached = |count: usize, origin: usize, height: usize| {
        let mut names = Vec::with_capacity(count + 1);
        let mut cols = Vec::with_capacity(count + 1);
        names.push("x".into());
        cols.push(Column::i64((0..height as i64).collect()));
        for i in 0..count {
            names.push(format!("c{i}"));
            cols.push(Column::f64(vec![1.0; height]));
        }
        let mut df = DataFrame::new(names, cols, None).unwrap().with_origin(origin).unwrap();
        for i in 0..count {
            df.set_computed(&format!("c{i}"), std::sync::Arc::new(()), reach).unwrap();
        }
        df
    };
    let take_checks = || super::history::RAW_CHECKPOINT_CHECKS.with(|c| c.replace(0));

    for count in [8usize, 16, 32] {
        let (loop_limit, compact_limit) = (2 * count, 3 * count);
        // 1. Compaction promoting pending state checkpoints (live EMA path).
        let mut df = build_cached(count, 0, 6);
        for i in 0..count {
            let name = format!("c{i}");
            df.set_computed_checkpoint(&name, Ok(state_at(&df, &name, 1, vec![1.0]))).unwrap();
            df.set_computed_pending(&name, Some(state_at(&df, &name, 2, vec![2.0]))).unwrap();
        }
        take_checks();
        for i in 0..count {
            assert!(df.promote_computed_pending(&format!("c{i}"), 2));
        }
        let promote_checks = take_checks();
        assert!(
            promote_checks <= loop_limit,
            "promote loop for {count} columns evaluated has_raw_rows {promote_checks} times (limit {loop_limit})",
        );
        df.compact_tail(3, &NoReplay).unwrap();
        let compact_checks = promote_checks + take_checks();
        assert!(
            compact_checks <= compact_limit,
            "compaction with pending promotion for {count} columns evaluated has_raw_rows {compact_checks} times (limit {compact_limit})",
        );

        // 2. Compaction replacing existing state checkpoints via set_computed_checkpoint.
        let mut df_set = build_cached(count, 0, 6);
        for i in 0..count {
            df_set.set_computed_checkpoint(&format!("c{i}"), Ok(state_at(&df_set, &format!("c{i}"), 1, vec![1.0]))).unwrap();
        }
        take_checks();
        for i in 0..count {
            df_set.set_computed_checkpoint(&format!("c{i}"), Ok(state_at(&df_set, &format!("c{i}"), 2, vec![2.0]))).unwrap();
        }
        let replace_checks = take_checks();
        assert!(
            replace_checks <= loop_limit,
            "set_computed_checkpoint replacement loop for {count} columns evaluated has_raw_rows {replace_checks} times (limit {loop_limit})",
        );
        df_set.compact_tail(3, &NoReplay).unwrap();
        let set_compact_checks = replace_checks + take_checks();
        assert!(
            set_compact_checks <= compact_limit,
            "compaction with set_computed_checkpoint for {count} columns evaluated has_raw_rows {set_compact_checks} times (limit {compact_limit})",
        );

        // 3. Initial checkpointing from None across all carried columns (checkpoint_carried_states path).
        let mut df_init = build_cached(count, 0, 6);
        take_checks();
        for i in 0..count {
            df_init.set_computed_checkpoint(&format!("c{i}"), Ok(state_at(&df_init, &format!("c{i}"), 2, vec![2.0]))).unwrap();
        }
        let init_checks = take_checks();
        assert!(
            init_checks <= count,
            "initial checkpoint loop for {count} columns evaluated has_raw_rows {init_checks} times (limit {count})",
        );

        // 4. Restarting one column's history from row 0 on a non-zero-origin frame clears its raw
        // checkpoint in O(1) without rescanning the other state-checkpointed columns.
        let shifted_seed = build_cached(count + 1, 2, 3);
        let mut carried = shifted_seed.continuation().unwrap();
        carried.source_history.spans[0].rows.start = 0;
        for meta in &mut carried.computed {
            meta.since = 0;
            meta.checkpoint = Some(Checkpoint::with_state(restored_binding(&carried.source_history, meta, 1), vec![1.0].try_into().unwrap()).unwrap());
        }
        carried.computed[count].checkpoint = Some(Checkpoint::with_raw(restored_binding(&carried.source_history, &carried.computed[count], 1), vec![("x".into(), Column::f64(vec![1.0, 2.0]))],
        ).unwrap());
        let raw_name = format!("c{count}");
        let mut shifted = DataFrame::new(shifted_seed.names().to_vec(), shifted_seed.columns().to_vec(), None)
            .unwrap()
            .with_continuation(carried, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true)
            .unwrap();
        take_checks();
        shifted.update_computed_tail(&raw_name, 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
        let restart_checks = take_checks();
        assert!(
            restart_checks <= 1,
            "restarting one column alongside {count} state checkpoints evaluated has_raw_rows {restart_checks} times (limit 1)",
        );

        // 5. Removing or overwriting one cached column adjusts raw count in O(1) without rescanning.
        let mut df_inv = build_cached(count + 1, 0, 3);
        for i in 0..count {
            df_inv.set_computed_checkpoint(&format!("c{i}"), Ok(state_at(&df_inv, &format!("c{i}"), 1, vec![1.0]))).unwrap();
        }
        df_inv.set_computed_checkpoint(&raw_name, Ok(Checkpoint::with_raw(binding(&df_inv, &raw_name, 0, 1),
            vec![("x".into(), Column::f64(vec![1.0, 2.0]))],
        ).unwrap())).unwrap();
        let mut df_inv = df_inv.rows(2, 3, &NoReplay).unwrap();
        let mut df_col = df_inv.clone();
        let mut df_rec = df_inv.clone();

        take_checks();
        df_inv.invalidate_computed_on_write(&raw_name).unwrap();
        let inv_checks = take_checks();
        assert!(
            inv_checks <= 1,
            "invalidate_computed_on_write alongside {count} state checkpoints evaluated has_raw_rows {inv_checks} times (limit 1)",
        );

        take_checks();
        df_col.set_column(&raw_name, Column::f64(vec![9.0])).unwrap();
        let col_checks = take_checks();
        assert!(
            col_checks <= 1,
            "set_column alongside {count} state checkpoints evaluated has_raw_rows {col_checks} times (limit 1)",
        );

        take_checks();
        df_rec.set_computed(&raw_name, std::sync::Arc::new(()), reach).unwrap();
        let rec_checks = take_checks();
        assert!(
            rec_checks <= 1,
            "set_computed overwrite alongside {count} state checkpoints evaluated has_raw_rows {rec_checks} times (limit 1)",
        );
    }
}

#[test]
fn raw_checkpoint_count_tracks_every_transition_removal_copy_and_restore() {
    let inexact = (1_i64 << 53) + 1;
    let incoming = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![inexact])], None).unwrap();
    let reach = Reach { lookback: 9, resume: 10, continuation: 9, history: History::Carried };
    let raw_cp = |frame: &DataFrame, name: &str| Checkpoint::with_raw(binding(frame, name, 0, 1), vec![("x".into(), Column::f64(vec![1.0, 2.0]))]).unwrap();
    let state_cp = |frame: &DataFrame, name: &str| state_at(frame, name, 1, vec![1.0]);
    let guarded = |frame: &DataFrame| matches!(frame.clone().append(&incoming), Err(VolasError::DType(_)));

    let mut df = DataFrame::new(
        vec!["x".into(), "a".into(), "b".into(), "s".into()],
        vec![Column::i64(vec![1, 2, 3]), Column::f64(vec![0.0; 3]), Column::f64(vec![0.0; 3]), Column::f64(vec![0.0; 3])],
        None,
    ).unwrap();
    for name in ["a", "b", "s"] {
        df.set_computed(name, std::sync::Arc::new(()), reach).unwrap();
    }
    df.set_computed_checkpoint("s", Ok(state_cp(&df, "s"))).unwrap();
    assert!(!guarded(&df));

    // State -> raw (0 -> 1), pending state -> raw (1 -> 2), raw -> raw (2 -> 2).
    df.set_computed_checkpoint("a", Ok(raw_cp(&df, "a"))).unwrap();
    assert!(guarded(&df));
    df.set_computed_pending("b", Some(raw_cp(&df, "b"))).unwrap();
    assert!(df.promote_computed_pending("b", 1));
    assert!(guarded(&df));
    df.set_computed_checkpoint("a", Ok(raw_cp(&df, "a"))).unwrap();
    assert!(guarded(&df));

    // Raw -> state on one column leaves the second raw checkpoint active (2 -> 1).
    df.set_computed_checkpoint("a", Ok(state_cp(&df, "a"))).unwrap();
    assert!(guarded(&df));
    // Clearing the last raw checkpoint via Err(None) or Err(Some) lifts the guard (1 -> 0).
    let mut cleared_none = df.clone();
    cleared_none.set_computed_checkpoint("b", Err(None)).unwrap();
    assert!(!guarded(&cleared_none));
    let mut cleared_err = df.clone();
    cleared_err.set_computed_checkpoint("b", Err(Some(VolasError::Value("lost".into())))).unwrap();
    assert!(!guarded(&cleared_err));
    // Original frame is unaffected by clearing the clones.
    assert!(guarded(&df));

    // Re-enable raw on "a" (now count = 2 across "a" and "b").
    df.set_computed_checkpoint("a", Ok(raw_cp(&df, "a"))).unwrap();

    // Clone, forming_fold_probe, and continuation round-trip all preserve the exact count.
    let delta = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![(1_i64 << 53) - 2])], None).unwrap();
    let mut probe = df.forming_fold_probe().unwrap();
    let ops = [(0, 0, crate::CombineOp::Sum)];
    let mut fold = seed_fold(&probe, 0, &ops);
    assert!(matches!(
        probe.check_forming_fold(0, &delta, 0, &ops, Default::default(), &mut fold).unwrap().land(),
        Err(VolasError::DType(_)),
    ));
    let carried = df.continuation().unwrap();
    let restored = DataFrame::new(df.names().to_vec(), df.columns().to_vec(), None)
        .unwrap()
        .with_continuation(carried, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true)
        .unwrap();
    assert!(guarded(&restored));

    // drop_columns: dropping state column or one of two raw columns keeps guard; dropping the last lifts it.
    let drop_s = df.drop_columns(&["s".into()], |_, _| true).unwrap();
    assert!(guarded(&drop_s));
    let drop_a = drop_s.drop_columns(&["a".into()], |_, _| true).unwrap();
    assert!(guarded(&drop_a));
    let drop_b = drop_a.drop_columns(&["b".into()], |_, _| true).unwrap();
    assert!(!guarded(&drop_b));

    // Remove cache roles from a retained tail. The other checkpoint still proves
    // the original prefix, which ends before the visible schema mutation.
    let tail = df.rows(2, 3, &NoReplay).unwrap();
    let mut f_inv = tail.clone();
    f_inv.invalidate_computed_on_write("a").unwrap();
    assert!(guarded(&f_inv));
    f_inv.invalidate_computed_on_write("b").unwrap();
    assert!(!guarded(&f_inv));

    let mut f_col = tail.clone();
    f_col.set_column("a", Column::f64(vec![1.0])).unwrap();
    assert!(guarded(&f_col));
    f_col.set_column("b", Column::f64(vec![1.0])).unwrap();
    assert!(!guarded(&f_col));

    let mut f_cell = tail.clone();
    f_cell.write_one(1, &[0], &Column::f64(vec![5.0])).unwrap();
    assert!(guarded(&f_cell));
    f_cell.write_one(2, &[0], &Column::f64(vec![5.0])).unwrap();
    assert!(!guarded(&f_cell));

    let mut f_rec = tail.clone();
    f_rec.set_computed("a", std::sync::Arc::new(()), reach).unwrap();
    assert!(guarded(&f_rec));
    f_rec.set_computed("b", std::sync::Arc::new(()), reach).unwrap();
    assert!(!guarded(&f_rec));

    // Restarting history from row 0 on two raw columns lifts guard only after the second restarts.
    let mut shifted_seed = DataFrame::new(
        vec!["x".into(), "a".into(), "b".into()],
        vec![Column::i64(vec![1, 2, 3]), Column::f64(vec![0.0; 3]), Column::f64(vec![0.0; 3])],
        None,
    ).unwrap().with_origin(2).unwrap();
    shifted_seed.set_computed("a", std::sync::Arc::new(()), reach).unwrap();
    shifted_seed.set_computed("b", std::sync::Arc::new(()), reach).unwrap();
    let mut sc = shifted_seed.continuation().unwrap();
    sc.source_history.spans[0].rows.start = 0;
    for meta in &mut sc.computed {
        meta.since = 0;
        meta.checkpoint = Some(Checkpoint::with_raw(restored_binding(&sc.source_history, meta, 1), vec![("x".into(), Column::f64(vec![1.0, 2.0]))]).unwrap());
    }
    let mut shifted = DataFrame::new(shifted_seed.names().to_vec(), shifted_seed.columns().to_vec(), None)
        .unwrap()
        .with_continuation(sc, |_| Ok((std::sync::Arc::new(()), reach)), |_, _| true)
        .unwrap();
    assert!(guarded(&shifted));
    shifted.update_computed_tail("a", 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
    assert!(guarded(&shifted));
    shifted.update_computed_tail("b", 0, &Column::f64(vec![1.0, 2.0, 3.0])).unwrap();
    assert!(!guarded(&shifted));
}

#[test]
fn replay_memory_error_propagates_out_of_derived_frame_and_compaction() {
    struct MemoryFailReplay;
    impl Replay for MemoryFailReplay {
        fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> crate::Result<Option<Checkpoint>> {
            Err(crate::VolasError::Memory("oom boundary".into()))
        }
        fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> crate::Result<Option<crate::CarriedStates>> {
            Err(crate::VolasError::Memory("oom continuation".into()))
        }
    }

    let n = crate::dataframe::ANCHOR_SPACING + 5;
    let reach = Reach { lookback: 2, resume: 0, continuation: 2, history: History::Carried };
    let mut frame = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..n).map(|i| i as f64).collect())],
        None,
    ).unwrap();
    frame.set_computed_column("ema", Column::f64(vec![1.0; n]), std::sync::Arc::new(()), reach, std::sync::Arc::from("ema"), Default::default()).unwrap();

    // Past ANCHOR_SPACING without anchors, derived selection and compaction call Replay::boundary.
    let err = frame.rows(crate::dataframe::ANCHOR_SPACING + 1, n, &MemoryFailReplay).unwrap_err();
    assert!(matches!(&err, crate::VolasError::Memory(msg) if msg == "oom boundary"), "{err}");

    let mut compacting = frame.clone();
    let err = compacting.compact_tail(4, &MemoryFailReplay).unwrap_err();
    assert!(matches!(&err, crate::VolasError::Memory(msg) if msg == "oom boundary"), "{err}");

    let err = MemoryFailReplay.continuation(&frame, "ema", n).unwrap_err();
    assert!(matches!(&err, crate::VolasError::Memory(msg) if msg == "oom continuation"), "{err}");
}
