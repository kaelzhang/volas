fn retained_point(
    frame: &super::LiveFrame, name: &str, at: usize, keep_from: usize, budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<Option<super::Checkpoint>> {
    budget.transient(|scope| {
        frame.admit_current_in(scope)?;
        Ok(super::stage_checkpoint_for_retention_in(frame, name, at, keep_from, scope)?
            .map(|(point, _)| point))
    })
}

#[cfg(test)]
mod cache_policy_tests {
    use super::super::*;
    use crate::checkpoint_fixtures::with_origin;
    use volas_core::Column;

    fn closes(n: usize, origin: usize) -> LiveFrame {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64((0..n).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect::<Vec<_>>())], None).unwrap();
        with_origin(df, origin)
    }
    fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }

    #[test]
    fn finite_cache_does_not_request_anchors_or_lose_terminal_states() {
        let source = closes(1600, 0);
        for text in ["ma:20", "close>ma:20", "ma:20@(roc:2)"] {
            let node = crate::parse(text).unwrap();
            let (_, cached_state, cached_before, cached_anchors) = crate::session_fixtures::execute_for_cache(source.frame(), &node, Default::default()).unwrap();
            assert!(cached_anchors.is_empty(), "finite cache: {text}");
            let (_, state, before, anchors) = crate::owner_cases::PeriodicCapture::new(source.frame(), &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
            assert_eq!(anchors.len(), 3, "explicit anchor request: {text}");
            assert_eq!(cached_state.as_deref().map(bits), state.as_deref().map(bits));
            assert_eq!(cached_before.as_deref().map(bits), before.as_deref().map(bits));
        }
    }

    #[test]
    fn finite_cached_tail_resumes_without_periodic_anchors() {
        for origin in [0, 17] {
            let source = closes(1700, origin);
            for text in ["ma:20", "close>ma:20", "ma:20@(roc:2)"] {
                let node = crate::parse(text).unwrap();
                let mut cached = with_origin(source.frame().slice_data(0, 1600).unwrap(), origin);
                crate::frame_runtime::PreparedCache::prepare_in(&cached, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
                    .unwrap().publish_in(&mut cached, &mut volas_core::MemoryBudget::host_default()).unwrap();
                assert!(cached.computed_anchors_ref(text).unwrap().nearest(usize::MAX).is_none());
                let mut part = cached
                    .slice_rows(600, 1600, &mut volas_core::MemoryBudget::host_default())
                    .unwrap();
                let carried = crate::exec::checkpoint_cached(
                    &part,
                    text,
                    &mut volas_core::MemoryBudget::host_default(),
                )
                .unwrap()
                .unwrap();
                let rows = DataFrame::new(vec!["close".into()], vec![source.frame().column("close").unwrap().slice(1600, 1700).unwrap()], None).unwrap();
                part.append_rows(&rows, &mut volas_core::MemoryBudget::host_default())
                    .unwrap();
                let mut budget = volas_core::MemoryBudget::host_default();
                let ws = budget.workspace("test");
                let (tail, next) = crate::exec_resume::resume::execute_resume_in(Frame::live(&part, &ws), &node, &carried, 1000..part.height(), origin,
                    &mut budget).unwrap().unwrap();
                let expected = crate::execute(source.frame(), &node, Default::default()).unwrap().to_f64_vec().unwrap();
                assert_eq!(bits(&tail.to_f64_vec().unwrap()), bits(&expected[1600..]), "{text}, origin{origin}");
                let ws = DirectiveExecPlan::execution(source.frame(), &node, 1700, Default::default(), ExecMode::WithStates).unwrap();
                assert_eq!(bits(next.state.as_deref().unwrap()), bits(&crate::exec_resume::initial_state::initial_state_in(Frame::live(&source, &ws), &node, 1700).unwrap().unwrap()), "state {text}, origin{origin}");
            }
        }
    }

    #[test]
    fn recursive_cache_keeps_finite_child_snapshots_at_every_requested_row() {
        for origin in [0, 17] {
            for gap in [None, Some(19), Some(79)] {
                let valid = |i| !gap.is_some_and(|gap| i % gap == 0 || (490..530).contains(&i));
                let close = (0..1600).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
                let mask = volas_core::Validity::from_valid_iter(1600, (0..1600).map(valid)).unwrap();
                let raw = DataFrame::new(vec!["close".into()], vec![Column::f64_with(close, mask).unwrap()], None).unwrap();
                let source = with_origin(raw, origin);
                for text in ["ema:5@(ma:20)", "ema:5@(close>ma:20)"] {
                    let node = crate::parse(text).unwrap();
                    let mut live = source
                        .try_clone(&mut volas_core::MemoryBudget::host_default())
                        .unwrap();
                    crate::frame_runtime::PreparedCache::prepare_in(&live, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
                        .unwrap().publish_in(&mut live, &mut volas_core::MemoryBudget::host_default()).unwrap();
                    // The typed pipeline snapshots its cursor even while a stage warms up.
                    let ends: Vec<_> = (512 - origin % 512..1600).step_by(512).collect();
                    let anchors = live.computed_anchors_ref(text).unwrap();
                    let mut found = Vec::new();
                    let mut budget = volas_core::MemoryBudget::host_default();
                    let ws = budget.workspace("test");
                    for &end in &ends {
                        let at = origin + end - 1;
                        let cp = anchors.nearest(at).unwrap();
                        assert_eq!(cp.at, at, "{text}");
                        let cp_ws = DirectiveExecPlan::execution(source.frame(), &node, cp.at + 1 - origin, Default::default(), ExecMode::WithStates).unwrap();
                        let prefix = crate::exec_resume::initial_state::initial_state_in(Frame::live(&source, &cp_ws), &node, cp.at + 1 - origin).unwrap().unwrap();
                        assert_eq!(bits(cp.state.as_ref().unwrap()), bits(&prefix), "{text}, origin{origin}, gap{gap:?}, at{}", cp.at);
                        found.push(cp.at + 1 - origin);
                    }
                    assert_eq!(found, ends, "{text}");
                    let explicit = crate::exec_resume::execute_for_live_cache_in(Frame::live(&source, &ws), &node, 0,
                        &mut budget,
                    ).unwrap();
                    assert_eq!(bits(&live.frame().column(text).unwrap().to_f64_vec().unwrap()), bits(&explicit.0.to_f64_vec().unwrap()));
                    let carried = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed.remove(0);
                    assert_eq!(carried.state.as_ref().map(|s| bits(&s.words)), explicit.1.as_ref().map(|s| bits(&s.snapshot(0, &mut volas_core::MemoryBudget::host_default()).unwrap())));
                    assert_eq!(carried.state_before_last.as_ref().map(|s| bits(&s.words)), explicit.2.as_ref().map(|s| bits(&s.snapshot(0, &mut volas_core::MemoryBudget::host_default()).unwrap())));
                }
            }
        }
    }

    #[test]
    fn cached_mavp_anchors_keep_their_borrowed_input_across_nested_slices() {
        let text = "mavp:2,16,1@close,p";
        let node = crate::parse(text).unwrap();
        let mut source = closes(1600, 17);
        source.assign_column_with_tf("p", Column::f64(vec![3.0; 1600]), None, &mut volas_core::MemoryBudget::host_default()).unwrap();
        crate::frame_runtime::PreparedCache::prepare_in(&source, &node, text, 0, Default::default(), &mut volas_core::MemoryBudget::host_default())
            .unwrap().publish_in(&mut source, &mut volas_core::MemoryBudget::host_default()).unwrap();

        let anchor = source.computed_anchors_ref(text).unwrap().nearest(1100).unwrap();
        assert_eq!(anchor.at, 1023);
        let directive = source.computed_directive(text).unwrap();
        assert_eq!(checkpoint_raw_start(directive, &anchor).unwrap(), Some(17));

        let sliced = source
            .slice_rows(1083, 1550, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(sliced.computed_checkpoint(text).unwrap().at, 1023);
        assert_eq!(sliced.origin() - sliced.lead_rows(), 17);
        let nested = sliced
            .slice_rows(40, 420, &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert_eq!(nested.computed_checkpoint(text).unwrap().at, 1023);
        assert_eq!(nested.origin() - nested.lead_rows(), 17);

        let sealed = super::retained_point(&nested, text, nested.origin() - 1, nested.origin(), &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
        assert_eq!(sealed.at + 1, nested.origin());
        assert_eq!(checkpoint_raw_start(directive, &sealed).unwrap(), None);
    }
}

#[cfg(test)]
mod checkpoint_sharing_tests {
    use super::super::*;
    use crate::checkpoint_fixtures::{binding, retained, with_origin};
    use volas_core::{Column, MemoryBudget, VolasError};

    fn checkpoint_at(frame: &LiveFrame, name: &str, at: usize) -> volas_core::Result<Option<Checkpoint>> {
        let Some(keep_from) = at.checked_add(1) else { return Ok(None); };
        checkpoint_for_retention(frame, name, at, keep_from)
    }

    fn states_at(frame: &LiveFrame, name: &str, end: usize) -> volas_core::Result<Option<CarriedStates>> {
        MemoryBudget::host_default().transient(|scope| {
            Ok(stage_states_at_in(frame, name, end, scope)?.map(|(states, _)| states))
        })
    }

    fn checkpoint_for_retention(
        frame: &LiveFrame,
        name: &str,
        at: usize,
        keep_from: usize,
    ) -> volas_core::Result<Option<Checkpoint>> {
        super::retained_point(frame, name, at, keep_from, &mut MemoryBudget::host_default())
    }

    #[test]
    fn a_retained_mavp_point_can_recover_an_endpoint_that_lost_its_raw_prefix() {
        let text = "mavp:2,16,1@,p";
        let node = crate::parse("mavp:2,16,1@close,p").unwrap();
        let full = DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::f64((0..241).map(|row| 100.0 + f64::from(row).sin()).collect()),
            Column::f64((0..241).map(|row| if row == 240 { 16.0 } else { 3.0 }).collect()),
        ], None).unwrap();
        let mut bounded = LiveFrame::new(full.slice_data(0, 240).unwrap()).unwrap();
        let options = volas_compute::IndicatorOptions::default();
        crate::frame_runtime::PreparedCache::prepare_in(&bounded, &node, text, 0, options, &mut volas_core::MemoryBudget::host_default())
            .unwrap().publish_in(&mut bounded, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let previous = bounded.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().computed.remove(0).state_before_last.unwrap();
        let point = Checkpoint::with_state_in(previous.binding, volas_compute::StateWords::from_vec_in(previous.words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        {
            let boundary = point;
            crate::live::active_boundary_fixtures::seed(&mut bounded, text, boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        let snapshot = bounded.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let restored = crate::bind_frame(&crate::parse(text).unwrap(),
            &|name| bounded.frame().has_column(name) && !bounded.is_computed(name)).unwrap();
        let reach = crate::lookback::reach(&restored);
        let plain = LiveFrame::new(DataFrame::new(bounded.frame().names().to_vec(), bounded.frame().columns().to_vec(), None).unwrap()).unwrap();
        let mut bounded = plain.with_continuation(snapshot, |_| Ok((restored.clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let sealed = checkpoint_for_retention(&bounded, text, 238, 205).unwrap().unwrap();
        {
            let boundary = sealed;
            crate::live::active_boundary_fixtures::seed(&mut bounded, text, boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        bounded.compact_to(35, &mut MemoryBudget::host_default()).unwrap();
        bounded
            .append_rows(&full.slice_data(240, 241).unwrap(), &mut MemoryBudget::host_default())
            .unwrap();

        let result = crate::frame_runtime::refresh_cached(&mut bounded, Some(text), Some(
            crate::frame_runtime::CacheWindow { visible_start: 16, retained_start: 1, capacity: 35,
            }), &mut MemoryBudget::host_default());
        result.1.unwrap();
        assert!(result.0);
        let expected = crate::execute(&full, &node, options).unwrap().slice(205, 241).unwrap();
        assert!(bounded.frame().column(text).unwrap().equals(&expected));
    }

    #[test]
    fn a_pending_mavp_checkpoint_can_seal_without_the_history_start_or_a_kept_point() {
        let text = "mavp:2,16,1@close,p";
        let node = crate::parse(text).unwrap();
        let full = DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::f64((0..640).map(|row| 100.0 + f64::from(row).sin()).collect()),
            Column::f64(vec![3.0; 640]),
        ], None).unwrap();
        let (values, _, _, mut anchors) = crate::owner_cases::PeriodicCapture::new(&full, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let anchor = anchors.pop().unwrap();
        assert_eq!(anchor.at, 511);
        let mut source = LiveFrame::new(full.clone()).unwrap();
        let anchor = Checkpoint::with_state_in(binding(&source, &node, 0, anchor.at + 1), anchor.state.unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let reach = crate::lookback::reach(&node);
        crate::checkpoint_fixtures::install_words(&mut source, text, &node, values, [None, None], Vec::new());
        {
            let boundary = anchor;
            crate::live::active_boundary_fixtures::seed(&mut source, text, boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        let pending = checkpoint_for_retention(&source, text, 511, 60).unwrap().unwrap();
        assert_eq!(checkpoint_raw_start(source.computed_directive(text).unwrap(), &pending).unwrap(), Some(60));

        let mut snapshot = source.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        snapshot.origin = 60;
        snapshot.computed[0].valid_rows -= 60;
        snapshot.computed[0].checkpoint = None;
        let rows = source.frame().slice_data(60, 640).unwrap();
        let rows = LiveFrame::new(DataFrame::new(rows.names().to_vec(), rows.columns().to_vec(), None).unwrap()).unwrap();
        let mut tail = rows.with_continuation(snapshot, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        crate::checkpoint_fixtures::publish_pending(&mut tail, text, pending, &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert_eq!(tail.computed_since(text), Some(0));
        assert!(tail.computed_checkpoint(text).is_none());
        assert!(tail.computed_pending_checkpoint(text, 511).is_some());

        let sealed = checkpoint_for_retention(&tail, text, 511, 100).unwrap().unwrap();
        assert_eq!(sealed.binding().covered, 0..512);
        assert_eq!(checkpoint_raw_start(tail.computed_directive(text).unwrap(), &sealed).unwrap(), Some(100));
        assert!(tail.computed_pending_checkpoint(text, 511).is_some());
    }

    #[test]
    fn a_wide_replay_declines_when_the_only_checkpoint_is_after_the_requested_row() {
        let text = "apo:2,100,8@(1)";
        let node = crate::parse(text).unwrap();
        let reach = crate::lookback::reach(&node);
        let full = LiveFrame::new(DataFrame::from_columns(vec![], vec![], 8).unwrap()).unwrap();
        let mut frame = retained(&full, 2);
        let point_binding = binding(&full, &node, 0, 5);
        crate::checkpoint_fixtures::install_words(&mut frame, text, &node, Column::f64(vec![f64::NAN; 6]), [None, None], Vec::new());
        let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(point_binding, Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap());
        let base = LiveFrame::new(DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap()).unwrap();
        let frame = base.with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        assert!(checkpoint_at(&frame, text, 3).unwrap().is_none());
    }

    #[test]
    fn nearest_replay_checkpoint_shares_its_existing_owner() {
        let mut frame = LiveFrame::new(DataFrame::new(vec!["close".into()],
            vec![Column::f64(vec![1.0; 1200])], None).unwrap()).unwrap();
        let node = crate::parse("ema:5").unwrap();
        let saved = crate::session_fixtures::capture(frame.frame(), &node, 512, Default::default()).unwrap().unwrap();
        let saved = Checkpoint::with_state_in(binding(&frame, &node, 0, 512), saved.state.unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        let values = Column::f64(vec![1.0; frame.height()]);
        crate::checkpoint_fixtures::install_words(&mut frame, "ema:5", &node, values, [None, None], Vec::new());
        {
            let boundary = saved;
            crate::live::active_boundary_fixtures::seed(&mut frame, "ema:5", boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        MemoryBudget::host_default().transient(|budget| -> volas_core::Result<()> {
            frame.admit_current_in(budget)?;
            let history = History::for_column(&frame, "ema:5").unwrap();
            let rows = history.rows_with_lead_in(budget)?;
            let history = history.over_rows(rows).unwrap();
            let ws = budget.workspace("test");
            let nearest = history.nearest_in(Frame::live(history.rows.as_ref(), &ws).with_proof(&frame), 600)?.unwrap();
            assert!(std::ptr::eq(&*nearest, frame.computed_checkpoint("ema:5").unwrap()));
            Ok(())
        }).unwrap();
        let at = checkpoint_at(&frame, "ema:5", 511).unwrap().unwrap();
        let saved = frame.computed_checkpoint("ema:5").unwrap();
        assert!(std::ptr::eq(at.state.as_deref().unwrap(), saved.state.as_deref().unwrap()));
    }

    /// A checkpoint is of a row the frame holds, or one of its lead's: one asked for past
    /// its last row (up to the last `usize`) is none, never a row count wrapped past it.
    #[test]
    fn a_checkpoint_past_the_frames_last_row_is_none() {
        let close: Vec<f64> = (0..40).map(|i| 100.0 + (i as f64 * 0.7).sin()).collect();
        for text in ["ema:5", "mavp:2,10,1@close,p"] {
            let source = DataFrame::new(vec!["close".into(), "p".into()],
                vec![volas_core::Column::f64(close.clone()), volas_core::Column::f64(vec![4.0; 40])], None).unwrap();
            let node = crate::parse(text).unwrap();
            let mut frame = LiveFrame::new(source).unwrap();
            frame.install_computed(text, (*node).clone(), Default::default(), &mut MemoryBudget::host_default()).unwrap();
            assert!(checkpoint_at(&frame, text, 30).unwrap().is_some(), "{text}");
            for at in [40, 41, usize::MAX - 1, usize::MAX] {
                assert!(checkpoint_at(&frame, text, at).unwrap().is_none(), "{text} at {at}");
            }
        }
    }

    #[test]
    fn raw_warmup_checkpoint_replays_states_and_anchors_through_replayer() {
        let text = "ema:3+wma:600+hhv:100@close";
        let node = crate::parse(text).unwrap();
        let full = LiveFrame::new(DataFrame::new(vec!["close".into()],
            vec![Column::f64((1..=1040).map(f64::from).collect())], None).unwrap()).unwrap();
        let mut frame = retained(&full, 550);
        let reach = crate::lookback::reach(&node);
        let point = crate::session_fixtures::raw_prefix(full.frame(), &node, 550, Default::default()).unwrap().unwrap();
        let point = Checkpoint::with_raw_in(binding(&full, &node, 0, 550), point.raw.into_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        crate::checkpoint_fixtures::install_words(&mut frame, text, &node, Column::f64(vec![f64::NAN; 490]), [None, None], Vec::new());
        let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
        carried.computed[0].checkpoint = Some(point);
        let base = LiveFrame::new(DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap()).unwrap();
        let frame = base.with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();

        let carried_states = states_at(&frame, text, 54).unwrap().unwrap();
        assert!(carried_states.last.as_ref().is_some_and(|s| !s.is_empty()) && carried_states.before_last.is_some());
        let anchor_pt = checkpoint_at(&frame, text, 1030).unwrap().unwrap();
        assert_eq!(anchor_pt.at, 1030);
        assert!(anchor_pt.state.is_some());

        // An invalid raw checkpoint (empty raw columns) declines cleanly.
        let mut bad = frame
            .try_clone(&mut volas_core::MemoryBudget::host_default())
            .unwrap();
        let point_binding = bad.computed_checkpoint(text).unwrap().binding().clone();
        {
            let boundary = Checkpoint::with_raw_in(point_binding, vec![], &mut volas_core::MemoryBudget::host_default()).unwrap();
            crate::live::active_boundary_fixtures::seed(&mut bad, text, boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        assert!(checkpoint_at(&bad, text, 603).unwrap().is_none());
    }

    #[test]
    fn oversized_raw_checkpoint_and_unbacked_frame_propagate_memory_error_through_replayer() {
        let host = volas_core::host_memory() as usize;
        let over_work = host / 24 + 16;

        let text = &format!("ema:{}@(1)", over_work + 8);
        let node = crate::parse(text).unwrap();
        let reach = crate::lookback::reach(&node);
        let full = LiveFrame::new(DataFrame::from_columns(vec![], vec![], over_work + 1).unwrap()).unwrap();
        let mut frame = retained(&full, over_work);
        let point_binding = binding(&full, &node, 0, over_work);
        crate::checkpoint_fixtures::install_words(&mut frame, text, &node, Column::f64(vec![1.0]), [None, None], Vec::new());
        let mut carried = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        carried.computed[0].since = 0;
        carried.source_history = full.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw_in(point_binding, vec![], &mut volas_core::MemoryBudget::host_default()).unwrap());
        let plain = LiveFrame::new(DataFrame::new(frame.frame().names().to_vec(), frame.frame().columns().to_vec(), None).unwrap()).unwrap();
        let frame = plain.with_continuation(carried, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()).unwrap();

        assert!(matches!(states_at(&frame, text, 1), Err(VolasError::Memory(_))));
        assert!(matches!(checkpoint_at(&frame, text, over_work), Err(VolasError::Memory(_))));
        assert!(matches!(checkpoint_for_retention(&frame, text, frame.origin(), frame.origin() + 1), Err(VolasError::Memory(_))));

        // Unbacked zero-column frame starting at history row 0 refuses deferred checkpoint
        // sealing and live state recovery before allocating.
        let deferred = "mavp:2,3,1@(1),(2)";
        let dnode = crate::parse(deferred).unwrap();
        let huge = LiveFrame::new(DataFrame::from_columns(vec![], vec![], over_work).unwrap()).unwrap();
        let mut tiny = LiveFrame::new(DataFrame::from_columns(vec![], vec![], 1).unwrap()).unwrap();
        crate::checkpoint_fixtures::install_words(&mut tiny, deferred, &dnode, Column::f64(vec![1.0]), [None, None], Vec::new());
        let anchors = tiny.computed_anchors_ref(deferred).unwrap();
        let history = History { node: &dnode, name: deferred, frame: &huge, since: 0, anchors, options: Default::default() };
        let mut budget = volas_core::MemoryBudget::host_default();
        let rows = history.rows_with_lead_in(&mut budget).unwrap();
        let ready = history.over_rows(rows).unwrap();
        let ws = budget.workspace("test");
        assert!(matches!(crate::exec_resume::initial_state::capture_prefix(
            Frame::live(ready.rows.as_ref(), &ws).with_options(ready.history.options), &dnode, over_work,
        ), Err(VolasError::Memory(_))));
        assert!(matches!(ready.at(over_work - 1), Err(VolasError::Memory(_))));

        // Semantic decline paths in over_lead and live_at return Ok(None).
        let mut dropped = with_origin(
            DataFrame::from_columns(vec![], vec![], 1).unwrap(),
            10,
        );
        crate::checkpoint_fixtures::install_words(&mut dropped, text, &node, Column::f64(vec![1.0]), [None, None], Vec::new());
        let mut carried_drop = dropped.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        carried_drop.computed[0].since = 0;
        let dropped = LiveFrame::new(DataFrame::new(dropped.frame().names().to_vec(), dropped.frame().columns().to_vec(), None)
            .unwrap()).unwrap()
            .with_continuation(carried_drop, |_| Ok(((*node).clone(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
            .unwrap();
        assert!(checkpoint_at(&dropped, text, 10).unwrap().is_none());

        let dep_text = "obv@close,p";
        let dep_node = crate::parse(dep_text).unwrap();
        let mut missing_col = LiveFrame::new(DataFrame::new(
            vec!["close".into(), dep_text.into()],
            vec![volas_core::Column::f64(vec![1.0, 2.0]), volas_core::Column::f64(vec![f64::NAN; 2])],
            None,
        ).unwrap()).unwrap();
        let complete = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(vec![1.0, 2.0]), Column::f64(vec![2.0, 2.0])],
            None,
        ).unwrap();
        let mut complete = LiveFrame::new(complete).unwrap();
        crate::checkpoint_fixtures::install_words(
            &mut complete, dep_text, &dep_node, Column::f64(vec![f64::NAN; 2]), [None, None], Vec::new(),
        );
        missing_col.computed = complete.computed.iter()
            .map(|(name, meta)| (name.clone(), meta.clone()))
            .collect();
        assert!(matches!(states_at(&missing_col, dep_text, 2), Err(VolasError::Directive(message)) if message.contains(r#""p""#)));
        let point_binding = complete.checkpoint_binding(complete.computed_binding_key(dep_text).unwrap().into(), Default::default(), 0, 1).unwrap();
        {
            let boundary = Checkpoint::with_state_in(point_binding, volas_compute::StateWords::from_vec_in(vec![1.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            crate::live::active_boundary_fixtures::seed(&mut complete, dep_text, boundary, &mut volas_core::MemoryBudget::host_default())
        }.unwrap();
        missing_col.computed = std::mem::take(&mut complete.computed);
        assert!(matches!(states_at(&missing_col, dep_text, 2), Err(VolasError::Directive(message)) if message.contains(r#""p""#)));
    }
}

mod covered_mavp_tests {
    use crate::live::LiveFrame;
    use volas_core::{Column, DataFrame, MemoryBudget, VolasError};

    #[test]
    fn covered_mavp_releases_displaced_prices_after_every_period_is_ready() {
        let name = "mavp:2,4,1@close,p";
        let data = |rows| DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![
                Column::f64(vec![12.0; rows]),
                Column::f64((0..rows).map(|i| (2 + i % 3) as f64).collect()),
            ],
            None,
        ).unwrap();
        let mut widths = Vec::new();
        for rows in [64, 2048] {
            let mut budget = MemoryBudget::with_cap(Some(4 << 20));
            let mut live = LiveFrame::new(data(rows)).unwrap();
            let node = crate::bind_live_frame(&live, &crate::parse(name).unwrap()).unwrap();
            live.install_computed(name, node, Default::default(), &mut budget).unwrap();
            let point = super::retained_point(&live, name, rows - 3, rows - 2, &mut budget).unwrap().unwrap();
            assert_eq!(point.raw_rows, 0);
            widths.push(point.state.as_ref().unwrap().len());
            let mut tail = live.slice_rows(rows - 2, rows, &mut budget).unwrap();
            tail.append_rows(&data(3), &mut budget).unwrap();
            tail.refresh_cached(Some(name), &mut budget).unwrap();
            let values = tail.frame().column(name).unwrap();
            assert_eq!(values.as_f64().unwrap(), &[12.0; 5]);
            assert_eq!(values.null_count(), 0);
        }
        assert_eq!(widths[0], widths[1]);
    }

    #[test]
    fn dormant_finite_mavp_period_restarts_from_its_trailing_window() {
        let name = "mavp:2,4,0@close,p";
        let data = |values, selectors| {
            DataFrame::new(
                vec!["close".into(), "p".into()],
                vec![Column::f64(values), Column::f64(selectors)],
                None,
            ).unwrap()
        };
        let mut budget = MemoryBudget::with_cap(Some(4 << 20));
        let mut live = LiveFrame::new(data((1..=70).map(f64::from).collect(), vec![2.0; 70])).unwrap();
        let node = crate::bind_live_frame(&live, &crate::parse(name).unwrap()).unwrap();
        live.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
        let mut live = live.slice_rows(69, 70, &mut budget).unwrap();
        live.append_rows(&data(vec![71.0], vec![4.0]), &mut budget).unwrap();

        let before = budget.transient(|scope| live.continuation(scope)).unwrap();
        let committed = budget.committed();
        let mut refused = MemoryBudget::with_cap(Some(0));
        assert!(matches!(live.refresh_cached(Some(name), &mut refused), Err(VolasError::Memory(_))));
        assert_eq!(refused.committed(), 0);
        assert_eq!(budget.committed(), committed);
        assert_eq!(budget.transient(|scope| live.continuation(scope)).unwrap(), before);

        live.refresh_cached(Some(name), &mut budget).unwrap();
        let values = live.frame().column(name).unwrap();
        assert_eq!(values.as_f64().unwrap(), &[69.5, 69.5]);
        assert_eq!(values.null_count(), 0);
    }

    #[test]
    fn finite_mavp_replay_matches_the_selected_weights_after_a_head_cut() {
        let data = |start: usize, end: usize| DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![
                Column::f64((start..end).map(|row| row as f64).collect()),
                Column::f64((start..end).map(|row| (2 + row % 4) as f64).collect()),
            ],
            None,
        ).unwrap();
        for matype in [0, 2, 5] {
            let name = format!("mavp:2,5,{matype}@close,p");
            let mut budget = MemoryBudget::with_cap(Some(2 << 20));
            let mut parent = LiveFrame::new(data(0, 96)).unwrap();
            let node = crate::bind_live_frame(&parent, &crate::parse(&name).unwrap()).unwrap();
            parent.install_computed(&name, node, Default::default(), &mut budget).unwrap();
            let mut live = parent.slice_rows(90, 96, &mut budget).unwrap();
            live.append_rows(&data(96, 114), &mut budget).unwrap();
            live.refresh_cached(Some(&name), &mut budget).unwrap();
            let col = live.frame().column(&name).unwrap();
            for row in 90..114 {
                let output = row - live.origin();
                let period = (2 + row % 4) as f64;
                let distance = (period - 1.0) / if matype == 2 { 3.0 } else { 2.0 };
                let expected = row as f64 - distance;
                assert!(col.is_valid(output));
                assert!((col.get_f64(output) - expected).abs() < 1e-12, "{name} at {row}");
            }
        }
    }
}

#[test]
fn unanchored_staging_declines_a_span_beyond_the_anchor_interval() {
    use super::{stage_states_at_in, LiveFrame};
    use crate::live::ANCHOR_SPACING;
    use volas_core::{Column, DataFrame, MemoryBudget};

    let len = 2 * ANCHOR_SPACING;
    let raw = DataFrame::new(vec!["close".into()], vec![Column::f64(
        (0..len).map(|row| 100.0 + (row as f64 * 0.7).sin()).collect(),
    )], None).unwrap();
    let mut frame = LiveFrame::new(raw.clone()).unwrap();
    let mut budget = MemoryBudget::host_default();
    let text = "ema:5";
    let node = crate::bind_live_frame(&frame, &crate::parse(text).unwrap()).unwrap();
    let values = crate::execute(&raw, &node, Default::default()).unwrap();
    {
        let values = values;
        let budget = &mut budget;
        frame.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in(text, values, 0, scope)
        }).and_then(|(candidate, ())| frame.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    let reach = crate::lookback::reach(&node);
    let position = frame.frame().column_pos(text).unwrap();
    frame.replace_column_role(
        position, text, None, Some((node, reach, text.into(), Default::default())), 0, &mut budget,
    ).unwrap();
    assert!(frame.computed_anchors_ref(text).unwrap().nearest(usize::MAX).is_none());
    assert!(stage_states_at_in(&frame, text, len, &mut budget).unwrap().is_none());
}

#[test]
fn a_rebound_anchor_prices_its_proof_once_and_reuses_funded_words() {
    use super::*;
    use crate::live::CheckpointBinding;
    use volas_core::materialization::state::share_bytes;
    use volas_core::{Column, MemoryBudget};

    let name = "ema:3";
    let rows = 600;
    let at = crate::live::ANCHOR_SPACING - 1;
    let data = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![8.0; rows])], None).unwrap();
    let mut owner = MemoryBudget::host_default();
    let mut foreign = MemoryBudget::host_default();
    let mut live = LiveFrame::new(data).unwrap();
    let parsed = crate::parse(name).unwrap();
    let node = crate::bind_live_frame(&live, &parsed).unwrap();
    live.install_computed(name, node, Default::default(), &mut owner).unwrap();
    let original = live.computed_anchors_ref(name).unwrap().nearest(at).unwrap();
    assert_eq!(original.at, at);
    let words = original.state.as_ref().unwrap().as_ptr();

    let stage = |rows: &DataFrame, ledger: &mut MemoryBudget| {
        let before = ledger.committed();
        let staged = ledger.transient(|scope| {
            live.admit_current_in(scope)?;
            let workspace = scope.workspace("anchor replay");
            let input = Frame::new(rows, &workspace).with_origin(live.origin());
            stage_checkpoint_at_in(&live, name, input, at, scope)
        }).unwrap().unwrap();
        assert_eq!(staged.point.state.as_ref().unwrap().as_ptr(), words);
        assert!(staged.anchors.is_empty());
        assert_eq!(ledger.committed(), before);
        staged
    };

    for ledger in [&mut owner, &mut foreign] {
        let shared = stage(live.frame(), ledger);
        assert_eq!(shared.bytes, 0);
        assert!(std::ptr::eq(shared.point.binding(), original.binding()));
    }
    let converted = DataFrame::new(vec!["close".into()], vec![Column::i64(vec![8; rows])], None).unwrap();
    for ledger in [&mut owner, &mut foreign] {
        let rebound = stage(&converted, ledger);
        assert_eq!(rebound.bytes, share_bytes::<CheckpointBinding>() as u128);
        assert!(rebound.point.binding().key.contains("int64"));
        assert_eq!(rebound.point.binding().covered, original.binding().covered);
    }
    drop(original);
    drop(live);
    assert_eq!(owner.committed(), 0);
    assert_eq!(foreign.committed(), 0);
}
