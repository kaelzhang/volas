//! Cache publication rebinding tests (narrowing, raw widening, raw rebind).

use std::sync::Arc;

use volas_core::{Column, DType, DataFrame, MemoryBudget};
use volas_compute::IndicatorOptions;
use volas_directive::live::{
    CachePublication, CacheStates, Carried, Checkpoint, CheckpointBinding, CheckpointPhase,
    History, LiveContinuation, LiveFrame, RawCheckpointRebind, Reach, StateBuffer,
};
use volas_directive::types::Ast;

fn reach(lookback: usize) -> Reach {
    Reach {
        lookback,
        resume: lookback,
        continuation: lookback,
        history: History::Window,
    }
}

fn directive() -> Ast {
    (*volas_directive::parse("x").unwrap()).clone()
}

fn admit(_: &Ast, _: Carried<'_>) -> bool {
    true
}

fn rebuilt(df: &LiveFrame) -> LiveFrame {
    let inner = df.frame();
    LiveFrame::new(
        DataFrame::new(
            inner.names().to_vec(),
            inner.columns().to_vec(),
            Some((**inner.index()).clone()),
        )
        .unwrap(),
    )
    .unwrap()
}

fn continued() -> LiveFrame {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![
                Column::f64((0..8).map(f64::from).collect()),
                Column::f64(vec![f64::NAN; 8]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let states = StateBuffer::word_pair_in_budget([Some(vec![1.0, 2.0]), Some(vec![0.5])], 0, &mut volas_core::MemoryBudget::host_default()).unwrap();
    role_fixtures::publish_fixture(&mut df, "m", directive(), reach(2)).unwrap();
    let key: Arc<str> = Arc::from("m");
    let source_binding = df
        .checkpoint_binding(key.clone(), Default::default(), 0, 8)
        .unwrap();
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
     &mut volas_core::MemoryBudget::host_default())
    .unwrap();
    df.slice_rows(4, 8, &mut volas_core::MemoryBudget::host_default()).unwrap()
}

fn proof(carried: &LiveContinuation, at: usize) -> CheckpointBinding {
    let column = &carried.computed[0];
    let end = at.checked_add(1).unwrap_or(at);
    let held_end = carried.source_history.spans.last().unwrap().rows.end;
    CheckpointBinding {
        key: column.binding_key.clone(),
        options: column.options,
        source: carried
            .source_history
            .generation_at(at)
            .unwrap_or(carried.source_history.spans[0].generation),
        history_start: column.since,
        covered: column.since..end,
        phase: if end == held_end && held_end > carried.origin {
            CheckpointPhase::Forming
        } else {
            CheckpointPhase::Closed
        },
    }
}

fn with_checkpoint(at: usize, raw_cols: Vec<(String, Column)>) -> LiveContinuation {
    let mut carried = continued().continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    carried.source_history.spans[0].rows.start = 0;
    let point = Checkpoint::with_raw_in(
        proof(&carried, at), raw_cols, &mut volas_core::MemoryBudget::host_default(),
    ).unwrap();
    carried.computed[0].checkpoint = Some(point);
    carried
}

fn raw_directive(df: &LiveFrame) -> Ast {
    let parsed = volas_directive::parse("ema:5@x").unwrap();
    volas_directive::bind_frame(&parsed, &|name| df.frame().has_column(name)).unwrap()
}

fn raw_warmup_frame() -> LiveFrame {
    let mut frame = rebuilt(&continued());
    frame.assign_column_with_tf("x", Column::i64(vec![4, 5, 6, 7]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let node = raw_directive(&frame);
    let mut history = with_checkpoint(3, vec![("x".into(), Column::i64(vec![0, 1, 2, 3]))]);
    history.lead_rows = 0;
    history.lead.clear();
    let column = &mut history.computed[0];
    column.first_present = None;
    column.state = None;
    column.state_before_last = None;
    column.binding_key = volas_directive::exec::checkpoint_key(&node, |_| Some(DType::I64)).unwrap();
    let point = column.checkpoint.take().unwrap();
    let binding = CheckpointBinding { key: column.binding_key.clone(), ..point.binding().clone() };
    column.checkpoint = Some(Checkpoint::with_raw_in(
        binding, point.raw.into_vec(), &mut MemoryBudget::host_default(),
    ).unwrap());
    frame
        .with_continuation(history, |_| Ok((node.clone(), reach(2))), admit, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap()
}

fn valid_rows(frame: &LiveFrame, name: &str) -> usize {
    frame
        .computed_entries().find(|(n, _)| *n == name)
        .unwrap()
        .1
        .valid_rows
}

fn set_computed_states(
    frame: &mut LiveFrame,
    name: &str,
    state: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
) {
    let end = valid_rows(frame, name);
    let from = end.saturating_sub(1);
    let tail = frame
        .frame()
        .column(name)
        .unwrap()
        .slice(from, end)
        .unwrap();
    let key = Arc::from(frame.computed_binding_key(name).unwrap());
    let options = frame.computed_options(name).unwrap();
    let since = frame.computed_since(name).unwrap();
    let source_binding = frame
        .checkpoint_binding(key, options, since, frame.origin() + end)
        .ok();
    frame
        .publish_computed_in(
            name,
            CachePublication::Rows {
                from,
                tail: &tail,
                continues: false,
                states: CacheStates::Words([state, before]),
                anchors: Vec::new(),
                pending: None,
                source_binding,
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
}

#[test]
fn exact_narrowing_preserves_the_prefix_and_rebinds_fresh_window_endpoints() {
    let key: Arc<str> =
        volas_directive::exec::checkpoint_key(&directive(), |_| Some(DType::F64)).unwrap();
    let narrow_key: Arc<str> =
        volas_directive::exec::checkpoint_key(&directive(), |_| Some(DType::F32)).unwrap();
    let options = IndicatorOptions::default();
    let r = Reach {
        lookback: 1,
        resume: 1,
        continuation: 1,
        history: History::Accumulating,
    };
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![-0., f64::NAN, 2.5, 3.5])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let install_binding = frame
        .checkpoint_binding(key.clone(), options, 0, 4)
        .unwrap();
    frame
        .publish_computed_in(
            "m",
            CachePublication::Install {
                values: Column::f64(vec![1., 2., 3., 4.]),
                directive: directive(),
                reach: r,
                states: [None, None],
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding: Some(install_binding),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    set_computed_states(&mut frame, "m", Some(vec![4.]), Some(vec![3.]));
    let prefix = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    let obsolete = frame
        .checkpoint_binding(narrow_key.clone(), options, 0, 4)
        .unwrap();
    frame
        .publish_anchor_batch_for_fixture(
            "m",
            vec![Checkpoint::with_state_in(prefix.clone(), volas_compute::StateWords::from_vec_in(vec![2.], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()], &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!({
        let values = Column::f32(vec![0., f32::NAN, 7.5, 8.5]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        frame.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("x", values, 2, scope)
        }).and_then(|(candidate, ())| frame.commit_staged_candidate(candidate, None, budget))
    }
        .is_err());
    {
        let values = Column::f32(vec![-0., f32::NAN, 7.5, 8.5]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        frame.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("x", values, 2, scope)
        }).and_then(|(candidate, ())| frame.commit_staged_candidate(candidate, None, budget))
    }
        .unwrap();
    assert!(frame.proves_checkpoint(&prefix));
    assert!(!frame.proves_checkpoint(&obsolete));
    assert_eq!(valid_rows(&frame, "m"), 2);

    let current = frame
        .checkpoint_binding(narrow_key.clone(), options, 0, 4)
        .unwrap();
    let wrong = frame
        .checkpoint_binding("unrelated".into(), options, 0, 4)
        .unwrap();
    let tail = Column::f64(vec![7.5, 8.5]);
    let rebind = |source_binding| CachePublication::RebindWindow {
        from: 2,
        tail: &tail,
        states: StateBuffer::word_pair_in_budget([Some(vec![8.5]), Some(vec![7.5])], 0, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        source_binding,
    };
    for invalid in [&obsolete, &wrong] {
        assert!(frame.publish_computed_in("m", rebind(invalid), &mut volas_core::MemoryBudget::host_default()).is_err());
        assert_eq!(frame.computed_binding_key("m"), Some(key.as_ref()));
        assert_eq!(
            frame.frame().column("m").unwrap().as_f64().unwrap(),
            &[1., 2., 3., 4.]
        );
        assert!(frame
            .computed_anchors_ref("m")
            .unwrap()
            .nearest(1)
            .is_some());
    }
    frame.publish_computed_in("m", rebind(&current), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(frame.computed_binding_key("m"), Some(narrow_key.as_ref()));
    assert_eq!(frame.computed_state_binding("m", false), Some(&current));
    assert_eq!(
        frame.computed_state_binding("m", true).unwrap().key,
        narrow_key
    );
    assert_eq!(
        frame.frame().column("m").unwrap().as_f64().unwrap(),
        &[1., 2., 7.5, 8.5]
    );
    assert_eq!(crate::checkpoint_fixtures::published_first_present(&frame, "m"), Some(0));
    assert!(frame
        .computed_anchors_ref("m")
        .unwrap()
        .nearest(1)
        .is_none());
    assert!(!frame.has_stale_computed());
}

#[test]
fn raw_widening_preserves_hidden_generations_and_invalidates_at_the_visible_write() {
    let mut frame = raw_warmup_frame();
    let hidden = frame.computed_checkpoint("m").unwrap().binding().clone();
    let prefix = frame
        .checkpoint_binding(hidden.key.clone(), hidden.options, 0, 5)
        .unwrap();
    let rewritten = frame
        .checkpoint_binding(hidden.key.clone(), hidden.options, 0, 6)
        .unwrap();
    assert!({
        let values = Column::f64(vec![99., 8.5, 9.5, 10.5]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        frame.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("x", values, 1, scope)
        }).and_then(|(candidate, ())| frame.commit_staged_candidate(candidate, None, budget))
    }
        .is_err());
    assert_eq!(
        frame.frame().column("x").unwrap().as_i64(),
        Some(&[4, 5, 6, 7][..])
    );
    {
        let values = Column::f64(vec![4., 8.5, 9.5, 10.5]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        frame.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("x", values, 1, scope)
        }).and_then(|(candidate, ())| frame.commit_staged_candidate(candidate, None, budget))
    }
        .unwrap();
    assert_eq!(valid_rows(&frame, "m"), 1);
    assert!(frame.proves_checkpoint(&hidden));
    assert!(frame.proves_checkpoint(&prefix));
    assert!(!frame.proves_checkpoint(&rewritten));
    assert_eq!(frame.computed_checkpoint("m").unwrap().binding(), &hidden);
}

#[test]
fn raw_rebind_validates_both_proofs_and_installs_the_complete_replay() {
    let mut frame = raw_warmup_frame();
    let previous = frame.computed_checkpoint("m").unwrap().binding().clone();
    let old_anchor =
        Checkpoint::with_state_in(previous.clone(), volas_compute::StateWords::from_vec_in(vec![3.], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    frame.publish_anchor_batch_for_fixture("m", vec![old_anchor], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let old_pending_binding = frame
        .checkpoint_binding(previous.key.clone(), previous.options, 0, 3)
        .unwrap();
    let pending = Checkpoint::with_raw_in(
        old_pending_binding,
        vec![("x".into(), Column::i64(vec![0, 1, 2]))],
        &mut MemoryBudget::host_default(),
    ).unwrap();
    role_fixtures::publish_pending(&mut frame, "m", pending, &mut MemoryBudget::host_default()).unwrap();

    let f64_key = volas_directive::exec::checkpoint_key(
        &raw_directive(&frame),
        |_| Some(DType::F64),
    )
    .unwrap();
    let stale_end = frame
        .checkpoint_binding(f64_key.clone(), previous.options, 0, 8)
        .unwrap();
    frame.assign_column_with_tf("x", Column::f64(vec![4.5, 5.5, 6.5, 7.5]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let current = frame
        .checkpoint_binding(f64_key, previous.options, 0, 8)
        .unwrap();
    let replacement = frame
        .checkpoint_binding(current.key.clone(), current.options, 0, 4)
        .unwrap();
    let other = continued()
        .checkpoint_binding(current.key.clone(), current.options, 0, 4)
        .unwrap();
    let states = [
        volas_compute::StateWords::from_vec_in(vec![43.], &mut volas_core::MemoryBudget::host_default()).unwrap(),
        volas_compute::StateWords::from_vec_in(vec![42.], &mut volas_core::MemoryBudget::host_default()).unwrap(),
    ];
    let key_at = |end| {
        frame
            .checkpoint_binding(current.key.clone(), current.options, 0, end)
            .unwrap()
    };
    let anchor = Checkpoint::with_state_in(key_at(5), states[1].clone(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let pending = Checkpoint::with_state_in(key_at(6), states[1].clone(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let old_values = frame.frame().column("m").unwrap().clone();
    let candidate =
        |binding, raw| Checkpoint::with_raw_in(binding, vec![("x".into(), Column::f64(raw))], &mut volas_core::MemoryBudget::host_default()).unwrap();
    let normalized = vec![0., 1., 2., 3.];
    let wrong_key = |binding: &CheckpointBinding| CheckpointBinding {
        key: "wrong".into(),
        ..binding.clone()
    };
    let rejected_old = wrong_key(&previous);
    let rejected_end = wrong_key(&current);
    let rejected_raw = candidate(wrong_key(&replacement), normalized.clone());
    let publish = |df: &mut LiveFrame,
                   old: &CheckpointBinding,
                   boundary,
                   source: &CheckpointBinding,
                   budget: &mut MemoryBudget| {
        df.publish_computed_in(
            "m",
            CachePublication::RebindRaw(RawCheckpointRebind {
                previous_boundary: old,
                boundary,
                source_binding: source,
                values: Column::f64(vec![31., 37., 41., 43.]),
                states: states.each_ref().map(Some),
                pending: Some(&pending),
                anchors: vec![anchor.clone()],
            }),
            budget,
        )
    };
    for (old, boundary, source, limit) in [
        (
            &rejected_old,
            candidate(replacement.clone(), normalized.clone()),
            &current,
            None,
        ),
        (
            &previous,
            candidate(other, normalized.clone()),
            &current,
            None,
        ),
        (
            &previous,
            candidate(replacement.clone(), vec![0., 1., 2., 4.]),
            &current,
            None,
        ),
        (
            &previous,
            candidate(replacement.clone(), normalized.clone()),
            &stale_end,
            None,
        ),
        (
            &previous,
            candidate(replacement.clone(), normalized.clone()),
            &rejected_end,
            None,
        ),
        (&previous, rejected_raw, &rejected_end, None),
        (
            &previous,
            candidate(replacement.clone(), normalized.clone()),
            &current,
            Some(0),
        ),
    ] {
        let mut budget = MemoryBudget::with_cap(limit);
        assert!(publish(&mut frame, old, boundary, source, &mut budget).is_err());
        assert_eq!(budget.committed(), 0);
        assert_eq!(frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), before);
        assert!(frame.frame().column("m").unwrap().equals(&old_values));
        assert!(frame.has_computed_pending("m", 2));
        assert_eq!(
            frame
                .computed_anchors_ref("m")
                .unwrap()
                .nearest(4)
                .unwrap()
                .binding()
                .key,
            previous.key
        );
    }

    publish(
        &mut frame,
        &previous,
        candidate(replacement.clone(), normalized),
        &current,
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert_eq!(
        frame.computed_checkpoint("m").unwrap().binding(),
        &replacement
    );
    assert_eq!(
        frame.frame().column("m").unwrap().as_f64().unwrap(),
        &[31., 37., 41., 43.]
    );
    assert_eq!(frame.computed_state_binding("m", false), Some(&current));
    assert_eq!(
        frame.computed_state_binding("m", true).unwrap().key,
        current.key
    );
    assert_eq!(crate::checkpoint_fixtures::published_first_present(&frame, "m"), Some(4));
    assert!(!frame.has_stale_computed());
    assert!(!frame.has_computed_pending("m", 2));
    assert!(frame.has_computed_pending("m", 5));
    assert!(frame
        .computed_anchors_ref("m")
        .unwrap()
        .nearest(3)
        .is_none());
    assert_eq!(
        frame
            .computed_anchors_ref("m")
            .unwrap()
            .nearest(4)
            .unwrap()
            .binding(),
        anchor.binding()
    );
    assert!(frame.proves_checkpoint(&previous));
    let obsolete =
        Checkpoint::with_raw_in(previous, vec![("x".into(), Column::i64(vec![0, 1, 2, 3]))], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!({
        let boundary = obsolete;
        crate::live::active_boundary_fixtures::seed(&mut frame, "m", boundary, &mut volas_core::MemoryBudget::host_default())
    }.is_err());
}

use crate::checkpoint_fixtures as role_fixtures;

#[test]
fn restored_mavp_rebind_keeps_the_raw_prefix_for_a_dormant_period() {
    use volas_directive::WindowState;
    use volas_core::{MemoryReservation, SliceMode};

    const NAME: &str = "mavp:2,6,1@close,period";
    let prices = |start: i32, end: i32| {
        let close: Vec<_> = (start..=end).collect();
        let period = vec![2; close.len()];
        DataFrame::new(
            vec!["close".into(), "period".into(), "extra".into()],
            vec![Column::i32(close), Column::i32(period.clone()), Column::i32(period)],
            None,
        ).unwrap()
    };
    let node = volas_directive::parse(NAME).unwrap();
    let opts = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let mut source = LiveFrame::new(prices(1, 20)).unwrap();
    source.install_computed(NAME, node.as_ref().clone(), opts, &mut budget).unwrap();
    let point = volas_directive::exec::checkpoint_cached(&source, NAME, &mut budget).unwrap().unwrap();
    assert_eq!(point.binding().covered, 0..20);
    source.append_rows(&prices(21, 25), &mut budget).unwrap();
    source.refresh_cached(Some(NAME), &mut budget).unwrap();
    let mut continuation = budget.transient(|scope| source.continuation(scope)).unwrap();
    continuation.origin = 5;
    continuation.lead_rows = 5;
    continuation.lead = vec![
        ("close".into(), Column::i32(vec![1, 2, 3, 4, 5])),
        ("period".into(), Column::i32(vec![2; 5])),
    ];
    continuation.computed[0].valid_rows = 20;
    continuation.computed[0].checkpoint = Some(point);
    let body = source.frame().slice_rows_in_budget(5, 25, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let inputs = body.select(&["close".into(), "period".into()]).unwrap();
    let bound = volas_directive::bind_dataframe(&inputs, &node).unwrap();
    let window = WindowState::restored(5, 15, vec![NAME.into()]).unwrap();
    window.admit_restored(body.height(), [(NAME, &bound)], |name| name == NAME).unwrap();
    let mut restored = LiveFrame::with_window(body, window).unwrap().with_continuation(
        continuation,
        |_| Ok((bound.clone(), volas_directive::lookback::reach(&bound))),
        admit,
        MemoryReservation::untracked(),
        &mut budget,
    ).unwrap();
    assert_eq!((restored.origin(), restored.lead_rows()), (5, 5));
    restored.assign_column_with_tf("close", Column::f64(vec![21.0, 22.0, 23.0, 24.0, 250.0]), None, &mut budget).unwrap();
    restored.refresh_cached(Some(NAME), &mut budget).unwrap();
    let point = restored.computed_checkpoint(NAME).unwrap();
    assert_eq!(point.binding().covered, 0..20);
    assert!(point.binding().key.contains("float64"));
    let mut trimmed = restored.drop_columns(&["extra"], &mut budget).unwrap();
    assert_eq!(trimmed.lead_rows(), 5);
    trimmed.assign_column_with_tf("period", Column::i32(vec![6; 5]), None, &mut budget).unwrap();
    trimmed.refresh_cached(Some(NAME), &mut budget).unwrap();
    let (start, len) = trimmed.logical_range();
    let output = trimmed.frame().column(NAME).unwrap();
    assert_eq!((len, output.dtype()), (5, DType::F64));
    for (row, expected) in [18.5, 19.5, 20.5, 21.5, 86.78571428571428_f64].into_iter().enumerate() {
        assert!(output.is_valid(start + row), "visible row {row}");
        assert_eq!(output.get_f64(start + row).to_bits(), expected.to_bits(), "visible row {row}");
    }
}
