//! Source-backed fixtures for tests that deliberately construct a checkpoint.

#![allow(dead_code)]
use volas_compute::StateWords;
use volas_core::{Column, DataFrame};
use volas_directive::{
    exec::checkpoint_key,
    live::{
        CachePublication, Checkpoint, CheckpointBinding, CheckpointPhase, GenerationSpan,
        LiveFrame, SourceGeneration,
    },
    types::Ast,
};

pub fn with_origin(frame: DataFrame, origin: usize) -> LiveFrame {
    let height = frame.height();
    let live = LiveFrame::new(frame.clone()).unwrap();
    if origin == 0 {
        return live;
    }
    let mut snapshot = live.continuation().unwrap();
    snapshot.origin = origin;
    if height > 0 {
        let generation = snapshot.source_history.spans[0].generation;
        snapshot.source_history.spans = vec![GenerationSpan {
            rows: origin..origin + height,
            generation,
        }];
    } else {
        snapshot.source_history.spans.clear();
    }
    LiveFrame::new(frame)
        .unwrap()
        .with_continuation(snapshot, |_| unreachable!("uncached source fixture"), |_, _| false)
        .unwrap()
}

pub fn binding(frame: &LiveFrame, node: &Ast, since: usize, end: usize) -> CheckpointBinding {
    let key = checkpoint_key(node, |name| frame.frame().column(name).ok().map(Column::dtype)).unwrap();
    frame.checkpoint_binding(key, Default::default(), since, end).unwrap()
}

/// Use the source directory from the published snapshot to keep proof of the cut rows.
pub fn retained(frame: &LiveFrame, cut: usize) -> LiveFrame {
    let rows = frame.frame().slice_data(cut, frame.height()).unwrap();
    let mut snapshot = frame.continuation().unwrap();
    snapshot.origin = frame.origin() + cut;
    LiveFrame::new(
        DataFrame::new(rows.names().to_vec(), rows.columns().to_vec(), Some((**rows.index()).clone()))
            .unwrap(),
    )
    .unwrap()
    .with_continuation(snapshot, |_| unreachable!("uncached source fixture"), |_, _| false)
    .unwrap()
}

pub fn standalone_binding(frame: &DataFrame, node: &Ast, since: usize, end: usize) -> CheckpointBinding {
    let key = checkpoint_key(node, |name| frame.column(name).ok().map(Column::dtype)).unwrap();
    CheckpointBinding {
        key,
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: since,
        covered: since..end,
        phase: if frame.height() > 0 && end == frame.height() {
            CheckpointPhase::Forming
        } else {
            CheckpointPhase::Closed
        },
    }
}

pub fn standalone_state(
    frame: &DataFrame, node: &Ast, since: usize, end: usize, words: &[f64],
) -> Checkpoint {
    Checkpoint::with_state(standalone_binding(frame, node, since, end), volas_compute::StateWords::from_vec_in(words.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap()
}

pub fn rebind(frame: &LiveFrame, node: &Ast, point: Checkpoint) -> Checkpoint {
    let b = point.binding();
    let key = checkpoint_key(node, |name| frame.frame().column(name).ok().map(Column::dtype)).unwrap();
    let bound = frame.checkpoint_binding(key, b.options, b.history_start, b.covered.end).unwrap();
    match point.state {
        Some(words) => Checkpoint::with_state(bound, words).unwrap(),
        None => Checkpoint::with_raw(bound, point.raw).unwrap(),
    }
}

pub fn raw_state(
    frame: &LiveFrame, node: &Ast, since: usize, end: usize, words: &[f64],
) -> Checkpoint {
    Checkpoint::with_state(binding(frame, node, since, end), volas_compute::StateWords::from_vec_in(words.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap()
}

pub fn install_words(
    frame: &mut LiveFrame,
    name: &str,
    node: &Ast,
    values: Column,
    endpoints: [Option<StateWords>; 2],
    anchors: Vec<Checkpoint>,
) {
    let proof = (!values.is_empty()).then(|| binding(frame, node, frame.origin(), frame.origin() + frame.height()));
    let binding_key = checkpoint_key(node, |name| frame.frame().column(name).ok().map(Column::dtype)).unwrap();
    let anchors = anchors.into_iter().map(|cp| {
        if frame.proves_checkpoint(cp.binding()) { cp } else { rebind(frame, node, cp) }
    }).collect();
    frame.publish_computed_in(name, CachePublication::Install {
        values,
        directive: node.clone(),
        reach: volas_directive::lookback::reach(node),
        states: endpoints.map(|words| words.map(|words| words.to_vec().try_into().unwrap())),
        anchors,
        options: Default::default(),
        binding_key,
        source_binding: proof,
    }, &mut volas_core::MemoryBudget::host_default()).unwrap();
}
