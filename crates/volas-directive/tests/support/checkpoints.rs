//! Source-backed fixtures for tests that deliberately construct a checkpoint.

#![allow(dead_code)]
use volas_core::{CheckpointBinding, Column, DataFrame};
use volas_directive::{exec::checkpoint_key, types::Ast};

pub fn binding(frame: &DataFrame, node: &Ast, since: usize, end: usize) -> CheckpointBinding {
    let key = checkpoint_key(node, |name| frame.column(name).ok().map(Column::dtype)).unwrap();
    frame.checkpoint_binding(key, Default::default(), since, end).unwrap()
}

/// Use the source directory from the published snapshot to keep proof of the cut rows.
pub fn retained(frame: &DataFrame, cut: usize) -> DataFrame {
    let rows = frame.slice_data(cut, frame.height()).unwrap();
    let mut snapshot = frame.continuation().unwrap();
    snapshot.origin = rows.origin();
    DataFrame::new(rows.names().to_vec(), rows.columns().to_vec(), Some((**rows.index()).clone()))
        .unwrap().with_continuation(snapshot, |_| unreachable!("uncached source fixture"), |_, _| false)
        .unwrap()
}

pub fn raw_state(
    frame: &DataFrame, node: &Ast, since: usize, end: usize, words: &[f64],
) -> volas_core::Checkpoint {
    volas_core::Checkpoint::with_state(binding(frame, node, since, end), words.to_vec().try_into().unwrap()).unwrap()
}

pub fn install_words(
    frame: &mut DataFrame,
    name: &str,
    node: &Ast,
    values: Column,
    endpoints: [Option<volas_core::StateWords>; 2],
    anchors: Vec<volas_core::Checkpoint>,
) {
    use volas_core::dataframe::CachePublication;
    let proof = (!values.is_empty()).then(|| binding(frame, node, frame.origin(), frame.origin() + frame.height()));
    let binding_key = checkpoint_key(node, |name| frame.column(name).ok().map(Column::dtype)).unwrap();
    frame.publish_computed(name, CachePublication::Install {
        values,
        directive: std::sync::Arc::new(node.clone()),
        reach: volas_directive::lookback::reach(node),
        states: endpoints.map(|words| words.map(|words| words.to_vec().try_into().unwrap())),
        anchors,
        options: Default::default(),
        binding_key,
        source_binding: proof,
    }).unwrap();
}
