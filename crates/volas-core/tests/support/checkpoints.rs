//! Proofs for frame-bound fixtures and standalone anchor storage tests.

use volas_core::{Checkpoint, CheckpointBinding, DataFrame};

pub fn binding(frame: &DataFrame, name: &str, since: usize, at: usize) -> CheckpointBinding {
    frame.checkpoint_binding(name.into(), frame.computed_options(name).unwrap_or_default(), since, at + 1).unwrap()
}

pub fn state_at(frame: &DataFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    Checkpoint::with_state_in(binding(frame, name, frame.origin(), at), words.try_into().unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}
