use volas_core::{CheckpointBinding, CheckpointPhase, SourceGeneration};

pub fn anchor_binding(at: usize) -> CheckpointBinding {
    CheckpointBinding {
        key: "anchor test".into(),
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: 0,
        covered: 0..at + 1,
        phase: CheckpointPhase::Closed,
    }
}
