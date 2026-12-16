use super::{Checkpoint, ObservationGeneration, SourceGeneration, StageHistory};
use crate::checkpoint_fixtures::{rebind, standalone_binding};
use crate::live::{GenerationSpan, LiveFrame};
use volas_core::{Column, DataFrame, MemoryBudget};

#[test]
fn rebinding_preserves_root_and_stage_observation_order_and_generation_slots() {
    let data = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])],
        None,
    ).unwrap();
    let mut budget = MemoryBudget::host_default();
    let original = SourceGeneration::from_words([0, 0, 2]).unwrap();
    let rewritten = SourceGeneration::from_words([0, 0, 3]).unwrap();
    let mut carried = LiveFrame::new(data.clone()).unwrap().continuation(&mut budget).unwrap();
    carried.source_history.spans = vec![
        GenerationSpan { rows: 0..4, generation: original },
        GenerationSpan { rows: 4..8, generation: rewritten },
    ];
    let live = LiveFrame::new(data).unwrap().with_continuation(
        carried, |_| unreachable!("uncached source"), |_, _| false,
        volas_core::materialization::MemoryReservation::untracked(), &mut budget,
    ).unwrap();
    let node = crate::parse("sum:3@(sum:2@(sum:2))").unwrap();
    let root = vec![0, 1, 5];
    let stages = vec![
        StageHistory::Input { positions: vec![2, 5, 6], column: Column::f64(vec![23.0, 29.0, 31.0]) },
        StageHistory::Input { positions: vec![3, 7], column: Column::f64(vec![48.0, 64.0]) },
    ];

    // Row 5 occurs in both the root and the first stage and occupies two slots.
    let coordinates = [0, 1, 5, 2, 5, 6, 3, 7];
    let generation_slots = [original, original, rewritten, original, rewritten, rewritten, original, rewritten];
    let expected_runs = [
        ObservationGeneration { end: 2, token: original },
        ObservationGeneration { end: 3, token: rewritten },
        ObservationGeneration { end: 4, token: original },
        ObservationGeneration { end: 6, token: rewritten },
        ObservationGeneration { end: 7, token: original },
        ObservationGeneration { end: 8, token: rewritten },
    ];
    assert_eq!(coordinates.map(|row| live.source_generation_at(row).unwrap()), generation_slots);
    assert!(ObservationGeneration::matches(&expected_runs, coordinates.into_iter(), |row| {
        live.source_generation_at(row)
    }));
    assert!(Checkpoint::observation_coordinates(&root, stages.iter().map(StageHistory::positions))
        .eq(coordinates));

    let binding = standalone_binding(live.frame(), &node, 0, 8);
    let point = Checkpoint::with_window_history_in(
        binding.clone(),
        vec![("close".into(), Column::f64(vec![10.0, 11.0, 15.0]))],
        root,
        stages,
        vec![ObservationGeneration { end: 8, token: binding.source }],
        &mut budget,
    ).unwrap();
    let rebound = rebind(&live, &node, point);
    assert_eq!(rebound.observation_generations(), expected_runs);
    assert!(live.proves_checkpoint_record(&rebound));
}
