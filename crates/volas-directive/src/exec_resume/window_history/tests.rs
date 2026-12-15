use super::*;
use volas_core::{MemoryBudget, Validity};

fn inputs(rows: usize, sparse: bool) -> DataFrame {
    let prices = (0..rows).map(|row| (row * row + 3) as f64).collect();
    let valid = Validity::from_valid_iter(rows, (0..rows).map(|row| {
        !sparse || [0, 5, 11, 16].contains(&row) || row >= 29
    })).unwrap();
    let periods = (0..rows).map(|row| match row {
        29 => 3.0,
        30 => 4.0,
        _ => 2.0,
    }).collect();
    DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![Column::f64_with(prices, valid).unwrap(), Column::f64(periods)],
        None,
    ).unwrap()
}

fn bits(column: &Column) -> Vec<Option<u64>> {
    (0..column.len()).map(|row| column.is_valid(row).then(|| column.get_f64(row).to_bits())).collect()
}

#[test]
fn packed_mavp_replay_matches_full_capture_at_an_interior_cut() {
    let data = inputs(38, true);
    let storage = MemoryBudget::host_default().workspace("packed covered replay");
    let frame = Frame::new(&data, &storage);
    for kind in [0, 1] {
        let node = crate::parse(&format!("median:3@(mavp:2,4,{kind}@close,p)")).unwrap();
        let point = super::super::history::checkpoint_in(frame, &node, None, 28, true).unwrap().unwrap();
        assert_eq!((point.raw_rows, point.binding().covered.end), (1, 28));

        let (tail, _, _, saved) = super::super::history::replay_raw_in(frame, &node, &point, 38, Some(29))
            .unwrap().unwrap();
        let saved = saved.unwrap();
        let full = super::super::history::checkpoint_in(frame, &node, None, 30, true).unwrap().unwrap();
        assert_eq!(saved.binding(), full.binding());
        assert_eq!(saved.observation_positions(), full.observation_positions());
        assert_eq!(saved.stage_history().len(), full.stage_history().len());
        for (restored, captured) in saved.stage_history().iter().zip(full.stage_history()) {
            assert_eq!(restored.positions(), captured.positions());
            assert_eq!(bits(restored.input()), bits(captured.input()));
        }

        let expected = crate::execute(&data, &node, frame.options()).unwrap();
        assert_eq!(bits(&tail), bits(&expected)[28..]);
        let (tail, _, _, _) = super::super::history::replay_raw_in(frame, &node, &saved, 38, None)
            .unwrap().unwrap();
        assert_eq!(bits(&tail), bits(&expected)[30..]);
    }
}

#[test]
fn packed_mavp_refuses_a_dormant_recursive_price_prefix_beyond_the_replay_reach() {
    let node = crate::parse("median:3@(mavp:2,4,1@close,p)").unwrap();
    let data = inputs(28, false);
    let storage = MemoryBudget::host_default().workspace("packed covered retention bound");
    let frame = Frame::new(&data, &storage);
    let end = crate::lookback::reach(&node).lead();
    assert!(super::super::history::checkpoint_in(frame, &node, None, end, true).unwrap().is_some());
    assert!(matches!(super::super::history::checkpoint_in(frame, &node, None, end + 1, true),
        Err(VolasError::Shape(message)) if message.contains("no longer holds enough prior observations")));
    let values = crate::execute(&data, &node, frame.options()).unwrap();
    assert!(values.is_valid(data.height() - 1));
}
