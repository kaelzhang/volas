//! The cache serving path continues selected MAVP lanes across head cuts.

use volas_core::{Column, DataFrame, MemoryBudget};

fn selected_periods(start: usize, end: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![
            Column::f64((start..end).map(|row| 100.0 + row as f64).collect()),
            Column::f64(vec![2.0; end - start]),
        ],
        None,
    ).unwrap()
}

fn refresh_selected_period(name: &str, start: usize, outer_lag: f64) {
    let mut budget = MemoryBudget::with_cap(Some(4 << 20));
    let mut parent = crate::LiveFrame::new(selected_periods(0, 700)).unwrap();
    let node = crate::bind_live_frame(&parent, &crate::parse(name).unwrap()).unwrap();
    parent.install_computed(name, node, Default::default(), &mut budget).unwrap();
    let mut selected = parent.slice_rows(start, 700, &mut budget).unwrap();
    let before = budget.transient(|scope| selected.continuation(scope)).unwrap();
    let previous = before.computed[0].state.as_ref().unwrap();
    assert_eq!(previous.binding.covered.end, 700);
    assert_eq!(before.computed[0].state_before_last.as_ref().unwrap().binding.covered.end, 699);

    selected.append_rows(&selected_periods(700, 725), &mut budget).unwrap();
    #[cfg(volas_test_work)]
    {
        let ((), work) = volas_numeric::exact::work::measure_work(4 * 25, || {
            selected.refresh_cached(Some(name), &mut budget).unwrap();
        });
        assert!(work >= 25);
    }
    #[cfg(not(volas_test_work))]
    selected.refresh_cached(Some(name), &mut budget).unwrap();
    let saved = budget.transient(|scope| selected.continuation(scope)).unwrap();
    assert_eq!(saved.computed[0].state.as_ref().unwrap().binding.covered.end, 725);
    assert_eq!(saved.computed[0].state_before_last.as_ref().unwrap().binding.covered.end, 724);
    assert_eq!(saved.computed[0].state.as_ref().unwrap().words.len(), previous.words.len());
    let values = selected.frame().column(name).unwrap();
    for row in 700..725 {
        let at = row - selected.origin();
        // The selected period-two EMA seeds at 138.5 at row 39 and
        // follows a unit ramp at lag 0.5. The outer period-three EMA
        // seeds from the first three of these values and adds lag 1.
        assert!(values.is_valid(at));
        assert_eq!(values.get_f64(at).to_bits(), (99.5 + row as f64 - outer_lag).to_bits());
    }
}

#[test]
fn selected_mavp_lane_refreshes_from_the_original_history() {
    refresh_selected_period("mavp:2,40,1@close,p", 0, 0.0);
}

#[test]
fn selected_mavp_lane_refreshes_after_an_anchor_cut() {
    refresh_selected_period("mavp:2,40,1@close,p", 550, 0.0);
}

#[test]
fn a_recursive_consumer_continues_a_selected_mavp_lane_after_a_cut() {
    refresh_selected_period("ema:3@(mavp:2,40,1@close,p)", 550, 1.0);
}

fn check_terminal_replay(name: &str, start: usize) {
    let rows = DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![
            Column::f64((0..800).map(|row| 10.0 + f64::from(row).sin()).collect()),
            Column::f64(vec![2.0; 800]),
        ],
        None,
    ).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 << 20));
    let mut parent = crate::LiveFrame::new(rows.clone()).unwrap();
    let ast = crate::parse(name).unwrap();
    let node = crate::bind_live_frame(&parent, &ast).unwrap();
    parent.install_computed(name, node, Default::default(), &mut budget).unwrap();
    let selected = parent.slice_rows(start, 700, &mut budget).unwrap();
    let replay = || budget.transient(|scope| {
        selected.stage_states_at_in(name, selected.height(), scope).unwrap().unwrap().0
    });
    #[cfg(volas_test_work)]
    let actual = {
        let (states, work) = volas_compute::resume::work::measure_unselected_mavp_work(0, replay);
        assert_eq!(work, 0, "{name} at cut {start}");
        states
    };
    #[cfg(not(volas_test_work))]
    let actual = { let mut replay = replay; replay() };

    let full = rows.slice_data(0, 700).unwrap();
    let (_, last, before_last, _) = crate::owner_cases::PeriodicCapture::new(&full, &ast, Default::default()).run(&mut budget).unwrap();
    for (actual, expected) in [(actual.last, last), (actual.before_last, before_last)] {
        let actual = actual.unwrap();
        let expected = expected.unwrap();
        assert_eq!(actual.len(), expected.len(), "{name} at cut {start}");
        for (word, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{name} at cut {start}, word {word}");
        }
    }
}

#[test]
fn terminal_mavp_replay_matches_both_full_capture_endpoints() {
    for name in ["mavp:2,40,1@close,p", "ema:3@(mavp:2,40,1@close,p)"] {
        for start in [0, 550] {
            check_terminal_replay(name, start);
        }
    }
}

#[test]
fn selected_integer_mavp_replays_sparse_rows_after_a_head_cut() {
    let data = |start, end| {
        DataFrame::new(vec!["close".into(), "p".into()], vec![
            Column::i64_from_options((start..end).map(|row: usize| (row % 5 != 2).then_some(row as i64))),
            Column::i64((start..end).map(|row| if row < 145 { 2 } else { 3 }).collect()),
        ], None).unwrap()
    };
    let name = "mavp:2,4,0@close,p";
    let ast = crate::parse(name).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 << 20));
    let mut parent = crate::LiveFrame::new(data(0, 128)).unwrap();
    let node = crate::bind_live_frame(&parent, &ast).unwrap();
    parent.install_computed(name, node, Default::default(), &mut budget).unwrap();
    let mut live = parent.slice_rows(32, 128, &mut budget).unwrap();
    live.append_rows(&data(128, 176), &mut budget).unwrap();
    let mut refresh = || live.refresh_cached(Some(name), &mut budget).unwrap();
    #[cfg(volas_test_work)]
    {
        let (_, visits) = volas_compute::resume::work::measure_f64_input_rows(&mut refresh);
        // Two Int64 operands, with room for both terminal endpoints and their
        // two coverage bindings. No bound depends on the number of candidates.
        assert!(visits > 0 && visits <= 8 * 176, "{visits} operand rows");
    }
    #[cfg(not(volas_test_work))]
    refresh();

    let result = live.frame().column(name).unwrap();
    for row in 128..176 {
        let index = row - live.origin();
        assert_eq!(result.is_valid(index), row % 5 != 2, "row {row}");
        if result.is_valid(index) {
            let period = if row < 145 { 2 } else { 3 };
            let sum: usize = (0..=row).rev().filter(|i| i % 5 != 2).take(period).sum();
            assert_eq!(result.get_f64(index).to_bits(), (sum as f64 / period as f64).to_bits());
        }
    }
}
