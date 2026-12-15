use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DataFrame, MemoryBudget, Validity};
use volas_directive::{bind_live_frame, parse, LiveFrame};

fn prices(start: usize, end: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((start..end).map(|row| 100.0 + row as f64).collect())],
        None,
    ).unwrap()
}

#[test]
fn weighted_psychological_line_preserves_its_observation_clock_after_repeated_cuts() {
    let name = "wma:3@(psy:5)";
    let mut budget = MemoryBudget::with_cap(Some(4 << 20));
    let mut parent = LiveFrame::new(prices(0, 200)).unwrap();
    let node = bind_live_frame(&parent, &parse(name).unwrap()).unwrap();
    parent.install_computed(name, node, Default::default(), &mut budget).unwrap();
    let mut live = parent.slice_rows(100, 200, &mut budget).unwrap();
    let first = live.frame().column(name).unwrap();
    assert!(first.is_valid(0));
    assert_eq!(first.get_f64(0).to_bits(), 100.0_f64.to_bits());
    for row in 200..203 {
        live.append_rows(&prices(row, row + 1), &mut budget).unwrap();
        live.refresh_cached(Some(name), &mut budget).unwrap();
        let col = live.frame().column(name).unwrap();
        let last = col.len() - 1;
        assert!(col.is_valid(last));
        // Both complete PSY windows are all increases. Every one of the
        // three weighted PSY inputs is exactly 100.
        assert_eq!(col.get_f64(last).to_bits(), 100.0_f64.to_bits());
        let mut fork = live.try_clone(&mut budget).unwrap();
        fork.append_rows(&prices(row + 1, row + 2), &mut budget).unwrap();
        let continued = fork.slice_rows(last + 1, last + 2, &mut budget).unwrap();
        let point = continued.computed_checkpoint(name).unwrap();
        assert_eq!(point.at, row);
        assert!(point.raw_rows <= 7);
        assert_eq!(point.stage_history().len(), 1);
        assert_eq!(point.stage_history()[0].positions(), &[row - 1, row]);
        live = live.slice_rows(last, last + 1, &mut budget).unwrap();
    }
}

#[test]
fn unit_period_averages_have_the_same_bounded_history_with_joint_missing_inputs() {
    let ohlc = |start: usize, end: usize| {
        let col = |offset| {
            let valid = Validity::from_valid_iter(end - start, (start..end).map(|row| row != 3 && row != 8)).unwrap();
            Column::f64_with((start..end).map(|row| row as f64 + 1.0 + offset).collect(), valid).unwrap()
        };
        DataFrame::new(vec!["high".into(), "low".into(), "close".into()], vec![col(1.0), col(-1.0), col(0.0)], None).unwrap()
    };
    for (clock, at_nine) in [(Clock::Observations, Some(9.0)), (Clock::Positions, None)] {
        for name in ["ma:1,0@(midprice:2)", "ma:1,1@(midprice:2)"] {
            let mut budget = MemoryBudget::with_cap(Some(2 << 20));
            let options = IndicatorOptions { window_clock: clock, ..Default::default() };
            let mut live = LiveFrame::bounded(ohlc(0, 3), 1, &[name], options, &mut budget).unwrap();
            for row in 3..12 {
                live.append_rows(&ohlc(row, row + 1), &mut budget).unwrap();
                live.refresh_cached(None, &mut budget).unwrap();
                let col = live.frame().columns().last().unwrap();
                let last = col.len() - 1;
                let value = col.is_valid(last).then(|| col.get_f64(last));
                match row {
                    8 => assert_eq!(value, None),
                    9 => assert_eq!(value, at_nine),
                    10 => assert_eq!(value, Some(10.5)),
                    _ => {}
                }
            }
            assert!(live.origin() > 0);
        }
    }
}

#[test]
fn omitted_rows_do_not_pin_every_source_generation_between_observations() {
    let name = "median:4";
    let data = |close: &[Option<f64>], marker: &[f64]| {
        let valid = Validity::from_valid_iter(close.len(), close.iter().map(Option::is_some)).unwrap();
        let close = Column::f64_with(close.iter().map(|v| v.unwrap_or_default()).collect(), valid).unwrap();
        DataFrame::new(vec!["close".into(), "marker".into()], vec![close, Column::f64(marker.to_vec())], None).unwrap()
    };
    for gap in [16, 128, 512] {
        let mut budget = MemoryBudget::with_cap(Some(4 << 20));
        let seed = data(&[Some(3.0), Some(1.0), Some(9.0), Some(5.0), None], &[0.0; 5]);
        let mut frame = LiveFrame::bounded(seed, 1, &[name], Default::default(), &mut budget).unwrap();
        for _ in 0..gap {
            frame.append_folded(&data(&[None, None], &[1.0, 0.0]), true, &mut budget).unwrap();
            frame.refresh_cached(Some(name), &mut budget).unwrap();
        }
        let committed = budget.committed();
        let snapshot = budget.transient(|scope| frame.continuation(scope)).unwrap();
        assert_eq!(budget.committed(), committed);
        let point = snapshot.computed[0].checkpoint.as_ref().unwrap();
        assert_eq!(point.raw_rows, 3);
        let ranges = &snapshot.source_history;
        let rows = point.observation_positions().unwrap();
        assert!(rows.iter().all(|&row| ranges.generation_at(row).is_some()));
        assert!(ranges.generation_at(4).is_none());
        assert!(ranges.spans.len() <= frame.height() + rows.len() + 1);
        assert!(committed < 4096, "{gap} gaps retained {committed} bytes");
        frame.append_rows(&data(&[Some(11.0)], &[0.0]), &mut budget).unwrap();
        frame.refresh_cached(Some(name), &mut budget).unwrap();
        let medians = frame.frame().column(name).unwrap();
        assert_eq!(medians.get_f64(medians.len() - 1), 7.0);
    }
}

#[test]
fn mixed_window_and_recursive_stages_survive_repeated_head_cuts() {
    for (name, expected) in [
        ("ema:3@(psy:5)", (|_: usize| 100.0) as fn(usize) -> f64),
        ("median:3@(ema:2)", |row| 98.5 + row as f64),
    ] {
        let mut budget = MemoryBudget::with_cap(Some(4 << 20));
        let mut parent = LiveFrame::new(prices(0, 704)).unwrap();
        let node = bind_live_frame(&parent, &parse(name).unwrap()).unwrap();
        parent.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
        let mut live = parent.slice_rows(600, 704, &mut budget).unwrap();
        assert_eq!(live.frame().column(name).unwrap().get_f64(0), expected(600));
        let point = live.computed_checkpoint(name).unwrap();
        assert!(point.raw_rows <= volas_directive::lookback::lookback(&node).max(1));
        let state = point.stage_history().iter().find(|stage| matches!(stage, volas_directive::live::StageHistory::State(_))).unwrap();
        assert!(state.input().as_f64().is_some());
        let expected_width = state.input().len();
        let index = point.stage_history().iter().position(|stage| std::ptr::eq(stage, state)).unwrap();
        let binding = point.binding().clone();
        let words = state.input().as_f64().unwrap();
        let mut shifted = words.to_vec();
        // The typed EMA wrapper has one directive word, three binding
        // words, then the two-word history start and next-row cursor.
        assert_eq!(shifted[6], binding.covered.end as f64);
        shifted[6] += 1.0;
        for forged in [&words[..words.len() - 1], shifted.as_slice()] {
            let mut stages = point.stage_history().to_vec();
            stages[index] = volas_directive::live::StageHistory::State(Column::f64(forged.to_vec()));
            let bad = volas_directive::live::Checkpoint::with_window_history_in(
                binding.clone(), point.raw.to_vec(), point.observation_positions().unwrap().to_vec(),
                stages, point.observation_generations().to_vec(), &mut budget,
            ).unwrap();
            assert!(volas_directive::exec::validate_checkpoint_record(
                &node, &binding.key, binding.options, binding.history_start, &bad,
            ).is_err());
        }
        for row in 704..712 {
            live.append_rows(&prices(row, row + 1), &mut budget).unwrap();
            live.refresh_cached(Some(name), &mut budget).unwrap();
            let values = live.frame().column(name).unwrap();
            let last = values.len() - 1;
            assert!(values.is_valid(last));
            assert_eq!(values.get_f64(last).to_bits(), expected(row).to_bits());
            live = live.slice_rows(last, last + 1, &mut budget).unwrap();
            let point = live.computed_checkpoint(name).unwrap();
            let stage = point.stage_history().iter().find(|stage| matches!(stage, volas_directive::live::StageHistory::State(_))).unwrap();
            assert_eq!(stage.input().len(), expected_width);
        }
    }
}
