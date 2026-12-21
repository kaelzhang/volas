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
    let mut budget = MemoryBudget::with_cap(4 << 20);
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
        let mut continued = fork.slice_rows(last + 1, last + 2, &mut budget).unwrap();
        assert_eq!(continued.origin(), row + 1);
        continued.refresh_cached(Some(name), &mut budget).unwrap();
        let value = continued.frame().column(name).unwrap();
        assert!(value.is_valid(0));
        assert_eq!(value.get_f64(0).to_bits(), 100.0_f64.to_bits());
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
            let mut budget = MemoryBudget::with_cap(2 << 20);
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
    let mut baseline = None;
    for gap in [16, 128, 512] {
        let budget_handle = volas_core::BudgetLedgerHandle::with_cap(4 << 20);
        let mut budget = budget_handle.open_budget();
        let seed = data(&[Some(3.0), Some(1.0), Some(9.0), Some(5.0), None], &[0.0; 5]);
        let mut frame = LiveFrame::bounded(seed, 1, &[name], Default::default(), &mut budget).unwrap();
        for _ in 0..gap {
            frame.append_folded(&data(&[None, None], &[1.0, 0.0]), true, &mut budget).unwrap();
            frame.refresh_cached(Some(name), &mut budget).unwrap();
        }
        let committed = budget_handle.committed();
        let snapshot = frame.encode_continuation(&mut budget).unwrap();
        // AR6 (M19 / V-08 / V-11) admitted LiveFrame's fixed metadata containers onto the
        // ledger (~2,950 B independent of gap count: AdmittedHashMap<Arc<str>, ComputedMeta>
        // ~1,804 B + Lead AdmittedArc<AdmittedHashMap<String, Column>> ~620 B + CheckpointRef
        // AdmittedArc ~120 B + SourceDirectory AdmittedVec<GenerationSpan> ~400 B), raising
        // the fixed per-frame footprint from ~2.6 KiB (a521e005) to ~5.6 KiB.
        assert!(committed < 7168, "{gap} gaps retained {committed} bytes");
        if let Some(base) = baseline {
            assert!(
                committed <= base + 512,
                "{gap} gaps grew by {} bytes over 16 gaps (base {base}, retained {committed})",
                committed.saturating_sub(base),
            );
        } else {
            baseline = Some(committed);
        }
        let physical = frame.frame().try_clone_in_budget(&mut budget).unwrap();
        let restored = LiveFrame::restore(physical, snapshot.as_bytes(), &mut budget).unwrap();
        assert_eq!(restored.origin(), frame.origin());
        assert_eq!(restored.visible_view().height(), frame.visible_view().height());
        assert_eq!(
            restored.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)),
            frame.visible_view().resolve_visible_row(volas_directive::live::VisRow(0)),
        );
        drop(snapshot);
        frame = restored;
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
        let mut budget = MemoryBudget::with_cap(4 << 20);
        let mut parent = LiveFrame::new(prices(0, 704)).unwrap();
        let node = bind_live_frame(&parent, &parse(name).unwrap()).unwrap();
        parent.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
        let mut live = parent.slice_rows(600, 704, &mut budget).unwrap();
        assert_eq!(live.frame().column(name).unwrap().get_f64(0), expected(600));
        for row in 704..712 {
            live.append_rows(&prices(row, row + 1), &mut budget).unwrap();
            live.refresh_cached(Some(name), &mut budget).unwrap();
            let values = live.frame().column(name).unwrap();
            let last = values.len() - 1;
            assert!(values.is_valid(last));
            assert_eq!(values.get_f64(last).to_bits(), expected(row).to_bits());
            live = live.slice_rows(last, last + 1, &mut budget).unwrap();
        }
    }
}
