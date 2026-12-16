use volas_compute::metadata::MaStage;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome, write_ring_state};
use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot};
use volas_core::materialization::{MaterializationPlan, StateWorkspace};
use volas_core::{Column, MemoryBudget, Validity};
use volas_compute::{Clock, IndicatorOptions};

fn assert_same_words(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (index, (&left, &right)) in left.iter().zip(right).enumerate() {
        assert_eq!(left.to_bits(), right.to_bits(), "word {index}");
    }
}

fn encode_twice(snapshot: RingSnapshot<'_>, words: &mut [f64]) -> volas_core::Result<()> {
    let end = snapshot.len();
    let mut repeated = vec![0.0; words.len()];
    write_ring_state(snapshot, 0..end, words)?;
    write_ring_state(snapshot, 0..end, &mut repeated)?;
    assert_same_words(words, &repeated);
    Ok(())
}

#[test]
fn production_encoder_accepts_the_same_ring_snapshot_twice() {
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(5, 0).unwrap()), options).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let prices = Column::f64_with(
        vec![-0.0, 99.0, nan, 2.0],
        Validity::from_valid_iter(4, [true, false, true, true]).unwrap(),
    )
    .unwrap();
    let mut plan = MaterializationPlan::new("ring snapshot", 6);
    let slot = plan.push_workspace(0, 1 << 20);
    let mut budget = MemoryBudget::host_default();
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();

    let pass = codec.capture_pass(&[&prices], 0, 0..prices.len(), &[], &workspace).unwrap();
    // Row 4: the old endpoint precedes the fixed ring width; advance through owned state first.
    let before = pass.after;
    let mut state = codec.restore(&before, &workspace).unwrap();
    let value = codec.advance_row(&mut state, 4, &[Some(3.0)], options.window_clock, &workspace).unwrap();
    assert_eq!(value, StepOutcome::Value(None));
    let mut after = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut after).unwrap();

    let prices5 = Column::f64_with(
        vec![-0.0, 99.0, nan, 2.0, 3.0],
        Validity::from_valid_iter(5, [true, false, true, true, true]).unwrap(),
    )
    .unwrap();
    let expected5 = codec.capture_pass(&[&prices5], 0, 0..5, &[], &workspace).unwrap();
    assert_same_words(&after, &expected5.after);
    assert_same_words(&before, &expected5.before);

    // Row 5: open the ring on the fixed-width endpoint and advance with `encode_twice`.
    let mut layouts = [RingLayout::default()];
    codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
    let required = RingBuffer::required_bytes(&layouts).unwrap();
    let mut state_ws = StateWorkspace::admit("ring snapshot state", 0, required * 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut reservation = state_ws.claim(1, required).unwrap();
    let mut seeds = [RingSeed::default()];
    codec.seed_ring(&after, &mut seeds).unwrap();
    let mut ring = RingBuffer::open(&layouts, &seeds, after.len(), encode_twice, &mut reservation)
        .unwrap()
        .unwrap();

    let next_words = codec.state_words_for_prefix(usize::MAX).unwrap();
    let resident = ring.allocated_bytes();
    {
        let mut step = ring.step(RingRow::Last, next_words);
        let outcome = codec
            .advance_scalar_ring(&mut step, 0, 5, &[Some(3.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), options.window_clock, &workspace, resident)
            .unwrap();
        assert_eq!(outcome, StepOutcome::Value(None));
        assert!(step.prepare());
    }
    assert!(ring.commit_staged());

    let prices6 = Column::f64_with(
        vec![-0.0, 99.0, nan, 2.0, 3.0, 3.0],
        Validity::from_valid_iter(6, [true, false, true, true, true, true]).unwrap(),
    )
    .unwrap();
    let expected6 = codec.capture_pass(&[&prices6], 0, 0..6, &[], &workspace).unwrap();
    let mut got_after = vec![0.0; ring.snapshot_len(RingRow::Last)];
    let mut got_before = vec![0.0; ring.snapshot_len(RingRow::Previous)];
    ring.write_snapshot(RingRow::Last, &mut got_after).unwrap();
    ring.write_snapshot(RingRow::Previous, &mut got_before).unwrap();
    assert_same_words(&got_after, &expected6.after);
    assert_same_words(&got_before, &expected6.before);
}

#[test]
fn acceleration_bands_admit_ring_storage_for_the_next_physical_prefix() {
    let period = 2_000_000_001;
    for kernel in [
        IndicatorKernel::MovingAverage(MaStage::new(period, 0).unwrap()),
        IndicatorKernel::AccelerationBand { period, upper: true },
        IndicatorKernel::AccelerationBand { period, upper: false },
    ] {
        let options = IndicatorOptions::default();
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let columns = |rows: std::ops::Range<usize>| {
            vec![
                Column::f64(rows.clone().map(|i| 20.0 + i as f64).collect()),
                Column::f64(rows.map(|i| 18.0 + i as f64).collect()),
            ]
        };
        let prices = columns(0..13);
        let mut layout = [RingLayout::default()];
        codec.ring_layouts_for_prefix(11, &mut layout).unwrap();
        let slots = usize::from(layout[0].slots);
        assert_eq!(layout[0].reach, 11);
        assert!(layout[0].live_bytes().unwrap() < 4096);
        let mut grown = [RingLayout::default()];
        codec.ring_layouts_for_prefix(12, &mut grown).unwrap();
        assert_eq!(grown[0].reach, 12);
        assert!(grown[0].live_bytes().unwrap() > layout[0].live_bytes().unwrap());

        let mut plan = MaterializationPlan::new("short acceleration bands", 13);
        let slot = plan.push_workspace(0, 1 << 15);
        let mut budget = MemoryBudget::host_default();
        let mut _s = budget.scope();
        let mut admitted = plan.admit(&mut _s).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish(); _s.commit();

        let head = columns(0..10);
        let pass = codec
            .capture_pass(&head.iter().take(slots).collect::<Vec<_>>(), 0, 0..10, &[], &workspace)
            .unwrap();
        let mut current_after = pass.after;
        let mut current_before;

        let expected = |end| {
            codec
                .capture_pass(&prices[..slots].iter().collect::<Vec<_>>(), 0, 0..end, &[], &workspace)
                .unwrap()
        };

        let mut ring: Option<RingBuffer> = None;
        let mut state_ws = StateWorkspace::admit("accel band ring", 0, 1 << 16, &mut volas_core::MemoryBudget::host_default()).unwrap();

        for row in 10..13 {
            let mut layouts = [RingLayout::default()];
            codec.ring_layouts_for_prefix(row + 1, &mut layouts).unwrap();
            let values = prices[..slots]
                .iter()
                .map(|column| Some(column.get_f64(row)))
                .collect::<Vec<_>>();
            let next_words = codec.state_words_for_prefix(row + 1).unwrap();

            let layout_matches = ring.as_ref().is_some_and(|r| r.matches_layouts(&layouts));
            if ring.is_none() {
                let required = RingBuffer::required_bytes(&layouts).unwrap();
                let mut reservation = state_ws.claim(1, required).unwrap();
                let mut seeds = [RingSeed::default()];
                codec.seed_ring(&current_after, &mut seeds).unwrap();
                ring = RingBuffer::open(&layouts, &seeds, current_after.len(), encode_twice, &mut reservation)
                    .unwrap();
            }

            if ring.as_ref().is_some_and(|r| r.matches_layouts(&layouts)) {
                let r = ring.as_mut().unwrap();
                let resident = r.allocated_bytes();
                {
                    let mut step = r.step(RingRow::Last, next_words);
                    let value = codec
                        .advance_scalar_ring(&mut step, 0, row, &values.iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), codec.clock(), &workspace, resident)
                        .unwrap();
                    assert_eq!(value, StepOutcome::Value(None));
                    assert!(step.prepare());
                }
                assert!(r.commit_staged());
                current_after = vec![0.0; r.snapshot_len(RingRow::Last)];
                current_before = vec![0.0; r.snapshot_len(RingRow::Previous)];
                r.write_snapshot(RingRow::Last, &mut current_after).unwrap();
                r.write_snapshot(RingRow::Previous, &mut current_before).unwrap();
                assert_ne!(row, 11, "row 11 should have outgrown the prefix-11 ring layout");
            } else {
                // Prefix grew beyond the active ring layout (row == 11): fall back to owned restore/advance.
                assert_eq!(row, 11);
                assert!(!layout_matches);
                ring = None;
                let before = current_after.clone();
                let mut owned = codec.restore(&before, &workspace).unwrap();
                assert_eq!(
                    codec.advance_row(&mut owned, row, &values, codec.clock(), &workspace).unwrap(),
                    StepOutcome::Value(None),
                );
                let mut after = vec![0.0; owned.word_len()];
                codec.write_words(&owned, &mut after).unwrap();
                current_after = after;
                current_before = before;
            }

            let pass = expected(row + 1);
            assert_same_words(&current_after, &pass.after);
            assert_same_words(&current_before, &pass.before);
        }
    }
}

#[test]
fn sparse_positions_recover_each_rolling_formula_after_the_missing_bars_expire() {
    use volas_core::Scalar;

    let cases = [
        (IndicatorKernel::ChaikinMoneyFlow { period: 3 }, 3, 0.5),
        (IndicatorKernel::VolumeRatio { period: 3 }, 4, f64::INFINITY),
        (IndicatorKernel::Coppock { period: 3, long: 2, short: 1 }, 5, 400.0),
        (IndicatorKernel::MoneyFlowIndex { period: 3 }, 4, 100.0),
        (IndicatorKernel::Kst, 45, 100.0 * (1023.0 + 2.0 * 32767.0 + 3.0 * 1048575.0 + 4.0 * 1073741823.0)),
        (IndicatorKernel::AccelerationBand { period: 3, upper: true }, 3, 0.0),
        (IndicatorKernel::IntradayMomentum { period: 3 }, 3, 100.0),
        (IndicatorKernel::EaseOfMovement { period: 3 }, 4, 2.0),
        (IndicatorKernel::UltimateOscillator { periods: [2, 3, 4] }, 5, 75.0),
        (IndicatorKernel::WilliamsVariableAccumulationDistribution { period: 3 }, 3, 6.0),
        (IndicatorKernel::Beta { period: 3 }, 4, 1.0),
    ];
    let origin = 7;
    let clock = Clock::Positions;
    let workspace = MemoryBudget::with_cap(Some(1 << 20)).workspace("sparse positions");
    for (kind, (kernel, ready, constant)) in cases.into_iter().enumerate() {
        let codec = IndicatorCodec::new(kernel, IndicatorOptions { window_clock: clock, ..Default::default() }).unwrap();
        let bar = |row: usize| {
            let low = row as f64;
            let (high, open, close, volume) = (low + 4.0, low + 1.0, low + 3.0, 4.0);
            match kind {
                0 | 3 => vec![high, low, close, volume],
                1 => vec![close, volume],
                2 | 4 => vec![2.0_f64.powi(row as i32)],
                5 => vec![low, low],
                6 => vec![open, close],
                7 => vec![high, low, 200_000_000.0],
                8 => vec![high, low, close],
                9 => vec![open, high, low, close, volume],
                10 => vec![close, close],
                _ => unreachable!(),
            }
        };
        let mut sparse = codec.start(origin, &workspace).unwrap();
        let mut expanded = codec.start(origin, &workspace).unwrap();
        let step = |state: &mut _, row, values: &[Option<f64>]| {
            let StepOutcome::Value(actual) = codec.advance_row(state, row, values, clock, &workspace).unwrap() else {
                panic!("fixed numeric inputs do not decline");
            };
            actual.map(f64::to_bits)
        };
        for row in origin..origin + 50 {
            let values: Vec<_> = bar(row).into_iter().map(Some).collect();
            step(&mut sparse, row, &values);
            step(&mut expanded, row, &values);
        }
        let mut checkpoint = vec![0.0; sparse.word_len()];
        codec.write_words(&sparse, &mut checkpoint).unwrap();
        let count = codec.ring_node_count().unwrap();
        let mut layouts = vec![RingLayout::default(); count];
        codec.ring_layouts_for_prefix(usize::MAX, &mut layouts).unwrap();
        let mut seeds = vec![RingSeed::default(); count];
        codec.seed_ring(&checkpoint, &mut seeds).unwrap();
        let required = RingBuffer::required_bytes(&layouts).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(1 << 20));
        let mut state_workspace = StateWorkspace::admit("sparse ring", 1, required, &mut budget).unwrap();
        let mut reservation = state_workspace.claim(1, required).unwrap();
        let mut ring = RingBuffer::open(&layouts, &seeds, checkpoint.len(), encode_twice, &mut reservation).unwrap().unwrap();
        let resident = ring.allocated_bytes();
        let end_gap = origin + 60;
        for row in origin + 50..end_gap {
            let missing = vec![None; bar(row).len()];
            assert_eq!(step(&mut expanded, row, &missing), None);
        }
        for row in end_gap..end_gap + ready + 2 {
            let values = bar(row);
            let want = (row + 1 - end_gap >= ready).then(|| {
                if kind == 5 { (row as f64 - 1.0).to_bits() } else { constant.to_bits() }
            });
            let expanded_values: Vec<_> = values.iter().copied().map(Some).collect();
            assert_eq!(step(&mut expanded, row, &expanded_values), want, "expanded {kind} at {row}");
            assert_eq!(step(&mut sparse, row, &expanded_values), want, "sparse {kind} at {row}");
            let values: Vec<_> = values.into_iter().map(Scalar::F64).collect();
            let mut borrowed = ring.step(RingRow::Last, checkpoint.len());
            let StepOutcome::Value(actual) = codec.advance_scalar_ring(&mut borrowed, 0, row, &values, clock, &workspace, resident).unwrap() else {
                panic!("fixed numeric inputs do not decline");
            };
            assert_eq!(actual.map(f64::to_bits), want, "borrowed {kind} at {row}");
            assert!(borrowed.prepare());
            assert!(ring.commit_staged());
            codec.write_words(&sparse, &mut checkpoint).unwrap();
            let mut output = vec![0.0; checkpoint.len()];
            ring.write_snapshot(RingRow::Last, &mut output).unwrap();
            assert_same_words(&checkpoint, &output);
            codec.inspect_words(checkpoint.len(), |i| checkpoint[i]).unwrap();
            sparse = codec.restore(&checkpoint, &workspace).unwrap();
        }
    }
}
