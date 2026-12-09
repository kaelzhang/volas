use std::sync::Arc;

use volas_compute::raw::indicators::MaStage;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, write_ring_state};
use volas_core::dataframe::{CachePublication, CacheStates, History, Reach, RingLayout, RingSnapshot, StateBuffer};
use volas_core::{Clock, Column, DType, DataFrame, IndicatorOptions, MaterializationPlan, MemoryBudget, Scalar, Validity};

fn assert_same_words(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (index, (&left, &right)) in left.iter().zip(right).enumerate() {
        assert_eq!(left.to_bits(), right.to_bits(), "word {index}");
    }
}

fn encode_twice(snapshot: RingSnapshot<'_>, words: &mut [f64]) {
    let end = snapshot.len();
    let mut repeated = vec![0.0; words.len()];
    write_ring_state(snapshot, 0..end, words).unwrap();
    write_ring_state(snapshot, 0..end, &mut repeated).unwrap();
    assert_same_words(words, &repeated);
}

#[test]
fn production_encoder_accepts_the_same_ring_snapshot_twice() {
    let options = IndicatorOptions { window_clock: Clock::Positions, ..IndicatorOptions::default() };
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(5, 0).unwrap()), options).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let prices = Column::f64_with(vec![-0.0, 99.0, nan, 2.0],
        Validity::from_valid_iter(4, [true, false, true, true]).unwrap()).unwrap();
    let mut plan = MaterializationPlan::new("ring snapshot", prices.len());
    let slot = plan.push_workspace(0, 1 << 20);
    let mut budget = MemoryBudget::host_default();
    let mut admitted = plan.admit(&mut budget).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();

    let pass = codec.capture_pass(&[&prices], 0, 0..prices.len(), &[], &workspace).unwrap();
    let mut data = DataFrame::new(vec!["price".into()], vec![prices], None).unwrap();
    let binding_key: Arc<str> = Arc::from("average(price)");
    let binding = data.checkpoint_binding(binding_key.clone(), options, 0, data.height()).unwrap();
    let states = StateBuffer::word_pair_in_budget([Some(pass.after), Some(pass.before)], 0, &mut budget).unwrap();
    data.publish_computed("average", CachePublication::Install {
        values: pass.values,
        directive: Arc::new(()),
        reach: Reach { lookback: 4, resume: 0, continuation: 0, history: History::Carried },
        states,
        anchors: Vec::new(),
        options,
        binding_key: binding_key.clone(),
        source_binding: Some(binding),
    }).unwrap();
    let row = data.height();
    let next = DataFrame::new(vec!["price".into()], vec![Column::f64(vec![3.0])], None).unwrap();
    data.append(&next).unwrap();
    // The old endpoint precedes the fixed ring width. Publish the exact
    // endpoint through range continuation, then open the ring on its next row.
    let before = data.copy_computed_checkpoint_words("average").unwrap().unwrap();
    let mut state = codec.restore(&before, &workspace).unwrap();
    let value = codec.advance_row(&mut state, row, &[Some(3.0)], options.window_clock, &workspace).unwrap();
    assert_eq!(value, None);
    let mut after = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut after).unwrap();
    let tail = Column::f64_with(vec![0.0], Validity::from_valid_iter(1, [false]).unwrap()).unwrap();
    let binding = data.checkpoint_binding(binding_key, options, 0, data.height()).unwrap();
    data.publish_computed("average", CachePublication::Rows {
        from: row, tail: &tail, continues: true, states: CacheStates::Words([Some(after), Some(before)]),
        anchors: Vec::new(), pending: None, source_binding: Some(binding),
    }).unwrap();
    let expected = codec.capture_pass(&[data.column("price").unwrap()], 0, 0..data.height(), &[], &workspace).unwrap();
    let continuation = data.continuation().unwrap();
    let cache = &continuation.computed[0];
    assert_same_words(&cache.state.as_ref().unwrap().words, &expected.after);
    assert_same_words(&cache.state_before_last.as_ref().unwrap().words, &expected.before);

    let row = data.height();
    data.append(&next).unwrap();
    let mut layouts = [RingLayout::default()];
    codec.ring_layouts(&mut layouts).unwrap();
    let advanced = data.advance_computed_in("average", &workspace, |data, session| {
        session.step_ring_words_in(
            data, &layouts, codec.max_state_words()?,
            |words, seeds| codec.seed_ring(words, seeds).ok(),
            encode_twice,
            |_, ring, storage, resident| {
                let value = codec.advance_ring(ring, 0, row, &[Some(3.0)], options.window_clock,
                    storage.unwrap(), resident)?;
                Ok(Some(value.map_or(Scalar::NA(DType::F64), Scalar::F64)))
            },
        )?;
        Ok(())
    }).unwrap();
    assert_eq!(advanced, Some(Scalar::NA(DType::F64)));
    let prices = data.column("price").unwrap();
    let expected = codec.capture_pass(&[prices], 0, 0..data.height(), &[], &workspace).unwrap();
    let continuation = data.continuation().unwrap();
    let cache = &continuation.computed[0];
    assert_same_words(&cache.state.as_ref().unwrap().words, &expected.after);
    assert_same_words(&cache.state_before_last.as_ref().unwrap().words, &expected.before);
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
            vec![Column::f64(rows.clone().map(|i| 20.0 + i as f64).collect()),
                Column::f64(rows.map(|i| 18.0 + i as f64).collect())]
        };
        let names = vec!["high".into(), "low".into()];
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
        let mut admitted = plan.admit(&mut budget).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        let mut frame = DataFrame::new(names.clone(), columns(0..10), None).unwrap();
        let key: Arc<str> = Arc::from("band(high,low)");
        let binding = frame.checkpoint_binding(key.clone(), options, 0, 10).unwrap();
        let pass = codec.capture_pass(&frame.columns().iter().take(slots).collect::<Vec<_>>(), 0, 0..10, &[], &workspace).unwrap();
        let states = StateBuffer::word_pair_in_budget([Some(pass.after), Some(pass.before)], 0, &mut budget).unwrap();
        frame.publish_computed("band", CachePublication::Install {
            values: pass.values, directive: Arc::new(()), states, anchors: Vec::new(), options,
            reach: Reach { lookback: period - 1, resume: 0, continuation: 0, history: History::Carried },
            binding_key: key.clone(), source_binding: Some(binding),
        }).unwrap();

        let expected = |end| codec.capture_pass(&prices[..slots].iter().collect::<Vec<_>>(), 0, 0..end, &[], &workspace).unwrap();
        for row in 10..13 {
            let mut layouts = [RingLayout::default()];
            codec.ring_layouts_for_prefix(row + 1, &mut layouts).unwrap();
            frame.append(&DataFrame::new(names.clone(), columns(row..row + 1), None).unwrap()).unwrap();
            let values = prices[..slots].iter().map(|column| Some(column.get_f64(row))).collect::<Vec<_>>();
            let advanced = frame.advance_computed_in("band", &workspace, |df, session| {
                session.step_ring_words_in(
                    df, &layouts, codec.state_words_for_prefix(row + 1)?,
                    |words, seeds| codec.seed_ring(words, seeds).ok(), encode_twice,
                    |_, ring, storage, resident| {
                        let value = codec.advance_ring(ring, 0, row, &values, codec.clock(), storage.unwrap(), resident)?;
                        assert_eq!(value, None);
                        Ok(Some(Scalar::NA(DType::F64)))
                    },
                )?;
                Ok(())
            }).unwrap();
            if row == 11 {
                assert_eq!(advanced, None);
                let before = frame.copy_computed_checkpoint_words("band").unwrap().unwrap();
                let mut owned = codec.restore(&before, &workspace).unwrap();
                assert_eq!(codec.advance_row(&mut owned, row, &values, codec.clock(), &workspace).unwrap(), None);
                let mut after = vec![0.0; owned.word_len()];
                codec.write_words(&owned, &mut after).unwrap();
                let binding = frame.checkpoint_binding(key.clone(), options, 0, row + 1).unwrap();
                let missing = Column::f64_with(vec![0.0], Validity::from_valid_iter(1, [false]).unwrap()).unwrap();
                frame.publish_computed("band", CachePublication::Rows {
                    from: row, tail: &missing, continues: true, states: CacheStates::Words([Some(after), Some(before)]),
                    anchors: Vec::new(), pending: None, source_binding: Some(binding),
                }).unwrap();
            } else {
                assert_eq!(advanced, Some(Scalar::NA(DType::F64)));
            }
            let checkpoint = frame.continuation().unwrap();
            let published = &checkpoint.computed[0];
            let pass = expected(row + 1);
            assert_same_words(&published.state.as_ref().unwrap().words, &pass.after);
            assert_same_words(&published.state_before_last.as_ref().unwrap().words, &pass.before);
        }
    }
}
