use std::sync::Arc;

use volas_compute::raw::indicators::MaStage;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, write_ring_state};
use volas_core::dataframe::{CachePublication, History, Reach, RingLayout, RingSnapshot, StateBuffer};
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
        binding_key,
        source_binding: Some(binding),
    }).unwrap();
    let row = data.height();
    let next = DataFrame::new(vec!["price".into()], vec![Column::f64(vec![3.0])], None).unwrap();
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
