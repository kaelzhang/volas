use super::*;

fn frame(values: &[Option<f64>]) -> DataFrame {
    let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    let values = values.iter().map(|value| value.unwrap_or_default()).collect();
    DataFrame::new(vec!["close".into()], vec![Column::f64_with(values, valid).unwrap()], None).unwrap()
}

const CACHE: &str = "adaptive";

fn step_workspace(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("cache step", 1);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

#[test]
fn wide_acceleration_bands_refresh_from_short_rings() {
    let bars = |rows| DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64(vec![105.0; rows]), Column::f64(vec![95.0; rows]), Column::f64(vec![100.0; rows])],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    for text in ["accbands:2147483647", "accbands.upper:2147483647", "accbands.lower:2147483647"] {
        let mut data = bars(10);
        let parsed = crate::parse(text).unwrap();
        let node = Arc::new(crate::bind_frame(&parsed, &|name| data.has_column(name), text).unwrap());
        PreparedCache::prepare(&data, &node, CACHE, 0, options).unwrap().publish(&mut data).unwrap();
        data.append(&bars(1)).unwrap();
        assert!(advance_cached_in(&mut data, CACHE, &node, (10, 0), None, &step_workspace(16_384))
            .unwrap().is_some(), "{text}");

        // The next row needs a larger physical ring. The ordinary refresh
        // must publish an admitted successor even when the old ring declines it.
        data.append(&bars(1)).unwrap();
        let (published, refresh) = refresh_cached(&mut data, Some(CACHE), None);
        refresh.unwrap();
        assert!(published, "{text}");
        let (values, after, before) = crate::exec::execute_with_states(&data, &node, options).unwrap();
        assert!(data.column(CACHE).unwrap().equals(&values), "{text}");
        let carried = data.continuation().unwrap();
        let cache = &carried.computed[0];
        assert_eq!(cache.state.as_ref().map(|state| state.words.as_slice()), after.as_deref(), "{text}");
        assert_eq!(cache.state_before_last.as_ref().map(|state| state.words.as_slice()), before.as_deref(), "{text}");
    }
}

#[test]
fn adaptive_cache_steps_in_its_ring_without_owned_restore_capacity() {
    use volas_compute::raw::indicators::MaStage;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let options = IndicatorOptions::default();
    let period = 2048;
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(period, 6).unwrap()), options).unwrap();
    assert_eq!(codec.ring_node_count().unwrap(), 1);
    let mut data = frame(&(0..period + 2).map(|row| Some(20.0 + (row % 17) as f64)).collect::<Vec<_>>());
    let text = "kama:2048";
    let parsed = crate::parse(text).unwrap();
    let node = Arc::new(crate::bind_frame(&parsed, &|name| data.has_column(name), text).unwrap());
    PreparedCache::prepare(&data, &node, CACHE, 0, options).unwrap().publish(&mut data).unwrap();
    data.append(&frame(&[Some(31.0)])).unwrap();
    let row = data.height() - 1;
    assert!(advance_cached(&mut data, CACHE, &node, (row, 0), None).unwrap().is_some());

    data.append(&frame(&[Some(27.0)])).unwrap();
    let row = data.height() - 1;
    let state = data.computed_resume_buffer(CACHE).unwrap();
    // Leave room for the candidate and borrowed scratch, below the owned restore peak.
    let bytes = state.allocated_bytes() + codec.max_state_words().unwrap() as u128 * 8
        + codec.peak_state_bytes().unwrap() - period as u128 * 8;
    assert!(advance_cached_in(&mut data, CACHE, &node, (row, 0), None, &step_workspace(bytes))
        .unwrap().is_some());
    let (values, after, before) = crate::exec::execute_with_states(&data, &node, options).unwrap();
    assert!(data.column(CACHE).unwrap().equals(&values));
    let continuation = data.continuation().unwrap();
    let cache = &continuation.computed[0];
    let bits = |words: &[f64]| words.iter().map(|word| word.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&cache.state.as_ref().unwrap().words), bits(&after.unwrap()));
    assert_eq!(bits(&cache.state_before_last.as_ref().unwrap().words), bits(&before.unwrap()));
}
