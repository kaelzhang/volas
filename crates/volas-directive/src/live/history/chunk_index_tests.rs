use super::*;
fn point(i: usize, width: usize) -> Checkpoint {
    let mut budget = MemoryBudget::host_default();
    let words = volas_compute::StateWords::from_vec_in(vec![i as f64; width], &mut budget).unwrap();
    Checkpoint::with_state_in(test_binding((i + 1) * ANCHOR_SPACING - 1), words, &mut budget).unwrap()
}

#[test]
fn a_uniform_index_does_not_read_an_unrelated_tail_to_locate_a_bank() {
    let store = AnchorStore::from_points((0..300).map(|i| point(i, 1)).collect(), 0).unwrap();
    assert_ne!(store.stride, 0);
    TAIL_INDEX_READS.with(|reads| reads.set(0));
    for slot in [0, 127, 128, 299] {
        assert_eq!(store.selected(slot).state.as_ref().unwrap()[0], slot as f64);
    }
    assert_eq!(TAIL_INDEX_READS.with(std::cell::Cell::get), 0,
        "the cached uniform span already identifies the target bank");
}

#[test]
fn uniform_chunks_cache_their_span_and_shared_partial_tails_invalidate_it() {
    let mut store = AnchorStore::from_points((0..300).map(|i| point(i, 1)).collect(), 0).unwrap();
    assert_eq!(store.stride as usize, ANCHOR_CHUNK_POINTS);
    assert_eq!(store.index().stride, store.stride);
    let held = store.selected(299);
    store.append(CheckpointRef::admit_owned(point(300, 1), 0, &mut MemoryBudget::host_default()).unwrap(), &mut MemoryBudget::host_default()).unwrap();
    assert_eq!(store.stride, 0);
    assert_eq!(held.state.as_ref().unwrap()[0], 299.);
    assert_eq!(store.selected(300).state.as_ref().unwrap()[0], 300.);
}

#[test]
fn variable_widths_clipping_and_partial_batch_extensions_invalidate_the_span() {
    assert_eq!(AnchorStore::from_points(vec![], 0).unwrap().stride, 0);
    let mixed = AnchorStore::from_points(
        (0..300)
            .map(|i| point(i, if i < 128 { 1 } else { 4097 }))
            .collect(),
        0,
    )
    .unwrap();
    assert_eq!(mixed.stride, 0);
    let mut store =
        AnchorStore::from_points((0..256).map(|i| point(i, 1)).collect(), 0).unwrap();
    let mut budget = MemoryBudget::host_default();
    store
        .extend(
            AnchorStore::from_points((256..300).map(|i| point(i, 1)).collect(), 0).unwrap(),
            &mut budget,
        )
        .unwrap();
    assert_eq!(store.stride as usize, ANCHOR_CHUNK_POINTS);
    let AnchorSnapshot::Many(clipped) = store.index().range_slots(96, 290, &mut budget).unwrap() else {
        panic!("multiple chunks");
    };
    assert_eq!(clipped.get().stride, 0);
    assert_eq!(clipped.get().selected(0).state.as_ref().unwrap()[0], 96.);
    store
        .extend(
            AnchorStore::from_points((300..344).map(|i| point(i, 1)).collect(), 0).unwrap(),
            &mut budget,
        )
        .unwrap();
    assert_eq!(store.stride, 0);
    assert_eq!(store.selected(343).state.as_ref().unwrap()[0], 343.);
}
