use super::*;

fn point(i: usize, width: usize, sparse: bool) -> Checkpoint {
    let mut budget = MemoryBudget::host_default();
    let words = volas_compute::StateWords::from_vec_in(vec![i as f64; width], &mut budget).unwrap();
    Checkpoint::with_state_in(
        test_binding(if sparse {
            i * 513 + 11
        } else {
            (i + 1) * ANCHOR_SPACING - 1
        }),
        words, &mut budget,
    )
    .unwrap()
}

#[test]
fn a_bank_can_grow_past_its_initial_capacity_when_later_states_are_shorter() {
    let mut store =
        AnchorStore::from_points(vec![point(0, ANCHOR_CHUNK_WORDS / 2, false)], 0).unwrap();
    for i in 1..3 {
        store
            .append(CheckpointRef::admit_owned(point(i, 1, false), 0, &mut MemoryBudget::host_default()).unwrap(), &mut MemoryBudget::host_default())
            .unwrap();
    }
    assert_eq!(store.chunks.len(), 1);
    assert_eq!(store.len, 3);
    assert_eq!(
        store.selected(0).state.as_ref().unwrap().len(),
        ANCHOR_CHUNK_WORDS / 2
    );
    assert_eq!(store.selected(2).state.as_deref(), Some([2.0].as_slice()));
}

#[test]
fn an_unshared_full_tail_opens_a_new_bank_at_both_capacity_limits() {
    for (count, width) in [(ANCHOR_CHUNK_POINTS, 1), (6, 1200)] {
        let mut store =
            AnchorStore::from_points((0..count).map(|i| point(i, width, false)).collect(), 0)
                .unwrap();
        let old = std::ptr::from_ref(store.chunks[0].points.get().point(count - 1));
        store
            .append(CheckpointRef::admit_owned(point(count, width, false), 0, &mut MemoryBudget::host_default()).unwrap(), &mut MemoryBudget::host_default())
            .unwrap();
        assert_eq!(store.chunks.len(), 2);
        assert_eq!(std::ptr::from_ref(&*store.selected(count - 1)), old);
        assert_eq!(
            store.selected(count).state.as_ref().unwrap()[0],
            count as f64
        );
    }
}

#[test]
fn collapsing_a_single_bank_index_preserves_its_offset_and_identity() {
    for sparse in [false, true] {
        let parent =
            AnchorStore::from_points((0..8).map(|i| point(i, 1, sparse)).collect(), 0).unwrap();
        let first = parent.selected(3);
        let mut budget = MemoryBudget::host_default();
        let workspace = anchor_workspace_in("test anchor directory", 2, 0, 1024, &mut budget).unwrap();
        let selected = AnchorStore::from_handles((3..5).map(|i| parent.selected(i)).collect(), &workspace).unwrap();
        let snapshot = AnchorSnapshot::from_store(selected, &mut budget).unwrap();
        assert_eq!(snapshot.len(), 2);
        assert!(snapshot.nearest(first.position() - 1).is_none());
        assert!(std::ptr::eq(&*snapshot.nearest(first.position()).unwrap(), &*first));
        assert_eq!(snapshot.nearest(usize::MAX).unwrap().position(), parent.position(4));
    }
}
