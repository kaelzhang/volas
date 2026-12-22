use super::*;

#[test]
fn admitted_capacity_is_kept_while_shorter_views_live_and_lost_to_a_longer_one() {
    let mut values = Vec::with_capacity(8);
    values.push(1.0);
    let mut buffer = Buffer::from_vec(values);
    assert!(buffer.has_tail(7));
    assert!(!buffer.has_tail(8));
    let pointer = buffer.as_ptr();
    buffer.try_reserve(1).unwrap();
    assert_eq!(buffer.as_ptr(), pointer);
    let mut alias = buffer.clone();
    // Both views sit at the end: the first to append wins it in place.
    assert!(buffer.has_tail(1));
    assert!(alias.has_tail(1));
    buffer.try_reserve(1).unwrap();
    assert_eq!(buffer.as_ptr(), pointer);
    buffer.append(&[2.]);
    assert_eq!(buffer.as_ptr(), pointer);
    assert_eq!(alias.as_slice(), &[1.]);
    assert_eq!(buffer.as_slice(), &[1., 2.]);
    // The shorter view cannot write past itself any more: it grows into a copy.
    assert!(!alias.has_tail(0));
    alias.try_reserve(1).unwrap();
    assert_ne!(alias.as_ptr(), pointer);
    assert!(alias.has_tail(1));
    alias.append(&[3.]);
    assert_eq!(alias.as_slice(), &[1., 3.]);
    assert_eq!(buffer.as_slice(), &[1., 2.]);
}

#[test]
fn borrowed_capacity_is_prepared_before_it_becomes_unique() {
    let budget = crate::MemoryBudget::tracked();
    let slab = Buffer::try_slab_with_reservation(vec![1i64, 2, 3], budget.try_reserve(0, "test slab").unwrap()).unwrap();
    let values = slab(0..3, false, None).unwrap();
    let mut buffer = slab(1..3, false, None).unwrap();
    assert!(!buffer.has_tail(0));
    buffer.try_reserve(1).unwrap();
    assert!(buffer.has_tail(1));
    buffer.extend_from_slice(&[4]);
    assert_eq!(values.as_slice(), &[1, 2, 3]);
    assert_eq!(buffer.as_slice(), &[2, 3, 4]);
}

#[test]
fn shared_and_borrowed_growth_keeps_amortized_spare() {
    let mut full = Vec::with_capacity(128);
    full.resize(128, 7i64);
    let shared = Buffer::from_vec(full);
    let snapshot = shared.clone();
    let budget = crate::MemoryBudget::tracked();
    let slab = Buffer::try_slab_with_reservation(vec![7i64; 128], budget.try_reserve(0, "test slab").unwrap()).unwrap();
    let borrowed = slab(0..128, false, None).unwrap();
    for mut buffer in [shared, borrowed] {
        buffer.try_reserve(1).unwrap();
        buffer.extend_from_slice(&[8]);
        assert!(buffer.has_tail(1), "COW growth must retain spare after its first append");
        let pointer = buffer.as_ptr();
        buffer.try_reserve(1).unwrap();
        assert_eq!(buffer.as_ptr(), pointer);
    }
    assert_eq!(snapshot.as_slice(), &[7; 128]);
}

#[test]
fn slice_with_spare_and_in_place_compaction_reject_overflow_and_shared_views() {
    let buffer = Buffer::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0]);
    let try_slice = |spare: usize| -> crate::Result<Buffer<f64>> {
        let budget = crate::MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "buffer slice values")?;
        buffer.try_copy_range_funded(0, 2, spare, &mut res, "buffer slice values")
    };
    assert!(matches!(
        try_slice(usize::MAX),
        Err(crate::VolasError::Overflow(message)) if message == "cannot reserve buffer slice values: capacity overflow"
    ));
    let host = u128::from(crate::host_memory());
    let over_host = (crate::host_memory() / 8 + 2) as usize;
    assert!(matches!(
        try_slice(over_host),
        Err(crate::VolasError::Memory(failure))
            if failure.origin == crate::MemoryRefusalOrigin::HostCap
                && failure.limit_bytes == host
                && failure.requested_bytes > host
    ));
    assert!(!buffer.can_compact_in_place(0, 2, usize::MAX));
    assert!(buffer.can_compact_in_place(2, 4, 2));
    assert!(!buffer.can_compact_in_place(2, 4, 1));
    assert!(!buffer.can_compact_in_place(2, 4, 3));

    // A held keepalive blocks in-place compaction just like a clone.
    let exported = buffer.try_keepalive().unwrap();
    assert!(!buffer.is_sole_owner());
    assert!(!buffer.can_compact_in_place(2, 4, 2));
    drop(exported);
    assert!(buffer.is_sole_owner());
}
