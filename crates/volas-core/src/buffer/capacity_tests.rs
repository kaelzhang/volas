use super::*;

#[test]
fn a_view_keeps_the_existing_storage_size() {
    assert_eq!(std::mem::size_of::<Owner<f64>>(), 2 * std::mem::size_of::<usize>());
    assert_eq!(std::mem::size_of::<Buffer<i64>>(), 4 * std::mem::size_of::<usize>());
    assert_eq!(std::mem::size_of::<Buffer<f64>>(), 5 * std::mem::size_of::<usize>());
}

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
fn exported_weak_owners_cannot_upgrade_after_capacity_admission() {
    let mut values = Vec::with_capacity(8);
    values.push(1.0);
    let mut buffer = Buffer::from_vec(values);
    let exported = buffer.keepalive().downcast::<Allocation<f64>>().unwrap();
    let weak = Arc::downgrade(&exported);
    drop(exported);
    let pointer = buffer.as_ptr();
    assert!(buffer.has_tail(1));
    buffer.try_reserve(8).unwrap();
    assert!(weak.upgrade().is_none());
    assert_ne!(buffer.as_ptr(), pointer);
    assert!(buffer.has_tail(8));
    buffer.append(&[2.]);
    assert_eq!(buffer.as_slice(), &[1., 2.]);
}

#[test]
fn replacing_a_published_row_reserves_a_copy_while_a_weak_owner_exists() {
    let mut values = Vec::with_capacity(8);
    values.push(1.0_f64);
    let mut buffer = Buffer::from_vec(values);
    let exported = buffer.keepalive().downcast::<Allocation<f64>>().unwrap();
    let weak = Arc::downgrade(&exported);
    drop(exported);

    let bytes = buffer.growth_bytes(0, 0).unwrap();
    assert!(bytes >= std::mem::size_of::<f64>() as u128);
    let (plan, slot) = crate::MaterializationPlan::single(
        "buffer replacement",
        1,
        crate::BufferKind::Overhead { bytes },
    );
    let mut budget = crate::MemoryBudget::with_cap(Some(bytes as u64));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    buffer
        .try_reserve_from_admitted(0, 0, &mut admitted, slot)
        .unwrap();
    admitted.finish();
    scope.commit();
    assert!(buffer.is_reserved_from(0, 0));
    assert!(weak.upgrade().is_none());
    buffer.put(0, 2.0);
    assert_eq!(buffer.as_slice(), &[2.0]);
}

#[test]
fn borrowed_capacity_is_prepared_before_it_becomes_unique() {
    let values = Arc::new(vec![1i64, 2, 3]);
    let mut buffer = Buffer::from_shared_range(values.clone(), 1..3).unwrap();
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
    let borrowed = Buffer::from_shared_range(Arc::new(vec![7i64; 128]), 0..128).unwrap();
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
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "buffer slice values",
            2,
            crate::BufferKind::FixedColumn {
                dtype: crate::DType::F64,
                rows: 2,
                spare,
                validity: crate::ValiditySpec::None,
            },
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let out = buffer.try_slice_with_spare(0, 2, spare, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(out)
    };
    assert!(matches!(
        try_slice(usize::MAX),
        Err(crate::VolasError::Overflow(message)) if message == "cannot reserve buffer slice values: capacity overflow"
    ));
    let over_host = (crate::host_memory() / 8 + 2) as usize;
    assert!(matches!(
        try_slice(over_host),
        Err(crate::VolasError::Memory(m)) if m.contains("physical memory")
    ));
    assert!(!buffer.can_compact_in_place(0, 2, usize::MAX));
    assert!(buffer.can_compact_in_place(2, 4, 2));
    assert!(!buffer.can_compact_in_place(2, 4, 1));
    assert!(!buffer.can_compact_in_place(2, 4, 3));

    // A weak owner blocks in-place compaction just like a strong clone.
    let exported = buffer.keepalive().downcast::<Allocation<f64>>().unwrap();
    let _weak = Arc::downgrade(&exported);
    drop(exported);
    assert!(!buffer.is_sole_owner());
    assert!(!buffer.can_compact_in_place(2, 4, 2));
}
