//! Boundary contract tests for budget-admitted containers, `AdmittedArc`,
//! `admit_external`, `MemoryReport`, and `Buffer::into_admitted_vec`.

use volas_core::materialization::{
    arc_bytes, buffer_bytes, hashmap_table_bytes, validity_bytes, vec_bytes, AdmittedArc,
    MemoryBudget, MemoryReport,
};
use volas_core::{AdmittedValidityBuilder, Buffer, VolasError};

#[test]
fn admitted_string_enforces_cap_tracks_peak_and_zeros_on_drop() {
    let budget = MemoryBudget::with_cap(Some(32));
    let ws = budget.workspace("string");

    assert!(matches!(ws.string(64), Err(VolasError::Memory(_))));
    let after_refusal = budget.report();
    assert_eq!(after_refusal.committed_bytes, 0);
    assert!(after_refusal.explicit_cap);
    assert_eq!(after_refusal.refusal_count, 1);

    let mut s = ws.string(8).unwrap();
    s.try_push_str("hello", &ws).unwrap();
    s.try_push('!', &ws).unwrap();
    assert_eq!(s.as_str(), "hello!");
    assert_eq!(s.len(), 6);
    assert!(!s.is_empty());
    assert!(s.capacity() >= 6);

    // Over-cap growth fails without altering existing content.
    assert!(matches!(s.try_reserve_exact(100, &ws), Err(VolasError::Memory(_))));
    assert_eq!(s.as_str(), "hello!");
    assert!(budget.report().refusal_count >= 2);

    let peak = budget.report().peak_committed_bytes;
    assert!(peak > 0);

    s.clear();
    assert!(s.is_empty());
    let (raw, owner) = s.into_parts();
    assert!(raw.is_empty());
    assert!(budget.report().committed_bytes > 0);
    drop(raw);
    drop(owner);

    let final_report: MemoryReport = budget.report();
    assert_eq!(final_report.committed_bytes, 0);
    assert_eq!(final_report.peak_committed_bytes, peak);

    budget.reset_peak();
    assert_eq!(budget.report().peak_committed_bytes, 0);
}

#[test]
fn admitted_deque_enforces_cap_and_zeros_on_drop() {
    let budget = MemoryBudget::with_cap(Some(128));
    let ws = budget.workspace("deque");

    assert!(matches!(ws.deque::<u64>(64), Err(VolasError::Memory(_))));
    assert_eq!(budget.report().committed_bytes, 0);

    let mut d = ws.deque::<u64>(4).unwrap();
    assert!(d.is_empty());
    d.try_push_back(10, &ws).unwrap();
    d.try_push_front(5, &ws).unwrap();
    d.try_push_back(20, &ws).unwrap();
    assert_eq!(d.len(), 3);
    assert_eq!(d.front(), Some(&5));
    assert_eq!(d.back(), Some(&20));
    let collected: Vec<u64> = d.iter().copied().collect();
    assert_eq!(collected, vec![5, 10, 20]);
    assert_eq!(d.pop_front(), Some(5));
    assert_eq!(d.pop_back(), Some(20));
    assert_eq!(d.len(), 1);
    assert!(budget.report().committed_bytes > 0);

    drop(d);
    assert_eq!(budget.report().committed_bytes, 0);
}

#[test]
fn admitted_hash_map_and_set_enforce_cap_and_zero_on_drop() {
    let tight = MemoryBudget::with_cap(Some(8));
    let tight_ws = tight.workspace("hash");
    assert!(matches!(tight_ws.hash_map::<u64, u64>(16), Err(VolasError::Memory(_))));
    assert!(matches!(tight_ws.hash_set::<u64>(16), Err(VolasError::Memory(_))));
    assert_eq!(tight.report().committed_bytes, 0);
    assert_eq!(tight.report().refusal_count, 2);

    let budget = MemoryBudget::with_cap(Some(4096));
    let ws = budget.workspace("hash");
    let mut map = ws.hash_map::<u64, u64>(4).unwrap();
    assert!(map.is_empty());
    assert_eq!(map.try_insert(1, 100, &ws).unwrap(), None);
    assert_eq!(map.try_insert(1, 200, &ws).unwrap(), Some(100));
    assert_eq!(map.get(&1), Some(&200));
    *map.get_mut(&1).unwrap() = 300;
    assert_eq!(map.iter().count(), 1);
    assert_eq!(map.remove(&1), Some(300));
    assert!(map.is_empty());
    assert!(budget.report().committed_bytes > 0);
    drop(map);
    assert_eq!(budget.report().committed_bytes, 0);

    let mut set = ws.hash_set::<u64>(4).unwrap();
    assert!(set.is_empty());
    assert!(set.try_insert(7, &ws).unwrap());
    assert!(!set.try_insert(7, &ws).unwrap());
    assert!(set.contains(&7));
    assert_eq!(set.len(), 1);
    assert!(budget.report().committed_bytes > 0);
    drop(set);
    assert_eq!(budget.report().committed_bytes, 0);
}

#[test]
fn admitted_arc_enforces_cap_on_creation_and_cow_and_zeros_on_drop() {
    let zero = MemoryBudget::with_cap(Some(0));
    let zero_ws = zero.workspace("arc");
    assert!(matches!(AdmittedArc::try_new(42u64, &zero_ws), Err(VolasError::Memory(_))));
    assert_eq!(zero.report().committed_bytes, 0);
    assert_eq!(zero.report().refusal_count, 1);

    let one_arc_bytes = arc_bytes::<u64>();
    assert!(one_arc_bytes > 0);

    let tight = MemoryBudget::with_cap(Some(one_arc_bytes as u64));
    let ws = tight.workspace("arc");
    let mut a = ws.arc(10u64).unwrap();
    assert_eq!(*a, 10);
    assert_eq!(AdmittedArc::strong_count(&a), 1);
    *AdmittedArc::get_mut(&mut a).unwrap() = 20;
    assert_eq!(*a, 20);

    let b = a.clone();
    assert_eq!(AdmittedArc::strong_count(&a), 2);
    assert!(AdmittedArc::get_mut(&mut a).is_none());
    // Cloning for try_make_mut requires a second AdmittedArc which exceeds the cap.
    assert!(matches!(AdmittedArc::try_make_mut(&mut a, &ws), Err(VolasError::Memory(_))));
    assert_eq!(*a, 20);
    assert_eq!(*b, 20);

    drop(b);
    assert_eq!(AdmittedArc::strong_count(&a), 1);
    *AdmittedArc::try_make_mut(&mut a, &ws).unwrap() = 30;
    assert_eq!(*a, 30);

    drop(a);
    assert_eq!(tight.report().committed_bytes, 0);
}

#[test]
fn admit_external_reserves_before_alloc_settles_actual_and_zeros_on_drop() {
    let budget = MemoryBudget::with_cap(Some(64));
    let ws = budget.workspace("external");

    // Over-cap refusal must never invoke the allocation closure.
    let mut called = false;
    let refused = ws.admit_external(
        1,
        128,
        || -> Result<(Vec<u8>, u128), VolasError> {
            called = true;
            Ok((Vec::new(), 0))
        },
        |e| e,
    );
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(!called);
    assert_eq!(budget.report().committed_bytes, 0);

    // Over-reported actual bytes must fail and refund completely.
    let over_actual = ws.admit_external(
        1,
        32,
        || -> Result<(Vec<u8>, u128), VolasError> { Ok((vec![1u8; 40], 40)) },
        |e| e,
    );
    assert!(matches!(over_actual, Err(VolasError::Memory(_))));
    assert_eq!(budget.report().committed_bytes, 0);

    // Successful external allocation settles down to actual_bytes and refunds on drop.
    let (buf, owner) = ws
        .admit_external(
            1,
            64,
            || -> Result<(Vec<u8>, u128), VolasError> { Ok((vec![7u8; 24], 24)) },
            |e| e,
        )
        .unwrap();
    assert_eq!(buf.len(), 24);
    assert_eq!(owner.bytes(), 24);
    assert_eq!(budget.report().committed_bytes, 24);
    drop(buf);
    drop(owner);
    assert_eq!(budget.report().committed_bytes, 0);
}

#[test]
fn buffer_into_admitted_vec_keeps_live_memory_charged_until_drop() {
    let budget = MemoryBudget::with_cap(Some(4096));
    let ws = budget.workspace("buffer");

    // Sole owner: zero-copy transfer retains live debit until AdmittedVec drops.
    let mut vec = ws.vec::<u64>(8).unwrap();
    vec.try_extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8], &ws).unwrap();
    let vec_bytes = budget.report().committed_bytes;
    assert!(vec_bytes > 0);

    let buffer = Buffer::from_admitted(vec, &ws).unwrap();
    let ptr = buffer.as_ptr();
    assert!(budget.report().committed_bytes > vec_bytes);

    let transferred = buffer.into_admitted_vec(&ws).unwrap();
    assert_eq!(transferred.as_slice().as_ptr(), ptr);
    assert_eq!(transferred.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(
        budget.report().committed_bytes,
        vec_bytes,
        "live memory must stay charged after into_admitted_vec until AdmittedVec drops"
    );
    drop(transferred);
    assert_eq!(budget.report().committed_bytes, 0);

    // Shared owner: copies via ws, both live views remain charged until dropped.
    let mut vec2 = ws.vec::<u64>(4).unwrap();
    vec2.try_extend_from_slice(&[10, 20, 30, 40], &ws).unwrap();
    let buf2 = Buffer::from_admitted(vec2, &ws).unwrap();
    let alias = buf2.clone();
    let copied = buf2.into_admitted_vec(&ws).unwrap();
    assert_ne!(copied.as_slice().as_ptr(), alias.as_ptr());
    assert_eq!(copied.as_slice(), &[10, 20, 30, 40]);
    assert!(budget.report().committed_bytes > 0);
    drop(copied);
    assert!(budget.report().committed_bytes > 0);
    drop(alias);
    assert_eq!(budget.report().committed_bytes, 0);
}

#[test]
fn admitted_hash_map_tombstone_rehash_and_growth_are_governed_by_budget_allocator() {
    // V1#1 regression: fill AdmittedHashMap to capacity, remove 1 key, then
    // insert under a tight cap. BudgetAllocator must never allow committed or
    // peak bytes to exceed the cap (in-place rehash allocates 0; any table
    // allocation or growth past cap is refused fail-closed).
    let initial_bytes = hashmap_table_bytes::<u64, u64>(7);
    let budget = MemoryBudget::with_cap(Some(initial_bytes as u64));
    let ws = budget.workspace("tombstone map");

    let mut map = ws.hash_map::<u64, u64>(7).unwrap();
    let cap = map.capacity();
    assert!(cap >= 7);
    let live_after_init = budget.report().committed_bytes;
    assert!(live_after_init <= initial_bytes);

    for k in 0..cap as u64 {
        map.try_insert(k, k * 10, &ws).unwrap();
    }
    assert_eq!(map.len(), cap);
    assert_eq!(map.remove(&0), Some(0));
    assert_eq!(map.len(), cap - 1);

    // Inserting a new key after tombstone removal either rehashes in place (0 extra bytes)
    // or is refused by BudgetAllocator; peak must never exceed the tight cap.
    let tight = MemoryBudget::with_cap(Some(1));
    let tight_ws = tight.workspace("tombstone map");
    let _ = map.try_insert(cap as u64 + 1, 999, &tight_ws);
    assert!(tight.report().peak_committed_bytes <= 1);
    assert!(budget.report().peak_committed_bytes <= initial_bytes);

    // Growing past capacity MUST require a new table allocation and be refused.
    while map.len() < cap {
        let next_key = 10_000 + map.len() as u64;
        map.try_insert(next_key, 1, &ws).unwrap();
    }
    assert!(matches!(
        map.try_insert(99_999, 42, &tight_ws),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().committed_bytes, 0);
    assert_eq!(map.len(), cap);

    drop(map);
    assert_eq!(budget.report().committed_bytes, 0);
}

#[test]
fn admitted_validity_builder_and_batch_respect_exact_cost_functions() {
    // Dense and leading-prefix masks allocate zero bytes.
    let zero = MemoryBudget::with_cap(Some(0));
    let zero_ws = zero.workspace("validity");
    let mut dense = AdmittedValidityBuilder::new(128, &zero_ws).unwrap();
    dense.extend(std::iter::repeat_n(true, 128)).unwrap();
    assert!(!dense.finish().unwrap().has_nulls());

    let mut prefix = AdmittedValidityBuilder::new(128, &zero_ws).unwrap();
    prefix.extend(std::iter::repeat_n(false, 5)).unwrap();
    prefix.extend(std::iter::repeat_n(true, 123)).unwrap();
    let prefix_val = prefix.finish().unwrap();
    assert_eq!(prefix_val.null_count(), 5);
    assert!(!prefix_val.is_valid(4));
    assert!(prefix_val.is_valid(5));
    assert_eq!(zero.report().committed_bytes, 0);

    // Non-prefix hole materializes exact `validity_bytes(len)`.
    let len = 130;
    let exact_val = validity_bytes(len);
    let short = MemoryBudget::with_cap(Some(exact_val as u64 - 1));
    let short_ws = short.workspace("validity");
    let mut batch_short = short_ws.admit_batch(1, exact_val - 1).unwrap();
    let res = (|| -> volas_core::Result<_> {
        let mut vb = batch_short.take_validity(len)?;
        vb.push(true)?;
        vb.push(false)?;
        vb.extend(std::iter::repeat_n(true, len - 2))?;
        vb.finish()
    })();
    assert!(matches!(res, Err(VolasError::Memory(_))));
    drop(batch_short);
    assert_eq!(short.report().committed_bytes, 0);

    let peak = buffer_bytes::<f64>(len) + exact_val;
    let exact = MemoryBudget::with_cap(Some(peak as u64));
    let exact_ws = exact.workspace("batch");
    let mut batch = exact_ws.admit_batch(len, peak).unwrap();
    let mut vals = batch.take_vec::<f64>(len, "vals").unwrap();
    vals.try_extend_from_slice(&vec![1.0; len], &exact_ws).unwrap();
    let buf = batch.take_buffer(vals).unwrap();
    let mut vb = batch.take_validity(len).unwrap();
    vb.push(true).unwrap();
    vb.push(false).unwrap();
    vb.extend(std::iter::repeat_n(true, len - 2)).unwrap();
    let validity = vb.finish().unwrap();
    assert_eq!(batch.remaining(), 0);
    drop(batch);
    assert_eq!(exact.report().committed_bytes, peak);
    assert_eq!(validity.null_count(), 1);
    assert!(!validity.is_valid(1));
    assert!(validity.is_valid(2));
    drop(validity);
    assert_eq!(exact.report().committed_bytes, buffer_bytes::<f64>(len));
    drop(buf);
    assert_eq!(exact.report().committed_bytes, 0);

    // Sanity check vec_bytes helper.
    assert_eq!(vec_bytes::<u64>(4), 32);
}
