//! Boundary contract tests for AR7 reservation-backed containers, `TrackedHandle`,
//! `MemoryReservation::carve_retained`, `MemoryReport`, `Buffer::try_into_vec_funded`,
//! and `FundedValidityBuilder`.

mod support;

use volas_core::budget::{
    try_alloc_exact_deque, try_alloc_exact_string, try_alloc_exact_vec, try_grow_exact_deque,
    try_grow_exact_string, try_push_str_exact, FundedValidityBuilder, HeldString, LeaseBag,
    MemoryReport, ReservationHashMap, ReservationHashSet, TrackedHandle,
};
use volas_core::{Buffer, Validity, VolasError};

#[test]
fn admitted_string_enforces_cap_tracks_peak_and_zeros_on_drop() {
    let budget = support::capped_budget(32);
    let peak = {
        let mut res = budget.try_reserve(0, "string").unwrap();

        assert!(matches!(
            try_alloc_exact_string(64, &mut res, "string"),
            Err(VolasError::Memory(_))
        ));
        let after_refusal = budget.report();
        assert_eq!(after_refusal.reserved_bytes, 0);
        assert!(after_refusal.explicit_cap);
        assert_eq!(after_refusal.refusal_count, 1);

        let mut s = try_alloc_exact_string(8, &mut res, "string").unwrap();
        try_push_str_exact(&mut s, "hello!", &mut res, "string").unwrap();
        assert_eq!(s.as_str(), "hello!");
        assert_eq!(s.len(), 6);
        assert!(!s.is_empty());
        assert_eq!(s.capacity(), 8);

        // Over-cap growth fails without altering existing content.
        assert!(matches!(
            try_grow_exact_string(&mut s, 100, &mut res, "string"),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(s.as_str(), "hello!");
        assert!(budget.report().refusal_count >= 2);

        let peak = budget.report().peak_reserved_bytes;
        assert_eq!(peak, 8);

        let held = HeldString::try_from_reservation(s, res).unwrap();
        assert_eq!(held.as_str(), "hello!");
        let (mut raw, hold) = held.into_parts();
        raw.clear();
        assert!(raw.is_empty());
        assert_eq!(budget.report().reserved_bytes, 8);
        drop(raw);
        drop(hold);
        peak
    };

    let final_report: MemoryReport = budget.report();
    assert_eq!(final_report.reserved_bytes, 0);
    assert_eq!(final_report.peak_reserved_bytes, peak);

    budget.reset_peak();
    assert_eq!(budget.report().peak_reserved_bytes, 0);
}

#[test]
fn admitted_deque_enforces_cap_and_zeros_on_drop() {
    let budget = support::capped_budget(128);
    {
        let mut res = budget.try_reserve(0, "deque").unwrap();

        assert!(matches!(
            try_alloc_exact_deque::<u64>(64, &mut res, "deque"),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(budget.report().reserved_bytes, 0);

        let mut d = try_alloc_exact_deque::<u64>(4, &mut res, "deque").unwrap();
        assert!(d.is_empty());
        d.push_back(10);
        d.push_front(5);
        d.push_back(20);
        assert_eq!(d.len(), 3);
        assert_eq!(d.front(), Some(&5));
        assert_eq!(d.back(), Some(&20));
        let collected: Vec<u64> = d.iter().copied().collect();
        assert_eq!(collected, vec![5, 10, 20]);
        assert_eq!(d.pop_front(), Some(5));
        assert_eq!(d.pop_back(), Some(20));
        assert_eq!(d.len(), 1);
        assert_eq!(budget.report().reserved_bytes, 32);

        try_grow_exact_deque(&mut d, 8, &mut res, "deque").unwrap();
        assert_eq!(budget.report().reserved_bytes, 64);
        assert!(matches!(
            try_grow_exact_deque(&mut d, 64, &mut res, "deque"),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(d.front(), Some(&10));
        drop(d);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn admitted_hash_map_and_set_enforce_cap_and_zero_on_drop() {
    let tight = support::capped_budget(8);
    assert!(matches!(
        ReservationHashMap::<u64, u64>::try_with_capacity(16, &tight, "hash"),
        Err(VolasError::Memory(_))
    ));
    assert!(matches!(
        ReservationHashSet::<u64>::try_with_capacity(16, &tight, "hash"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert_eq!(tight.report().refusal_count, 2);

    let budget = support::capped_budget(4096);
    {
        let mut map = ReservationHashMap::<u64, u64>::try_with_capacity(4, &budget, "hash").unwrap();
        assert!(map.is_empty());
        assert_eq!(map.try_insert(1, 100).unwrap(), None);
        assert_eq!(map.try_insert(1, 200).unwrap(), Some(100));
        assert_eq!(map.get(&1), Some(&200));
        *map.get_mut(&1).unwrap() = 300;
        assert_eq!(map.iter().count(), 1);
        assert_eq!(map.remove(&1), Some(300));
        assert!(map.is_empty());
        assert!(budget.report().reserved_bytes > 0);
        drop(map);
        assert_eq!(budget.report().reserved_bytes, 0);

        let mut set = ReservationHashSet::<u64>::try_with_capacity(4, &budget, "hash").unwrap();
        assert!(set.is_empty());
        assert!(set.try_insert(7).unwrap());
        assert!(!set.try_insert(7).unwrap());
        assert!(set.contains(&7));
        assert_eq!(set.len(), 1);
        assert!(budget.report().reserved_bytes > 0);
        drop(set);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn admitted_arc_enforces_cap_on_creation_and_cow_and_zeros_on_drop() {
    let zero = support::capped_budget(0);
    assert!(matches!(
        zero.try_reserve(64, "tracked handle"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(zero.report().reserved_bytes, 0);
    assert_eq!(zero.report().refusal_count, 1);

    let origin = support::capped_budget(64);
    let mut res = origin.try_reserve(0, "tracked handle").unwrap();
    let mut values = try_alloc_exact_vec::<u64>(8, &mut res, "tracked handle").unwrap();
    values.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let handle = TrackedHandle::try_new(values, res, 64, "tracked handle").unwrap();
    assert_eq!(handle.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(handle.chargeable_bytes(), 64);
    assert_eq!(origin.report().reserved_bytes, 64);

    // Cross-ledger serving admission refuses below chargeable_bytes and deduplicates at exact cap.
    let short_serving = support::capped_budget(63);
    let mut short_leases = LeaseBag::empty();
    assert!(matches!(
        handle.admit_on(&short_serving, &mut short_leases, "serving"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short_serving.report().reserved_bytes, 0);
    assert_eq!(short_serving.report().refusal_count, 1);

    let serving = support::capped_budget(64);
    let mut leases = LeaseBag::empty();
    handle.admit_on(&serving, &mut leases, "serving").unwrap();
    assert_eq!(serving.report().reserved_bytes, 64);
    handle.admit_on(&serving, &mut leases, "serving").unwrap();
    assert_eq!(serving.report().reserved_bytes, 64);

    let alias = handle.clone();
    assert_eq!(alias.owner_id(), handle.owner_id());
    drop(leases);
    assert_eq!(serving.report().reserved_bytes, 0);

    drop(alias);
    assert_eq!(origin.report().reserved_bytes, 64);
    drop(handle);
    assert_eq!(origin.report().reserved_bytes, 0);
}

#[test]
fn direct_reservation_enforces_cap_settles_actual_and_zeros_on_drop() {
    let budget = support::capped_budget(64);

    // Over-cap refusal must fail closed with zero debit.
    assert!(matches!(
        budget.try_reserve(128, "external"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().refusal_count, 1);

    // Over-carving more than logical bytes fails and leaves reservation intact until dropped.
    {
        let mut res = budget.try_reserve(32, "external").unwrap();
        assert!(matches!(
            res.carve_retained(40, "external"),
            Err(VolasError::Value(_))
        ));
        assert_eq!(res.logical_bytes(), 32);
    }
    assert_eq!(budget.report().reserved_bytes, 0);

    // Successful reservation resizes down to actual bytes, carves into a hold, and refunds on drop.
    let mut res = budget.try_reserve(64, "external").unwrap();
    res.try_resize(24, "external").unwrap();
    let carved = res.carve_retained(24, "external").unwrap();
    drop(res);
    let hold = carved.into_hold().unwrap();
    assert_eq!(hold.held_bytes(), 24);
    assert_eq!(budget.report().reserved_bytes, 24);
    drop(hold);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn buffer_into_admitted_vec_keeps_live_memory_charged_until_drop() {
    let budget = support::capped_budget(4096);
    {
        let mut res = budget.try_reserve(0, "buffer").unwrap();

        // Sole owner: zero-copy transfer retains live debit until MemoryHold drops.
        let mut vec = try_alloc_exact_vec::<u64>(8, &mut res, "buffer").unwrap();
        vec.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let vec_bytes = budget.report().reserved_bytes;
        assert_eq!(vec_bytes, 64);

        let carved = res.carve_retained(vec_bytes, "buffer").unwrap();
        let buffer = Buffer::try_from_vec_with_reservation(vec, carved).unwrap();
        let ptr = buffer.as_ptr();
        assert_eq!(budget.report().reserved_bytes, vec_bytes);

        let (transferred, hold) = buffer.try_into_vec_funded(&mut res, "buffer").unwrap();
        assert_eq!(transferred.as_ptr(), ptr);
        assert_eq!(transferred.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            budget.report().reserved_bytes,
            vec_bytes,
            "live memory must stay charged after try_into_vec_funded until hold drops"
        );
        drop(transferred);
        drop(hold);
        assert_eq!(budget.report().reserved_bytes, 0);

        // Shared owner: copies onto res, both live views remain charged until dropped.
        let mut vec2 = try_alloc_exact_vec::<u64>(4, &mut res, "buffer").unwrap();
        vec2.extend_from_slice(&[10, 20, 30, 40]);
        let carved2 = res.carve_retained(32, "buffer").unwrap();
        let buf2 = Buffer::try_from_vec_with_reservation(vec2, carved2).unwrap();
        let alias = buf2.clone();
        let (copied, hold2) = buf2.try_into_vec_funded(&mut res, "buffer").unwrap();
        assert_ne!(copied.as_ptr(), alias.as_ptr());
        assert_eq!(copied.as_slice(), &[10, 20, 30, 40]);
        assert_eq!(budget.report().reserved_bytes, 64);
        drop(copied);
        drop(hold2);
        assert_eq!(budget.report().reserved_bytes, 32);
        drop(alias);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn admitted_hash_map_tombstone_rehash_and_growth_are_governed_by_budget_allocator() {
    let probe = support::tracked_budget();
    let initial_bytes = {
        let map = ReservationHashMap::<u64, u64>::try_with_capacity(7, &probe, "tombstone map").unwrap();
        let bytes = map.logical_bytes();
        assert!(bytes > 0);
        drop(map);
        bytes
    };
    assert_eq!(probe.report().reserved_bytes, 0);

    let budget = support::capped_budget(initial_bytes);
    {
        // weaken-guard: allow AR7-19 ReservationHashMap replaces AR6 AdmittedHashMap exact layout checks
        let mut map =
            ReservationHashMap::<u64, u64>::try_with_capacity(7, &budget, "tombstone map").unwrap();
        let cap = map.capacity();
        assert!(cap >= 7);
        assert_eq!(budget.report().reserved_bytes, initial_bytes);

        for k in 0..cap as u64 {
            map.try_insert(k, k * 10).unwrap();
        }
        assert_eq!(map.len(), cap);
        assert_eq!(map.remove(&0), Some(0));
        assert_eq!(map.len(), cap - 1);

        // Reinserting into a tombstone slot stays within the cap; growing past cap fails closed.
        while map.len() < cap {
            let next_key = 10_000 + map.len() as u64;
            map.try_insert(next_key, 1).unwrap();
        }
        assert!(budget.report().peak_reserved_bytes <= initial_bytes);
        assert!(matches!(
            map.try_insert(99_999, 42),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(map.len(), cap);
        assert!(budget.report().refusal_count >= 1);
        assert_eq!(budget.report().reserved_bytes, initial_bytes);

        drop(map);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn admitted_validity_builder_and_pre_reserved_sink_respect_exact_cost_functions() {
    // Dense and leading-prefix masks allocate zero bytes.
    let zero = support::capped_budget(0);
    {
        let mut res = zero.try_reserve(0, "validity").unwrap();
        let mut dense = FundedValidityBuilder::new(128, &mut res);
        dense.extend(std::iter::repeat_n(true, 128)).unwrap();
        assert!(!dense.finish().unwrap().has_nulls());

        let mut prefix = FundedValidityBuilder::new(128, &mut res);
        prefix.extend(std::iter::repeat_n(false, 5)).unwrap();
        prefix.extend(std::iter::repeat_n(true, 123)).unwrap();
        let prefix_val = prefix.finish().unwrap();
        assert_eq!(prefix_val.null_count(), 5);
        assert!(!prefix_val.is_valid(4));
        assert!(prefix_val.is_valid(5));
    }
    assert_eq!(zero.report().reserved_bytes, 0);

    // Non-prefix hole allocates exact ceil(len / 64) * 8 bytes and refuses at exact_val - 1.
    let len = 130usize;
    let exact_val = (len.div_ceil(64) * std::mem::size_of::<u64>()) as u64;
    let short = support::capped_budget(exact_val - 1);
    {
        let mut res = short.try_reserve(0, "validity").unwrap();
        let err = (|| -> volas_core::Result<Validity> {
            let mut vb = FundedValidityBuilder::new(len, &mut res);
            vb.push(true)?;
            vb.push(false)?;
            vb.extend(std::iter::repeat_n(true, len - 2))?;
            vb.finish()
        })()
        .unwrap_err();
        assert!(short.is_explicit_cap_refusal(&err), "got {err:?}");
        assert_eq!(short.report().reserved_bytes, 0);
    }
    assert_eq!(short.report().reserved_bytes, 0);

    let lazy = support::capped_budget(exact_val);
    {
        let mut res = lazy.try_reserve(0, "validity").unwrap();
        let validity = {
            let mut vb = FundedValidityBuilder::new(len, &mut res);
            vb.push(true).unwrap();
            vb.push(false).unwrap();
            vb.extend(std::iter::repeat_n(true, len - 2)).unwrap();
            vb.finish().unwrap()
        };
        drop(res);
        assert_eq!(lazy.report().reserved_bytes, exact_val);
        drop(validity);
    }
    assert_eq!(lazy.report().reserved_bytes, 0);

    // Combined f64 buffer + non-prefix validity carved from a single exact-cap reservation.
    let buf_bytes = (len * std::mem::size_of::<f64>()) as u64;
    let peak = buf_bytes + exact_val;
    let exact = support::capped_budget(peak);
    let (buf, validity) = {
        let mut res = exact.try_reserve(0, "batch").unwrap();
        let mut vals = try_alloc_exact_vec::<f64>(len, &mut res, "vals").unwrap();
        vals.resize(len, 1.0);
        let carved = res.carve_retained(buf_bytes, "vals").unwrap();
        let buf = Buffer::try_from_vec_with_reservation(vals, carved).unwrap();
        let mut vb = FundedValidityBuilder::new(len, &mut res);
        vb.push(true).unwrap();
        vb.push(false).unwrap();
        vb.extend(std::iter::repeat_n(true, len - 2)).unwrap();
        let validity = vb.finish().unwrap();
        (buf, validity)
    };
    assert_eq!(exact.report().reserved_bytes, peak);
    assert_eq!(validity.null_count(), 1);
    assert!(!validity.is_valid(1));
    assert!(validity.is_valid(2));
    drop(validity);
    assert_eq!(exact.report().reserved_bytes, buf_bytes);
    drop(buf);
    assert_eq!(exact.report().reserved_bytes, 0);
}
