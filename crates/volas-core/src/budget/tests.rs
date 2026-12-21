//! AR7 unit tests covering quantized ledger arithmetic, refusal payloads,
//! fallible publication & teardown ordering, spill bridges, and exact-capacity
//! containers with `CountingAllocator` (AR7 v4 §8.2, §9.3 Step 2).

#[path = "tests_concurrency.rs"]
mod concurrency;

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::ledger::quantize;
use super::{
    try_alloc_exact_deque, try_alloc_exact_string, try_alloc_exact_vec, try_extend_exact_vec,
    try_grow_exact_deque, try_grow_exact_string, try_grow_exact_vec, try_push_exact_vec,
    try_push_str_exact, HeldString, KeepAlive, LeaseBag, MemoryBudget, MemoryHold,
    MemoryReservation, OwnerDescriptor, OwnerId, ReservationHashAllocator, ReservationHashMap,
    ReservationHashSet, TrackedHandle, DEFAULT_QUANTUM_BYTES,
};
use super::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed, measure, measure_peak, measure_retained, refuse_nth_allocation,
    CountingAllocator,
};
use crate::{host_memory, Buffer, MemoryRefusalOrigin, VolasError};

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

// ---------------------------------------------------------------------------
// §8.2(a) Exact ledger arithmetic & refusal payloads
// ---------------------------------------------------------------------------

#[test]
fn zero_byte_reserve_quantizes_to_zero_and_allocates_zero_heap_bytes() {
    assert_eq!(quantize(0, 64, 100), 0);
    assert_eq!(quantize(0, 1, 0), 0);
    assert_eq!(quantize(0, DEFAULT_QUANTUM_BYTES, u64::MAX), 0);

    let budget = ar7_capped_budget_with_quantum(1024, 64);
    let (res, calls, bytes) = measure(|| budget.try_reserve(0, "zero").unwrap());
    assert_eq!((calls, bytes), (0, 0), "try_reserve(0) must allocate 0 heap bytes");
    assert_eq!(res.logical_bytes(), 0);
    assert_eq!(res.held_bytes(), 0);
    assert!(res.is_empty());
    assert_eq!(res.ledger_id(), Some(budget.ledger_id()));

    let report = budget.report();
    assert_eq!(report.reserved_bytes, 0);
    assert_eq!(report.peak_reserved_bytes, 0);
    assert_eq!(report.refusal_count, 0);
    drop(res);

    // Zero-cap budget still admits 0-byte reservations with zero heap allocations.
    let zero_cap = ar7_capped_budget(0);
    let (zero_res, calls, bytes) = measure(|| zero_cap.try_reserve(0, "zero cap").unwrap());
    assert_eq!((calls, bytes), (0, 0));
    assert!(zero_res.is_empty());
    drop(zero_res);

    // Detached empty reservation cannot grow by >0 bytes, converts to empty hold cleanly.
    let mut detached = MemoryReservation::empty();
    assert!(detached.is_empty());
    assert_eq!(detached.ledger_id(), None);
    detached.try_grow(0, "noop").unwrap();
    assert!(matches!(detached.try_grow(1, "detached"), Err(VolasError::Value(_))));
    let hold = detached.into_hold().unwrap();
    assert!(hold.is_empty());
    assert_eq!(hold.held_bytes(), 0);
    assert_eq!(hold.ledger_id(), None);
}

#[test]
fn quantize_u128_overflow_safety_and_cap_clamping() {
    // Canonical rounding rule: Q(0) = 0; Q(n) = min(ceil(n / q) * q, limit).
    assert_eq!(quantize(1, 64, 100), 64);
    assert_eq!(quantize(64, 64, 100), 64);
    assert_eq!(quantize(65, 64, 100), 100);
    assert_eq!(quantize(100, 64, 100), 100);
    // Quantum larger than limit clamps to whole limit.
    assert_eq!(quantize(1, 65_536, 100), 100);
    // Wide u128 values never overflow.
    assert_eq!(quantize(u128::from(u64::MAX), u64::MAX, u64::MAX), u64::MAX);
    assert_eq!(quantize(u128::MAX, u64::MAX, u64::MAX), u64::MAX);
    assert_eq!(quantize(u128::MAX, 1, u64::MAX), u64::MAX);
    assert_eq!(quantize(u128::from(u64::MAX) - 1, DEFAULT_QUANTUM_BYTES, u64::MAX), u64::MAX);

    let budget = ar7_capped_budget_with_quantum(100, 64);
    let mut res = budget.try_reserve(65, "clamped").unwrap();
    assert_eq!(res.logical_bytes(), 65);
    assert_eq!(res.held_bytes(), 100);
    assert_eq!(budget.report().reserved_bytes, 100);
    assert_ar7_cap_bounded(&budget);

    // Remaining 35 bytes of slack absorb lock-free without touching the ledger.
    res.try_grow(35, "slack").unwrap();
    assert_eq!(res.logical_bytes(), 100);
    assert_eq!(res.held_bytes(), 100);
    assert_eq!(budget.report().reserved_bytes, 100);

    drop(res);
    assert_ar7_reclaimed(&budget, 100);
}

#[test]
fn early_over_limit_rejection_preserves_wide_u128_and_origin() {
    let host = host_memory();
    let budget = ar7_capped_budget_with_quantum(100, 64);
    let seed = budget.try_reserve(10, "seed").unwrap();
    assert_eq!(seed.held_bytes(), 64);
    assert_eq!(budget.report().reserved_bytes, 64);
    assert_eq!(budget.report().peak_reserved_bytes, 64);

    // 1. n > explicit limit (but <= host): ExplicitCap, refusal_count += 1, peak unchanged.
    let err_cap = budget.try_reserve(101, "over_cap").unwrap_err();
    assert!(budget.is_explicit_cap_refusal(&err_cap));
    match &err_cap {
        VolasError::Memory(f) => {
            assert_eq!(f.origin, MemoryRefusalOrigin::ExplicitCap);
            assert_eq!(f.requested_bytes, 101);
            assert_eq!(f.additional_debit_bytes, 101);
            assert_eq!(f.available_bytes, 36);
            assert_eq!(f.limit_bytes, 100);
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    let snap = budget.report();
    assert_eq!(snap.reserved_bytes, 64);
    assert_eq!(snap.peak_reserved_bytes, 64);
    assert_eq!(snap.refusal_count, 1);

    // 2. Wide u128 request (> u64::MAX and > host): HostCap, wide requested_bytes preserved.
    let wide = u128::from(u64::MAX) + 12_345;
    let err_wide = budget.try_reserve(wide, "huge_u128").unwrap_err();
    assert!(!budget.is_explicit_cap_refusal(&err_wide));
    match &err_wide {
        VolasError::Memory(f) => {
            assert_eq!(f.origin, MemoryRefusalOrigin::HostCap);
            assert_eq!(f.requested_bytes, wide);
            assert_eq!(f.additional_debit_bytes, wide);
            assert_eq!(f.available_bytes, 36);
            assert_eq!(f.limit_bytes, u128::from(host));
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    let snap = budget.report();
    assert_eq!(snap.reserved_bytes, 64);
    assert_eq!(snap.peak_reserved_bytes, 64);
    assert_eq!(snap.refusal_count, 2);

    drop(seed);
    assert_ar7_reclaimed(&budget, 64);

    // 3. Tracked (host-bounded) budget reports HostCap when exceeding host memory.
    let tracked = ar7_tracked_budget();
    assert!(!tracked.report().explicit_cap);
    assert_eq!(tracked.limit(), host);
    let over_host = u128::from(host) + 1;
    let err_host = tracked.try_reserve(over_host, "over_host").unwrap_err();
    assert!(!tracked.is_explicit_cap_refusal(&err_host));
    match &err_host {
        VolasError::Memory(f) => {
            assert_eq!(f.origin, MemoryRefusalOrigin::HostCap);
            assert_eq!(f.requested_bytes, over_host);
            assert_eq!(f.limit_bytes, u128::from(host));
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }
    assert_eq!(tracked.report().reserved_bytes, 0);
    assert_eq!(tracked.report().peak_reserved_bytes, 0);
    assert_eq!(tracked.report().refusal_count, 1);

    // 4. Cap >= host_memory() clamps to host_memory() with explicit_cap == false.
    let clamped = MemoryBudget::with_cap(u64::MAX);
    assert_eq!(clamped.limit(), host);
    assert!(!clamped.report().explicit_cap);
}

#[test]
fn quantized_refusal_payload_matches_ar7_section_6_6_example() {
    // AR7 §6.6 canonical example: limit=100, q=64, used=64, fresh logical request=1
    // -> ExplicitCap, requested=1, additional_debit=64, available=36, limit=100, refusal_count=1.
    let budget = ar7_capped_budget_with_quantum(100, 64);
    let first = budget.try_reserve(1, "first").unwrap();
    assert_eq!(first.held_bytes(), 64);
    assert_eq!(budget.report().reserved_bytes, 64);

    let err = budget.try_reserve(1, "second").unwrap_err();
    assert!(budget.is_explicit_cap_refusal(&err));
    match &err {
        VolasError::Memory(f) => {
            assert_eq!(f.origin, MemoryRefusalOrigin::ExplicitCap);
            assert_eq!(f.requested_bytes, 1);
            assert_eq!(f.additional_debit_bytes, 64);
            assert_eq!(f.available_bytes, 36);
            assert_eq!(f.limit_bytes, 100);
        }
        other => panic!("expected VolasError::Memory, got {other:?}"),
    }

    let snap = budget.report();
    assert_eq!(snap.reserved_bytes, 64);
    assert_eq!(snap.peak_reserved_bytes, 64);
    assert_eq!(snap.refusal_count, 1);

    // Another budget with a different cap must not claim ownership of this cap refusal.
    let other_budget = ar7_capped_budget_with_quantum(200, 64);
    assert!(!other_budget.is_explicit_cap_refusal(&err));
    assert!(!budget.is_explicit_cap_refusal(&VolasError::Value("other".into())));
    assert!(!budget.is_explicit_cap_refusal(&VolasError::allocator_failure(1, "oom")));

    drop(first);
    assert_ar7_reclaimed(&budget, 64);
}

#[test]
fn try_grow_try_resize_shrink_and_carve_retained_conserve_slack() {
    let budget = ar7_capped_budget_with_quantum(256, 64);
    let mut res = budget.try_reserve(10, "work").unwrap();
    assert_eq!((res.logical_bytes(), res.held_bytes()), (10, 64));

    // Sub-quantum try_grow absorbed lock-free.
    res.try_grow(54, "fit_quantum").unwrap();
    assert_eq!((res.logical_bytes(), res.held_bytes()), (64, 64));
    assert_eq!(budget.report().reserved_bytes, 64);

    // Crossing quantum boundary reserves only the quantized delta (+64).
    res.try_grow(1, "next_quantum").unwrap();
    assert_eq!((res.logical_bytes(), res.held_bytes()), (65, 128));
    assert_eq!(budget.report().reserved_bytes, 128);

    // try_resize up and down.
    res.try_resize(200, "grow_up").unwrap();
    assert_eq!((res.logical_bytes(), res.held_bytes()), (200, 256));
    assert_eq!(budget.report().reserved_bytes, 256);

    res.try_resize(100, "shrink_down").unwrap();
    assert_eq!((res.logical_bytes(), res.held_bytes()), (100, 128));
    assert_eq!(budget.report().reserved_bytes, 128);

    // shrink computes min(old_held, Q(new_logical)).
    res.shrink(36);
    assert_eq!((res.logical_bytes(), res.held_bytes()), (64, 64));
    assert_eq!(budget.report().reserved_bytes, 64);

    // Saturating shrink down to 0 refunds everything.
    res.shrink(100);
    assert_eq!((res.logical_bytes(), res.held_bytes()), (0, 0));
    assert_eq!(budget.report().reserved_bytes, 0);

    // carve_retained: over-carve, zero, partial, and full transfers with zero release gap.
    res.try_grow(100, "refill").unwrap();
    assert_eq!((res.logical_bytes(), res.held_bytes()), (100, 128));
    assert_eq!(budget.report().reserved_bytes, 128);

    assert!(matches!(
        res.carve_retained(101, "over"),
        Err(VolasError::Value(_))
    ));
    assert_eq!((res.logical_bytes(), res.held_bytes()), (100, 128));

    // Zero carve leaves parent and ledger completely untouched.
    let zero = res.carve_retained(0, "zero").unwrap();
    assert_eq!((zero.logical_bytes(), zero.held_bytes()), (0, 0));
    assert_eq!((res.logical_bytes(), res.held_bytes()), (100, 128));
    assert_eq!(budget.report().reserved_bytes, 128);
    drop(zero);

    // Partial carve: child gets exact bytes (zero slack); parent keeps remaining + slack.
    let mut partial = res.carve_retained(40, "partial").unwrap();
    assert_eq!((partial.logical_bytes(), partial.held_bytes()), (40, 40));
    assert_eq!((res.logical_bytes(), res.held_bytes()), (60, 88));
    assert_eq!(partial.held_bytes() + res.held_bytes(), 128);
    assert_eq!(budget.report().reserved_bytes, 128);

    // Shrinking a carved child uses min(old_held, Q(new_logical)): Q(30)=64 > 40 => stays 40.
    partial.shrink(10);
    assert_eq!((partial.logical_bytes(), partial.held_bytes()), (30, 40));
    assert_eq!(budget.report().reserved_bytes, 128);
    partial.shrink(30);
    assert_eq!((partial.logical_bytes(), partial.held_bytes()), (0, 0));
    assert_eq!(budget.report().reserved_bytes, 88);
    drop(partial);

    // Full carve transfers all remaining held bytes (including slack) with zero release gap.
    let full = res.carve_retained(60, "full").unwrap();
    assert_eq!((full.logical_bytes(), full.held_bytes()), (60, 88));
    assert_eq!((res.logical_bytes(), res.held_bytes()), (0, 0));
    assert_eq!(budget.report().reserved_bytes, 88);

    // HeldString keeps backing storage bound to its hold and refunds on drop.
    let held = HeldString::try_from_reservation(String::from("hello"), full).unwrap();
    assert_eq!(held.as_str(), "hello");
    assert_eq!(held, "hello");
    assert_eq!(held.len(), 5);
    assert!(!held.is_empty());
    assert_eq!(held.hold().held_bytes(), 88);
    assert!(held.hold().shares_ledger(&budget));
    let (raw, hold) = held.into_parts();
    assert_eq!(raw, "hello");
    let rebuilt = HeldString::from_parts(raw, hold);
    assert_eq!(&*rebuilt, "hello");
    drop(rebuilt);
    drop(res);
    assert_ar7_reclaimed(&budget, 256);
}

#[test]
fn report_reset_peak_refusal_count_and_fallible_constructors() {
    let budget = ar7_capped_budget_with_quantum(512, 64);
    let mut res = budget.try_reserve(128, "peak").unwrap();
    res.try_grow(64, "higher").unwrap();
    assert_eq!(budget.report().reserved_bytes, 192);
    assert_eq!(budget.report().peak_reserved_bytes, 192);

    res.shrink(128);
    assert_eq!(budget.report().reserved_bytes, 64);
    assert_eq!(budget.report().peak_reserved_bytes, 192);

    // reset_peak sets peak to current reserved_bytes (64), NOT 0.
    budget.reset_peak();
    let snap = budget.report();
    assert_eq!(snap.reserved_bytes, 64);
    assert_eq!(snap.peak_reserved_bytes, 64);
    assert_eq!(snap.quantum_bytes, 64);
    assert!(snap.explicit_cap);

    // Repeated refusals increment refusal_count monotonically.
    for expected in 1..=10u64 {
        assert!(budget.try_reserve(500, "too_big").is_err());
        assert_eq!(budget.report().refusal_count, expected);
    }

    res.free();
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.report().peak_reserved_bytes, 64);
    budget.reset_peak();
    assert_eq!(budget.report().peak_reserved_bytes, 0);
    drop(res);

    // Fallible constructors validate quantum == 0 and survive injected allocator OOM.
    assert!(matches!(
        MemoryBudget::try_tracked_with_quantum(0),
        Err(VolasError::Value(_))
    ));
    assert!(matches!(
        MemoryBudget::try_with_cap_and_quantum(512, 0),
        Err(VolasError::Value(_))
    ));
    let tracked = MemoryBudget::try_tracked().unwrap();
    assert_eq!(tracked.quantum(), DEFAULT_QUANTUM_BYTES);
    assert!(!tracked.report().explicit_cap);
    let capped = MemoryBudget::try_with_cap(512).unwrap();
    assert_eq!(capped.limit(), 512);
    assert!(capped.report().explicit_cap);

    let (oom_tracked, fired_t) = refuse_nth_allocation(1, MemoryBudget::try_tracked);
    assert!(fired_t);
    assert!(matches!(
        oom_tracked,
        Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
    ));

    let (oom_capped, fired_c) = refuse_nth_allocation(1, || MemoryBudget::try_with_cap(512));
    assert!(fired_c);
    assert!(matches!(
        oom_capped,
        Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
    ));
}

// ---------------------------------------------------------------------------
// §8.2(c) Fallible publication & strict teardown ordering (AR7 §5.1–§5.2)
// ---------------------------------------------------------------------------

struct DropProbe {
    origin_budget: MemoryBudget,
    serving_budget: Option<MemoryBudget>,
    observed_origin_reserved: Arc<AtomicU64>,
    observed_serving_reserved: Arc<AtomicU64>,
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.observed_origin_reserved
            .store(self.origin_budget.report().reserved_bytes, Ordering::SeqCst);
        if let Some(serving) = &self.serving_budget {
            self.observed_serving_reserved
                .store(serving.report().reserved_bytes, Ordering::SeqCst);
        }
        self.events.lock().unwrap().push("payload_dropped");
    }
}

type ProbeBundle = (DropProbe, Arc<AtomicU64>, Arc<AtomicU64>, Arc<Mutex<Vec<&'static str>>>);

fn make_probe(
    origin: &MemoryBudget,
    serving: Option<&MemoryBudget>,
) -> ProbeBundle {
    let obs_origin = Arc::new(AtomicU64::new(0));
    let obs_serving = Arc::new(AtomicU64::new(0));
    let events = Arc::new(Mutex::new(Vec::with_capacity(4)));
    let probe = DropProbe {
        origin_budget: origin.clone(),
        serving_budget: serving.cloned(),
        observed_origin_reserved: Arc::clone(&obs_origin),
        observed_serving_reserved: Arc::clone(&obs_serving),
        events: Arc::clone(&events),
    };
    (probe, obs_origin, obs_serving, events)
}

#[test]
fn keepalive_try_new_and_try_from_reservation_drop_payload_before_refund_normal_and_oom() {
    let origin = ar7_capped_budget_with_quantum(512, 64);
    let serving = ar7_capped_budget_with_quantum(512, 64);
    let serving_desc = OwnerDescriptor {
        owner_id: OwnerId::from_raw(1001),
        ledger_id: None,
        chargeable_bytes: 64,
        excluded: false,
    };

    // 1. KeepAlive::try_new normal drop (including clone lifetime).
    {
        let hold = origin.try_reserve(128, "ka_new").unwrap().into_hold().unwrap();
        let leases = LeaseBag::admit_owners([serving_desc], &serving, "ka_lease").unwrap();
        let (probe, obs_o, obs_s, events) = make_probe(&origin, Some(&serving));
        let ka = KeepAlive::try_new(probe, hold, leases, "keepalive").unwrap();
        let ka_clone = ka.clone();
        drop(ka);
        assert!(events.lock().unwrap().is_empty());
        assert_eq!(origin.report().reserved_bytes, 128);
        assert_eq!(serving.report().reserved_bytes, 64);

        drop(ka_clone);
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 128, "payload must drop BEFORE origin hold refunds");
        assert_eq!(obs_s.load(Ordering::SeqCst), 64, "payload must drop BEFORE serving lease refunds");
        assert_ar7_reclaimed(&origin, 128);
        assert_ar7_reclaimed(&serving, 64);
    }

    // 2. KeepAlive::try_new allocator-OOM path.
    {
        let hold = origin.try_reserve(128, "ka_new_oom").unwrap().into_hold().unwrap();
        let leases = LeaseBag::admit_owners([serving_desc], &serving, "ka_lease_oom").unwrap();
        let (probe, obs_o, obs_s, events) = make_probe(&origin, Some(&serving));
        let (res, fired) = refuse_nth_allocation(1, || {
            KeepAlive::try_new(probe, hold, leases, "keepalive oom")
        });
        assert!(fired);
        assert!(matches!(
            res,
            Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 128);
        assert_eq!(obs_s.load(Ordering::SeqCst), 64);
        assert_eq!(origin.report().reserved_bytes, 0);
        assert_eq!(serving.report().reserved_bytes, 0);
    }

    // 3. KeepAlive::try_from_reservation normal drop.
    {
        let res = origin.try_reserve(128, "ka_res").unwrap();
        let leases = LeaseBag::admit_owners([serving_desc], &serving, "ka_res_lease").unwrap();
        let (probe, obs_o, obs_s, events) = make_probe(&origin, Some(&serving));
        let ka = KeepAlive::try_from_reservation(probe, res, leases, "ka_res").unwrap();
        drop(ka);
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 128);
        assert_eq!(obs_s.load(Ordering::SeqCst), 64);
        assert_eq!(origin.report().reserved_bytes, 0);
        assert_eq!(serving.report().reserved_bytes, 0);
    }

    // 4. KeepAlive::try_from_reservation allocator-OOM path.
    {
        let res = origin.try_reserve(128, "ka_res_oom").unwrap();
        let leases = LeaseBag::admit_owners([serving_desc], &serving, "ka_res_lease_oom").unwrap();
        let (probe, obs_o, obs_s, events) = make_probe(&origin, Some(&serving));
        let (out, fired) = refuse_nth_allocation(1, || {
            KeepAlive::try_from_reservation(probe, res, leases, "ka_res_oom")
        });
        assert!(fired);
        assert!(matches!(
            out,
            Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 128);
        assert_eq!(obs_s.load(Ordering::SeqCst), 64);
        assert_eq!(origin.report().reserved_bytes, 0);
        assert_eq!(serving.report().reserved_bytes, 0);
    }
}

#[test]
fn tracked_handle_and_buffer_publication_enforce_payload_before_refund_normal_and_oom() {
    let budget = ar7_capped_budget_with_quantum(512, 64);

    // 1. TrackedHandle::try_new normal drop.
    {
        let res = budget.try_reserve(64, "tracked").unwrap();
        let (probe, obs_o, _, events) = make_probe(&budget, None);
        let handle = TrackedHandle::try_new(probe, res, 64, "tracked").unwrap();
        let clone = handle.clone();
        drop(handle);
        assert!(events.lock().unwrap().is_empty());
        assert_eq!(budget.report().reserved_bytes, 64);
        drop(clone);
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 64);
        assert_ar7_reclaimed(&budget, 64);
    }

    // 2. TrackedHandle::try_new allocator-OOM path.
    {
        let res = budget.try_reserve(64, "tracked_oom").unwrap();
        let (probe, obs_o, _, events) = make_probe(&budget, None);
        let (out, fired) = refuse_nth_allocation(1, || {
            TrackedHandle::try_new(probe, res, 64, "tracked_oom")
        });
        assert!(fired);
        assert!(matches!(
            out,
            Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 64);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 3. Buffer::try_from_vec_with_reservation normal drop & allocator-OOM path.
    {
        let mut res = budget.try_reserve(0, "buf_ok").unwrap();
        let mut vec = try_alloc_exact_vec::<u64>(16, &mut res, "buf_ok").unwrap();
        vec.extend(0..16u64);
        let buf = Buffer::try_from_vec_with_reservation(vec, res).unwrap();
        assert_eq!(budget.report().reserved_bytes, 128);
        assert_eq!(buf.as_slice(), &(0..16u64).collect::<Vec<_>>()[..]);
        drop(buf);
        assert_ar7_reclaimed(&budget, 128);

        // Verify zero retained bytes and zero leaked reservation on OOM.
        let ((), net_retained) = measure_retained(|| {
            let mut res = budget.try_reserve(0, "buf_oom_clean").unwrap();
            let mut vec = try_alloc_exact_vec::<u64>(16, &mut res, "buf_oom_clean").unwrap();
            vec.extend(0..16u64);
            let (err, fired) =
                refuse_nth_allocation(1, || Buffer::try_from_vec_with_reservation(vec, res));
            assert!(fired);
            assert!(matches!(
                err,
                Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
            ));
        });
        assert_eq!(net_retained, 0);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 4. Buffer::try_from_foreign_tracked with DropProbe in KeepAlive (normal + OOM).
    {
        let backing = [1.0_f64; 16];
        let ptr = NonNull::new(backing.as_ptr() as *mut f64).unwrap();

        let res = budget.try_reserve(128, "foreign_ok").unwrap();
        let (probe, obs_o, _, events) = make_probe(&budget, None);
        let ka = KeepAlive::try_new(probe, MemoryHold::empty(), LeaseBag::empty(), "ka").unwrap();
        // SAFETY: `backing` outlives `buf` and is never mutated.
        let buf = unsafe { Buffer::try_from_foreign_tracked(ptr, 16, ka, res, 128).unwrap() };
        assert_eq!(budget.report().reserved_bytes, 128);
        assert!(!buf.is_excluded_producer());
        drop(buf);
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 128);
        assert_eq!(budget.report().reserved_bytes, 0);

        let res_oom = budget.try_reserve(128, "foreign_oom").unwrap();
        let (probe, obs_o, _, events) = make_probe(&budget, None);
        let ka = KeepAlive::try_new(probe, MemoryHold::empty(), LeaseBag::empty(), "ka").unwrap();
        let (out, fired) = refuse_nth_allocation(1, || {
            // SAFETY: `backing` is live and immutable.
            unsafe { Buffer::try_from_foreign_tracked(ptr, 16, ka, res_oom, 128) }
        });
        assert!(fired);
        assert!(matches!(
            out,
            Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(events.lock().unwrap().as_slice(), &["payload_dropped"]);
        assert_eq!(obs_o.load(Ordering::SeqCst), 128);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

// ---------------------------------------------------------------------------
// §8.2(e) Exact-capacity containers & ReservationHashAllocator
// ---------------------------------------------------------------------------

#[test]
fn exact_capacity_vec_string_and_deque_match_counting_allocator() {
    // 1. Vec: zero/ZST, exact alloc, growth covering old+new, push, extend, OOM & cap rollback.
    {
        let budget = ar7_capped_budget_with_quantum(4096, 64);
        let mut res = budget.try_reserve(0, "vec").unwrap();

        let (empty_v, calls, bytes) =
            measure(|| try_alloc_exact_vec::<u64>(0, &mut res, "empty").unwrap());
        assert_eq!((calls, bytes, empty_v.capacity()), (0, 0, 0));
        let (zst_v, calls, bytes) =
            measure(|| try_alloc_exact_vec::<()>(128, &mut res, "zst").unwrap());
        assert_eq!((calls, bytes), (0, 0));
        drop(zst_v);

        let (v0, retained0) =
            measure_retained(|| try_alloc_exact_vec::<u64>(8, &mut res, "vec0").unwrap());
        assert_eq!((v0.capacity(), retained0, res.logical_bytes()), (8, 64, 64));
        drop(v0);
        res.free();

        let ((), peak) = measure_peak(|| {
            let mut v = try_alloc_exact_vec::<u64>(8, &mut res, "vec").unwrap();
            for i in 0..8u64 {
                v.push(i);
            }
            try_grow_exact_vec(&mut v, 16, &mut res, "vec_grow").unwrap();
            assert_eq!((v.capacity(), res.logical_bytes()), (16, 128));
            assert_eq!(v.as_slice(), &[0, 1, 2, 3, 4, 5, 6, 7]);

            for i in 8..17u64 {
                try_push_exact_vec(&mut v, i, &mut res, "vec_push").unwrap();
            }
            assert_eq!((v.capacity(), res.logical_bytes()), (32, 256));

            let extra = [99u64; 40];
            try_extend_exact_vec(&mut v, &extra, &mut res, "vec_extend").unwrap();
            assert_eq!(v.len(), 57);
            assert_eq!(
                res.logical_bytes(),
                (v.capacity() * std::mem::size_of::<u64>()) as u64
            );
            drop(v);
        });
        assert!(
            peak >= 768 && peak as u64 <= budget.report().peak_reserved_bytes,
            "live allocator peak ({peak}) must cover growth and stay <= peak reservation ({})",
            budget.report().peak_reserved_bytes
        );
        drop(res);
        assert_ar7_reclaimed(&budget, 768);

        // OOM during try_alloc_exact_vec rolls back reservation cleanly.
        let mut oom_res = budget.try_reserve(0, "vec_oom").unwrap();
        let (out, fired) =
            refuse_nth_allocation(1, || try_alloc_exact_vec::<u64>(16, &mut oom_res, "vec_oom"));
        assert!(fired);
        assert!(matches!(
            out,
            Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        assert_eq!(oom_res.logical_bytes(), 0);
        assert_eq!(oom_res.held_bytes(), 0);
        assert_eq!(budget.report().reserved_bytes, 0);
        drop(oom_res);

        // Tight cap refusal during try_grow_exact_vec (old 64 + new 128 = 192 > 128) keeps old Vec intact.
        let tight = ar7_capped_budget_with_quantum(128, 64);
        let mut tight_res = tight.try_reserve(0, "tight").unwrap();
        let mut v = try_alloc_exact_vec::<u64>(8, &mut tight_res, "tight").unwrap();
        v.extend_from_slice(&[10, 20, 30]);
        let err = try_grow_exact_vec(&mut v, 16, &mut tight_res, "tight").unwrap_err();
        assert!(tight.is_explicit_cap_refusal(&err));
        assert_eq!(v.as_slice(), &[10, 20, 30]);
        assert_eq!(tight_res.logical_bytes(), 64);
        drop(v);
        drop(tight_res);
        assert_ar7_reclaimed(&tight, 64);
    }

    // 2. String: exact alloc, push_str, grow.
    {
        let budget = ar7_capped_budget_with_quantum(1024, 64);
        let mut res = budget.try_reserve(0, "str").unwrap();
        let (mut s, retained) =
            measure_retained(|| try_alloc_exact_string(16, &mut res, "str").unwrap());
        assert_eq!((s.capacity(), retained, res.logical_bytes()), (16, 16, 16));

        try_push_str_exact(&mut s, "hello, quantized world!", &mut res, "str").unwrap();
        assert_eq!(s, "hello, quantized world!");
        assert_eq!(res.logical_bytes(), s.capacity() as u64);

        try_grow_exact_string(&mut s, 128, &mut res, "str").unwrap();
        assert_eq!(s.capacity(), 128);
        assert_eq!(res.logical_bytes(), 128);
        assert_eq!(s, "hello, quantized world!");
        drop(s);
        drop(res);
        assert_ar7_reclaimed(&budget, 128);
    }

    // 3. VecDeque: exact alloc, wraparound, and exact growth.
    {
        let budget = ar7_capped_budget_with_quantum(2048, 64);
        let mut res = budget.try_reserve(0, "deque").unwrap();
        let (mut d, retained) =
            measure_retained(|| try_alloc_exact_deque::<u64>(8, &mut res, "deque").unwrap());
        assert_eq!(d.capacity(), 8);
        assert_eq!(retained, 64);
        assert_eq!(res.logical_bytes(), 64);

        for i in 0..8u64 {
            d.push_back(i);
        }
        assert_eq!(d.pop_front(), Some(0));
        assert_eq!(d.pop_front(), Some(1));
        d.push_back(8);
        d.push_back(9);

        try_grow_exact_deque(&mut d, 32, &mut res, "deque_grow").unwrap();
        assert_eq!(d.capacity(), 32);
        assert_eq!(res.logical_bytes(), 256);
        let items: Vec<u64> = d.iter().copied().collect();
        assert_eq!(items, vec![2, 3, 4, 5, 6, 7, 8, 9]);
        drop(d);
        drop(res);
        assert_ar7_reclaimed(&budget, 256);
    }
}

#[test]
fn reservation_hash_map_and_set_track_rehash_peak_and_refund_to_zero() {
    // 1. ReservationHashMap: live peak <= peak reservation, retained == logical_bytes, drop -> 0.
    {
        let budget = ar7_capped_budget_with_quantum(64 * 1024, 64);
        let alloc = ReservationHashAllocator::try_new(&budget, "map").unwrap();
        assert_eq!(alloc.ledger_id(), Some(budget.ledger_id()));

        let (mut map, peak) = measure_peak(|| {
            let mut m =
                ReservationHashMap::<u64, u64>::try_with_allocator(4, alloc.clone(), "map")
                    .unwrap();
            for k in 0..256u64 {
                m.try_insert(k, k * 3).unwrap();
                assert!(m.logical_bytes() <= budget.report().reserved_bytes);
            }
            m
        });
        assert_eq!(map.len(), 256);
        assert!(
            peak > 0 && peak as u64 <= budget.report().peak_reserved_bytes,
            "hash map live peak ({peak}) exceeded peak reservation ({})",
            budget.report().peak_reserved_bytes
        );
        for k in 0..256u64 {
            assert_eq!(map.get(&k), Some(&(k * 3)));
        }
        *map.get_mut(&10).unwrap() = 999;
        assert_eq!(map.get(&10), Some(&999));
        assert!(map.contains_key(&10));
        assert_eq!(map.remove(&10), Some(999));
        assert!(!map.contains_key(&10));

        let min_peak = map.logical_bytes();
        drop(map);
        drop(alloc);
        assert_ar7_reclaimed(&budget, min_peak);

        let budget_r = ar7_capped_budget_with_quantum(64 * 1024, 64);
        let alloc_r = ReservationHashAllocator::try_new(&budget_r, "map_r").unwrap();
        let (map_r, retained) = measure_retained(|| {
            let mut m =
                ReservationHashMap::<u64, u64>::try_with_allocator(4, alloc_r.clone(), "map_r")
                    .unwrap();
            for k in 0..128u64 {
                m.try_insert(k, k).unwrap();
            }
            m
        });
        assert_eq!(retained as u64, map_r.logical_bytes());
        assert!(retained as u64 <= budget_r.report().reserved_bytes);
        drop(map_r);
        drop(alloc_r);
        assert_ar7_reclaimed(&budget_r, retained as u64);
    }

    // 2. ReservationHashSet: live peak <= peak reservation, retained == logical_bytes, drop -> 0.
    {
        let budget = ar7_capped_budget_with_quantum(64 * 1024, 64);
        let alloc = ReservationHashAllocator::try_new(&budget, "set").unwrap();

        let (set, peak) = measure_peak(|| {
            let mut s =
                ReservationHashSet::<u64>::try_with_allocator(4, alloc.clone(), "set").unwrap();
            for k in 0..256u64 {
                assert!(s.try_insert(k).unwrap());
            }
            s
        });
        assert_eq!(set.len(), 256);
        assert!(peak > 0 && peak as u64 <= budget.report().peak_reserved_bytes);
        for k in 0..256u64 {
            assert!(set.contains(&k));
            assert_eq!(set.get(&k), Some(&k));
        }

        let min_peak = set.logical_bytes();
        drop(set);
        drop(alloc);
        assert_ar7_reclaimed(&budget, min_peak);

        let budget_r = ar7_capped_budget_with_quantum(64 * 1024, 64);
        let alloc_r = ReservationHashAllocator::try_new(&budget_r, "set_r").unwrap();
        let (set_r, retained) = measure_retained(|| {
            let mut s =
                ReservationHashSet::<u64>::try_with_allocator(4, alloc_r.clone(), "set_r")
                    .unwrap();
            for k in 0..128u64 {
                assert!(s.try_insert(k).unwrap());
            }
            s
        });
        assert_eq!(retained as u64, set_r.logical_bytes());
        assert!(retained as u64 <= budget_r.report().reserved_bytes);
        drop(set_r);
        drop(alloc_r);
        assert_ar7_reclaimed(&budget_r, retained as u64);
    }

    // 3. Tight explicit cap refuses rehash with ExplicitCap while keeping existing entries intact.
    {
        let tight = ar7_capped_budget_with_quantum(512, 64);
        let mut map = ReservationHashMap::<u64, u64>::try_with_capacity(4, &tight, "tight_map")
            .unwrap();
        let mut inserted = 0u64;
        let mut saw_cap_refusal = false;
        for k in 0..512u64 {
            match map.try_insert(k, k) {
                Ok(_) => inserted += 1,
                Err(err) => {
                    assert!(
                        tight.is_explicit_cap_refusal(&err),
                        "expected explicit cap refusal, got {err:?}"
                    );
                    saw_cap_refusal = true;
                    break;
                }
            }
        }
        assert!(saw_cap_refusal && inserted > 0);
        for k in 0..inserted {
            assert_eq!(map.get(&k), Some(&k));
        }
        drop(map);
        assert_ar7_reclaimed(&tight, 64);
    }
}

#[test]
fn reservation_hash_map_and_set_handle_tombstones_and_exact_cap_overwrite_without_aborting() {
    // 1. ReservationHashMap: fill-to-cap -> overwrite existing -> remove (tombstones, growth_left == 0) -> try_insert.
    {
        let probe_budget = ar7_capped_budget_with_quantum(64 * 1024, 1);
        let probe = ReservationHashMap::<u64, u64>::try_with_capacity(28, &probe_budget, "probe")
            .unwrap();
        let exact_bytes = probe.logical_bytes();
        let cap = probe.capacity();
        drop(probe);
        assert!(cap >= 28 && exact_bytes > 0);

        let tight = ar7_capped_budget_with_quantum(exact_bytes, 1);
        let mut map =
            ReservationHashMap::<u64, u64>::try_with_capacity(cap, &tight, "tombstone_map")
                .unwrap();
        assert_eq!(map.logical_bytes(), exact_bytes);
        for k in 0..cap as u64 {
            assert_eq!(map.try_insert(k, k * 10).unwrap(), None);
        }
        assert_eq!(map.len(), cap);
        // Overwriting an existing key at exact cap with zero headroom must succeed without resizing.
        assert_eq!(map.try_insert(0, 777).unwrap(), Some(0));
        assert_eq!(map.get(&0), Some(&777));

        // Remove keys to create tombstones (len < capacity while growth_left == 0).
        assert_eq!(map.remove(&0), Some(777));
        assert_eq!(map.remove(&1), Some(10));
        assert_eq!(map.len(), cap - 2);
        match map.try_insert(cap as u64 + 1, 999) {
            Ok(None) => assert_eq!(map.get(&(cap as u64 + 1)), Some(&999)),
            Err(VolasError::Memory(_)) => assert!(!map.contains_key(&(cap as u64 + 1))),
            other => panic!("unexpected result on tombstone insert: {other:?}"),
        }
        drop(map);
        assert_ar7_reclaimed(&tight, exact_bytes);
    }

    // 2. ReservationHashSet: fill-to-cap -> duplicate existing -> remove (tombstones) -> try_insert.
    {
        let probe_budget = ar7_capped_budget_with_quantum(64 * 1024, 1);
        let probe = ReservationHashSet::<u64>::try_with_capacity(28, &probe_budget, "probe")
            .unwrap();
        let exact_bytes = probe.logical_bytes();
        let cap = probe.capacity();
        drop(probe);
        assert!(cap >= 28 && exact_bytes > 0);

        let tight = ar7_capped_budget_with_quantum(exact_bytes, 1);
        let mut set =
            ReservationHashSet::<u64>::try_with_capacity(cap, &tight, "tombstone_set").unwrap();
        assert_eq!(set.logical_bytes(), exact_bytes);
        for k in 0..cap as u64 {
            assert!(set.try_insert(k).unwrap());
        }
        assert_eq!(set.len(), cap);
        // Re-inserting an existing key at exact cap with zero headroom must succeed returning Ok(false).
        assert!(!set.try_insert(0).unwrap());

        assert!(set.remove(&0));
        assert!(set.remove(&1));
        assert_eq!(set.len(), cap - 2);
        match set.try_insert(cap as u64 + 1) {
            Ok(true) => assert!(set.contains(&(cap as u64 + 1))),
            Err(VolasError::Memory(_)) => assert!(!set.contains(&(cap as u64 + 1))),
            other => panic!("unexpected result on tombstone set insert: {other:?}"),
        }
        drop(set);
        assert_ar7_reclaimed(&tight, exact_bytes);
    }
}
