//! Physical backing stores, migration, and peak admission at the ledger boundary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use std::sync::Arc;

use volas_core::budget::{
    try_alloc_exact_vec, try_grow_exact_vec, KeepAlive, LeaseBag, MemoryBudget, MemoryHold,
    TrackedHandle,
};
use volas_core::{
    Buffer, Column, DataFrame, MemoryRefusalOrigin, SliceMode, Validity, VolasError,
};
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

thread_local! {
    static REFUSE_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
}

struct FaultAllocator;

fn refuse(bytes: usize) -> bool {
    REFUSE_BYTES
        .try_with(|wanted| {
            if wanted.get() == Some(bytes) {
                wanted.set(None);
                true
            } else {
                false
            }
        })
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for FaultAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) {
            ptr::null_mut()
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn realloc(&self, data: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if refuse(size) {
            ptr::null_mut()
        } else {
            unsafe { System.realloc(data, layout, size) }
        }
    }

    unsafe fn dealloc(&self, data: *mut u8, layout: Layout) {
        unsafe { System.dealloc(data, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: FaultAllocator = FaultAllocator;

#[test]
fn a_view_keeps_its_old_backing_charged_while_a_replacement_is_staged() {
    let budget = MemoryBudget::with_cap_and_quantum(16, 1);
    let mut res = budget.try_reserve(0, "backing").unwrap();
    let mut old = try_alloc_exact_vec::<u8>(4, &mut res, "backing").unwrap();
    old.extend_from_slice(&[1u8, 2, 3, 4]);
    let old_carved = res.carve_retained(4, "backing").unwrap();
    let backing = TrackedHandle::try_new(old, old_carved, 4, "backing").unwrap();
    let view = backing.clone();

    let mut replacement = try_alloc_exact_vec::<u8>(4, &mut res, "backing").unwrap();
    replacement.extend_from_slice(&view);
    let scratch = try_alloc_exact_vec::<u8>(1, &mut res, "scratch").unwrap();
    assert!(matches!(
        try_grow_exact_vec(&mut replacement, 8, &mut res, "backing"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(replacement.as_slice(), [1, 2, 3, 4]);
    assert_eq!(budget.report().reserved_bytes, 9);
    assert!(budget.report().refusal_count >= 1);
    drop(backing);
    assert_eq!(budget.report().reserved_bytes, 9);
    drop(scratch);
    res.shrink(1);

    try_grow_exact_vec(&mut replacement, 8, &mut res, "backing").unwrap();
    replacement.extend_from_slice(&[5, 6, 7, 8]);
    assert_eq!(replacement.as_slice(), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(budget.report().reserved_bytes, 12);
    assert_eq!(view.as_slice(), [1, 2, 3, 4]);
    drop(view);
    assert_eq!(budget.report().reserved_bytes, 8);
    drop(replacement);
    drop(res);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn transfers_coalesce_and_release_on_final_drop() {
    // weaken-guard: allow AR7-19 M20 excludes lease bookkeeping from ledger cap; exact 24B transfer debit enforced
    let source = MemoryBudget::with_cap_and_quantum(24, 1);
    let backing = {
        let mut res = source.try_reserve(0, "backing").unwrap();
        let mut values = try_alloc_exact_vec::<u64>(3, &mut res, "backing").unwrap();
        values.extend_from_slice(&[1u64, 2, 3]);
        let handle = TrackedHandle::try_new(values, res, 24, "backing").unwrap();
        let mut same = LeaseBag::empty();
        handle.admit_on(&source, &mut same, "same").unwrap();
        handle.admit_on(&source, &mut same, "same").unwrap();
        assert_eq!(source.report().reserved_bytes, 24);
        handle
    };
    let view = backing.clone();

    let target = MemoryBudget::with_cap_and_quantum(512, 1);
    // Leave exactly one byte less headroom than the 24-byte transfer requires.
    let blocker_bytes = 512 - 23;
    let blocker = target.try_reserve(u128::from(blocker_bytes), "blocker").unwrap();
    let mut failed_leases = LeaseBag::empty();
    assert!(matches!(
        backing.admit_on(&target, &mut failed_leases, "transfer"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(
        (source.report().reserved_bytes, target.report().reserved_bytes),
        (24, blocker_bytes)
    );
    assert_eq!(view.as_slice(), [1, 2, 3]);

    drop(blocker);
    let mut provisional_a = LeaseBag::empty();
    backing.admit_on(&target, &mut provisional_a, "nested").unwrap();
    backing.admit_on(&target, &mut provisional_a, "outer").unwrap();
    assert_eq!(target.report().reserved_bytes, 24);
    drop(provisional_a);
    assert_eq!((source.report().reserved_bytes, target.report().reserved_bytes), (24, 0));

    let mut committed = LeaseBag::empty();
    backing.admit_on(&target, &mut committed, "commit").unwrap();
    assert_eq!(target.report().reserved_bytes, 24);
    let mut same_target = LeaseBag::empty();
    backing.admit_on(&target, &mut same_target, "repeat").unwrap();
    assert_eq!(target.report().reserved_bytes, 24);
    drop(same_target);
    drop(backing);
    assert_eq!(
        (source.report().reserved_bytes, target.report().reserved_bytes),
        (24, 24)
    );
    drop(committed);
    assert_eq!(
        (source.report().reserved_bytes, target.report().reserved_bytes),
        (24, 0)
    );
    drop(view);
    assert_eq!((source.report().reserved_bytes, target.report().reserved_bytes), (0, 0));
}

#[test]
fn v01_shared_ledger_handle_ref_counts_provisional_vs_committed_admissions() {
    // weaken-guard: allow AR7-19 M20 excludes lease bookkeeping; shared owner coalesced debit is exact 32B
    let source = MemoryBudget::with_cap_and_quantum(64, 1);
    let owner = {
        let mut res = source.try_reserve(0, "source").unwrap();
        let vec = try_alloc_exact_vec::<u64>(4, &mut res, "source").unwrap();
        TrackedHandle::try_new(vec, res, 32, "source").unwrap()
    };

    let target = MemoryBudget::with_cap_and_quantum(128, 1);
    let tx_a = target.clone();
    let tx_b = target.clone();
    let mut lease_b = LeaseBag::empty();
    {
        let mut lease_a = LeaseBag::empty();
        owner.admit_on(&tx_a, &mut lease_a, "tx a").unwrap();
        owner.admit_on(&tx_b, &mut lease_b, "tx b").unwrap();
        assert_eq!(target.report().reserved_bytes, 32);
        // lease_a drops (rolled back) -> must NOT remove B's committed debit
    }
    assert_eq!(target.report().reserved_bytes, 32);
    drop(lease_b);
    assert_eq!(target.report().reserved_bytes, 0);
    drop(owner);
    assert_eq!(source.report().reserved_bytes, 0);
}

#[test]
fn failed_allocation_refunds_admission_and_preserves_data_for_retry() {
    let budget = MemoryBudget::with_cap_and_quantum(12_288, 1);
    let mut res = budget.try_reserve(0, "vector").unwrap();
    let mut values = try_alloc_exact_vec::<u8>(4_096, &mut res, "vector").unwrap();
    values.push(13u8);

    REFUSE_BYTES.with(|wanted| wanted.set(Some(8_192)));
    let failed = try_grow_exact_vec(&mut values, 8_192, &mut res, "vector");
    assert_eq!(REFUSE_BYTES.with(|wanted| wanted.replace(None)), None);
    assert!(matches!(failed, Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, 4_096);
    assert_eq!(values.as_slice(), [13]);
    assert_eq!(values.capacity(), 4_096);

    try_grow_exact_vec(&mut values, 8_192, &mut res, "vector").unwrap();
    assert_eq!(budget.report().reserved_bytes, 8_192);
    assert_eq!(values.as_slice(), [13]);
    drop(values);
    drop(res);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn cancelling_an_unconsumed_reservation_returns_headroom_to_every_sink() {
    let budget = MemoryBudget::with_cap_and_quantum(128, 1);
    let reservation = budget.try_reserve(128, "prospective output").unwrap();
    assert_eq!(budget.report().reserved_bytes, 128);
    assert!(matches!(
        budget.try_reserve(1, "scratch"),
        Err(VolasError::Memory(_))
    ));
    drop(reservation);
    assert_eq!(budget.report().reserved_bytes, 0);
    let mut scratch_res = budget.try_reserve(0, "scratch").unwrap();
    let scratch = try_alloc_exact_vec::<u8>(128, &mut scratch_res, "scratch").unwrap();
    assert_eq!(budget.report().reserved_bytes, 128);
    drop(scratch);
    drop(scratch_res);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn numeric_spill_and_ordinary_growth_compete_for_the_same_peak() {
    // weaken-guard: allow AR7-19 M20 excludes spill bridge header; dynamic and lent spill compete on exact payload bytes
    let add_words = |sum: &mut WideExpansion<'_>| {
        for i in 0..20 {
            sum.try_add(Wide::new(1.0, 500 - 60 * i))?;
        }
        Ok::<_, SpillExhausted>(())
    };
    let control = SpillBudget::new(1 << 16);
    let mut reference = WideExpansion::with_budget(&control);
    add_words(&mut reference).unwrap();
    let spill = u64::try_from(control.report().live_bytes).unwrap();
    assert!(spill > 0);

    // 1. Dynamic spill and ordinary growth competing under one tight cap.
    {
        let budget = MemoryBudget::with_cap_and_quantum(spill + 7, 1);
        let spill_budget = budget.try_spill_budget("spill").unwrap();
        assert_eq!(budget.report().reserved_bytes, 0);
        let mut res = budget.try_reserve(0, "mixed storage").unwrap();
        let mut values = try_alloc_exact_vec::<u8>(3, &mut res, "mixed storage").unwrap();
        values.extend_from_slice(&[1u8, 2, 3]);
        let blocker = try_alloc_exact_vec::<u8>(5, &mut res, "blocker").unwrap();
        {
            let mut denied = WideExpansion::with_budget(&spill_budget);
            assert_eq!(add_words(&mut denied), Err(SpillExhausted));
            assert_eq!(spill_budget.report().live_bytes, 0);
            assert_eq!(budget.report().reserved_bytes, 8);
        }
        drop(blocker);
        res.shrink(5);

        let mut sum = WideExpansion::with_budget(&spill_budget);
        add_words(&mut sum).unwrap();
        assert_eq!(budget.report().reserved_bytes, spill + 3);
        assert_eq!(sum.cmp_zero(), reference.cmp_zero());
        assert!(matches!(
            try_grow_exact_vec(&mut values, 5, &mut res, "mixed storage"),
            Err(VolasError::Memory(_))
        ));
        try_grow_exact_vec(&mut values, 4, &mut res, "mixed storage").unwrap();
        assert_eq!(budget.report().reserved_bytes, spill + 4);
        assert_eq!(values.as_slice(), [1, 2, 3]);

        drop(sum);
        assert_eq!(budget.report().reserved_bytes, 4);
        try_grow_exact_vec(&mut values, 5, &mut res, "mixed storage").unwrap();
        assert_eq!(budget.report().reserved_bytes, 5);
        drop(spill_budget);
        assert_eq!(budget.report().reserved_bytes, 5);
        drop(values);
        drop(res);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 2. Reusable lent spill carved from a reservation competing under one tight cap.
    {
        let budget = MemoryBudget::with_cap_and_quantum(spill + 7, 1);
        let mut res = budget.try_reserve(u128::from(spill), "lent spill").unwrap();
        let lent = res.try_lend_spill(spill, "lent spill").unwrap();
        assert_eq!(lent.lent_bytes(), spill);
        assert_eq!(budget.report().reserved_bytes, spill);
        let mut values = try_alloc_exact_vec::<u8>(3, &mut res, "mixed storage").unwrap();
        values.extend_from_slice(&[1u8, 2, 3]);
        assert_eq!(budget.report().reserved_bytes, spill + 3);

        for _ in 0..2 {
            let mut sum = WideExpansion::with_budget(lent.spill_budget());
            add_words(&mut sum).unwrap();
            assert_eq!(sum.cmp_zero(), reference.cmp_zero());
            assert_eq!(lent.in_use_bytes(), spill);
            assert_eq!(budget.report().reserved_bytes, spill + 3);
            drop(sum);
            assert_eq!(lent.in_use_bytes(), 0);
        }

        assert!(matches!(
            try_grow_exact_vec(&mut values, 5, &mut res, "mixed storage"),
            Err(VolasError::Memory(_))
        ));
        try_grow_exact_vec(&mut values, 4, &mut res, "mixed storage").unwrap();
        assert_eq!(budget.report().reserved_bytes, spill + 4);
        drop(lent);
        assert_eq!(budget.report().reserved_bytes, 4);
        try_grow_exact_vec(&mut values, 5, &mut res, "mixed storage").unwrap();
        assert_eq!(budget.report().reserved_bytes, 5);
        drop(values);
        drop(res);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

#[test]
fn admit_wide_spill_refuses_zero_cap_before_allocating() {
    // weaken-guard: allow AR7-19 M20 excludes spill bridge header; spill refusal enforced at exact spill byte boundary
    let add_words = |sum: &mut WideExpansion<'_>| {
        for i in 0..20 {
            sum.try_add(Wide::new(1.0, 500 - 60 * i))?;
        }
        Ok::<_, SpillExhausted>(())
    };
    let control = SpillBudget::new(1 << 16);
    let mut reference = WideExpansion::with_budget(&control);
    add_words(&mut reference).unwrap();
    let spill = u64::try_from(control.report().live_bytes).unwrap();
    assert!(spill > 0);

    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    let spill_zero = zero.try_spill_budget("spill").unwrap();
    {
        let mut sum = WideExpansion::with_budget(&spill_zero);
        assert_eq!(add_words(&mut sum), Err(SpillExhausted));
    }
    let err = zero.spill_refusal_error("spill");
    assert!(zero.is_explicit_cap_refusal(&err));
    assert_eq!(zero.report().reserved_bytes, 0);
    assert!(zero.report().refusal_count >= 1);
    drop(spill_zero);
    assert_eq!(zero.report().reserved_bytes, 0);

    let short = MemoryBudget::with_cap_and_quantum(spill - 1, 1);
    let spill_short = short.try_spill_budget("spill").unwrap();
    {
        let mut sum = WideExpansion::with_budget(&spill_short);
        assert_eq!(add_words(&mut sum), Err(SpillExhausted));
    }
    let err = short.spill_refusal_error("spill");
    assert!(short.is_explicit_cap_refusal(&err));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
    drop(spill_short);
    assert_eq!(short.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(spill, 1);
    let spill_exact = exact.try_spill_budget("spill").unwrap();
    {
        let mut sum = WideExpansion::with_budget(&spill_exact);
        add_words(&mut sum).unwrap();
        assert_eq!(exact.report().reserved_bytes, spill);
    }
    drop(spill_exact);
    assert_eq!(exact.report().reserved_bytes, 0);
}

#[test]
fn into_owner_and_explicit_cap_refusal_at_allocator_boundary() {
    let budget = MemoryBudget::with_cap_and_quantum(128, 1);
    let hold = {
        let mut res = budget.try_reserve(64, "custom").unwrap();
        res.shrink(24);
        let hold = res.into_hold().unwrap();
        assert_eq!(hold.held_bytes(), 40);
        assert_eq!(budget.report().reserved_bytes, 40);
        assert_eq!(budget.limit() - budget.report().reserved_bytes, 88);
        hold
    };
    assert_eq!(budget.report().reserved_bytes, 40);
    drop(hold);
    assert_eq!(budget.report().reserved_bytes, 0);

    let cap_err = budget.try_reserve(129, "vector").unwrap_err();
    assert!(budget.is_explicit_cap_refusal(&cap_err));

    REFUSE_BYTES.with(|wanted| wanted.set(Some(64)));
    let mut res = budget.try_reserve(0, "vector").unwrap();
    let alloc_err = try_alloc_exact_vec::<u8>(64, &mut res, "vector").unwrap_err();
    assert_eq!(REFUSE_BYTES.with(|wanted| wanted.replace(None)), None);
    assert!(matches!(
        alloc_err,
        VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::Allocator
    ));
    assert!(!budget.is_explicit_cap_refusal(&alloc_err));

    let host = u128::from(MemoryBudget::tracked().limit());
    let host_err = budget.try_reserve(host + 1, "host").unwrap_err();
    assert!(matches!(host_err, VolasError::Memory(_)));
    assert!(!budget.is_explicit_cap_refusal(&host_err));
    drop(res);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn cross_budget_clone_charges_slab_and_foreign_owned_header_and_payload() {
    // weaken-guard: allow AR7-19 M20 excludes buffer headers; cross-budget clone charges full slab and foreign payload
    // V1 AR3-02 / V1#2 regression: ReadOnly slice of multi-column dense F64 DataFrame
    // pools columns into an admitted_slab Owner::Slab buffer. Cloning into a tight
    // budget_b (1 KB) must fail and must charge payload when sufficient.
    let rows = 1024usize;
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.5; rows]), Column::f64(vec![2.5; rows])],
        None,
    )
    .unwrap();

    let budget_a = MemoryBudget::tracked_with_quantum(1);
    let slab_rows = rows - 1;
    let sliced = df
        .slice_rows_funded(0, slab_rows, SliceMode::ReadOnly, &budget_a)
        .unwrap();
    let slab_payload = (2 * slab_rows * std::mem::size_of::<f64>()) as u64;
    assert!(budget_a.report().reserved_bytes >= slab_payload);

    let tight_b = MemoryBudget::with_cap_and_quantum(1024, 1);
    assert!(matches!(
        sliced.try_clone_funded(&tight_b),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_b.report().reserved_bytes, 0);
    assert!(tight_b.report().refusal_count >= 1);

    let ample_b = MemoryBudget::tracked_with_quantum(1);
    let cloned = sliced.try_clone_funded(&ample_b).unwrap();
    assert!(
        ample_b.report().reserved_bytes >= slab_payload,
        "cross-budget clone of slab must charge full payload"
    );
    drop(cloned);
    drop(sliced);
    drop(df);
    assert_eq!(ample_b.report().reserved_bytes, 0);
    assert_eq!(budget_a.report().reserved_bytes, 0);

    // Same contract for Buffer::try_from_foreign_tracked.
    let foreign_a = MemoryBudget::tracked_with_quantum(1);
    let foreign_bytes = (rows * std::mem::size_of::<f64>()) as u64;
    let backing = Arc::new(vec![3.25_f64; rows]);
    let res = foreign_a
        .try_reserve(u128::from(foreign_bytes), "foreign payload")
        .unwrap();
    let ka = KeepAlive::try_new(
        Arc::clone(&backing),
        MemoryHold::empty(),
        LeaseBag::empty(),
        "foreign payload",
    )
    .unwrap();
    let foreign_buf = unsafe {
        Buffer::try_from_foreign_tracked(
            std::ptr::NonNull::new(backing.as_ptr() as *mut f64).unwrap(),
            rows,
            ka,
            res,
            foreign_bytes,
        )
        .unwrap()
    };
    let foreign_df = DataFrame::try_new_funded(
        vec!["f".into()],
        vec![Column::from_f64_buffer(foreign_buf, Validity::dense()).unwrap()],
        None,
        None,
        &foreign_a,
    )
    .unwrap();

    let tight_foreign_b = MemoryBudget::with_cap_and_quantum(1024, 1);
    assert!(matches!(
        foreign_df.try_clone_funded(&tight_foreign_b),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_foreign_b.report().reserved_bytes, 0);
    assert!(tight_foreign_b.report().refusal_count >= 1);

    let ample_foreign_b = MemoryBudget::tracked_with_quantum(1);
    let cloned_foreign = foreign_df.try_clone_funded(&ample_foreign_b).unwrap();
    assert!(
        ample_foreign_b.report().reserved_bytes >= foreign_bytes,
        "cross-budget clone of try_from_foreign_tracked must charge full payload"
    );
    drop(cloned_foreign);
    drop(foreign_df);
    assert_eq!(ample_foreign_b.report().reserved_bytes, 0);
    assert_eq!(foreign_a.report().reserved_bytes, 0);
}
