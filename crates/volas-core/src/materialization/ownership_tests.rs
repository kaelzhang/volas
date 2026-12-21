use super::test_support::{capped_budget as capped, tracked_budget as tracked};
use super::{
    AdmissionsLayout, AllocLayout, AllocPlan, BudgetLedgerHandle, BufferLayout, ExternalLayout,
    LedgerEntryLayout, MemoryBudget, PendingAdmissionLayout, ServingLeasesLayout, StringLayout,
    VecLayout, WideSpillLayout,
};
use crate::{Buffer, VolasError};
use std::ptr::NonNull;
use std::sync::{Arc, Barrier};

fn first_admission_retained_bytes() -> u128 {
    AdmissionsLayout::new().exact_bytes().unwrap() + LedgerEntryLayout::new().exact_bytes().unwrap()
}
fn pending_admission_bytes() -> u128 {
    PendingAdmissionLayout::new(1).exact_bytes().unwrap()
}
fn first_admission_peak_bytes() -> u128 {
    first_admission_retained_bytes() + pending_admission_bytes()
}
fn serving_lease_bytes(count: usize) -> u128 {
    ServingLeasesLayout::new(count).exact_bytes().unwrap()
}

#[test]
fn publication_validates_the_ledger_and_the_funded_bound() {
    let book_peak = first_admission_peak_bytes();
    let book_retained = first_admission_retained_bytes();
    let cap = (32 + book_peak) as u64;
    let (source_h, mut source) = capped(cap);
    let mut source_scope = source.scope();
    let (other_h, mut other) = capped(cap);
    let mut other_scope = other.scope();
    // Even equal caps and an initialized destination cannot redeem a foreign debit.
    let reservation = source_scope.sink("storage").reserve(1, u128::from(cap)).unwrap();
    assert!(matches!(
        reservation.publish_from_scope(&mut other_scope, u128::from(cap)),
        Err(VolasError::Value(_))
    ));
    assert_eq!((source_h.committed(), other_h.committed()), (0, 0));

    let reservation = source_scope.sink("storage").reserve(1, 16).unwrap();
    assert!(matches!(
        reservation.publish_from_scope(&mut source_scope, 17),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(source_h.committed(), 0);

    // Fill the entire source cap; publishing 24 must refund unused credit in time
    // to fund bookkeeping and leave exactly 8 bytes of headroom.
    let reservation = source_scope.sink("storage").reserve(1, u128::from(cap)).unwrap();
    assert_eq!(source_h.committed(), u128::from(cap));
    let owner = reservation
        .publish_from_scope(&mut source_scope, 24)
        .unwrap();
    assert_eq!(owner.bytes(), 24);
    assert_eq!(source_h.committed(), 24 + book_peak);
    assert_eq!(source_h.limit() - source_h.committed(), 8);
    source_scope.commit();
    assert_eq!(source_h.committed(), 24 + book_retained);
    drop(owner);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn out_of_range_layout_differs_from_a_cap_refusal() {
    let (h, mut budget) = capped(8);
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("vector");
        assert!(matches!(
            sink.vec::<u64>(usize::MAX),
            Err(VolasError::Overflow(_))
        ));
        assert!(matches!(
            sink.with_role("pair").vec::<u64>(2),
            Err(VolasError::Memory(failure))
                if failure.explicit_cap && failure.limit_bytes == 8 && failure.requested_bytes == 16
        ));
    }
    assert_eq!(h.committed(), 0);
    scope.commit();

    let host = BudgetLedgerHandle::tracked().limit();
    let mut tiny = MemoryBudget::with_cap(1);
    let mut scope = tiny.scope();
    assert!(matches!(
        scope.sink("payload").reserve(1, host + 1),
        Err(VolasError::Memory(failure))
            if !failure.explicit_cap && failure.limit_bytes == host && failure.requested_bytes == host + 1
    ));
    scope.commit();
    assert_eq!(BudgetLedgerHandle::with_cap(u64::MAX).limit(), host);
}

#[test]
fn typed_storage_does_not_fund_existing_spare_or_zero_sized_elements() {
    let (h, mut budget) = capped(4);
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("values");
        let mut values = sink.vec(4).unwrap();
        values
            .try_extend_from_slice(&[1u8, 2, 3], &mut sink)
            .unwrap();
        values.try_reserve_exact(1, &mut sink).unwrap();
        values.try_push(4, &mut sink).unwrap();
        values.as_mut_slice()[0] = 10;
        assert_eq!(values.as_slice(), [10, 2, 3, 4]);
        assert_eq!(h.committed(), 4);

        let mut empty = sink.vec::<u64>(0).unwrap();
        assert_eq!(empty.len(), 0);
        assert!(matches!(
            empty.try_push(0, &mut sink),
            Err(VolasError::Memory(_))
        ));
        let mut units = sink.vec::<()>(usize::MAX).unwrap();
        units.try_extend_from_slice(&[(), ()], &mut sink).unwrap();
        assert!(matches!(
            units.try_reserve_exact(usize::MAX, &mut sink),
            Err(VolasError::Overflow(_))
        ));
        assert_eq!(h.committed(), 4);
    }
    scope.commit();
}

#[test]
fn publishing_to_live_storage_rolls_back_even_if_the_owner_survives() {
    let book_peak = first_admission_peak_bytes();
    let book_retained = first_admission_retained_bytes();
    let (h, mut budget) = capped((16 + book_peak) as u64);
    let owner = {
        let mut scope = budget.scope();
        let reservation = scope.sink("input").reserve(1, 16).unwrap();
        let owner = reservation.publish_from_scope(&mut scope, 16).unwrap();
        assert_eq!(h.committed(), 16 + book_peak);
        owner
    };
    assert_eq!(h.committed(), 0);
    let mut scope = budget.scope();
    owner.admit_in(&mut scope).unwrap();
    assert_eq!(h.committed(), 16 + book_peak);
    scope.commit();
    assert_eq!(h.committed(), 16 + book_retained);
    drop(owner);
    assert_eq!(h.committed(), 0);
}

#[test]
fn into_owner_validates_bound_refunds_unused_and_releases_on_drop() {
    let (h, mut budget) = capped(32);
    let owner = {
        let mut scope = budget.scope();
        let owner = {
            let mut sink = scope.sink("owned");
            let over = sink.reserve(1, 16).unwrap().into_owner(17);
            assert!(matches!(over, Err(VolasError::Memory(_))));
            assert_eq!(h.committed(), 0);

            let zero = sink.reserve(1, 16).unwrap().into_owner(0).unwrap();
            assert_eq!(zero.bytes(), 0);
            assert_eq!(h.committed(), 0);
            drop(zero);

            let owner = sink.reserve(1, 32).unwrap().into_owner(20).unwrap();
            assert_eq!(owner.bytes(), 20);
            assert_eq!(h.committed(), 20);
            assert_eq!(h.limit() - h.committed(), 12);
            owner
        };
        // Scope drops uncommitted; newly created owner still retains its debit.
        owner
    };
    assert_eq!(h.committed(), 20);
    {
        let mut scope = budget.scope();
        owner.admit_in(&mut scope).unwrap();
        assert_eq!(h.committed(), 20);
        scope.commit();
    }
    drop(owner);
    assert_eq!(h.committed(), 0);
}

#[test]
fn is_explicit_cap_refusal_distinguishes_cap_sources_and_errors() {
    let mut capped = MemoryBudget::with_cap(64);
    let other_cap = MemoryBudget::with_cap(128);
    let (host_h, mut host_budget) = tracked();
    let host = host_h.limit();

    let (cap_err, spill_err, host_err_on_capped, alloc_err, overflow_err, value_err, plan_err) = {
        let mut scope = capped.scope();
        let mut sink = scope.sink("payload");
        let cap_err = sink.reserve(1, 65).unwrap_err();
        let spill_err = sink.over_budget_for_spill("spill");
        let host_err_on_capped = sink.reserve(1, host + 1).unwrap_err();
        let alloc_err = super::reservation_error(1, "payload");
        let overflow_err = sink.vec::<u64>(usize::MAX).unwrap_err();
        let value_err = VolasError::Value("not memory".into());
        let plan_err = VolasError::PlanExhausted { role: "payload", count: 1, requested_bytes: 65 };
        (cap_err, spill_err, host_err_on_capped, alloc_err, overflow_err, value_err, plan_err)
    };
    assert!(capped.is_explicit_cap_refusal(&cap_err));
    assert!(capped.is_explicit_cap_refusal(&spill_err));
    assert!(!other_cap.is_explicit_cap_refusal(&cap_err));
    assert!(!other_cap.is_explicit_cap_refusal(&spill_err));
    assert!(!capped.is_explicit_cap_refusal(&host_err_on_capped));
    assert!(!capped.is_explicit_cap_refusal(&alloc_err));
    assert!(!capped.is_explicit_cap_refusal(&overflow_err));
    assert!(!capped.is_explicit_cap_refusal(&value_err));
    assert!(!capped.is_explicit_cap_refusal(&plan_err));
    let host_err = host_budget.scope().sink("payload").reserve(1, host + 1).unwrap_err();
    assert!(!host_budget.is_explicit_cap_refusal(&host_err));
    assert!(!host_budget.is_explicit_cap_refusal(&cap_err));
    assert!(!MemoryBudget::with_cap(u64::MAX).is_explicit_cap_refusal(&host_err));
}

#[test]
fn untracked_owner_preserves_full_u64_byte_range_without_48bit_truncation() {
    let huge = 1u128 << 50;
    let owner = super::AllocationOwner::untracked_with_bytes(huge, "huge payload");
    assert_eq!(owner.bytes(), huge);

    let max_u64 = u128::from(u64::MAX);
    let max_owner = super::AllocationOwner::untracked_with_bytes(max_u64, "max payload");
    assert_eq!(max_owner.bytes(), max_u64);
}

#[test]
fn funded_plan_drop_refunds_unused_credit_while_outputs_stay_live() {
    let mut plan = AllocPlan::empty();
    let scratch_tok = plan.scratch(VecLayout::<u64>::new(6)).unwrap();
    let kept_tok = plan.output(VecLayout::<u64>::new(2)).unwrap();
    assert_eq!(plan.peak_bytes(), 64);

    let (h, mut budget) = capped(100);
    let kept = {
        let mut scope = budget.scope();
        let kept = {
            let funded = plan.fund(&mut scope, "batch", 8).unwrap();
            assert_eq!(h.committed(), 64);
            assert_eq!(funded.remaining_credit(), 64);
            let kept = funded.with_role("kept").alloc(kept_tok).unwrap();
            assert_eq!(funded.remaining_credit(), 48);
            let scratch = funded.alloc_scratch(scratch_tok).unwrap();
            assert_eq!(funded.remaining_credit(), 0);
            drop(scratch);
            assert_eq!(funded.remaining_credit(), 48);
            kept
        };
        assert_eq!(h.committed(), 16);
        scope.commit();
        kept
    };
    assert_eq!(h.committed(), 16);
    drop(kept);
    assert_eq!(h.committed(), 0);
}

#[test]
fn funded_plan_enforces_peak_reclaims_scratch_via_guard_and_refunds_remainder() {
    let scratch_bytes = VecLayout::<u64>::new(4).exact_bytes().unwrap();
    let buf_bytes = BufferLayout::<u64>::new(4).exact_bytes().unwrap();
    let phase2_bytes = VecLayout::<u64>::new(2).exact_bytes().unwrap();
    let peak = scratch_bytes + buf_bytes;
    let retained = buf_bytes + phase2_bytes;

    let mut plan = AllocPlan::empty();
    let scratch_tok = plan.scratch(VecLayout::<u64>::new(4)).unwrap();
    let buf_tok = plan.output(BufferLayout::<u64>::new(4)).unwrap();
    plan.release_scratch(&scratch_tok);
    let phase2_tok = plan.output(VecLayout::<u64>::new(2)).unwrap();
    assert_eq!(plan.peak_bytes(), peak);
    assert_eq!(plan.retained_bytes(), retained);

    let (h, mut budget) = capped(peak as u64);

    // A plan requiring peak + 1 must fail at fund() without raising the ledger peak.
    {
        let mut over = plan.clone();
        let bump = (peak - retained + 1) as usize;
        let _ = over.output(VecLayout::<u8>::new(bump)).unwrap();
        assert_eq!(over.peak_bytes(), peak + 1);
        let mut scope = budget.scope();
        assert!(matches!(
            over.fund(&mut scope, "batch", 1),
            Err(VolasError::Memory(_))
        ));
        assert_eq!((h.committed(), h.report().peak_committed_bytes), (0, 0));
        scope.commit();
    }

    let mut extra_plan = AllocPlan::empty();
    let extra_tok = extra_plan.output(VecLayout::<u8>::new(1)).unwrap();

    let (buf, phase2) = {
        let mut scope = budget.scope();
        let (buf, phase2) = {
            let funded = plan.fund(&mut scope, "batch", 8).unwrap();
            assert_eq!((h.committed(), funded.remaining_credit()), (peak, peak));

            let scratch_plan = funded.with_role("scratch");
            let scratch = scratch_plan.alloc_scratch(scratch_tok).unwrap();
            assert_eq!(funded.remaining_credit(), buf_bytes);
            let mut out = funded.with_role("out").alloc(buf_tok).unwrap();
            out.extend_from_slice(&[1, 2, 3, 4]);
            let buf = out.finish().unwrap();
            assert_eq!(funded.remaining_credit(), 0);

            // Exhausted plan fails closed with PlanExhausted before allocating.
            assert!(matches!(
                funded.with_role("over").alloc(extra_tok),
                Err(VolasError::PlanExhausted { .. })
            ));
            assert_eq!(funded.remaining_credit(), 0);

            // Dropping ScratchGuard returns its bytes directly to FundedPlan credit.
            drop(scratch);
            assert_eq!((h.committed(), funded.remaining_credit()), (peak, scratch_bytes));

            let phase2 = funded.with_role("phase2").alloc(phase2_tok).unwrap();
            assert_eq!(funded.remaining_credit(), scratch_bytes - phase2_bytes);
            (buf, phase2)
        };
        assert_eq!(h.committed(), retained);
        scope.commit();
        (buf, phase2)
    };
    assert_eq!(h.committed(), retained);
    drop(phase2);
    assert_eq!(h.committed(), buf_bytes);
    drop(buf);
    assert_eq!(h.committed(), 0);
}

#[test]
fn funded_string_carves_exact_capacity() {
    let mut plan = AllocPlan::empty();
    let str_tok = plan.output(StringLayout::new(10)).unwrap();
    let rem_tok = plan.output(StringLayout::new(6)).unwrap();
    assert_eq!(plan.peak_bytes(), 16);
    let mut over_plan = AllocPlan::empty();
    let over_tok = over_plan.output(StringLayout::new(7)).unwrap();

    let (h, mut budget) = capped(16);
    let (s, s2) = {
        let mut scope = budget.scope();
        let (s, s2) = {
            let funded = plan.fund(&mut scope, "batch", 1).unwrap();
            assert_eq!(funded.remaining_credit(), 16);
            let s = funded.with_role("name").alloc(str_tok).unwrap();
            assert_eq!((s.capacity(), funded.remaining_credit()), (10, 6));
            assert!(matches!(
                funded.with_role("over").alloc(over_tok),
                Err(VolasError::PlanExhausted { .. })
            ));
            assert_eq!(funded.remaining_credit(), 6);
            let s2 = funded.with_role("rem").alloc(rem_tok).unwrap();
            assert_eq!((s2.capacity(), funded.remaining_credit()), (6, 0));
            (s, s2)
        };
        assert_eq!(h.committed(), 16);
        scope.commit();
        (s, s2)
    };
    drop(s2);
    assert_eq!(h.committed(), 10);
    drop(s);
    assert_eq!(h.committed(), 0);
}

#[test]
fn v01_concurrent_budgets_from_shared_handle_retain_committed_debit_on_peer_rollback() {
    let (source_h, mut source) = tracked();
    let (_values, owner) = {
        let mut scope = source.scope();
        let v = scope.sink("shared vec").vec::<u64>(8).unwrap();
        scope.commit();
        v.into_parts()
    };
    assert_eq!(owner.bytes(), 64);

    let handle = BudgetLedgerHandle::with_cap(1024);
    let mut budget_a = handle.open_budget();
    let mut budget_b = handle.open_budget();

    let book_retained = first_admission_retained_bytes();
    let book_peak = first_admission_peak_bytes();
    let pending = pending_admission_bytes();

    // Order 1: scope B commits, then scope A rolls back.
    {
        let mut scope_a = budget_a.scope();
        let mut scope_b = budget_b.scope();
        owner.admit_in(&mut scope_a).unwrap();
        owner.admit_in(&mut scope_b).unwrap();
        assert_eq!(
            handle.committed(),
            64 + book_retained + 2 * pending,
            "same-ledger concurrent scopes must share one 64-byte debit"
        );
        scope_b.commit();
        drop(scope_a);
        assert_eq!(
            handle.committed(),
            64 + book_retained,
            "rolling back scope A must not evict debit committed by scope B"
        );
    }

    // Order 2: scope A rolls back before scope B commits (second foreign ledger
    // carries its own bookkeeping debit without disturbing ledger 1).
    let handle2 = BudgetLedgerHandle::with_cap(1024);
    let mut a2 = handle2.open_budget();
    let mut b2 = handle2.open_budget();
    {
        let mut scope_a = a2.scope();
        let mut scope_b = b2.scope();
        owner.admit_in(&mut scope_a).unwrap();
        owner.admit_in(&mut scope_b).unwrap();
        assert_eq!(handle.committed(), 64 + book_retained);
        assert_eq!(handle2.committed(), 64 + book_retained + 2 * pending);
        drop(scope_a);
        assert_eq!(
            handle2.committed(),
            64 + book_retained + pending,
            "debit must stay alive while scope B still holds a pending admission"
        );
        scope_b.commit();
    }
    assert_eq!(handle.committed(), 64 + book_retained);
    assert_eq!(handle2.committed(), 64 + book_retained);

    // Order 3: nested scope commits (scope_depth > 1) on the previously admitted owner,
    // then outer rolls back without disturbing either earlier ledger's retained debit.
    let handle3 = BudgetLedgerHandle::with_cap(1024);
    let mut b3 = handle3.open_budget();
    {
        let mut outer = b3.scope();
        {
            let mut inner = outer.nested_scope();
            owner.admit_in(&mut inner).unwrap();
            assert_eq!(handle3.committed(), 64 + book_peak);
            inner.commit();
        }
        assert_eq!(handle3.committed(), 64 + book_peak);
    }
    assert_eq!(
        handle3.committed(),
        0,
        "nested commit must remain provisional until outermost scope commits"
    );
    assert_eq!(handle.committed(), 64 + book_retained);
    assert_eq!(handle2.committed(), 64 + book_retained);

    drop(owner);
    assert_eq!(handle.committed(), 0);
    assert_eq!(handle2.committed(), 0);
    assert_eq!(handle3.committed(), 0);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn v06_funded_wide_spill_carves_from_pre_funded_plan() {
    let spill_cap = 256u128;
    let total = WideSpillLayout::new().exact_bytes().unwrap() + spill_cap;
    let mut plan = AllocPlan::empty();
    let spill_tok = plan.output(WideSpillLayout::new()).unwrap();
    let _room = plan.scratch(ExternalLayout::new(1, spill_cap)).unwrap();
    assert_eq!(plan.peak_bytes(), total);

    let (h, mut budget) = capped(total as u64);
    let mut scope = budget.scope();
    {
        let funded = plan.fund(&mut scope, "wide spill", 1).unwrap();
        assert_eq!(h.committed(), total);
        assert_eq!(funded.remaining_credit(), total);
        let spill = funded.alloc(spill_tok).unwrap();
        assert_eq!(funded.remaining_credit(), spill_cap);
        // Acquiring within pre-funded credit succeeds even though Capacity has 0 headroom left.
        let guard = volas_numeric::SpillVec::<u8>::try_with_capacity(128, &spill).unwrap();
        assert_eq!(funded.remaining_credit(), spill_cap - 128);
        assert_eq!(h.committed(), total);
        // Exceeding remaining pre-funded credit is refused.
        assert!(volas_numeric::SpillVec::<u8>::try_with_capacity(129, &spill).is_err());
        assert_eq!(funded.remaining_credit(), spill_cap - 128);
        drop(guard);
        assert_eq!(funded.remaining_credit(), spill_cap);
    }
    assert_eq!(h.committed(), 0);
    scope.commit();
}

#[test]
fn v07_commit_leased_loop_does_not_accumulate_entries_on_source_owner() {
    let mut source = MemoryBudget::tracked();
    let owner = {
        let mut scope = source.scope();
        let v = scope.sink("src").vec::<u8>(128).unwrap();
        scope.commit();
        v.into_parts().1
    };
    let expected_live = 128 + first_admission_retained_bytes() + serving_lease_bytes(1);
    for _ in 0..32 {
        let (h, mut view_budget) = tracked();
        let leases = {
            let mut scope = view_budget.scope();
            owner.admit_in(&mut scope).unwrap();
            scope.commit_leased().unwrap()
        };
        assert_eq!(h.committed(), expected_live);
        assert_eq!(owner.admitted_entry_count(), 1);
        drop(leases);
        assert_eq!(h.committed(), 0);
        assert_eq!(owner.admitted_entry_count(), 0);
    }
    drop(owner);
}

#[test]
fn v08_concurrent_first_admission_does_not_require_2x_headroom() {
    let mut source = MemoryBudget::tracked();
    let owner = Arc::new({
        let mut scope = source.scope();
        let v = scope.sink("shared").vec::<u8>(1024).unwrap();
        scope.commit();
        v.into_parts().1
    });

    let expected_retained =
        1024 + first_admission_retained_bytes() + 4 * serving_lease_bytes(1);
    let cap_1x = expected_retained + 4 * pending_admission_bytes();
    assert!(
        cap_1x < 2048,
        "1x cap ({cap_1x}) must stay strictly below 2x payload (2048)"
    );
    for _ in 0..16 {
        // Exact 1x + bookkeeping cap: fits 1x but never 2x (2048 B).
        let handle = BudgetLedgerHandle::with_cap(cap_1x as u64);
        let barrier = Arc::new(Barrier::new(4));
        let mut threads = Vec::new();
        for _ in 0..4 {
            let h = handle.clone();
            let o = Arc::clone(&owner);
            let b = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                let mut budget = h.open_budget();
                b.wait();
                let mut scope = budget.scope();
                o.admit_in(&mut scope)
                    .expect("must not spuriously refuse at 1x + bookkeeping cap");
                scope.commit_leased().unwrap()
            }));
        }
        let leases: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(handle.committed(), expected_retained);
        drop(leases);
        assert_eq!(handle.committed(), 0);
    }
}

#[test]
fn v09_into_admitted_vec_charges_destination_on_foreign_or_rolled_back_owner() {
    let (h_a, mut budget_a) = tracked();
    let buf = {
        let mut scope = budget_a.scope();
        let mut sink = scope.sink("buf a");
        let mut v = sink.vec::<u64>(8).unwrap();
        v.try_extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8], &mut sink)
            .unwrap();
        let b = sink.buffer(v).unwrap();
        drop(sink);
        scope.commit();
        b
    };
    assert_eq!(
        h_a.committed(),
        BufferLayout::<u64>::new(8).exact_bytes().unwrap()
    );

    // Transfer to foreign ledger B: must charge B (64 B) and release A when `buf` moves.
    let (h_b, mut budget_b) = capped(64);
    let moved = {
        let mut scope = budget_b.scope();
        let moved = {
            let mut sink = scope.sink("dest b");
            buf.into_admitted_vec(&mut sink).unwrap()
        };
        scope.commit();
        moved
    };
    assert_eq!(h_a.committed(), 0);
    assert_eq!(h_b.committed(), 64);
    drop(moved);
    assert_eq!(h_b.committed(), 0);
}

#[test]
fn v10_shares_ledger_is_false_for_uncommitted_concurrent_admission() {
    let mut source = MemoryBudget::tracked();
    let owner = {
        let mut scope = source.scope();
        let v = scope.sink("src").vec::<u8>(64).unwrap();
        scope.commit();
        v.into_parts().1
    };

    let handle = BudgetLedgerHandle::with_cap(512);
    let mut a = handle.open_budget();
    let mut b = handle.open_budget();

    let mut scope_a = a.scope();
    owner.admit_in(&mut scope_a).unwrap();
    // Scope A has NOT committed yet: scope B's sink must NOT observe shares_ledger == true.
    {
        let mut scope_b = b.scope();
        let sink_b = scope_b.sink("probe");
        assert!(
            !owner.shares_ledger(&sink_b),
            "uncommitted admission must not report shares_ledger == true"
        );
    }

    let leases = scope_a.commit_leased().unwrap();
    {
        let mut scope_b = b.scope();
        let sink_b = scope_b.sink("probe");
        assert!(
            owner.shares_ledger(&sink_b),
            "committed leased admission must report shares_ledger == true"
        );
    }
    drop(leases);
    {
        let mut scope_b = b.scope();
        let sink_b = scope_b.sink("probe");
        assert!(
            !owner.shares_ledger(&sink_b),
            "released lease must no longer report shares_ledger == true"
        );
    }
    assert_eq!(handle.committed(), 0);
}

#[test]
fn borrowed_foreign_buffers_charge_only_header_and_foreign_owned_charges_owner_bytes() {
    let len = 128usize;
    let payload_bytes = (len * std::mem::size_of::<f64>()) as u128;
    let header_bytes = Buffer::<f64>::foreign_header_bytes();
    let book_retained = first_admission_retained_bytes();
    let book_peak = first_admission_peak_bytes();
    let borrowed_peak = header_bytes + book_peak;
    let borrowed_retained = header_bytes + book_retained;
    assert!(borrowed_peak < payload_bytes);

    let check_borrowed = |buf: Buffer<f64>| {
        let (tight_h, mut tight) = capped(borrowed_peak as u64 - 1);
        {
            let mut scope = tight.scope();
            assert!(matches!(buf.admit_storage_in(&mut scope), Err(VolasError::Memory(_))));
        }
        assert_eq!(tight_h.committed(), 0);
        let (exact_h, mut exact) = capped(borrowed_peak as u64);
        for _ in 0..2 {
            let mut scope = exact.scope();
            buf.admit_storage_in(&mut scope).unwrap();
            scope.commit();
            assert_eq!(exact_h.committed(), borrowed_retained);
        }
        drop(buf);
        assert_eq!(exact_h.committed(), 0);
    };

    // One-byte-short refusal and exact-cap success for foreign borrowed buffer.
    let backing = Arc::new(vec![1.5_f64; len]);
    let foreign_buf = unsafe {
        Buffer::from_foreign(
            NonNull::new(backing.as_ptr() as *mut f64).unwrap(),
            len,
            Arc::clone(&backing) as Arc<dyn std::any::Any + Send + Sync>,
        )
    };
    check_borrowed(foreign_buf);

    // Separate one-byte-short refusal and exact-cap success for shared borrowed storage.
    let shared_vec = Arc::new(vec![2.5_f64; len]);
    let shared_buf = Buffer::from_shared_range(shared_vec, 10..len).unwrap();
    check_borrowed(shared_buf);

    // Foreign-owned buffer charges both header and owned payload bytes.
    let (source_h, mut source) = tracked();
    let owned_backing = Arc::new(vec![3.5_f64; len]);
    let owned_buf = {
        let mut scope = source.scope();
        let buf = {
            let mut sink = scope.sink("foreign owned payload");
            let owner = sink
                .reserve(len, payload_bytes)
                .unwrap()
                .into_owner(payload_bytes)
                .unwrap();
            unsafe {
                Buffer::from_foreign_owned(
                    NonNull::new(owned_backing.as_ptr() as *mut f64).unwrap(),
                    len,
                    Arc::clone(&owned_backing) as Arc<dyn std::any::Any + Send + Sync>,
                    owner,
                    &mut sink,
                )
                .unwrap()
            }
        };
        scope.commit();
        buf
    };
    assert_eq!(source_h.committed(), payload_bytes + header_bytes);

    let owned_retained = header_bytes + payload_bytes + 2 * book_retained;
    let owned_peak = owned_retained + 2 * pending_admission_bytes();

    let (tight_owned_h, mut tight_owned) = capped(owned_peak as u64 - 1);
    {
        let mut scope = tight_owned.scope();
        assert!(matches!(
            owned_buf.admit_storage_in(&mut scope),
            Err(VolasError::Memory(_))
        ));
    }
    assert_eq!(tight_owned_h.committed(), 0);

    let (exact_owned_h, mut exact_owned_budget) = capped(owned_peak as u64);
    {
        let mut scope = exact_owned_budget.scope();
        owned_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(exact_owned_h.committed(), owned_retained);
    drop(owned_buf);
    assert_eq!(exact_owned_h.committed(), 0);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn funded_plan_exhaustion_returns_plan_exhausted_never_explicit_cap_refusal() {
    let mut small = AllocPlan::empty();
    let _ = small.output(ExternalLayout::new(1, 16)).unwrap();
    let mut large = AllocPlan::empty();
    let large_tok = large.output(ExternalLayout::new(5, 64)).unwrap();

    let mut tracked_budget = MemoryBudget::tracked();
    let err = {
        let mut scope = tracked_budget.scope();
        let funded = small.fund(&mut scope, "plan", 1).unwrap();
        let err = funded
            .with_role("fold checkpoint")
            .alloc(large_tok)
            .unwrap_err();
        err
    };
    assert_eq!(
        err,
        VolasError::PlanExhausted {
            role: "fold checkpoint",
            count: 5,
            requested_bytes: 64,
        }
    );
    assert!(!tracked_budget.is_explicit_cap_refusal(&err));

    let (cap_h, mut capped_budget) = capped(1024);
    let cap_err = {
        let mut scope = capped_budget.scope();
        let funded = small.fund(&mut scope, "plan", 1).unwrap();
        let err = funded
            .with_role("fold checkpoint")
            .alloc(large_tok)
            .unwrap_err();
        err
    };
    assert_eq!(
        cap_err,
        VolasError::PlanExhausted {
            role: "fold checkpoint",
            count: 5,
            requested_bytes: 64,
        }
    );
    assert!(!cap_h.is_explicit_cap_refusal(&cap_err));
    assert_eq!(cap_h.committed(), 0);
}

#[test]
fn attach_charge_sublinear_for_leased_duplicate_and_nested_scopes() {
    use super::budget::{has_pending_scans, reset_has_pending_scans};

    assert_eq!(LedgerEntryLayout::new().exact_bytes().unwrap(), 40);

    let mut source_budget = MemoryBudget::tracked();
    let mut owners = Vec::with_capacity(512);
    {
        let mut scope = source_budget.scope();
        let mut sink = scope.sink("source owners");
        for _ in 0..512 {
            let v = sink.vec::<u64>(8).unwrap();
            let (_raw, owner) = v.into_parts();
            owners.push(owner);
        }
        scope.commit();
    }

    let target_h = BudgetLedgerHandle::tracked();
    let mut target_budget = target_h.open_budget();

    // First admit onto target with commit_leased -> every entry has leases = 1, pending = 0.
    let leases1 = {
        let mut scope = target_budget.scope();
        for owner in &owners {
            owner.admit_in(&mut scope).unwrap();
        }
        scope.commit_leased().unwrap()
    };

    // Re-admitting already-leased owners (drop_columns -> project_names pattern),
    // duplicate admissions in the same scope, and nested scope admissions must all
    // avoid linear scans of `budget.admissions`.
    reset_has_pending_scans();
    let leases2 = {
        let mut scope = target_budget.scope();
        for owner in &owners {
            owner.admit_in(&mut scope).unwrap();
        }
        assert_eq!(has_pending_scans(), 0);

        for owner in &owners {
            owner.admit_in(&mut scope).unwrap();
        }
        assert_eq!(has_pending_scans(), 0);

        {
            let mut nested = scope.nested_scope();
            for owner in &owners {
                owner.admit_in(&mut nested).unwrap();
            }
            assert_eq!(has_pending_scans(), 0);
            // Roll back nested scope.
        }

        {
            let mut nested2 = scope.nested_scope();
            for owner in &owners {
                owner.admit_in(&mut nested2).unwrap();
            }
            assert_eq!(has_pending_scans(), 0);
            let _nested_leases = nested2.commit_leased().unwrap();
        }

        // Re-admitting in outer scope after child scopes ran still deduplicates cleanly.
        owners[0].admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };

    drop(leases1);
    drop(leases2);
    assert_eq!(target_h.committed(), 0);
    drop(owners);
}

#[test]
fn dead_ephemeral_ledgers_are_reclaimed_from_owner_and_leases() {
    let mut source = MemoryBudget::tracked();
    let owner = {
        let mut scope = source.scope();
        let mut sink = scope.sink("shared backing");
        let v = sink.vec::<u8>(128).unwrap();
        drop(sink);
        scope.commit();
        v.into_parts().1
    };

    // Keep one live external ledger attached via ServingLeases.
    let live_handle = BudgetLedgerHandle::tracked();
    let mut live_leases = {
        let mut b = live_handle.open_budget();
        let mut scope = b.scope();
        owner.admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    assert!(live_leases.is_ledger_live());
    assert!(live_handle.committed() >= 128);
    assert_eq!(owner.admitted_entry_count(), 1);

    // Repeatedly admit and commit (both pinned and leased) on ephemeral budgets
    // that immediately drop; dead entries must be reclaimed on subsequent admissions.
    for _ in 0..32 {
        let mut ephemeral = MemoryBudget::tracked();
        let mut scope = ephemeral.scope();
        owner.admit_in(&mut scope).unwrap();
        let dead_lease = scope.commit_leased().unwrap();
        drop(ephemeral);
        assert!(!dead_lease.is_ledger_live());
        live_leases.merge(dead_lease).unwrap();
    }

    for _ in 0..32 {
        let mut ephemeral = MemoryBudget::tracked();
        let mut scope = ephemeral.scope();
        owner.admit_in(&mut scope).unwrap();
        scope.commit();
        drop(ephemeral);
    }

    // One more live admission triggers pruning of all dead pinned entries.
    let probe_handle = BudgetLedgerHandle::tracked();
    {
        let mut probe_budget = probe_handle.open_budget();
        let mut scope = probe_budget.scope();
        owner.admit_in(&mut scope).unwrap();
        assert_eq!(owner.admitted_entry_count(), 2);
        // Uncommitted scope rolls back cleanly.
    }
    assert_eq!(owner.admitted_entry_count(), 1);
    assert_eq!(probe_handle.committed(), 0);
    assert!(live_handle.committed() >= 128);

    drop(live_leases);
    assert_eq!(owner.admitted_entry_count(), 0);
    assert_eq!(live_handle.committed(), 0);
    drop(owner);
}




