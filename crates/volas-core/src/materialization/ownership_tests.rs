use super::{BudgetLedgerHandle, MemoryBudget};
use crate::{Buffer, VolasError};
use std::ptr::NonNull;
use std::sync::{Arc, Barrier};

fn tracked() -> (BudgetLedgerHandle, MemoryBudget) {
    let handle = BudgetLedgerHandle::tracked();
    let budget = handle.open_budget();
    (handle, budget)
}

fn capped(cap: u64) -> (BudgetLedgerHandle, MemoryBudget) {
    let handle = BudgetLedgerHandle::with_cap(cap);
    let budget = handle.open_budget();
    (handle, budget)
}

#[test]
fn publication_validates_the_ledger_and_the_funded_bound() {
    let (source_h, mut source) = capped(32);
    let mut source_scope = source.scope();
    let (other_h, mut other) = capped(32);
    let mut other_scope = other.scope();
    // Even equal caps and an initialized destination cannot redeem a foreign debit.
    let reservation = source_scope.sink("storage").reserve(1, 32).unwrap();
    assert!(matches!(
        reservation.publish_from_scope(&mut other_scope, 32),
        Err(VolasError::Value(_))
    ));
    assert_eq!((source_h.committed(), other_h.committed()), (0, 0));

    let reservation = source_scope.sink("storage").reserve(1, 16).unwrap();
    assert!(matches!(
        reservation.publish_from_scope(&mut source_scope, 17),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(source_h.committed(), 0);

    let reservation = source_scope.sink("storage").reserve(1, 32).unwrap();
    let owner = reservation
        .publish_from_scope(&mut source_scope, 24)
        .unwrap();
    assert_eq!(owner.bytes(), 24);
    assert_eq!(source_h.limit() - source_h.committed(), 8);
    source_scope.commit();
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
    let (h, mut budget) = capped(16);
    let owner = {
        let mut scope = budget.scope();
        let reservation = scope.sink("input").reserve(1, 16).unwrap();
        let owner = reservation.publish_from_scope(&mut scope, 16).unwrap();
        assert_eq!(h.committed(), 16);
        owner
    };
    assert_eq!(h.committed(), 0);
    let mut scope = budget.scope();
    owner.admit_in(&mut scope).unwrap();
    assert_eq!(h.committed(), 16);
    scope.commit();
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

    let (cap_err, spill_err, host_err_on_capped, alloc_err, overflow_err, value_err) = {
        let mut scope = capped.scope();
        let mut sink = scope.sink("payload");
        let cap_err = sink.reserve(1, 65).unwrap_err();
        let spill_err = sink.over_budget_for_spill("spill");
        let host_err_on_capped = sink.reserve(1, host + 1).unwrap_err();
        let alloc_err = super::reservation_error(1, "payload");
        let overflow_err = sink.vec::<u64>(usize::MAX).unwrap_err();
        let value_err = VolasError::Value("not memory".into());
        (
            cap_err,
            spill_err,
            host_err_on_capped,
            alloc_err,
            overflow_err,
            value_err,
        )
    };

    assert!(capped.is_explicit_cap_refusal(&cap_err));
    assert!(capped.is_explicit_cap_refusal(&spill_err));
    assert!(!other_cap.is_explicit_cap_refusal(&cap_err));
    assert!(!other_cap.is_explicit_cap_refusal(&spill_err));
    assert!(!capped.is_explicit_cap_refusal(&host_err_on_capped));
    assert!(!capped.is_explicit_cap_refusal(&alloc_err));
    assert!(!capped.is_explicit_cap_refusal(&overflow_err));
    assert!(!capped.is_explicit_cap_refusal(&value_err));

    let host_err = {
        let mut host_scope = host_budget.scope();
        let err = host_scope.sink("payload").reserve(1, host + 1).unwrap_err();
        err
    };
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
fn pre_reserved_sink_drop_refunds_unused_credit_while_outputs_stay_live() {
    let (h, mut budget) = capped(100);
    let kept = {
        let mut scope = budget.scope();
        let kept = {
            let mut sink = scope.pre_reserve("batch", 8, 64).unwrap();
            assert_eq!(sink.remaining_credit(), Some(64));
            assert_eq!(h.committed(), 64);

            let kept = sink.with_role("kept").vec::<u64>(2).unwrap();
            assert_eq!(sink.remaining_credit(), Some(48));
            assert_eq!(h.committed(), 64);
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
fn pre_reserved_sink_enforces_peak_reclaims_scratch_with_provenance_and_refunds_remainder() {
    let peak = super::buffer_bytes::<u64>(4) + super::vec_bytes::<u64>(4);
    let (h, mut budget) = capped(peak as u64);

    {
        let mut scope = budget.scope();
        assert!(matches!(
            scope.pre_reserve("batch", 1, peak + 1),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(h.committed(), 0);
        scope.commit();
    }

    let (buf, phase2) = {
        let mut scope = budget.scope();
        let (buf, phase2) = {
            let mut sink = scope.pre_reserve("batch", 8, peak).unwrap();
            assert_eq!(sink.remaining_credit(), Some(peak));
            assert_eq!(h.committed(), peak);

            let scratch = sink.with_role("scratch").vec::<u64>(4).unwrap();
            let mut out = sink.with_role("out").vec::<u64>(4).unwrap();
            out.try_extend_from_slice(&[1, 2, 3, 4], &mut sink).unwrap();
            let buf = sink.buffer(out).unwrap();
            assert_eq!(sink.remaining_credit(), Some(0));
            // Exhausted credit fails closed before allocating.
            assert!(matches!(
                sink.with_role("over").vec::<u8>(1),
                Err(VolasError::Memory(_))
            ));

            // Reclaiming scratch from another sink/unbounded source must be rejected.
            let mut foreign_budget = MemoryBudget::unbounded();
            let foreign_vec = {
                let mut fscope = foreign_budget.scope();
                let v = fscope.sink("foreign").vec::<u64>(4).unwrap();
                fscope.commit();
                v
            };
            assert!(matches!(
                sink.reclaim_scratch(foreign_vec),
                Err(VolasError::Value(_))
            ));
            assert_eq!(sink.remaining_credit(), Some(0));

            // Reclaiming own scratch returns its debit directly to the credit.
            sink.reclaim_scratch(scratch).unwrap();
            assert_eq!(sink.remaining_credit(), Some(super::vec_bytes::<u64>(4)));
            assert_eq!(h.committed(), peak);

            let phase2 = sink.with_role("phase2").vec::<u64>(2).unwrap();
            assert_eq!(sink.remaining_credit(), Some(super::vec_bytes::<u64>(2)));
            (buf, phase2)
        };
        assert_eq!(
            h.committed(),
            super::buffer_bytes::<u64>(4) + super::vec_bytes::<u64>(2)
        );
        scope.commit();
        (buf, phase2)
    };
    assert_eq!(
        h.committed(),
        super::buffer_bytes::<u64>(4) + super::vec_bytes::<u64>(2)
    );
    drop(phase2);
    assert_eq!(h.committed(), super::buffer_bytes::<u64>(4));
    drop(buf);
    assert_eq!(h.committed(), 0);
}

#[test]
fn extend_credit_is_atomic_records_refusal_and_enforces_unbounded_limit() {
    let (h, mut budget) = capped(64);
    {
        let mut scope = budget.scope();
        let kept = {
            let mut sink = scope.pre_reserve("batch", 4, 32).unwrap();
            let before = h.report();
            assert_eq!(before.committed_bytes, 32);
            assert_eq!(before.peak_committed_bytes, 32);
            assert_eq!(before.refusal_count, 0);

            let err = sink.with_role("extra").extend_credit(4, 33).unwrap_err();
            assert!(h.is_explicit_cap_refusal(&err));
            assert_eq!(sink.remaining_credit(), Some(32));
            let after_refusal = h.report();
            assert_eq!(after_refusal.committed_bytes, 32);
            assert_eq!(after_refusal.peak_committed_bytes, 32);
            assert_eq!(after_refusal.refusal_count, 1);

            let overflow_err = sink
                .with_role("huge")
                .extend_credit(1, u128::from(u64::MAX) + 1)
                .unwrap_err();
            assert!(matches!(overflow_err, VolasError::Memory(_)));
            assert_eq!(sink.remaining_credit(), Some(32));
            let after_huge = h.report();
            assert_eq!(after_huge.committed_bytes, 32);
            assert_eq!(after_huge.peak_committed_bytes, 32);
            assert_eq!(after_huge.refusal_count, 2);

            sink.with_role("zero").extend_credit(0, 0).unwrap();
            assert_eq!(sink.remaining_credit(), Some(32));
            assert_eq!(h.committed(), 32);

            sink.with_role("extra").extend_credit(4, 32).unwrap();
            assert_eq!(sink.remaining_credit(), Some(64));
            let after_grow = h.report();
            assert_eq!(after_grow.committed_bytes, 64);
            assert_eq!(after_grow.peak_committed_bytes, 64);

            let kept = sink.with_role("kept").vec::<u8>(48).unwrap();
            assert_eq!(sink.remaining_credit(), Some(16));
            assert_eq!(h.committed(), 64);
            kept
        };
        assert_eq!(h.committed(), 48);
        scope.commit();
        drop(kept);
    }
    assert_eq!(h.committed(), 0);

    let mut unbounded = MemoryBudget::unbounded();
    let limit = BudgetLedgerHandle::tracked().limit();
    let half = limit / 2 + 1;
    let mut scope = unbounded.scope();
    {
        let mut sink = scope.pre_reserve("unbounded", 1, half).unwrap();
        assert!(matches!(
            sink.extend_credit(1, half),
            Err(VolasError::Memory(_))
        ));
    }
    scope.commit();
}

#[test]
fn pre_reserved_string_carves_exact_capacity() {
    let (h, mut budget) = capped(16);
    let s = {
        let mut scope = budget.scope();
        let s = {
            let mut sink = scope.pre_reserve("batch", 1, 16).unwrap();
            let s = sink.with_role("name").string(10).unwrap();
            assert_eq!(s.capacity(), 10);
            assert_eq!(sink.remaining_credit(), Some(6));
            assert!(matches!(
                sink.with_role("over").string(7),
                Err(VolasError::Memory(_))
            ));
            s
        };
        assert_eq!(h.committed(), 10);
        scope.commit();
        s
    };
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

    // Order 1: scope B commits, then scope A rolls back.
    {
        let mut scope_a = budget_a.scope();
        let mut scope_b = budget_b.scope();
        owner.admit_in(&mut scope_a).unwrap();
        owner.admit_in(&mut scope_b).unwrap();
        assert_eq!(handle.committed(), 64, "shared owner must only debit once");
        scope_b.commit();
        drop(scope_a);
    }
    assert_eq!(
        handle.committed(),
        64,
        "rolling back scope A must not evict debit committed by scope B"
    );

    // Order 2: scope A rolls back before scope B commits.
    let handle2 = BudgetLedgerHandle::with_cap(1024);
    let mut a2 = handle2.open_budget();
    let mut b2 = handle2.open_budget();
    {
        let mut scope_a = a2.scope();
        let mut scope_b = b2.scope();
        owner.admit_in(&mut scope_a).unwrap();
        owner.admit_in(&mut scope_b).unwrap();
        assert_eq!(handle2.committed(), 64);
        drop(scope_a);
        assert_eq!(
            handle2.committed(),
            64,
            "debit must stay alive while scope B still holds a pending admission"
        );
        scope_b.commit();
    }
    assert_eq!(handle2.committed(), 64);

    // Order 3: nested scope commits (scope_depth > 1), then outer rolls back.
    let handle3 = BudgetLedgerHandle::with_cap(1024);
    let mut b3 = handle3.open_budget();
    {
        let mut outer = b3.scope();
        {
            let mut inner = outer.nested_scope();
            owner.admit_in(&mut inner).unwrap();
            assert_eq!(handle3.committed(), 64);
            inner.commit();
        }
        assert_eq!(handle3.committed(), 64);
    }
    assert_eq!(
        handle3.committed(),
        0,
        "nested commit must remain provisional until outermost scope commits"
    );

    drop(owner);
    assert_eq!(handle.committed(), 0);
    assert_eq!(handle2.committed(), 0);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn v06_pre_reserved_admit_wide_spill_carves_from_pre_credit() {
    let spill_cap = 256u128;
    let total = super::wide_spill_bytes() + spill_cap;
    let (h, mut budget) = capped(total as u64);
    let mut scope = budget.scope();
    {
        let mut sink = scope.pre_reserve("wide spill", 1, total).unwrap();
        assert_eq!(h.committed(), total);
        let spill = sink.admit_wide_spill().unwrap();
        assert_eq!(sink.remaining_credit(), Some(spill_cap));
        // Acquiring within pre-credit succeeds even though Capacity has 0 headroom left.
        let guard = volas_numeric::SpillVec::<u8>::try_with_capacity(128, &spill).unwrap();
        assert_eq!(sink.remaining_credit(), Some(spill_cap - 128));
        assert_eq!(h.committed(), total);
        // Exceeding remaining pre-credit is refused.
        assert!(volas_numeric::SpillVec::<u8>::try_with_capacity(129, &spill).is_err());
        drop(guard);
        assert_eq!(sink.remaining_credit(), Some(spill_cap));
    }
    assert_eq!(h.committed(), 0);
    scope.commit();
}

#[test]
fn v07_commit_leased_loop_does_not_accumulate_entries_on_source_owner() {
    let mut source = MemoryBudget::unbounded();
    let owner = {
        let mut scope = source.scope();
        let v = scope.sink("src").vec::<u8>(128).unwrap();
        scope.commit();
        v.into_parts().1
    };
    for _ in 0..32 {
        let (h, mut view_budget) = tracked();
        let leases = {
            let mut scope = view_budget.scope();
            owner.admit_in(&mut scope).unwrap();
            scope.commit_leased()
        };
        assert_eq!(h.committed(), 128);
        assert_eq!(owner.admitted_entry_count(), 1);
        drop(leases);
        assert_eq!(h.committed(), 0);
        assert_eq!(owner.admitted_entry_count(), 0);
    }
    drop(owner);
}

#[test]
fn v08_concurrent_first_admission_does_not_require_2x_headroom() {
    let mut source = MemoryBudget::unbounded();
    let owner = Arc::new({
        let mut scope = source.scope();
        let v = scope.sink("shared").vec::<u8>(1024).unwrap();
        scope.commit();
        v.into_parts().1
    });

    for _ in 0..16 {
        // 1.5x cap: fits 1x (1024 B) but never 2x (2048 B).
        let handle = BudgetLedgerHandle::with_cap(1536);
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
                o.admit_in(&mut scope).expect("must not spuriously refuse at 1.5x cap");
                scope.commit_leased()
            }));
        }
        let leases: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(handle.committed(), 1024);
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
    assert_eq!(h_a.committed(), super::buffer_bytes::<u64>(8));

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
    let mut source = MemoryBudget::unbounded();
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

    let leases = scope_a.commit_leased();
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

    let backing = Arc::new(vec![1.5_f64; len]);
    let foreign_buf = unsafe {
        Buffer::from_foreign(
            NonNull::new(backing.as_ptr() as *mut f64).unwrap(),
            len,
            Arc::clone(&backing) as Arc<dyn std::any::Any + Send + Sync>,
        )
    };
    let (measure_h, mut measure_budget) = tracked();
    {
        let mut scope = measure_budget.scope();
        foreign_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    let header_bytes = measure_h.committed();
    assert!(
        header_bytes > 0 && header_bytes < payload_bytes,
        "borrowed foreign admission must charge only header (< {payload_bytes}), got {header_bytes}"
    );
    {
        let mut scope = measure_budget.scope();
        foreign_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(measure_h.committed(), header_bytes);

    let (tight_h, mut tight) = capped(header_bytes as u64 - 1);
    {
        let mut scope = tight.scope();
        assert!(matches!(
            foreign_buf.admit_storage_in(&mut scope),
            Err(VolasError::Memory(_))
        ));
    }
    assert_eq!(tight_h.committed(), 0);

    let (exact_h, mut exact) = capped(header_bytes as u64);
    {
        let mut scope = exact.scope();
        foreign_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(exact_h.committed(), header_bytes);
    drop(foreign_buf);
    assert_eq!(exact_h.committed(), 0);
    assert_eq!(measure_h.committed(), 0);

    let shared_vec = Arc::new(vec![2.5_f64; len]);
    let shared_buf = Buffer::from_shared_range(shared_vec, 10..len).unwrap();
    let (shared_h, mut shared_measure) = tracked();
    {
        let mut scope = shared_measure.scope();
        shared_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(shared_h.committed(), header_bytes);

    let (tight_shared_h, mut tight_shared) = capped(header_bytes as u64 - 1);
    {
        let mut scope = tight_shared.scope();
        assert!(matches!(
            shared_buf.admit_storage_in(&mut scope),
            Err(VolasError::Memory(_))
        ));
    }
    assert_eq!(tight_shared_h.committed(), 0);

    let (exact_shared_h, mut exact_shared) = capped(header_bytes as u64);
    {
        let mut scope = exact_shared.scope();
        shared_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(exact_shared_h.committed(), header_bytes);
    drop(shared_buf);
    assert_eq!(exact_shared_h.committed(), 0);
    assert_eq!(shared_h.committed(), 0);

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
    let exact_owned = header_bytes + payload_bytes;
    assert_eq!(source_h.committed(), exact_owned);

    let (tight_owned_h, mut tight_owned) = capped(exact_owned as u64 - 1);
    {
        let mut scope = tight_owned.scope();
        assert!(matches!(
            owned_buf.admit_storage_in(&mut scope),
            Err(VolasError::Memory(_))
        ));
    }
    assert_eq!(tight_owned_h.committed(), 0);

    let (exact_owned_h, mut exact_owned_budget) = capped(exact_owned as u64);
    {
        let mut scope = exact_owned_budget.scope();
        owned_buf.admit_storage_in(&mut scope).unwrap();
        scope.commit();
    }
    assert_eq!(exact_owned_h.committed(), exact_owned);
    drop(owned_buf);
    assert_eq!(exact_owned_h.committed(), 0);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn pre_reserved_plan_exhaustion_reports_internal_plan_and_requested_bytes() {
    let mut unbounded = MemoryBudget::unbounded();
    let err = {
        let mut scope = unbounded.scope();
        let mut sink = scope.pre_reserve("plan", 1, 16).unwrap();
        let err = sink.with_role("fold checkpoint").reserve(5, 64).unwrap_err();
        err
    };
    match err {
        VolasError::Memory(failure) => {
            assert!(!failure.explicit_cap);
            assert_eq!(failure.requested_bytes, 64);
            assert!(
                failure.message.contains("pre-reserved plan"),
                "unexpected message: {}",
                failure.message
            );
            assert!(
                !failure.message.contains("physical memory"),
                "unbounded plan exhaustion must not claim host physical memory: {}",
                failure.message
            );
        }
        other => panic!("expected Memory error, got {other:?}"),
    }

    let (cap_h, mut capped) = capped(1024);
    let cap_err = {
        let mut scope = capped.scope();
        let mut sink = scope.pre_reserve("plan", 1, 16).unwrap();
        let err = sink.with_role("fold checkpoint").reserve(5, 64).unwrap_err();
        err
    };
    assert!(cap_h.is_explicit_cap_refusal(&cap_err));
    match cap_err {
        VolasError::Memory(failure) => {
            assert_eq!(failure.requested_bytes, 64);
            assert!(failure.message.contains("1024 bytes"));
        }
        other => panic!("expected Memory error, got {other:?}"),
    }
}
