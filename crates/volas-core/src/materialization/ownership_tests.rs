use super::MemoryBudget;
use crate::VolasError;

#[test]
fn publication_validates_the_ledger_and_the_funded_bound() {
    let mut source = MemoryBudget::with_cap(Some(32));
    let mut source_scope = source.scope();
    let workspace = source_scope.workspace("storage");
    let mut other = MemoryBudget::with_cap(Some(32));
    let mut other_scope = other.scope();
    // Even equal caps and an initialized destination cannot redeem a foreign debit.
    let _other_workspace = other_scope.workspace("other storage");
    let reservation = workspace.reserve(1, 32).unwrap();
    assert!(matches!(
        reservation.publish_from_scope(&mut other_scope, 32),
        Err(VolasError::Value(_))
    ));
    assert_eq!((source_scope.committed(), other_scope.committed()), (0, 0));

    let reservation = workspace.reserve(1, 16).unwrap();
    assert!(matches!(
        reservation.publish_from_scope(&mut source_scope, 17),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(source_scope.committed(), 0);

    let owner = workspace.reserve(1, 32).unwrap().publish_from_scope(&mut source_scope, 24).unwrap();
    assert_eq!(owner.bytes(), 24);
    assert_eq!(source_scope.remaining(), 8);
    source_scope.commit();
    drop(owner);
    assert_eq!(source.committed(), 0);
}

#[test]
fn out_of_range_layout_differs_from_a_cap_refusal() {
    let mut budget = MemoryBudget::with_cap(Some(8));
    let scope = budget.scope();
    let workspace = scope.workspace("vector");
    assert!(matches!(workspace.vec::<u64>(usize::MAX), Err(VolasError::Overflow(_))));
    assert!(matches!(
        workspace.with_role("pair").vec::<u64>(2),
        Err(VolasError::Memory(failure))
            if failure.explicit_cap && failure.limit_bytes == 8 && failure.requested_bytes == 16
    ));
    assert_eq!(scope.committed(), 0);

    let host = MemoryBudget::host_default().limit();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let scope = tiny.scope();
    assert!(matches!(
        scope.workspace("payload").reserve(1, host + 1),
        Err(VolasError::Memory(failure))
            if !failure.explicit_cap && failure.limit_bytes == host && failure.requested_bytes == host + 1
    ));
    assert_eq!(MemoryBudget::with_cap(None).limit(), host);
    assert_eq!(MemoryBudget::with_cap(Some(u64::MAX)).limit(), host);
}

#[test]
fn typed_storage_does_not_fund_existing_spare_or_zero_sized_elements() {
    let mut budget = MemoryBudget::with_cap(Some(4));
    let scope = budget.scope();
    let workspace = scope.workspace("values");
    let mut values = workspace.vec(4).unwrap();
    values.try_extend_from_slice(&[1u8, 2, 3], &workspace).unwrap();
    values.try_reserve_exact(1, &workspace).unwrap();
    values.try_push(4, &workspace).unwrap();
    values.as_mut_slice()[0] = 10;
    assert_eq!(values.as_slice(), [10, 2, 3, 4]);
    assert_eq!(scope.committed(), 4);

    let mut empty = workspace.vec::<u64>(0).unwrap();
    assert_eq!(empty.len(), 0);
    assert!(matches!(empty.try_push(0, &workspace), Err(VolasError::Memory(_))));
    let mut units = workspace.vec::<()>(usize::MAX).unwrap();
    units.try_extend_from_slice(&[(), ()], &workspace).unwrap();
    assert!(matches!(units.try_reserve_exact(usize::MAX, &workspace), Err(VolasError::Overflow(_))));
    assert_eq!(scope.committed(), 4);
}

#[test]
fn publishing_to_live_storage_rolls_back_even_if_the_owner_survives() {
    let mut budget = MemoryBudget::with_cap(Some(16));
    let owner = {
        let mut scope = budget.scope();
        let workspace = scope.workspace("input");
        let owner = workspace.reserve(1, 16).unwrap().publish_from_scope(&mut scope, 16).unwrap();
        assert_eq!(scope.committed(), 16);
        owner
    };
    assert_eq!(budget.committed(), 0);
    let mut scope = budget.scope();
    owner.admit_in(&mut scope).unwrap();
    assert_eq!(scope.committed(), 16);
    scope.commit();
    drop(owner);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn into_owner_validates_bound_refunds_unused_and_releases_on_drop() {
    let mut budget = MemoryBudget::with_cap(Some(32));
    let owner = {
        let scope = budget.scope();
        let workspace = scope.workspace("owned");
        let over = workspace.reserve(1, 16).unwrap().into_owner(17);
        assert!(matches!(over, Err(VolasError::Memory(_))));
        assert_eq!(scope.committed(), 0);

        let zero = workspace.reserve(1, 16).unwrap().into_owner(0).unwrap();
        assert_eq!(zero.bytes(), 0);
        assert_eq!(scope.committed(), 0);
        drop(zero);

        let owner = workspace.reserve(1, 32).unwrap().into_owner(20).unwrap();
        assert_eq!(owner.bytes(), 20);
        assert_eq!(scope.committed(), 20);
        assert_eq!(scope.remaining(), 12);
        // Scope drops uncommitted; newly created owner still retains its debit.
        owner
    };
    assert_eq!(budget.committed(), 20);
    {
        let mut scope = budget.scope();
        owner.admit_in(&mut scope).unwrap();
        assert_eq!(scope.committed(), 20);
        scope.commit();
    }
    drop(owner);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn is_explicit_cap_refusal_distinguishes_cap_sources_and_errors() {
    let mut capped = MemoryBudget::with_cap(Some(64));
    let other_cap = MemoryBudget::with_cap(Some(128));
    let mut host_budget = MemoryBudget::host_default();
    let host = host_budget.limit();

    let scope = capped.scope();
    let workspace = scope.workspace("payload");
    let cap_err = workspace.reserve(1, 65).unwrap_err();
    let spill_err = workspace.over_budget_for_spill("spill");
    let host_err_on_capped = workspace.reserve(1, host + 1).unwrap_err();
    let alloc_err = super::reservation_error(1, "payload");
    let overflow_err = workspace.vec::<u64>(usize::MAX).unwrap_err();
    let value_err = VolasError::Value("not memory".into());
    drop(scope);

    assert!(capped.is_explicit_cap_refusal(&cap_err));
    assert!(capped.is_explicit_cap_refusal(&spill_err));
    assert!(!other_cap.is_explicit_cap_refusal(&cap_err));
    assert!(!other_cap.is_explicit_cap_refusal(&spill_err));
    assert!(!capped.is_explicit_cap_refusal(&host_err_on_capped));
    assert!(!capped.is_explicit_cap_refusal(&alloc_err));
    assert!(!capped.is_explicit_cap_refusal(&overflow_err));
    assert!(!capped.is_explicit_cap_refusal(&value_err));

    let host_scope = host_budget.scope();
    let host_err = host_scope.workspace("payload").reserve(1, host + 1).unwrap_err();
    drop(host_scope);
    assert!(!host_budget.is_explicit_cap_refusal(&host_err));
    assert!(!host_budget.is_explicit_cap_refusal(&cap_err));
    assert!(!MemoryBudget::with_cap(Some(u64::MAX)).is_explicit_cap_refusal(&host_err));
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
fn admitted_batch_enforces_peak_reclaims_scratch_and_refunds_remainder() {
    let peak = super::buffer_bytes::<u64>(4) + super::vec_bytes::<u64>(4);
    let budget = MemoryBudget::with_cap(Some(peak as u64));
    let ws = budget.workspace("batch");

    assert!(matches!(ws.admit_batch(1, peak + 1), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);

    let mut batch = ws.admit_batch(8, peak).unwrap();
    assert_eq!(budget.committed(), peak);
    assert_eq!(batch.remaining(), peak);

    let scratch = batch.take_vec::<u64>(4, "scratch").unwrap();
    let mut out = batch.take_vec::<u64>(4, "out").unwrap();
    out.try_extend_from_slice(&[1, 2, 3, 4], &ws).unwrap();
    let buf = batch.take_buffer(out).unwrap();
    assert_eq!(batch.remaining(), 0);
    // Exhausted batch fails closed before allocating.
    assert!(matches!(batch.take_vec::<u8>(1, "over"), Err(VolasError::Memory(_))));

    // Reclaiming scratch returns its debit to the batch without releasing to Capacity.
    batch.reclaim_scratch(scratch);
    assert_eq!(batch.remaining(), super::vec_bytes::<u64>(4));
    assert_eq!(budget.committed(), peak);

    let phase2 = batch.take_vec::<u64>(2, "phase2").unwrap();
    assert_eq!(batch.remaining(), super::vec_bytes::<u64>(2));
    drop(batch);
    // Unused 2 * 8 bytes refunded on drop; live `buf` + `phase2` remain charged.
    assert_eq!(
        budget.committed(),
        super::buffer_bytes::<u64>(4) + super::vec_bytes::<u64>(2)
    );
    drop(phase2);
    assert_eq!(budget.committed(), super::buffer_bytes::<u64>(4));
    drop(buf);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn admitted_batch_release_refunds_immediately_and_drop_refunds_rest() {
    let budget = MemoryBudget::with_cap(Some(100));
    let ws = budget.workspace("batch");

    let mut batch = ws.admit_batch(8, 64).unwrap();
    assert_eq!(budget.committed(), 64);
    assert_eq!(batch.remaining(), 64);

    batch.release(24);
    assert_eq!(batch.remaining(), 40);
    assert_eq!(budget.committed(), 40);

    batch.release(0);
    assert_eq!(batch.remaining(), 40);
    assert_eq!(budget.committed(), 40);

    // Clamps to remaining without underflow or double-refund on drop.
    batch.release(100);
    assert_eq!(batch.remaining(), 0);
    assert_eq!(budget.committed(), 0);
    drop(batch);
    assert_eq!(budget.committed(), 0);

    let mut batch = ws.admit_batch(8, 64).unwrap();
    batch.release(20);
    assert_eq!(batch.remaining(), 44);
    assert_eq!(budget.committed(), 44);
    let kept = batch.take_vec::<u64>(2, "kept").unwrap();
    assert_eq!(batch.remaining(), 28);
    assert_eq!(budget.committed(), 44);
    drop(batch);
    assert_eq!(budget.committed(), 16);
    drop(kept);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn admitted_batch_reserve_more_is_atomic_and_records_refusal() {
    let budget = MemoryBudget::with_cap(Some(64));
    let ws = budget.workspace("batch");

    let mut batch = ws.admit_batch(4, 32).unwrap();
    let before = budget.report();
    assert_eq!(before.committed_bytes, 32);
    assert_eq!(before.peak_committed_bytes, 32);
    assert_eq!(before.refusal_count, 0);

    let err = batch.reserve_more(4, 33, "extra").unwrap_err();
    assert!(budget.is_explicit_cap_refusal(&err));
    assert_eq!(batch.remaining(), 32);
    let after_refusal = budget.report();
    assert_eq!(after_refusal.committed_bytes, 32);
    assert_eq!(after_refusal.peak_committed_bytes, 32);
    assert_eq!(after_refusal.refusal_count, 1);

    let overflow_err = batch
        .reserve_more(1, u128::from(u64::MAX) + 1, "huge")
        .unwrap_err();
    assert!(matches!(overflow_err, VolasError::Memory(_)));
    assert_eq!(batch.remaining(), 32);
    let after_huge = budget.report();
    assert_eq!(after_huge.committed_bytes, 32);
    assert_eq!(after_huge.peak_committed_bytes, 32);
    assert_eq!(after_huge.refusal_count, 2);

    batch.reserve_more(0, 0, "zero").unwrap();
    assert_eq!(batch.remaining(), 32);
    assert_eq!(budget.committed(), 32);

    batch.reserve_more(4, 32, "extra").unwrap();
    assert_eq!(batch.remaining(), 64);
    let after_grow = budget.report();
    assert_eq!(after_grow.committed_bytes, 64);
    assert_eq!(after_grow.peak_committed_bytes, 64);

    batch.release(16);
    assert_eq!(batch.remaining(), 48);
    assert_eq!(budget.committed(), 48);
    drop(batch);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn admitted_batch_take_string_carves_exact_capacity() {
    let budget = MemoryBudget::with_cap(Some(16));
    let ws = budget.workspace("batch");
    let mut batch = ws.admit_batch(1, 16).unwrap();

    let s = batch.take_string(10, "name").unwrap();
    assert_eq!(s.capacity(), 10);
    assert_eq!(batch.remaining(), 6);
    assert!(matches!(
        batch.take_string(7, "over"),
        Err(VolasError::Memory(_))
    ));
    drop(batch);
    assert_eq!(budget.committed(), 10);
    drop(s);
    assert_eq!(budget.committed(), 0);
}
