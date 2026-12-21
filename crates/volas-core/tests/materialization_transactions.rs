//! Physical backing stores, migration, and peak admission at the ledger boundary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use std::sync::Arc;

mod support;

use volas_core::materialization::{
    AdmissionsLayout, AllocLayout, AllocPlan, BudgetLedgerHandle, DirectWideSpillLayout,
    LedgerEntryLayout, PendingAdmissionLayout, WideSpillLayout,
};
use volas_core::{Buffer, Column, DataFrame, SliceMode, Validity, VolasError};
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
    let h = BudgetLedgerHandle::with_cap(16);
    let mut budget = h.open_budget();
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("backing");
        let mut old = sink.vec(4).unwrap();
        old.try_extend_from_slice(&[1u8, 2, 3, 4], &mut sink)
            .unwrap();
        let backing = Arc::new(old.into_parts());
        let view = Arc::clone(&backing);

        let mut replacement = sink.vec(4).unwrap();
        replacement
            .try_extend_from_slice(&view.0, &mut sink)
            .unwrap();
        let scratch = sink.vec::<u8>(1).unwrap();
        assert!(matches!(
            replacement.try_reserve_exact(4, &mut sink),
            Err(VolasError::Memory(_))
        ));
        assert_eq!(replacement.as_slice(), [1, 2, 3, 4]);
        assert_eq!(h.committed(), 9);
        drop(backing);
        assert_eq!(h.committed(), 9);
        drop(scratch);

        replacement.try_reserve_exact(4, &mut sink).unwrap();
        replacement
            .try_extend_from_slice(&[5, 6, 7, 8], &mut sink)
            .unwrap();
        assert_eq!(replacement.as_slice(), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(h.committed(), 12);
        assert_eq!(view.0, [1, 2, 3, 4]);
        drop(view);
        assert_eq!(h.committed(), 8);
        drop(replacement);
        assert_eq!(h.committed(), 0);
    }
    scope.commit();
}

#[test]
fn transfers_coalesce_and_release_on_final_drop() {
    let source_h = BudgetLedgerHandle::with_cap(24);
    let mut source = source_h.open_budget();
    let backing = {
        let mut scope = source.scope();
        let values = {
            let mut sink = scope.sink("backing");
            let mut values = sink.vec(3).unwrap();
            values
                .try_extend_from_slice(&[1u64, 2, 3], &mut sink)
                .unwrap();
            values
        };
        let backing = Arc::new(values.into_parts());
        backing.1.admit_in(&mut scope).unwrap();
        backing.1.admit_in(&mut scope).unwrap();
        assert_eq!(source_h.committed(), 24);
        scope.commit();
        backing
    };
    let view = Arc::clone(&backing);

    let book_retained = AdmissionsLayout::new().exact_bytes().unwrap()
        + LedgerEntryLayout::new().exact_bytes().unwrap();
    let book_peak = book_retained + PendingAdmissionLayout::new(1).exact_bytes().unwrap();
    let expected_peak = 24 + book_peak;
    let expected_retained = 24 + book_retained;

    let target_h = BudgetLedgerHandle::with_cap(512);
    let mut target = target_h.open_budget();
    let mut scope = target.scope();
    // Leave exactly one byte less headroom than the 24-byte transfer + bookkeeping requires.
    let blocker_bytes = 512 - (expected_peak - 1);
    let blocker = scope.sink("blocker").reserve(1, blocker_bytes).unwrap();
    assert!(matches!(
        backing.1.admit_in(&mut scope),
        Err(VolasError::Memory(_))
    ));
    assert_eq!((source_h.committed(), target_h.committed()), (24, blocker_bytes));
    assert_eq!(view.0, [1, 2, 3]);

    drop(blocker);
    {
        let mut nested = scope.nested_scope();
        backing.1.admit_in(&mut nested).unwrap();
        nested.commit();
    }
    backing.1.admit_in(&mut scope).unwrap();
    assert_eq!(target_h.committed(), expected_peak);
    drop(scope);
    assert_eq!((source_h.committed(), target_h.committed()), (24, 0));

    let mut scope = target.scope();
    backing.1.admit_in(&mut scope).unwrap();
    scope.commit();
    assert_eq!(target_h.committed(), expected_retained);
    let mut same_target = target.scope();
    backing.1.admit_in(&mut same_target).unwrap();
    assert_eq!(target_h.committed(), expected_retained);
    drop(same_target);
    drop(backing);
    assert_eq!(
        (source_h.committed(), target_h.committed()),
        (24, expected_retained)
    );
    drop(view);
    assert_eq!((source_h.committed(), target_h.committed()), (0, 0));
}

#[test]
fn v01_shared_ledger_handle_ref_counts_provisional_vs_committed_admissions() {
    let book_retained = AdmissionsLayout::new().exact_bytes().unwrap()
        + LedgerEntryLayout::new().exact_bytes().unwrap();
    let pending = PendingAdmissionLayout::new(1).exact_bytes().unwrap();

    let source_h = BudgetLedgerHandle::with_cap(64);
    let mut source = source_h.open_budget();
    let (_vals, owner) = {
        let mut scope = source.scope();
        let v = scope.sink("source").vec::<u64>(4).unwrap();
        scope.commit();
        v.into_parts()
    };

    // Preserve the original 96-byte headroom (128 - 32) above the layout-derived bookkeeping.
    let cap = (128 + book_retained + 2 * pending) as u64;
    let handle = BudgetLedgerHandle::with_cap(cap);
    let mut tx_a = handle.open_budget();
    let mut tx_b = handle.open_budget();
    {
        let mut scope_a = tx_a.scope();
        let mut scope_b = tx_b.scope();
        owner.admit_in(&mut scope_a).unwrap();
        owner.admit_in(&mut scope_b).unwrap();
        assert_eq!(handle.committed(), 32 + book_retained + 2 * pending);
        scope_b.commit();
        // scope_a drops uncommitted -> must NOT remove B's committed debit
    }
    assert_eq!(handle.committed(), 32 + book_retained);
    drop(owner);
    assert_eq!(handle.committed(), 0);
    assert_eq!(source_h.committed(), 0);
}

#[test]
fn failed_allocation_refunds_admission_and_preserves_data_for_retry() {
    let h = BudgetLedgerHandle::with_cap(12_288);
    let mut budget = h.open_budget();
    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("vector");
        let mut values = sink.vec(4_096).unwrap();
        values.try_push(13u8, &mut sink).unwrap();

        REFUSE_BYTES.with(|wanted| wanted.set(Some(8_192)));
        let failed = values.try_reserve_exact(8_191, &mut sink);
        assert_eq!(REFUSE_BYTES.with(|wanted| wanted.replace(None)), None);
        assert!(matches!(failed, Err(VolasError::Memory(_))));
        assert_eq!(h.committed(), 4_096);
        assert_eq!(values.as_slice(), [13]);
        assert_eq!(values.capacity(), 4_096);

        values.try_reserve_exact(8_191, &mut sink).unwrap();
        assert_eq!(h.committed(), 8_192);
        assert_eq!(values.as_slice(), [13]);
    }
    scope.commit();
}

#[test]
fn cancelling_an_unconsumed_reservation_returns_headroom_to_every_sink() {
    let h = BudgetLedgerHandle::with_cap(128);
    let mut budget = h.open_budget();
    let mut scope = budget.scope();
    let reservation = scope.sink("prospective output").reserve(2, 128).unwrap();
    assert_eq!(h.committed(), 128);
    assert!(matches!(
        scope.sink("scratch").vec::<u8>(1),
        Err(VolasError::Memory(_))
    ));
    drop(reservation);
    assert_eq!(h.committed(), 0);
    let scratch = scope.sink("scratch").vec::<u8>(128).unwrap();
    assert_eq!(h.committed(), 128);
    drop(scratch);
    assert_eq!(h.committed(), 0);
    scope.commit();
}

#[test]
fn numeric_spill_and_ordinary_growth_compete_for_the_same_peak() {
    let add_words = |sum: &mut WideExpansion<'_>| {
        for i in 0..20 {
            sum.try_add(Wide::new(1.0, 500 - 60 * i))?;
        }
        Ok::<_, SpillExhausted>(())
    };
    let control = SpillBudget::new(1 << 16);
    let mut reference = WideExpansion::with_budget(&control);
    add_words(&mut reference).unwrap();
    let spill = control.report().live_bytes;
    assert!(spill > 0);

    // 1. Direct-sink spill and ordinary growth competing under one tight cap.
    let direct_header = DirectWideSpillLayout::new().exact_bytes().unwrap();
    assert!(direct_header > 0);
    {
        let h = BudgetLedgerHandle::with_cap((direct_header + spill + 7) as u64);
        let mut budget = h.open_budget();
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("mixed storage");
            let spill_budget = sink.admit_wide_spill().unwrap();
            assert_eq!(h.committed(), direct_header);
            let mut values = sink.vec(3).unwrap();
            values
                .try_extend_from_slice(&[1u8, 2, 3], &mut sink)
                .unwrap();
            let blocker = sink.vec::<u8>(5).unwrap();
            {
                let mut denied = WideExpansion::with_budget(&spill_budget);
                assert_eq!(add_words(&mut denied), Err(SpillExhausted));
                assert_eq!(spill_budget.report().live_bytes, 0);
                assert_eq!(h.committed(), direct_header + 8);
            }
            drop(blocker);

            let mut sum = WideExpansion::with_budget(&spill_budget);
            add_words(&mut sum).unwrap();
            assert_eq!(h.committed(), direct_header + spill + 3);
            assert_eq!(sum.cmp_zero(), reference.cmp_zero());
            assert!(matches!(
                values.try_reserve_exact(2, &mut sink),
                Err(VolasError::Memory(_))
            ));
            values.try_reserve_exact(1, &mut sink).unwrap();
            assert_eq!(h.committed(), direct_header + spill + 4);
            assert_eq!(values.as_slice(), [1, 2, 3]);

            drop(sum);
            assert_eq!(h.committed(), direct_header + 4);
            values.try_reserve_exact(2, &mut sink).unwrap();
            assert_eq!(h.committed(), direct_header + 5);
            drop(spill_budget);
            assert_eq!(h.committed(), 5);
            drop(values);
            assert_eq!(h.committed(), 0);
        }
        scope.commit();
    }

    // 2. Funded-plan spill and ordinary growth competing under one tight cap.
    let spill_header = WideSpillLayout::new().exact_bytes().unwrap();
    assert!(spill_header > 0);

    let h = BudgetLedgerHandle::with_cap((spill_header + spill + 7) as u64);
    let mut budget = h.open_budget();
    let mut scope = budget.scope();
    {
        let mut plan = AllocPlan::empty();
        let spill_tok = plan.output(WideSpillLayout::new()).unwrap();
        let spill_budget = {
            let funded = plan.fund(&mut scope, "spill", 1).unwrap();
            funded.alloc(spill_tok).unwrap()
        };
        assert_eq!(h.committed(), spill_header);
        let mut sink = scope.sink("mixed storage");
        let mut values = sink.vec(3).unwrap();
        values
            .try_extend_from_slice(&[1u8, 2, 3], &mut sink)
            .unwrap();
        let blocker = sink.vec::<u8>(5).unwrap();
        {
            let mut denied = WideExpansion::with_budget(&spill_budget);
            assert_eq!(add_words(&mut denied), Err(SpillExhausted));
            assert_eq!(spill_budget.report().live_bytes, 0);
            assert_eq!(h.committed(), spill_header + 8);
        }
        drop(blocker);

        let mut sum = WideExpansion::with_budget(&spill_budget);
        add_words(&mut sum).unwrap();
        assert_eq!(h.committed(), spill_header + spill + 3);
        assert_eq!(sum.cmp_zero(), reference.cmp_zero());
        assert!(matches!(
            values.try_reserve_exact(2, &mut sink),
            Err(VolasError::Memory(_))
        ));
        values.try_reserve_exact(1, &mut sink).unwrap();
        assert_eq!(h.committed(), spill_header + spill + 4);
        assert_eq!(values.as_slice(), [1, 2, 3]);

        drop(sum);
        assert_eq!(h.committed(), spill_header + 4);
        values.try_reserve_exact(2, &mut sink).unwrap();
        assert_eq!(h.committed(), spill_header + 5);
        drop(spill_budget);
        assert_eq!(h.committed(), 5);
        drop(values);
        assert_eq!(h.committed(), 0);
    }
    scope.commit();
}

#[test]
fn admit_wide_spill_refuses_zero_cap_before_allocating() {
    let zero_h = BudgetLedgerHandle::with_cap(0);
    let mut zero = zero_h.open_budget();
    {
        let mut scope = zero.scope();
        let err = scope.sink("spill").admit_wide_spill().unwrap_err();
        assert!(zero_h.is_explicit_cap_refusal(&err));
        assert_eq!(zero_h.committed(), 0);
        scope.commit();
    }
    assert_eq!(zero_h.committed(), 0);

    let header_bytes = DirectWideSpillLayout::new().exact_bytes().unwrap();
    assert!(header_bytes > 0);

    let short_h = BudgetLedgerHandle::with_cap((header_bytes - 1) as u64);
    let mut short = short_h.open_budget();
    {
        let mut scope = short.scope();
        let err = scope.sink("spill").admit_wide_spill().unwrap_err();
        assert!(short_h.is_explicit_cap_refusal(&err));
        assert_eq!(short_h.committed(), 0);
        scope.commit();
    }
    assert_eq!(short_h.committed(), 0);

    let exact_h = BudgetLedgerHandle::with_cap(header_bytes as u64);
    let mut exact = exact_h.open_budget();
    let spill = {
        let mut scope = exact.scope();
        let spill = scope.sink("spill").admit_wide_spill().unwrap();
        scope.commit();
        spill
    };
    assert_eq!(exact_h.committed(), header_bytes);
    drop(spill);
    assert_eq!(exact_h.committed(), 0);
}

#[test]
fn into_owner_and_explicit_cap_refusal_at_allocator_boundary() {
    let h = BudgetLedgerHandle::with_cap(128);
    let mut budget = h.open_budget();
    let owner = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("custom");
        let owner = sink.reserve(1, 64).unwrap().into_owner(40).unwrap();
        assert_eq!(owner.bytes(), 40);
        assert_eq!(h.committed(), 40);
        assert_eq!(h.limit() - h.committed(), 88);
        owner
    };
    assert_eq!(h.committed(), 40);
    drop(owner);
    assert_eq!(h.committed(), 0);

    let mut scope = budget.scope();
    {
        let mut sink = scope.sink("vector");
        let cap_err = sink.vec::<u8>(129).unwrap_err();
        assert!(h.is_explicit_cap_refusal(&cap_err));

        REFUSE_BYTES.with(|wanted| wanted.set(Some(64)));
        let alloc_err = sink.vec::<u8>(64).unwrap_err();
        assert_eq!(REFUSE_BYTES.with(|wanted| wanted.replace(None)), None);
        assert!(matches!(alloc_err, VolasError::Memory(_)));
        assert!(!h.is_explicit_cap_refusal(&alloc_err));

        let host = BudgetLedgerHandle::tracked().limit();
        let host_err = sink.reserve(1, host + 1).unwrap_err();
        assert!(matches!(host_err, VolasError::Memory(_)));
        assert!(!h.is_explicit_cap_refusal(&host_err));
        assert_eq!(h.committed(), 0);
    }
    scope.commit();
}

#[test]
fn cross_budget_clone_charges_slab_and_foreign_owned_header_and_payload() {
    // V1 AR3-02 / V1#2 regression: ReadOnly slice of multi-column dense F64 DataFrame
    // pools columns into an admitted_slab Owner::Slab buffer. Cloning into a tight
    // budget_b (1 KB) must fail and must charge both header + payload when sufficient.
    let rows = 1024usize;
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.5; rows]), Column::f64(vec![2.5; rows])],
        None,
    )
    .unwrap();

    let handle_a = volas_core::BudgetLedgerHandle::tracked();
    let mut budget_a = handle_a.open_budget();
    let slab_rows = rows - 1;
    let sliced = df
        .slice_rows_in_budget(0, slab_rows, SliceMode::ReadOnly, &mut budget_a)
        .unwrap();
    let slab_payload = (2 * slab_rows * std::mem::size_of::<f64>()) as u128;
    assert!(handle_a.committed() > slab_payload);

    let tight_b_h = volas_core::BudgetLedgerHandle::with_cap(1024);
    let mut tight_b = tight_b_h.open_budget();
    assert!(matches!(
        sliced.try_clone_in_budget(&mut tight_b),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_b_h.committed(), 0);

    let ample_b_h = volas_core::BudgetLedgerHandle::tracked();
    let mut ample_b = ample_b_h.open_budget();
    let cloned = sliced.try_clone_in_budget(&mut ample_b).unwrap();
    assert!(
        ample_b_h.committed() > slab_payload,
        "cross-budget clone of admitted_slab must charge both slab header and payload"
    );
    drop(cloned);
    drop(sliced);
    drop(df);
    assert_eq!(ample_b_h.committed(), 0);
    assert_eq!(handle_a.committed(), 0);

    // Same contract for Buffer::from_foreign_owned.
    let foreign_a_h = volas_core::BudgetLedgerHandle::tracked();
    let mut foreign_a = foreign_a_h.open_budget();
    let foreign_bytes = (rows * std::mem::size_of::<f64>()) as u128;
    let backing = Arc::new(vec![3.25_f64; rows]);
    let foreign_buf = {
        let mut scope = foreign_a.scope();
        let buf = {
            let mut sink = scope.sink("foreign payload");
            let owner = sink
                .reserve(rows, foreign_bytes)
                .unwrap()
                .into_owner(foreign_bytes)
                .unwrap();
            let out = unsafe {
                Buffer::from_foreign_owned(
                    std::ptr::NonNull::new(backing.as_ptr() as *mut f64).unwrap(),
                    rows,
                    Arc::clone(&backing) as Arc<dyn std::any::Any + Send + Sync>,
                    owner,
                    &mut sink.with_role("foreign header"),
                )
                .unwrap()
            };
            out
        };
        scope.commit();
        buf
    };
    let foreign_df = DataFrame::new(
        vec!["f".into()],
        vec![Column::from_f64_buffer(foreign_buf, Validity::dense()).unwrap()],
        None,
    )
    .unwrap();

    let tight_foreign_b_h = volas_core::BudgetLedgerHandle::with_cap(1024);
    let mut tight_foreign_b = tight_foreign_b_h.open_budget();
    assert!(matches!(
        foreign_df.try_clone_in_budget(&mut tight_foreign_b),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_foreign_b_h.committed(), 0);

    let ample_foreign_b_h = volas_core::BudgetLedgerHandle::tracked();
    let mut ample_foreign_b = ample_foreign_b_h.open_budget();
    let cloned_foreign = foreign_df.try_clone_in_budget(&mut ample_foreign_b).unwrap();
    assert!(
        ample_foreign_b_h.committed() > foreign_bytes,
        "cross-budget clone of from_foreign_owned must charge both header and payload"
    );
    drop(cloned_foreign);
    drop(foreign_df);
    assert_eq!(ample_foreign_b_h.committed(), 0);
    assert_eq!(foreign_a_h.committed(), 0);
}
