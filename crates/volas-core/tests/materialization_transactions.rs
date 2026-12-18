//! Physical backing stores, migration, and peak admission at the ledger boundary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;
use std::sync::Arc;

use volas_core::materialization::{wide_spill_bytes, MemoryBudget};
use volas_core::{Buffer, Column, DataFrame, SliceMode, Validity, VolasError};
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

thread_local! {
    static REFUSE_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
}

struct FaultAllocator;

fn refuse(bytes: usize) -> bool {
    REFUSE_BYTES.try_with(|wanted| {
        if wanted.get() == Some(bytes) {
            wanted.set(None);
            true
        } else {
            false
        }
    }).unwrap_or(false)
}

unsafe impl GlobalAlloc for FaultAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) { ptr::null_mut() } else { unsafe { System.alloc(layout) } }
    }

    unsafe fn realloc(&self, data: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if refuse(size) { ptr::null_mut() } else { unsafe { System.realloc(data, layout, size) } }
    }

    unsafe fn dealloc(&self, data: *mut u8, layout: Layout) {
        unsafe { System.dealloc(data, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: FaultAllocator = FaultAllocator;

#[test]
fn a_view_keeps_its_old_backing_charged_while_a_replacement_is_staged() {
    let mut budget = MemoryBudget::with_cap(Some(16));
    let scope = budget.scope();
    let workspace = scope.workspace("backing");
    let mut old = workspace.vec(4).unwrap();
    old.try_extend_from_slice(&[1u8, 2, 3, 4], &workspace).unwrap();
    let backing = Arc::new(old.into_parts());
    let view = Arc::clone(&backing);

    let mut replacement = workspace.vec(4).unwrap();
    replacement.try_extend_from_slice(&view.0, &workspace).unwrap();
    let scratch = workspace.vec::<u8>(1).unwrap();
    assert!(matches!(replacement.try_reserve_exact(4, &workspace), Err(VolasError::Memory(_))));
    assert_eq!(replacement.as_slice(), [1, 2, 3, 4]);
    assert_eq!(scope.committed(), 9);
    drop(backing);
    assert_eq!(scope.committed(), 9);
    drop(scratch);

    replacement.try_reserve_exact(4, &workspace).unwrap();
    replacement.try_extend_from_slice(&[5, 6, 7, 8], &workspace).unwrap();
    assert_eq!(replacement.as_slice(), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(scope.committed(), 12);
    assert_eq!(view.0, [1, 2, 3, 4]);
    drop(view);
    assert_eq!(scope.committed(), 8);
    drop(replacement);
    assert_eq!(scope.committed(), 0);
}

#[test]
fn transfers_coalesce_and_release_on_final_drop() {
    let mut source = MemoryBudget::with_cap(Some(24));
    let backing = {
        let mut scope = source.scope();
        let workspace = scope.workspace("backing");
        let mut values = workspace.vec(3).unwrap();
        values.try_extend_from_slice(&[1u64, 2, 3], &workspace).unwrap();
        let backing = Arc::new(values.into_parts());
        backing.1.admit_in(&mut scope).unwrap();
        backing.1.admit_in(&mut scope).unwrap();
        assert_eq!(scope.committed(), 24);
        scope.commit();
        backing
    };
    let view = Arc::clone(&backing);

    let mut target = MemoryBudget::with_cap(Some(24));
    let mut scope = target.scope();
    let blocker = scope.workspace("blocker").reserve(1, 1).unwrap();
    assert!(matches!(backing.1.admit_in(&mut scope), Err(VolasError::Memory(_))));
    assert_eq!((source.committed(), scope.committed()), (24, 1));
    assert_eq!(view.0, [1, 2, 3]);

    drop(blocker);
    {
        let mut nested = scope.scope();
        backing.1.admit_in(&mut nested).unwrap();
        nested.commit();
    }
    backing.1.admit_in(&mut scope).unwrap();
    assert_eq!(scope.committed(), 24);
    drop(scope);
    assert_eq!((source.committed(), target.committed()), (24, 0));

    let mut scope = target.scope();
    backing.1.admit_in(&mut scope).unwrap();
    scope.commit();
    let mut same_target = target.scope();
    backing.1.admit_in(&mut same_target).unwrap();
    assert_eq!(same_target.committed(), 24);
    drop(same_target);
    drop(backing);
    assert_eq!((source.committed(), target.committed()), (24, 24));
    drop(view);
    assert_eq!((source.committed(), target.committed()), (0, 0));
}

#[test]
fn failed_allocation_refunds_admission_and_preserves_data_for_retry() {
    let mut budget = MemoryBudget::with_cap(Some(12_288));
    let scope = budget.scope();
    let workspace = scope.workspace("vector");
    let mut values = workspace.vec(4_096).unwrap();
    values.try_push(13u8, &workspace).unwrap();

    REFUSE_BYTES.with(|wanted| wanted.set(Some(8_192)));
    let failed = values.try_reserve_exact(8_191, &workspace);
    assert_eq!(REFUSE_BYTES.with(|wanted| wanted.replace(None)), None);
    assert!(matches!(failed, Err(VolasError::Memory(_))));
    assert_eq!(scope.committed(), 4_096);
    assert_eq!(values.as_slice(), [13]);
    assert_eq!(values.capacity(), 4_096);

    values.try_reserve_exact(8_191, &workspace).unwrap();
    assert_eq!(scope.committed(), 8_192);
    assert_eq!(values.as_slice(), [13]);
}

#[test]
fn cancelling_an_unconsumed_reservation_returns_headroom_to_every_workspace() {
    let mut budget = MemoryBudget::with_cap(Some(128));
    let scope = budget.scope();
    let first = scope.workspace("prospective output");
    let second = scope.workspace("scratch");
    let reservation = first.reserve(2, 128).unwrap();
    assert_eq!(scope.committed(), 128);
    assert!(matches!(second.vec::<u8>(1), Err(VolasError::Memory(_))));
    drop(reservation);
    assert_eq!(scope.committed(), 0);
    let scratch = second.vec::<u8>(128).unwrap();
    assert_eq!(scope.committed(), 128);
    drop(scratch);
    assert_eq!(scope.committed(), 0);
}

#[test]
fn numeric_spill_and_ordinary_growth_compete_for_the_same_peak() {
    // The standalone Numeric boundary measures its own allocation requirement.
    // The ledger assertions need no knowledge of Numeric's word layout or growth rule.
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

    let spill_header = wide_spill_bytes();
    assert!(spill_header > 0);

    let mut budget = MemoryBudget::with_cap(Some((spill_header + spill + 7) as u64));
    let scope = budget.scope();
    let workspace = scope.workspace("mixed storage");
    let spill_budget = workspace.admit_wide_spill().unwrap();
    assert_eq!(scope.committed(), spill_header);
    let mut values = workspace.vec(3).unwrap();
    values.try_extend_from_slice(&[1u8, 2, 3], &workspace).unwrap();
    let blocker = workspace.vec::<u8>(5).unwrap();
    {
        let mut denied = WideExpansion::with_budget(&spill_budget);
        assert_eq!(add_words(&mut denied), Err(SpillExhausted));
        assert_eq!(spill_budget.report().live_bytes, 0);
        assert_eq!(scope.committed(), spill_header + 8);
    }
    drop(blocker);

    let mut sum = WideExpansion::with_budget(&spill_budget);
    add_words(&mut sum).unwrap();
    assert_eq!(scope.committed(), spill_header + spill + 3);
    assert_eq!(sum.cmp_zero(), reference.cmp_zero());
    assert!(matches!(values.try_reserve_exact(2, &workspace), Err(VolasError::Memory(_))));
    values.try_reserve_exact(1, &workspace).unwrap();
    assert_eq!(scope.committed(), spill_header + spill + 4);
    assert_eq!(values.as_slice(), [1, 2, 3]);

    drop(sum);
    assert_eq!(scope.committed(), spill_header + 4);
    values.try_reserve_exact(2, &workspace).unwrap();
    assert_eq!(scope.committed(), spill_header + 5);
    drop(spill_budget);
    assert_eq!(scope.committed(), 5);
    drop(values);
    assert_eq!(scope.committed(), 0);
}

#[test]
fn admit_wide_spill_refuses_zero_cap_before_allocating() {
    let mut zero = MemoryBudget::with_cap(Some(0));
    let scope = zero.scope();
    let workspace = scope.workspace("spill");
    let err = workspace.admit_wide_spill().unwrap_err();
    assert!(scope.is_explicit_cap_refusal(&err));
    assert_eq!(scope.committed(), 0);
    drop(scope);
    assert_eq!(zero.committed(), 0);

    let header_bytes = wide_spill_bytes();
    assert!(header_bytes > 0);

    let mut tight = MemoryBudget::with_cap(Some((header_bytes - 1) as u64));
    let scope = tight.scope();
    let err = scope.workspace("spill").admit_wide_spill().unwrap_err();
    assert!(scope.is_explicit_cap_refusal(&err));
    assert_eq!(scope.committed(), 0);
    drop(scope);

    let mut exact = MemoryBudget::with_cap(Some(header_bytes as u64));
    let scope = exact.scope();
    let spill = scope.workspace("spill").admit_wide_spill().unwrap();
    assert_eq!(scope.committed(), header_bytes);
    drop(spill);
    assert_eq!(scope.committed(), 0);
}

#[test]
fn into_owner_and_explicit_cap_refusal_at_allocator_boundary() {
    let mut budget = MemoryBudget::with_cap(Some(128));
    let owner = {
        let scope = budget.scope();
        let workspace = scope.workspace("custom");
        let owner = workspace.reserve(1, 64).unwrap().into_owner(40).unwrap();
        assert_eq!(owner.bytes(), 40);
        assert_eq!(scope.committed(), 40);
        assert_eq!(scope.remaining(), 88);
        owner
    };
    assert_eq!(budget.committed(), 40);
    drop(owner);
    assert_eq!(budget.committed(), 0);

    let scope = budget.scope();
    let workspace = scope.workspace("vector");
    let cap_err = workspace.vec::<u8>(129).unwrap_err();
    assert!(scope.is_explicit_cap_refusal(&cap_err));

    REFUSE_BYTES.with(|wanted| wanted.set(Some(64)));
    let alloc_err = workspace.vec::<u8>(64).unwrap_err();
    assert_eq!(REFUSE_BYTES.with(|wanted| wanted.replace(None)), None);
    assert!(matches!(alloc_err, VolasError::Memory(_)));
    assert!(!scope.is_explicit_cap_refusal(&alloc_err));

    let host = MemoryBudget::host_default().limit();
    let host_err = workspace.reserve(1, host + 1).unwrap_err();
    assert!(matches!(host_err, VolasError::Memory(_)));
    assert!(!scope.is_explicit_cap_refusal(&host_err));
    assert_eq!(scope.committed(), 0);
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

    let mut budget_a = MemoryBudget::host_default();
    let slab_rows = rows - 1;
    let sliced = df
        .slice_rows_in_budget(0, slab_rows, SliceMode::ReadOnly, &mut budget_a)
        .unwrap();
    let slab_payload = (2 * slab_rows * std::mem::size_of::<f64>()) as u128;
    assert!(budget_a.committed() > slab_payload);

    let mut tight_b = MemoryBudget::with_cap(Some(1024));
    assert!(matches!(
        sliced.try_clone_in_budget(&mut tight_b),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_b.committed(), 0);

    let mut ample_b = MemoryBudget::host_default();
    let cloned = sliced.try_clone_in_budget(&mut ample_b).unwrap();
    assert!(
        ample_b.committed() > slab_payload,
        "cross-budget clone of admitted_slab must charge both slab header and payload"
    );
    drop(cloned);
    drop(sliced);
    drop(df);
    assert_eq!(ample_b.committed(), 0);
    assert_eq!(budget_a.committed(), 0);

    // Same contract for Buffer::from_foreign_owned.
    let foreign_a = MemoryBudget::host_default();
    let foreign_bytes = (rows * std::mem::size_of::<f64>()) as u128;
    let backing = Arc::new(vec![3.25_f64; rows]);
    let owner = foreign_a
        .workspace("foreign payload")
        .reserve(rows, foreign_bytes)
        .unwrap()
        .into_owner(foreign_bytes)
        .unwrap();
    let foreign_buf = unsafe {
        Buffer::from_foreign_owned(
            std::ptr::NonNull::new(backing.as_ptr() as *mut f64).unwrap(),
            rows,
            Arc::clone(&backing) as Arc<dyn std::any::Any + Send + Sync>,
            owner,
            &foreign_a.workspace("foreign header"),
        )
        .unwrap()
    };
    let foreign_df = DataFrame::new(
        vec!["f".into()],
        vec![Column::from_f64_buffer(foreign_buf, Validity::dense()).unwrap()],
        None,
    )
    .unwrap();

    let mut tight_foreign_b = MemoryBudget::with_cap(Some(1024));
    assert!(matches!(
        foreign_df.try_clone_in_budget(&mut tight_foreign_b),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_foreign_b.committed(), 0);

    let mut ample_foreign_b = MemoryBudget::host_default();
    let cloned_foreign = foreign_df.try_clone_in_budget(&mut ample_foreign_b).unwrap();
    assert!(
        ample_foreign_b.committed() > foreign_bytes,
        "cross-budget clone of from_foreign_owned must charge both header and payload"
    );
    drop(cloned_foreign);
    drop(foreign_df);
    assert_eq!(ample_foreign_b.committed(), 0);
    assert_eq!(foreign_a.committed(), 0);
}
