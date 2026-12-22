//! Round-1 red-first reproducing integration tests for `volas-core` correctness
//! candidates `P1-I1`..`P1-I7`.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use volas_core::budget::{try_alloc_exact_vec, FundedStrBuilder, LeaseBag, MemoryBudget};
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, refuse_nth_allocation, CountingAllocator,
};
use volas_core::{
    Buffer, Column, CombineOp, DataFrame, Index, IndexKind, MemoryRefusalOrigin, Reduction,
    ReductionOptions, RowGroups, Validity, VolasError,
};

struct ObservingAllocator;

thread_local! {
    static WATCH_PTR: Cell<usize> = const { Cell::new(0) };
    static WATCH_STATE: RefCell<Option<(MemoryBudget, Arc<AtomicU64>)>> =
        const { RefCell::new(None) };
}

// SAFETY: Delegates directly to `CountingAllocator` with unchanged layouts and pointers.
unsafe impl GlobalAlloc for ObservingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 { CountingAllocator.alloc(layout) }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 { CountingAllocator.alloc_zeroed(layout) }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CountingAllocator.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !ptr.is_null() && WATCH_PTR.try_with(Cell::get).unwrap_or(0) == ptr as usize {
            let _ = WATCH_PTR.try_with(|p| p.set(0));
            let _ = WATCH_STATE.try_with(|s| {
                if let Ok(guard) = s.try_borrow() {
                    if let Some((budget, observed)) = guard.as_ref() {
                        observed.store(budget.report().reserved_bytes, Ordering::SeqCst);
                    }
                }
            });
        }
        CountingAllocator.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: ObservingAllocator = ObservingAllocator;

struct DeallocWatchGuard;

impl DeallocWatchGuard {
    fn install(ptr: usize, budget: MemoryBudget, observed: Arc<AtomicU64>) -> Self {
        WATCH_STATE.with(|s| {
            *s.borrow_mut() = Some((budget, observed));
        });
        WATCH_PTR.with(|p| p.set(ptr));
        Self
    }
}

impl Drop for DeallocWatchGuard {
    fn drop(&mut self) {
        WATCH_PTR.with(|p| p.set(0));
        let prev = WATCH_STATE.with(|s| s.borrow_mut().take());
        drop(prev);
    }
}

/// P1-I1: `prepare_row_append_funded` must not hold a second quantized
/// preflight reservation simultaneously with its working reservation.
#[test]
fn p1_i1_prepare_row_append_single_quantum_budget() {
    let budget = MemoryBudget::with_cap(65_536);
    let mut df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![1.0; 100]), Column::f64(vec![2.0; 100])],
        None,
    )
    .unwrap();
    let other = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![3.0]), Column::f64(vec![4.0])],
        Some(Index::new(None, IndexKind::Range { start: 100, len: 1 }).unwrap()),
    )
    .unwrap();

    df.append_new_funded(&other, &budget)
        .expect("single-quantum 64 KiB budget must fit small row append");
    assert_eq!(df.height(), 101);
    assert_eq!(df.columns()[0].as_f64().unwrap()[100], 3.0);
    assert_eq!(df.columns()[1].as_f64().unwrap()[100], 4.0);
    drop(df);
    assert_eq!(budget.report().reserved_bytes, 0);
}

/// P1-I2: `Buffer::replace_storage` (COW unshare) must clear stale serving
/// leases from the previous backing allocation.
#[test]
fn p1_i2_buffer_replace_storage_clears_stale_serving_leases() {
    let budget_a = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let budget_b = ar7_capped_budget_with_quantum(64 * 1024, 64);

    let mut res = budget_a.try_reserve(0, "buf_a").unwrap();
    let mut vals = try_alloc_exact_vec::<f64>(16, &mut res, "buf_a").unwrap();
    vals.resize(16, 1.0);
    let mut buf = Buffer::try_from_vec_with_reservation(vals, res).unwrap();
    assert_eq!(budget_a.report().reserved_bytes, 128);

    let snap = buf.clone();
    buf.admit_on(&budget_b, "serve").unwrap();
    assert_eq!(budget_b.report().reserved_bytes, 128);

    buf.put(0, 99.0);
    assert_eq!(buf.as_slice()[0], 99.0);
    assert_eq!(snap.as_slice()[0], 1.0);

    drop(snap);
    assert_eq!(budget_a.report().reserved_bytes, 0);
    assert_eq!(
        budget_b.report().reserved_bytes,
        0,
        "COW replace_storage must release stale serving leases for the old allocation"
    );

    buf.admit_on(&budget_b, "serve").unwrap();
    assert_eq!(
        budget_b.report().reserved_bytes,
        128,
        "re-admitting after COW must charge 1x (128 B), not 2x (256 B)"
    );
    drop(buf);
    assert_eq!(budget_b.report().reserved_bytes, 0);
}

/// P1-I3: `SharedIndex::replace_leases_for_ledger` must also clear/replace
/// serving leases attached to the inner `Index` backing storage.
#[test]
fn p1_i3_shared_index_replace_leases_clears_inner_index_leases() {
    let budget_a = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let budget_b = ar7_capped_budget_with_quantum(64 * 1024, 64);

    let mut res = budget_a.try_reserve(0, "idx_a").unwrap();
    let mut labels = try_alloc_exact_vec::<i64>(256, &mut res, "idx_a").unwrap();
    labels.extend(0..256i64);
    let buf_a = Buffer::try_from_vec_with_reservation(labels, res).unwrap();
    assert_eq!(budget_a.report().reserved_bytes, 2048);

    let idx = Index::new_funded(None, IndexKind::Int64(buf_a), &budget_b).unwrap();
    assert_eq!(budget_b.report().reserved_bytes, 2048);

    let mut df = DataFrame::try_new_funded(vec![], vec![], Some(idx), Some(256), &budget_b).unwrap();
    assert_eq!(budget_b.report().reserved_bytes, 2048);

    df.replace_leases_for_ledger(budget_b.ledger_id(), LeaseBag::empty())
        .unwrap();
    assert_eq!(
        budget_b.report().reserved_bytes,
        0,
        "DataFrame::replace_leases_for_ledger must clear inner Index serving leases"
    );

    drop(df);
    assert_eq!(budget_b.report().reserved_bytes, 0);
    assert_eq!(budget_a.report().reserved_bytes, 0);
}

/// P1-I4: Error paths in `FoldPlan::execute_funded_in` (`FundedValidityBuilder`),
/// `FundedStrBuilder`, and `StrBuffer::try_slice_funded` (via `Column::slice_funded`)
/// must refund caller-owned `MemoryReservation` bytes rather than leaking them.
#[test]
fn p1_i4_fold_plan_and_str_builder_error_refunds_caller_reservation() {
    // 1. FoldPlan::execute_funded_in overflow after FundedValidityBuilder allocates packed words.
    {
        let budget = ar7_capped_budget_with_quantum(64 * 1024, 1);
        let col = Column::from_i64_buffer(
            Buffer::from_vec(vec![1, 0, i64::MAX, 1]),
            Validity::from_valid_iter(4, [true, false, true, true]).unwrap(),
        )
        .unwrap();
        let groups_vec = vec![vec![0], vec![1], vec![2, 3]];
        let groups = RowGroups::new(&groups_vec, 4).unwrap();
        let plan = groups
            .plan_fold(&col, CombineOp::Sum, ReductionOptions::default(), 0, 0)
            .unwrap();

        let mut res = budget.try_reserve(0, "fold").unwrap();
        let err = plan.execute_funded_in(&mut res, &budget).unwrap_err();
        assert!(matches!(err, VolasError::Overflow(_)), "expected overflow, got {err:?}");
        assert_eq!(res.logical_bytes(), 0, "FoldPlan::execute_funded_in error must refund FundedValidityBuilder bytes");
        assert_eq!(budget.report().reserved_bytes, 0);
        drop(res);
    }

    // 2. FundedStrBuilder::try_with_capacity partial-allocation error (offsets succeeded, data refused).
    {
        let budget = ar7_capped_budget_with_quantum(32, 1);
        let mut res = budget.try_reserve(0, "str_builder").unwrap();
        match FundedStrBuilder::try_with_capacity(2, 64, &mut res) {
            Err(VolasError::Memory(_)) => {}
            Err(other) => panic!("expected memory error, got {other:?}"),
            Ok(_) => panic!("expected data allocation refusal under 32 B cap"),
        }
        assert_eq!(res.logical_bytes(), 0, "FundedStrBuilder::try_with_capacity error must refund offsets");
        assert_eq!(budget.report().reserved_bytes, 0);
        drop(res);
    }

    // 3. Dropping FundedStrBuilder after try_push error must refund offsets + data.
    {
        let budget = ar7_capped_budget_with_quantum(48, 1);
        let mut res = budget.try_reserve(0, "str_push").unwrap();
        {
            let mut builder = FundedStrBuilder::try_with_capacity(1, 8, &mut res).unwrap();
            let err = builder.try_push(&"x".repeat(64)).unwrap_err();
            assert!(matches!(err, VolasError::Memory(_)), "expected memory error, got {err:?}");
        }
        assert_eq!(res.logical_bytes(), 0, "dropping FundedStrBuilder after try_push error must refund caller res");
        assert_eq!(budget.report().reserved_bytes, 0);
        drop(res);
    }

    // 4. Column::slice_funded (StrBuffer::try_slice_funded) partial-allocation error.
    {
        let col = Column::str(vec!["a".repeat(64), "b".repeat(64)]);
        let budget = ar7_capped_budget_with_quantum(32, 1);
        let mut res = budget.try_reserve(0, "str_slice").unwrap();
        let err = col.slice_funded(0, 2, 0, &mut res).unwrap_err();
        assert!(matches!(err, VolasError::Memory(_)), "expected memory error, got {err:?}");
        assert_eq!(res.logical_bytes(), 0, "StrBuffer::try_slice_funded error must refund offsets");
        assert_eq!(budget.report().reserved_bytes, 0);
        drop(res);
    }
}

/// P1-I5: `DataFrame::reduce_all_funded` must reject inexact `i64 -> f64`
/// inputs with `PrecisionLoss` even when the reduction yields `NA` (`Var { ddof: 1 }`).
#[test]
fn p1_i5_reduce_all_funded_rejects_inexact_i64_on_na_var() {
    let budget = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let col = Column::i64(vec![(1i64 << 53) + 1]);
    let df = DataFrame::new(vec!["a".into()], vec![col], None).unwrap();

    let res = df.reduce_all_funded(
        Reduction::Var { ddof: 1 },
        ReductionOptions::default(),
        &budget,
    );
    assert!(
        matches!(res, Err(VolasError::PrecisionLoss(_))),
        "reduce_all_funded(Var{{ddof:1}}) on inexact i64 must return PrecisionLoss, got {res:?}"
    );
    assert_eq!(budget.report().reserved_bytes, 0);
}

/// P1-I6: Allocator OOM inside `MemoryReservation::try_lend_spill` must leave
/// the parent reservation's logical/held bytes and ledger accounting intact.
#[test]
fn p1_i6_try_lend_spill_oom_preserves_parent_reservation() {
    for ord in 1..=2 {
        let budget = ar7_capped_budget_with_quantum(4096, 64);
        let mut parent = budget.try_reserve(128, "spill parent").unwrap();
        assert_eq!((parent.logical_bytes(), parent.held_bytes()), (128, 128));
        assert_eq!(budget.report().reserved_bytes, 128);

        let (out, fired) = refuse_nth_allocation(ord, || parent.try_lend_spill(64, "spill"));
        assert!(fired, "ord={ord}: expected allocator refusal to fire");
        assert!(
            matches!(out, Err(VolasError::Memory(ref f)) if f.origin == MemoryRefusalOrigin::Allocator),
            "ord={ord}: expected allocator OOM error"
        );
        assert_eq!(parent.logical_bytes(), 128, "ord={ord}: OOM must preserve parent logical_bytes");
        assert_eq!(parent.held_bytes(), 128, "ord={ord}: OOM must preserve parent held_bytes");
        assert_eq!(budget.report().reserved_bytes, 128, "ord={ord}: OOM must preserve ledger reserved_bytes");

        drop(parent);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}

/// P1-I7: When `Buffer::try_into_vec_funded` fails during cross-ledger
/// `res.try_grow`, the extracted `Vec<T>` must deallocate strictly BEFORE the
/// origin `MemoryHold` refunds its ledger (AR7 §5.1 drop-before-refund).
#[test]
fn p1_i7_try_into_vec_funded_drops_values_before_hold_on_grow_error() {
    let budget_a = ar7_capped_budget_with_quantum(64 * 1024, 64);
    let budget_b = ar7_capped_budget_with_quantum(0, 64);

    let mut res_a = budget_a.try_reserve(0, "buf_a").unwrap();
    let mut vals = try_alloc_exact_vec::<f64>(512, &mut res_a, "buf_a").unwrap();
    vals.resize(512, 1.0);
    let buf = Buffer::try_from_vec_with_reservation(vals, res_a).unwrap();
    assert_eq!(budget_a.report().reserved_bytes, 4096);

    let target_ptr = buf.as_ptr() as usize;
    let observed = Arc::new(AtomicU64::new(u64::MAX));
    let _watch = DeallocWatchGuard::install(target_ptr, budget_a.clone(), Arc::clone(&observed));

    let mut res_b = budget_b.try_reserve(0, "transfer").unwrap();
    let err = buf
        .try_into_vec_funded(&mut res_b, "transfer")
        .unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected cap refusal, got {err:?}");
    drop(_watch);
    drop(res_b);

    assert_eq!(
        observed.load(Ordering::SeqCst),
        4096,
        "values Vec must deallocate strictly BEFORE origin MemoryHold refunds budget_a"
    );
    assert_eq!(budget_a.report().reserved_bytes, 0);
    assert_eq!(budget_b.report().reserved_bytes, 0);
}
