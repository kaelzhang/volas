//! Exact byte-layout verification (`exact_bytes() == allocator-measured bytes`)
//! for every [`AllocLayout`] implementation, plus regression tests for V-03,
//! V-04, V-05, and M17 (`AllocPlan` / `FundedPlan` / `ScratchGuard`).

use super::test_support::{
    assert_exact_cap_boundary, assert_reclaimed, capped_budget, measure_retained, tracked_budget,
    CountingAllocator,
};
use super::{
    AllocLayout, AllocPlan, ArcLayout, BufferLayout, DequeLayout, ExternalLayout, HashMapLayout,
    HashSetLayout, MemoryBudget, ServingLeases, StringLayout, Utf8BufferLayout, ValidityLayout,
    VecLayout, WideSpillLayout,
};
use crate::{SeededHashBuilder, VolasError};

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

fn assert_layout_exact<L: AllocLayout + Copy, F, R>(layout: L, finalize: F)
where
    F: FnOnce(L::Output) -> R,
{
    let expected = layout.exact_bytes().expect("layout exact_bytes");
    let (handle, mut budget) = tracked_budget();

    let (result, retained_bytes) = {
        let mut scope = budget.scope();
        let mut plan = AllocPlan::empty();
        let tok = plan.output(layout).unwrap();
        assert_eq!(plan.peak_bytes(), expected);
        assert_eq!(plan.retained_bytes(), expected);

        let funded = plan.fund(&mut scope, "layout test", 1).unwrap();
        assert_eq!(handle.committed(), expected);

        let (result, retained) = measure_retained(|| {
            let out = funded.alloc(tok).unwrap();
            finalize(out)
        });
        drop(funded);
        scope.commit();
        (result, retained)
    };

    assert_eq!(
        retained_bytes as u128, expected,
        "allocator-measured bytes ({retained_bytes}) must equal exact_bytes() ({expected})"
    );
    assert_eq!(
        handle.committed(),
        expected,
        "ledger committed bytes must equal exact_bytes()"
    );
    drop(result);
    assert_reclaimed(&handle, expected);
}

#[test]
fn vec_layout_exact_bytes_matches_allocator() {
    for cap in [0usize, 1, 7, 128] {
        assert_layout_exact(VecLayout::<u8>::new(cap), |v| v);
        assert_layout_exact(VecLayout::<u64>::new(cap), |v| v);
        assert_layout_exact(VecLayout::<()>::new(cap), |v| v);
    }
}

#[test]
fn string_layout_exact_bytes_matches_allocator() {
    for cap in [0usize, 1, 13, 256] {
        assert_layout_exact(StringLayout::new(cap), |s| s);
    }
}

#[test]
fn deque_layout_exact_bytes_matches_allocator() {
    for cap in [0usize, 8, 16] {
        assert_layout_exact(DequeLayout::<u8>::new(cap), |d| d);
    }
    for cap in [0usize, 4, 8, 16] {
        assert_layout_exact(DequeLayout::<u64>::new(cap), |d| d);
    }
    // Non-power-of-two capacities are upper-bounded by DequeLayout::exact_bytes().
    for cap in [1usize, 3, 5] {
        let layout = DequeLayout::<u64>::new(cap);
        let upper = layout.exact_bytes().unwrap();
        let (handle, mut budget) = tracked_budget();
        let (deque, retained) = {
            let mut scope = budget.scope();
            let mut plan = AllocPlan::empty();
            let tok = plan.output(layout).unwrap();
            let funded = plan.fund(&mut scope, "deque", cap).unwrap();
            let (d, r) = measure_retained(|| funded.alloc(tok).unwrap());
            drop(funded);
            scope.commit();
            (d, r)
        };
        assert!(retained as u128 <= upper);
        assert_eq!(handle.committed(), retained as u128);
        drop(deque);
        assert_reclaimed(&handle, retained as u128);
    }
}

#[test]
fn buffer_layout_exact_bytes_matches_allocator() {
    for len in [0usize, 1, 17, 128] {
        assert_layout_exact(BufferLayout::<f64>::new(len), |mut b| {
            b.resize(len, 1.5);
            b.finish().unwrap()
        });
        assert_layout_exact(BufferLayout::<i64>::new(len), |mut b| {
            b.resize(len, 7);
            b.finish().unwrap()
        });
        assert_layout_exact(BufferLayout::<u8>::new(len), |mut b| {
            b.resize(len, 3);
            b.finish().unwrap()
        });
    }
}

#[test]
fn validity_layout_exact_bytes_matches_allocator() {
    // Empty validity allocates 0 bytes.
    assert_layout_exact(ValidityLayout::new(0), |b| b.finish().unwrap());

    // Non-prefix hole forces full packed bitmap materialization (words + owner headers).
    for len in [2usize, 64, 65, 130] {
        assert_layout_exact(ValidityLayout::new(len), |mut b| {
            b.push(true);
            b.push(false);
            b.extend(std::iter::repeat_n(true, len - 2));
            let v = b.finish().unwrap();
            assert_eq!(v.null_count(), 1);
            v
        });
    }
}

#[test]
fn utf8_buffer_layout_exact_bytes_matches_allocator() {
    assert_layout_exact(Utf8BufferLayout::new(0, 0), |b| b.finish().unwrap());
    assert_layout_exact(Utf8BufferLayout::new(1, 0), |mut b| {
        b.push_empty().unwrap();
        b.finish().unwrap()
    });
    assert_layout_exact(Utf8BufferLayout::new(4, 17), |mut b| {
        b.push("hello").unwrap();
        b.push("world").unwrap();
        b.push("1234").unwrap();
        b.push("567").unwrap();
        b.finish().unwrap()
    });
}

#[test]
fn arc_layout_exact_bytes_matches_allocator_and_init_is_zero_alloc() {
    let expected = ArcLayout::<u64>::new().exact_bytes().unwrap();
    let (handle, mut budget) = tracked_budget();
    let (arc, slot_bytes, init_bytes) = {
        let mut scope = budget.scope();
        let mut plan = AllocPlan::empty();
        let tok = plan.output(ArcLayout::<u64>::new()).unwrap();
        let funded = plan.fund(&mut scope, "arc", 1).unwrap();
        let (slot, sb) = measure_retained(|| funded.alloc(tok).unwrap());
        let (arc, ib) = measure_retained(|| slot.init(42u64));
        drop(funded);
        scope.commit();
        (arc, sb, ib)
    };
    assert_eq!(slot_bytes as u128, expected);
    assert_eq!(init_bytes, 0, "ArcSlot::init must perform zero heap allocations");
    assert_eq!(handle.committed(), expected);
    assert_eq!(*arc, 42);
    drop(arc);
    assert_reclaimed(&handle, expected);

    assert_layout_exact(ArcLayout::<[u8; 64]>::new(), |slot| slot.init([7u8; 64]));
}

#[test]
fn hashmap_and_hashset_layouts_exact_bytes_match_hashbrown_allocator() {
    // Cover hashbrown 0.15.5 small-slot minimum capacities (1B, 2B, 3B, 8B, 16B).
    for cap in [0usize, 1, 2, 3, 4, 7, 8, 14, 15, 64] {
        assert_layout_exact(HashMapLayout::<u8, u8, SeededHashBuilder>::new(cap), |m| m);
        assert_layout_exact(HashMapLayout::<u16, u8, SeededHashBuilder>::new(cap), |m| m);
        assert_layout_exact(HashMapLayout::<u64, u64, SeededHashBuilder>::new(cap), |m| m);
        assert_layout_exact(HashSetLayout::<u8, SeededHashBuilder>::new(cap), |s| s);
        assert_layout_exact(HashSetLayout::<u16, SeededHashBuilder>::new(cap), |s| s);
        assert_layout_exact(HashSetLayout::<u64, SeededHashBuilder>::new(cap), |s| s);
    }
}

#[test]
fn wide_spill_layout_exact_bytes_matches_promoted_allocator_bytes() {
    let expected = WideSpillLayout::new().exact_bytes().unwrap();
    assert!(expected > 0);
    let (handle, mut budget) = tracked_budget();
    let (spill, retained) = {
        let mut scope = budget.scope();
        let mut plan = AllocPlan::empty();
        let tok = plan.output(WideSpillLayout::new()).unwrap();
        assert_eq!(plan.peak_bytes(), expected);
        let funded = plan.fund(&mut scope, "wide spill", 1).unwrap();
        let (spill, retained) = measure_retained(|| funded.alloc(tok).unwrap());
        drop(funded);
        scope.commit();
        (spill, retained)
    };
    assert_eq!(
        retained as u128, expected,
        "WideSpillLayout exact_bytes must include promoted StateLock AdmittedArc + PreReservedSpill"
    );
    assert_eq!(handle.committed(), expected);
    drop(spill);
    assert_reclaimed(&handle, expected);
}

#[test]
fn external_layout_exact_bytes_charges_without_heap_alloc() {
    for bytes in [0u128, 64, 4096] {
        let layout = ExternalLayout::new(1, bytes);
        assert_eq!(layout.exact_bytes().unwrap(), bytes);
        let (handle, mut budget) = tracked_budget();
        let (res, retained) = {
            let mut scope = budget.scope();
            let mut plan = AllocPlan::empty();
            let tok = plan.output(layout).unwrap();
            let funded = plan.fund(&mut scope, "external", 1).unwrap();
            let (res, r) = measure_retained(|| funded.alloc(tok).unwrap());
            drop(funded);
            scope.commit();
            (res, r)
        };
        assert_eq!(retained, 0);
        assert_eq!(handle.committed(), bytes);
        drop(res);
        assert_reclaimed(&handle, bytes);
    }
}

#[test]
fn alloc_plan_scratch_release_and_include_compose_exact_peak() {
    let mut plan = AllocPlan::empty();
    let s1 = plan.scratch(VecLayout::<u64>::new(8)).unwrap(); // 64
    let o1 = plan.output(VecLayout::<u64>::new(4)).unwrap(); // 32 -> live 96, peak 96
    plan.release_scratch(&s1); // live 32

    let mut child = AllocPlan::empty();
    let cs = child.scratch(VecLayout::<u8>::new(48)).unwrap(); // 48
    let co = child.output(VecLayout::<u8>::new(16)).unwrap(); // 16 -> child peak 64, retained 16
    child.release_scratch(&cs);

    plan.include(&child).unwrap(); // 32 + 64 = 96 peak, retained 32 + 16 = 48
    assert_eq!(plan.peak_bytes(), 96);
    assert_eq!(plan.retained_bytes(), 48);

    assert_exact_cap_boundary(|budget| {
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "composed", 1)?;
        let mut guard1 = funded.alloc_scratch(s1)?;
        guard1.push_reserved(1);
        let out1 = funded.alloc(o1)?;
        drop(guard1); // returns 64 bytes to funded without dipping ledger usage
        let guard2 = funded.alloc_scratch(cs)?;
        let out2 = funded.alloc(co)?;
        drop(guard2);
        drop(funded);
        scope.commit();
        Ok((out1, out2))
    });
}

#[test]
fn v05_plan_under_quote_returns_plan_exhausted_never_explicit_cap_refusal() {
    let mut plan = AllocPlan::empty();
    let _tok = plan.output(VecLayout::<u8>::new(16)).unwrap();

    let mut big_plan = AllocPlan::empty();
    let big_tok = big_plan.output(VecLayout::<u8>::new(64)).unwrap();

    // Even under an explicit cap with ample headroom, under-quoting returns PlanExhausted
    // and is_explicit_cap_refusal MUST be false.
    let (h, mut capped) = capped_budget(4096);
    let err = {
        let mut scope = capped.scope();
        let funded = plan.fund(&mut scope, "outer", 1).unwrap();
        let err = funded.with_role("underquoted").alloc(big_tok).unwrap_err();
        drop(funded);
        scope.commit();
        err
    };
    assert!(
        matches!(
            err,
            VolasError::PlanExhausted {
                role: "underquoted",
                count: 64,
                requested_bytes: 64
            }
        ),
        "expected PlanExhausted, got {err:?}"
    );
    assert!(!h.is_explicit_cap_refusal(&err));
    assert!(!capped.is_explicit_cap_refusal(&err));
    assert_eq!(h.committed(), 0);
}

#[test]
fn v03_commit_leased_and_merge_fund_bookkeeping_and_rollback_on_tight_cap() {
    let mut source = MemoryBudget::tracked();
    let owner_a = {
        let mut scope = source.scope();
        let v = scope.sink("a").vec::<u8>(128).unwrap();
        scope.commit();
        v.into_parts().1
    };
    let owner_b = {
        let mut scope = source.scope();
        let v = scope.sink("b").vec::<u8>(64).unwrap();
        scope.commit();
        v.into_parts().1
    };

    // Exact cap boundary for admitting + commit_leased (includes Admissions, charges, lease set).
    assert_exact_cap_boundary(|budget| {
        let mut scope = budget.scope();
        owner_a.admit_in(&mut scope)?;
        scope.commit_leased()
    });

    // Merging two ServingLeases keeps both foreign debits alive and refunds cleanly on drop.
    let (h, mut view) = tracked_budget();
    let mut leases_a = {
        let mut scope = view.scope();
        owner_a.admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    let committed_after_a = h.committed();
    assert!(committed_after_a > 128);
    assert!(!leases_a.is_empty());

    let leases_b = {
        let mut scope = view.scope();
        owner_b.admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    leases_a.merge(leases_b).unwrap();
    assert!(h.committed() > committed_after_a + 64);

    // Merging with an empty ServingLeases is a no-op.
    let empty = ServingLeases::default();
    assert!(empty.is_empty());
    leases_a.merge(empty).unwrap();

    drop(leases_a);
    assert_reclaimed(&h, committed_after_a);
}

#[test]
fn v04_publish_from_scope_rejects_foreign_ledger_unconditionally() {
    let (h_a, mut a) = capped_budget(1024);
    let (h_b, mut b) = capped_budget(1024);
    assert_ne!(h_a.ledger_id(), h_b.ledger_id());

    let mut scope_a = a.scope();
    let mut scope_b = b.scope();
    let res = scope_a.sink("payload").reserve(1, 64).unwrap();
    assert!(matches!(
        res.publish_from_scope(&mut scope_b, 64),
        Err(VolasError::Value(_))
    ));
    assert_eq!(h_a.committed(), 0);
    assert_eq!(h_b.committed(), 0);
    scope_a.commit();
    scope_b.commit();
}

#[test]
fn fund_with_holds_transfers_atomically_on_exact_headroom_and_refuses_foreign_ledger() {
    use super::BudgetLedgerHandle;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};

    // 1. On a shared ledger with exact headroom, a competing budget cannot steal
    //    headroom between hold and fund, and committed never drops below held.
    let mut plan = AllocPlan::empty();
    let out_tok = plan.output(VecLayout::<u64>::new(16)).unwrap();
    assert_eq!(plan.peak_bytes(), 128);

    for _ in 0..32 {
        let handle = BudgetLedgerHandle::with_cap(128);
        let mut budget_a = handle.open_budget();
        let mut scope_a = budget_a.scope();
        let hold1 = scope_a.sink("hold1").reserve(1, 40).unwrap();
        let hold2 = scope_a.sink("hold2").reserve(1, 40).unwrap();
        assert_eq!(handle.committed(), 80);

        let barrier = Arc::new(Barrier::new(2));
        let done = Arc::new(AtomicBool::new(false));
        let competitor = {
            let h = handle.clone();
            let b = Arc::clone(&barrier);
            let d = Arc::clone(&done);
            std::thread::spawn(move || {
                let mut budget_b = h.open_budget();
                b.wait();
                while !d.load(Ordering::Acquire) {
                    assert!(
                        h.committed() >= 80,
                        "committed dipped below held bytes during atomic hold-to-plan transfer"
                    );
                    let mut scope_b = budget_b.scope();
                    assert!(
                        scope_b.sink("competitor").reserve(1, 49).is_err(),
                        "competing budget must not acquire headroom held across transfer"
                    );
                }
            })
        };

        barrier.wait();
        let out = {
            let funded = plan
                .fund_with_holds(&mut scope_a, "atomic transfer", 16, [hold1, hold2])
                .unwrap();
            assert_eq!(handle.committed(), 128);
            done.store(true, Ordering::Release);
            competitor.join().unwrap();
            funded.alloc(out_tok).unwrap()
        };
        assert_eq!(handle.committed(), 128);
        scope_a.commit();
        drop(out);
        assert_eq!(handle.committed(), 0);
    }

    // 2. Excess held bytes (held > peak) are refunded down to peak without dipping below peak.
    {
        let (h, mut budget) = capped_budget(128);
        let mut small_plan = AllocPlan::empty();
        let small_tok = small_plan.output(VecLayout::<u64>::new(8)).unwrap();
        assert_eq!(small_plan.peak_bytes(), 64);

        let mut scope = budget.scope();
        let hold = scope.sink("overhold").reserve(1, 100).unwrap();
        assert_eq!(h.committed(), 100);
        let kept = {
            let funded = small_plan
                .fund_with_holds(&mut scope, "shrink", 8, [hold])
                .unwrap();
            assert_eq!(h.committed(), 64);
            funded.alloc(small_tok).unwrap()
        };
        assert_eq!(h.committed(), 64);
        scope.commit();
        drop(kept);
        assert_eq!(h.committed(), 0);
    }

    // 3. Over-cap additional reservation fails cleanly and refunds all consumed holds.
    {
        let (h, mut budget) = capped_budget(100);
        let mut over_plan = AllocPlan::empty();
        let _ = over_plan.output(VecLayout::<u8>::new(120)).unwrap();

        let mut scope = budget.scope();
        let hold = scope.sink("hold").reserve(1, 60).unwrap();
        assert_eq!(h.committed(), 60);
        let err = over_plan
            .fund_with_holds(&mut scope, "over", 120, [hold])
            .unwrap_err();
        assert!(matches!(
            err,
            VolasError::Memory(ref failure)
                if failure.explicit_cap
                    && failure.limit_bytes == 100
                    && failure.requested_bytes == 120
        ));
        assert_eq!(h.committed(), 0);
        scope.commit();
    }

    // 4. Cross-ledger holds (including zero-byte holds) are refused and all holds are refunded.
    {
        let (h_a, mut budget_a) = capped_budget(256);
        let (h_b, mut budget_b) = capped_budget(256);
        let mut scope_a = budget_a.scope();
        let mut scope_b = budget_b.scope();

        let hold_a = scope_a.sink("same").reserve(1, 32).unwrap();
        let hold_b = scope_b.sink("foreign").reserve(1, 32).unwrap();
        let err = plan
            .fund_with_holds(&mut scope_a, "cross ledger", 16, [hold_a, hold_b])
            .unwrap_err();
        assert!(matches!(err, VolasError::Value(_)));
        assert_eq!((h_a.committed(), h_b.committed()), (0, 0));

        let zero_b = scope_b.sink("foreign zero").reserve(0, 0).unwrap();
        let err = plan
            .fund_with_holds(&mut scope_a, "cross ledger zero", 16, [zero_b])
            .unwrap_err();
        assert!(matches!(err, VolasError::Value(_)));
        assert_eq!((h_a.committed(), h_b.committed()), (0, 0));

        scope_a.commit();
        scope_b.commit();
    }
}

#[test]
fn fund_and_fund_with_holds_cover_refusal_counts_overflow_zero_host_limit_and_scratch_rejection() {
    use super::{AllocSink, BudgetLedgerHandle, MemoryReservation};
    use crate::Result;

    // 1. Zero-byte funding both with empty credit and while holding nonzero credit.
    {
        let (h, mut budget) = capped_budget(64);
        let empty = AllocPlan::empty();
        let mut scope = budget.scope();
        let f1 = empty.fund(&mut scope, "zero", 0).unwrap();
        assert_eq!((h.committed(), f1.remaining_credit(), h.report().refusal_count), (0, 0, 0));
        drop(f1);
        let zero_hold = scope.sink("zero hold").reserve(0, 0).unwrap();
        let f2 = empty.fund_with_holds(&mut scope, "zero", 0, [zero_hold]).unwrap();
        assert_eq!((h.committed(), f2.remaining_credit(), h.report().refusal_count), (0, 0, 0));
        drop(f2);
        // Zero-byte plan and zero-byte allocation while holding nonzero credit (24 B).
        let mut nonzero = AllocPlan::empty();
        let zero_tok = nonzero.output(ExternalLayout::new(0, 0)).unwrap();
        let _ = nonzero.output(VecLayout::<u8>::new(24)).unwrap();
        let held = scope.sink("held").reserve(1, 24).unwrap();
        let f3 = nonzero.fund_with_holds(&mut scope, "zero extra", 0, [held]).unwrap();
        let _zero_res = f3.alloc(zero_tok).unwrap();
        assert_eq!((h.committed(), f3.remaining_credit(), h.report().peak_committed_bytes, h.report().refusal_count), (24, 24, 24, 0));
        drop(f3);
        scope.commit();
    }
    // 2. Exact refusal counts and peak invariance on atomic refusal and overflow.
    {
        let (h, mut budget) = capped_budget(100);
        let mut over = AllocPlan::empty();
        let _ = over.output(VecLayout::<u8>::new(101)).unwrap();
        let mut scope = budget.scope();
        let hold = scope.sink("hold").reserve(1, 40).unwrap();
        let peak_before = h.report().peak_committed_bytes;
        assert!(matches!(
            over.fund_with_holds(&mut scope, "over", 101, [hold]),
            Err(VolasError::Memory(f)) if f.explicit_cap && f.limit_bytes == 100 && f.requested_bytes == 101
        ));
        assert_eq!((h.committed(), h.report().peak_committed_bytes, h.report().refusal_count), (0, peak_before, 1));
        let mut overflow_plan = AllocPlan::empty();
        let _ = overflow_plan.output(ExternalLayout::new(1, u128::MAX)).unwrap();
        assert!(matches!(overflow_plan.output(ExternalLayout::new(1, 1)), Err(VolasError::Overflow(_))));
        assert_eq!((h.report().peak_committed_bytes, h.report().refusal_count), (peak_before, 1));
        let mut huge_plan = AllocPlan::empty();
        let _ = huge_plan.output(ExternalLayout::new(1, u128::from(u64::MAX) + 1)).unwrap();
        let hold2 = scope.sink("hold2").reserve(1, 20).unwrap();
        let peak_before_huge = h.report().peak_committed_bytes;
        assert!(matches!(
            huge_plan.fund_with_holds(&mut scope, "huge", 1, [hold2]),
            Err(VolasError::Memory(f)) if !f.explicit_cap
        ));
        assert_eq!((h.committed(), h.report().peak_committed_bytes, h.report().refusal_count), (0, peak_before_huge, 2));
        scope.commit();
    }
    // 3. Combined host physical memory limit with existing committed bytes + peak invariance.
    {
        let (h, mut budget) = tracked_budget();
        let host = h.limit();
        let mut scope = budget.scope();
        let existing = scope.sink("existing").vec::<u8>(64).unwrap();
        let hold = scope.sink("hold").reserve(1, 32).unwrap();
        let peak_before = h.report().peak_committed_bytes;
        let mut over_host = AllocPlan::empty();
        let _ = over_host.output(ExternalLayout::new(1, host - 31)).unwrap();
        assert!(matches!(
            over_host.fund_with_holds(&mut scope, "host cap", 1, [hold]),
            Err(VolasError::Memory(f)) if !f.explicit_cap && f.limit_bytes == host
        ));
        assert_eq!((h.committed(), h.report().peak_committed_bytes, h.report().refusal_count), (64, peak_before, 1));
        drop(existing);
        scope.commit();
        assert_eq!(h.committed(), 0);
    }
    // 4. Scratch reservation is rejected on the SAME ledger with the specific scratch error.
    #[derive(Clone, Copy)]
    struct ReserveLayout(u128);
    impl AllocLayout for ReserveLayout {
        type Output = MemoryReservation;
        fn exact_bytes(&self) -> Result<u128> { Ok(self.0) }
        fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<MemoryReservation> {
            sink.reserve(1, self.0)
        }
    }
    {
        let handle = BudgetLedgerHandle::with_cap(128);
        let mut budget_a = handle.open_budget();
        let mut budget_b = handle.open_budget();
        let mut plan = AllocPlan::empty();
        let tok = plan.scratch(ReserveLayout(32)).unwrap();
        let mut scope_a = budget_a.scope();
        let mut scope_b = budget_b.scope();
        let funded = plan.fund(&mut scope_a, "scratch owner", 1).unwrap();
        let mut tmp = AllocPlan::empty();
        let _ = tmp.output(VecLayout::<u8>::new(16)).unwrap();
        let mut inner = funded.alloc_scratch(tok).unwrap();
        let scratch_only = std::mem::replace(&mut *inner, scope_b.sink("d").reserve(0, 0).unwrap());
        assert!(matches!(
            tmp.fund_with_holds(&mut scope_b, "same ledger scratch", 1, [scratch_only]),
            Err(VolasError::Value(ref msg)) if msg.contains("cannot fund plan from a scratch reservation")
        ));
        drop(inner);
        let mut inner2 = funded.alloc_scratch(tok).unwrap();
        let scratch_only2 = std::mem::replace(&mut *inner2, scope_b.sink("d").reserve(0, 0).unwrap());
        assert!(matches!(
            scratch_only2.publish_from_scope(&mut scope_b, 16),
            Err(VolasError::Value(ref msg)) if msg.contains("cannot publish a scratch reservation into a scope")
        ));
        drop(inner2);
        drop(funded);
        scope_a.commit();
        scope_b.commit();
        assert_eq!(handle.committed(), 0);
    }
}
