//! Boundary contract tests for budget-admitted containers, `AdmittedArc`,
//! `reserve().into_owner`, `MemoryReport`, and `Buffer::into_admitted_vec`.

mod support;

use volas_core::materialization::{
    AdmittedArc, AllocLayout, AllocPlan, ArcLayout, BufferLayout, HashMapLayout, MemoryReport,
    ValidityLayout, VecLayout,
};
use volas_core::{AdmittedValidityBuilder, Buffer, SeededHashBuilder, VolasError};

#[test]
fn admitted_string_enforces_cap_tracks_peak_and_zeros_on_drop() {
    let h = volas_core::BudgetLedgerHandle::with_cap(32);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        let peak = {
            let mut sink = scope.sink("string");

            assert!(matches!(sink.string(64), Err(VolasError::Memory(_))));
            let after_refusal = h.report();
            assert_eq!(after_refusal.committed_bytes, 0);
            assert!(after_refusal.explicit_cap);
            assert_eq!(after_refusal.refusal_count, 1);

            let mut s = sink.string(8).unwrap();
            s.try_push_str("hello", &mut sink).unwrap();
            s.try_push('!', &mut sink).unwrap();
            assert_eq!(s.as_str(), "hello!");
            assert_eq!(s.len(), 6);
            assert!(!s.is_empty());
            assert!(s.capacity() >= 6);

            // Over-cap growth fails without altering existing content.
            assert!(matches!(
                s.try_reserve_exact(100, &mut sink),
                Err(VolasError::Memory(_))
            ));
            assert_eq!(s.as_str(), "hello!");
            assert!(h.report().refusal_count >= 2);

            let peak = h.report().peak_committed_bytes;
            assert!(peak > 0);

            s.clear();
            assert!(s.is_empty());
            let (raw, owner) = s.into_parts();
            assert!(raw.is_empty());
            assert!(h.report().committed_bytes > 0);
            drop(raw);
            drop(owner);
            peak
        };
        scope.commit();

        let final_report: MemoryReport = h.report();
        assert_eq!(final_report.committed_bytes, 0);
        assert_eq!(final_report.peak_committed_bytes, peak);
    }

    h.reset_peak();
    assert_eq!(h.report().peak_committed_bytes, 0);
}

#[test]
fn admitted_deque_enforces_cap_and_zeros_on_drop() {
    let h = volas_core::BudgetLedgerHandle::with_cap(128);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("deque");

            assert!(matches!(sink.deque::<u64>(64), Err(VolasError::Memory(_))));
            assert_eq!(h.report().committed_bytes, 0);

            let mut d = sink.deque::<u64>(4).unwrap();
            assert!(d.is_empty());
            d.try_push_back(10, &mut sink).unwrap();
            d.try_push_front(5, &mut sink).unwrap();
            d.try_push_back(20, &mut sink).unwrap();
            assert_eq!(d.len(), 3);
            assert_eq!(d.front(), Some(&5));
            assert_eq!(d.back(), Some(&20));
            let collected: Vec<u64> = d.iter().copied().collect();
            assert_eq!(collected, vec![5, 10, 20]);
            assert_eq!(d.pop_front(), Some(5));
            assert_eq!(d.pop_back(), Some(20));
            assert_eq!(d.len(), 1);
            assert!(h.report().committed_bytes > 0);

            drop(d);
        }
        scope.commit();
    }
    assert_eq!(h.report().committed_bytes, 0);
}

#[test]
fn admitted_hash_map_and_set_enforce_cap_and_zero_on_drop() {
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(8);
    let mut tight = tight_h.open_budget();
    {
        let mut scope = tight.scope();
        {
            let mut sink = scope.sink("hash");
            assert!(matches!(
                sink.hash_map::<u64, u64, SeededHashBuilder>(16),
                Err(VolasError::Memory(_))
            ));
            assert!(matches!(
                sink.hash_set::<u64, SeededHashBuilder>(16),
                Err(VolasError::Memory(_))
            ));
        }
        scope.commit();
    }
    assert_eq!(tight_h.report().committed_bytes, 0);
    assert_eq!(tight_h.report().refusal_count, 2);

    let h = volas_core::BudgetLedgerHandle::with_cap(4096);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("hash");
            let mut map = sink.hash_map::<u64, u64, SeededHashBuilder>(4).unwrap();
            assert!(map.is_empty());
            assert_eq!(map.try_insert(1, 100, &mut sink).unwrap(), None);
            assert_eq!(map.try_insert(1, 200, &mut sink).unwrap(), Some(100));
            assert_eq!(map.get(&1), Some(&200));
            *map.get_mut(&1).unwrap() = 300;
            assert_eq!(map.iter().count(), 1);
            assert_eq!(map.remove(&1), Some(300));
            assert!(map.is_empty());
            assert!(h.report().committed_bytes > 0);
            drop(map);
            assert_eq!(h.report().committed_bytes, 0);

            let mut set = sink.hash_set::<u64, SeededHashBuilder>(4).unwrap();
            assert!(set.is_empty());
            assert!(set.try_insert(7, &mut sink).unwrap());
            assert!(!set.try_insert(7, &mut sink).unwrap());
            assert!(set.contains(&7));
            assert_eq!(set.len(), 1);
            assert!(h.report().committed_bytes > 0);
            drop(set);
        }
        scope.commit();
    }
    assert_eq!(h.report().committed_bytes, 0);
}

#[test]
fn admitted_arc_enforces_cap_on_creation_and_cow_and_zeros_on_drop() {
    let zero_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut zero = zero_h.open_budget();
    {
        let mut scope = zero.scope();
        {
            let mut sink = scope.sink("arc");
            assert!(matches!(
                AdmittedArc::try_new(42u64, &mut sink),
                Err(VolasError::Memory(_))
            ));
        }
        scope.commit();
    }
    assert_eq!(zero_h.report().committed_bytes, 0);
    assert_eq!(zero_h.report().refusal_count, 1);

    let one_arc_bytes = ArcLayout::<u64>::new().exact_bytes().unwrap();
    assert!(one_arc_bytes > 0);

    let tight_h = volas_core::BudgetLedgerHandle::with_cap(one_arc_bytes as u64);
    let mut tight = tight_h.open_budget();
    {
        let mut scope = tight.scope();
        {
            let mut sink = scope.sink("arc");
            let mut a = sink.arc(10u64).unwrap();
            assert_eq!(*a, 10);
            assert_eq!(AdmittedArc::strong_count(&a), 1);
            *AdmittedArc::get_mut(&mut a).unwrap() = 20;
            assert_eq!(*a, 20);

            let b = a.clone();
            assert_eq!(AdmittedArc::strong_count(&a), 2);
            assert!(AdmittedArc::get_mut(&mut a).is_none());
            // Cloning for try_make_mut requires a second AdmittedArc which exceeds the cap.
            assert!(matches!(
                AdmittedArc::try_make_mut(&mut a, &mut sink),
                Err(VolasError::Memory(_))
            ));
            assert_eq!(*a, 20);
            assert_eq!(*b, 20);

            drop(b);
            assert_eq!(AdmittedArc::strong_count(&a), 1);
            *AdmittedArc::try_make_mut(&mut a, &mut sink).unwrap() = 30;
            assert_eq!(*a, 30);

            drop(a);
        }
        scope.commit();
    }
    assert_eq!(tight_h.report().committed_bytes, 0);
}

#[test]
fn direct_reservation_enforces_cap_settles_actual_and_zeros_on_drop() {
    let h = volas_core::BudgetLedgerHandle::with_cap(64);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("external");

            // Over-cap refusal must fail closed with zero debit.
            assert!(matches!(sink.reserve(1, 128), Err(VolasError::Memory(_))));
            assert_eq!(h.report().committed_bytes, 0);

            // Over-reported actual bytes must fail and refund completely.
            let over_actual = sink.reserve(1, 32).unwrap().into_owner(40);
            assert!(matches!(over_actual, Err(VolasError::Memory(_))));
            assert_eq!(h.report().committed_bytes, 0);

            // Successful reservation settles down to actual_bytes and refunds on drop.
            let owner = sink.reserve(1, 64).unwrap().into_owner(24).unwrap();
            assert_eq!(owner.bytes(), 24);
            assert_eq!(h.report().committed_bytes, 24);
            drop(owner);
        }
        scope.commit();
    }
    assert_eq!(h.report().committed_bytes, 0);
}

#[test]
fn buffer_into_admitted_vec_keeps_live_memory_charged_until_drop() {
    let h = volas_core::BudgetLedgerHandle::with_cap(4096);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("buffer");

            // Sole owner: zero-copy transfer retains live debit until AdmittedVec drops.
            let mut vec = sink.vec::<u64>(8).unwrap();
            vec.try_extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8], &mut sink)
                .unwrap();
            let vec_bytes = h.report().committed_bytes;
            assert!(vec_bytes > 0);

            let buffer = Buffer::from_admitted(vec, &mut sink).unwrap();
            let ptr = buffer.as_ptr();
            assert!(h.report().committed_bytes > vec_bytes);

            let transferred = buffer.into_admitted_vec(&mut sink).unwrap();
            assert_eq!(transferred.as_slice().as_ptr(), ptr);
            assert_eq!(transferred.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(
                h.report().committed_bytes,
                vec_bytes,
                "live memory must stay charged after into_admitted_vec until AdmittedVec drops"
            );
            drop(transferred);
            assert_eq!(h.report().committed_bytes, 0);

            // Shared owner: copies via sink, both live views remain charged until dropped.
            let mut vec2 = sink.vec::<u64>(4).unwrap();
            vec2.try_extend_from_slice(&[10, 20, 30, 40], &mut sink)
                .unwrap();
            let buf2 = Buffer::from_admitted(vec2, &mut sink).unwrap();
            let alias = buf2.clone();
            let copied = buf2.into_admitted_vec(&mut sink).unwrap();
            assert_ne!(copied.as_slice().as_ptr(), alias.as_ptr());
            assert_eq!(copied.as_slice(), &[10, 20, 30, 40]);
            assert!(h.report().committed_bytes > 0);
            drop(copied);
            assert!(h.report().committed_bytes > 0);
            drop(alias);
        }
        scope.commit();
    }
    assert_eq!(h.report().committed_bytes, 0);
}

#[test]
fn admitted_hash_map_tombstone_rehash_and_growth_are_governed_by_budget_allocator() {
    let initial_bytes = HashMapLayout::<u64, u64, SeededHashBuilder>::new(7)
        .exact_bytes()
        .unwrap();
    let h = volas_core::BudgetLedgerHandle::with_cap(initial_bytes as u64);
    let mut budget = h.open_budget();
    {
        let mut scope = budget.scope();
        {
            let mut sink = scope.sink("tombstone map");

            let mut map = sink.hash_map::<u64, u64, SeededHashBuilder>(7).unwrap();
            let cap = map.capacity();
            assert!(cap >= 7);
            let live_after_init = h.report().committed_bytes;
            assert!(live_after_init <= initial_bytes);

            for k in 0..cap as u64 {
                map.try_insert(k, k * 10, &mut sink).unwrap();
            }
            assert_eq!(map.len(), cap);
            assert_eq!(map.remove(&0), Some(0));
            assert_eq!(map.len(), cap - 1);

            let tight_h = volas_core::BudgetLedgerHandle::with_cap(1);
            let mut tight = tight_h.open_budget();
            {
                let mut tscope = tight.scope();
                {
                    let mut tsink = tscope.sink("tombstone map");
                    let _ = map.try_insert(cap as u64 + 1, 999, &mut tsink);
                }
                tscope.commit();
            }
            assert!(tight_h.report().peak_committed_bytes <= 1);
            assert!(h.report().peak_committed_bytes <= initial_bytes);

            while map.len() < cap {
                let next_key = 10_000 + map.len() as u64;
                map.try_insert(next_key, 1, &mut sink).unwrap();
            }
            {
                let mut tscope = tight.scope();
                {
                    let mut tsink = tscope.sink("tombstone map");
                    assert!(matches!(
                        map.try_insert(99_999, 42, &mut tsink),
                        Err(VolasError::Memory(_))
                    ));
                }
                tscope.commit();
            }
            assert_eq!(tight_h.report().committed_bytes, 0);
            assert_eq!(map.len(), cap);

            drop(map);
        }
        scope.commit();
    }
    assert_eq!(h.report().committed_bytes, 0);
}

#[test]
fn admitted_validity_builder_and_pre_reserved_sink_respect_exact_cost_functions() {
    // Dense and leading-prefix masks allocate zero bytes.
    let zero_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut zero = zero_h.open_budget();
    {
        let mut scope = zero.scope();
        {
            let mut sink = scope.sink("validity");
            let mut dense = AdmittedValidityBuilder::new(128, sink.with_role("validity")).unwrap();
            dense.extend(std::iter::repeat_n(true, 128)).unwrap();
            assert!(!dense.finish().unwrap().has_nulls());

            let mut prefix = sink.validity(128).unwrap();
            prefix.extend(std::iter::repeat_n(false, 5)).unwrap();
            prefix.extend(std::iter::repeat_n(true, 123)).unwrap();
            let prefix_val = prefix.finish().unwrap();
            assert_eq!(prefix_val.null_count(), 5);
            assert!(!prefix_val.is_valid(4));
            assert!(prefix_val.is_valid(5));
        }
        scope.commit();
    }
    assert_eq!(zero_h.report().committed_bytes, 0);

    // Non-prefix hole through the public lazy `sink.validity` path materializes
    // exact `ValidityLayout::new(len).exact_bytes()` and refuses at `exact_val - 1`.
    let len = 130;
    let exact_val = ValidityLayout::new(len).exact_bytes().unwrap();
    let (short_h, mut short_budget) = support::capped_budget((exact_val - 1) as u64);
    {
        let mut scope = short_budget.scope();
        let err = (|| -> volas_core::Result<volas_core::Validity> {
            let mut sink = scope.sink("validity");
            let mut vb = sink.validity(len)?;
            vb.push(true)?;
            vb.push(false)?;
            vb.extend(std::iter::repeat_n(true, len - 2))?;
            vb.finish()
        })()
        .unwrap_err();
        assert!(short_h.is_explicit_cap_refusal(&err), "got {err:?}");
        assert_eq!(short_h.committed(), 0);
        scope.commit();
    }
    assert_eq!(short_h.committed(), 0);
    let (lazy_h, mut lazy_budget) = support::capped_budget(exact_val as u64);
    {
        let mut scope = lazy_budget.scope();
        let validity = {
            let mut sink = scope.sink("validity");
            let mut vb = sink.validity(len).unwrap();
            vb.push(true).unwrap();
            vb.push(false).unwrap();
            vb.extend(std::iter::repeat_n(true, len - 2)).unwrap();
            vb.finish().unwrap()
        };
        scope.commit();
        assert_eq!(lazy_h.committed(), exact_val);
        drop(validity);
    }
    assert_eq!(lazy_h.committed(), 0);

    let mut plan = AllocPlan::empty();
    let buf_tok = plan.output(BufferLayout::<f64>::new(len)).unwrap();
    let val_tok = plan.output(ValidityLayout::new(len)).unwrap();
    let peak = plan.peak_bytes();
    assert_eq!(
        peak,
        BufferLayout::<f64>::new(len).exact_bytes().unwrap() + exact_val
    );

    let exact_h = volas_core::BudgetLedgerHandle::with_cap(peak as u64);
    let mut exact = exact_h.open_budget();
    let (buf, validity) = {
        let mut scope = exact.scope();
        let (buf, validity) = {
            let funded = plan.fund(&mut scope, "batch", len).unwrap();
            let mut vals = funded.with_role("vals").alloc(buf_tok).unwrap();
            vals.resize(len, 1.0);
            let buf = vals.finish().unwrap();
            let mut vb = funded.with_role("validity").alloc(val_tok).unwrap();
            vb.push(true);
            vb.push(false);
            vb.extend(std::iter::repeat_n(true, len - 2));
            let validity = vb.finish().unwrap();
            (buf, validity)
        };
        scope.commit();
        (buf, validity)
    };
    assert_eq!(exact_h.report().committed_bytes, peak);
    assert_eq!(validity.null_count(), 1);
    assert!(!validity.is_valid(1));
    assert!(validity.is_valid(2));
    drop(validity);
    assert_eq!(
        exact_h.report().committed_bytes,
        BufferLayout::<f64>::new(len).exact_bytes().unwrap()
    );
    drop(buf);
    assert_eq!(exact_h.report().committed_bytes, 0);

    // Sanity check VecLayout exact_bytes.
    assert_eq!(VecLayout::<u64>::new(4).exact_bytes().unwrap(), 32);
}
