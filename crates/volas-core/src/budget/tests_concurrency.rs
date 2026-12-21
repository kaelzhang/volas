//! AR7 deterministic cross-ledger lease protocol, concurrency, deadlock-freedom,
//! dead-ledger pruning, multi-threaded property tests, and spill bridge tests
//! (AR7 v4 §8.2(b), §8.2(d)).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Barrier};

use volas_numeric::{SpillExhausted, SpillVec};

use crate::budget::{
    admit_owner_on, LeaseBag, MemoryHold, OwnerChargeClass, OwnerDescriptor, OwnerId, TrackedHandle,
};
use crate::budget::test_support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed, refuse_next_layout, refuse_nth_allocation,
};
use crate::{MemoryRefusalOrigin, VolasError};

#[test]
fn same_ledger_and_excluded_producer_charge_zero_and_leave_bag_empty() {
    let budget_a = ar7_capped_budget_with_quantum(1024, 64);
    let hold = budget_a
        .try_reserve(128, "origin_a")
        .unwrap()
        .into_hold()
        .unwrap();
    let class = OwnerChargeClass::Tracked {
        hold,
        chargeable_bytes: 128,
    };
    let desc = class.descriptor(OwnerId::from_raw(1));
    assert_eq!(desc.ledger_id, Some(budget_a.ledger_id()));

    // Same-ledger admission: 0 extra debit and empty LeaseBag.
    assert!(admit_owner_on(desc, &budget_a, "same_ledger").unwrap().is_none());
    let bag = LeaseBag::admit_owners([desc], &budget_a, "same_ledger").unwrap();
    assert!(bag.is_empty());
    assert_eq!(bag.len(), 0);
    assert_eq!(budget_a.report().reserved_bytes, 128);

    // M10 ExcludedProducer: 0 extra debit regardless of size (even on 1-byte cap).
    let tiny = ar7_capped_budget_with_quantum(1, 1);
    let excluded_class = OwnerChargeClass::ExcludedProducer.descriptor(OwnerId::from_raw(2));
    assert!(admit_owner_on(excluded_class, &tiny, "excluded").unwrap().is_none());
    let huge_excluded = OwnerDescriptor {
        owner_id: OwnerId::from_raw(3),
        ledger_id: None,
        chargeable_bytes: u64::MAX,
        excluded: true,
    };
    let bag_ex = LeaseBag::admit_owners([excluded_class, huge_excluded], &tiny, "ex").unwrap();
    assert!(bag_ex.is_empty());
    assert_eq!(tiny.report().reserved_bytes, 0);

    drop(class);
    assert_ar7_reclaimed(&budget_a, 128);
}

#[test]
fn untracked_chargeable_deduplicates_concurrently_and_refunds_on_last_drop() {
    // Cap fits exactly 1x 128 bytes (never 2x).
    let budget_b = ar7_capped_budget_with_quantum(128, 64);
    let desc = OwnerChargeClass::UntrackedChargeable {
        chargeable_bytes: 128,
    }
    .descriptor(OwnerId::from_raw(42));

    let barrier = Arc::new(Barrier::new(8));
    let mut threads = Vec::with_capacity(8);
    for _ in 0..8 {
        let b = budget_b.clone();
        let bar = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            bar.wait();
            admit_owner_on(desc, &b, "untracked")
                .expect("concurrent deduplicated admission must succeed at 1x cap")
                .expect("untracked chargeable must return a lease handle")
        }));
    }
    let mut handles: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(budget_b.report().reserved_bytes, 128);
    assert_eq!(budget_b.report().peak_reserved_bytes, 128);
    assert_eq!(budget_b.report().refusal_count, 0);

    // Repeated admission on same ledger still deduplicates.
    let extra = admit_owner_on(desc, &budget_b, "untracked_again")
        .unwrap()
        .unwrap();
    assert_eq!(budget_b.report().reserved_bytes, 128);
    drop(extra);

    // Dropping all but the last handle keeps the 128-byte lease alive.
    let last = handles.pop().unwrap();
    drop(handles);
    assert_eq!(budget_b.report().reserved_bytes, 128);

    drop(last);
    assert_ar7_reclaimed(&budget_b, 128);
}

#[test]
fn cross_ledger_a_to_b_charges_once_and_refunds_b_while_a_stays_live() {
    let budget_a = ar7_capped_budget_with_quantum(256, 64);
    let budget_b = ar7_capped_budget_with_quantum(128, 64); // fits 1x only!

    let res_a = budget_a.try_reserve(128, "origin_a").unwrap();
    let owner_a = TrackedHandle::try_new(vec![7u8; 128], res_a, 128, "owner_a").unwrap();
    assert_eq!(budget_a.report().reserved_bytes, 128);

    let mut bag1 = LeaseBag::empty();
    owner_a.admit_on(&budget_b, &mut bag1, "view1").unwrap();
    // Re-admitting same owner into same bag is a deduplicated no-op.
    owner_a.admit_on(&budget_b, &mut bag1, "view1_dup").unwrap();
    let bag1_clone = bag1.clone();

    let bag2 = LeaseBag::admit_owners(
        [owner_a.descriptor(), owner_a.descriptor()],
        &budget_b,
        "view2",
    )
    .unwrap();

    assert_eq!(bag1.len(), 1);
    assert_eq!(bag2.len(), 1);
    assert_eq!(budget_a.report().reserved_bytes, 128);
    assert_eq!(budget_b.report().reserved_bytes, 128);

    drop(bag1);
    drop(bag1_clone);
    assert_eq!(budget_b.report().reserved_bytes, 128);

    drop(bag2);
    assert_ar7_reclaimed(&budget_b, 128);
    // Originating ledger A remains live while owner_a is still alive.
    assert_eq!(budget_a.report().reserved_bytes, 128);

    drop(owner_a);
    assert_ar7_reclaimed(&budget_a, 128);
}

#[test]
fn deterministic_last_drop_reacquire_race_at_one_lease_cap() {
    let budget = ar7_capped_budget_with_quantum(128, 64);
    let desc = OwnerDescriptor {
        owner_id: OwnerId::from_raw(777),
        ledger_id: None,
        chargeable_bytes: 128,
        excluded: false,
    };

    for iter in 0..160 {
        let initial = admit_owner_on(desc, &budget, "seed").unwrap().unwrap();
        assert_eq!(budget.report().reserved_bytes, 128);

        let barrier = Arc::new(Barrier::new(3));

        let b_drop = Arc::clone(&barrier);
        let dropper = std::thread::spawn(move || {
            b_drop.wait();
            drop(initial);
        });

        let b_acq = Arc::clone(&barrier);
        let budget_acq = budget.clone();
        let acquirer = std::thread::spawn(move || {
            b_acq.wait();
            admit_owner_on(desc, &budget_acq, "reacquire_t2")
                .unwrap_or_else(|err| {
                    panic!("spurious cap refusal on iter {iter} in t2: {err}")
                })
                .unwrap()
        });

        barrier.wait();
        let main_handle = admit_owner_on(desc, &budget, "reacquire_main")
            .unwrap_or_else(|err| panic!("spurious cap refusal on iter {iter} in main: {err}"))
            .unwrap();

        dropper.join().unwrap();
        let t2_handle = acquirer.join().unwrap();

        assert_eq!(budget.report().reserved_bytes, 128);
        drop(main_handle);
        drop(t2_handle);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    assert_eq!(budget.report().refusal_count, 0);
    assert_ar7_reclaimed(&budget, 128);
}

#[test]
fn identity_keyed_owner_id_lease_id_cleanup_prevents_stale_removal() {
    let budget = ar7_capped_budget_with_quantum(128, 64);
    let desc = OwnerDescriptor {
        owner_id: OwnerId::from_raw(99),
        ledger_id: None,
        chargeable_bytes: 64,
        excluded: false,
    };

    // Sequential cycle: drop old lease, reacquire new lease on same owner_id, dedup, drop.
    let l1 = admit_owner_on(desc, &budget, "c1").unwrap().unwrap();
    assert_eq!(budget.report().reserved_bytes, 64);
    drop(l1);
    assert_eq!(budget.report().reserved_bytes, 0);

    let l2 = admit_owner_on(desc, &budget, "c2").unwrap().unwrap();
    let l2_dup = admit_owner_on(desc, &budget, "c2_dup").unwrap().unwrap();
    assert_eq!(budget.report().reserved_bytes, 64);
    drop(l2);
    assert_eq!(budget.report().reserved_bytes, 64);
    let l2_dup2 = admit_owner_on(desc, &budget, "c2_dup2").unwrap().unwrap();
    assert_eq!(budget.report().reserved_bytes, 64);
    drop(l2_dup);
    drop(l2_dup2);
    assert_eq!(budget.report().reserved_bytes, 0);

    // Concurrent churn on the exact same owner_id at a one-lease cap (64 B).
    let tight = ar7_capped_budget_with_quantum(64, 64);
    let barrier = Arc::new(Barrier::new(4));
    let mut threads = Vec::with_capacity(4);
    for _ in 0..4 {
        let b = tight.clone();
        let bar = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            bar.wait();
            for _ in 0..64 {
                let h = admit_owner_on(desc, &b, "churn")
                    .expect("must not spuriously refuse on same owner_id at 1-lease cap")
                    .unwrap();
                let h2 = h.clone();
                drop(h);
                drop(h2);
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(tight.report().refusal_count, 0);
    assert_ar7_reclaimed(&tight, 64);
}

#[test]
fn opposite_order_multi_owner_and_multi_ledger_admission_never_deadlocks() {
    // 1. LeaseBag::admit_owners with opposite-order input slices.
    let budget = ar7_capped_budget_with_quantum(4096, 64);
    let forward: Vec<OwnerDescriptor> = (1u64..=8)
        .map(|id| OwnerDescriptor {
            owner_id: OwnerId::from_raw(id),
            ledger_id: None,
            chargeable_bytes: 64,
            excluded: false,
        })
        .collect();
    let reverse: Vec<OwnerDescriptor> = forward.iter().copied().rev().collect();

    for _ in 0..64 {
        let barrier = Arc::new(Barrier::new(2));
        let b1 = budget.clone();
        let f1 = forward.clone();
        let bar1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            bar1.wait();
            LeaseBag::admit_owners(f1, &b1, "fwd").unwrap()
        });

        let b2 = budget.clone();
        let r2 = reverse.clone();
        let bar2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            bar2.wait();
            LeaseBag::admit_owners(r2, &b2, "rev").unwrap()
        });

        let bag1 = t1.join().unwrap();
        let bag2 = t2.join().unwrap();
        assert_eq!((bag1.len(), bag2.len()), (8, 8));
        assert_eq!(budget.report().reserved_bytes, 512);
        drop(bag1);
        drop(bag2);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 2. LeaseBag::admit_multi_ledger across 4 budgets x 4 owners in opposite orders.
    let budgets: Vec<_> = (0..4)
        .map(|_| ar7_capped_budget_with_quantum(1024, 64))
        .collect();
    let owners: Vec<_> = (100u64..104)
        .map(|id| OwnerDescriptor {
            owner_id: OwnerId::from_raw(id),
            ledger_id: None,
            chargeable_bytes: 64,
            excluded: false,
        })
        .collect();

    let mut pairs = Vec::with_capacity(16);
    for b in &budgets {
        for &o in &owners {
            pairs.push((b.clone(), o));
        }
    }
    let rev_pairs: Vec<_> = pairs.iter().rev().cloned().collect();

    for _ in 0..64 {
        let barrier = Arc::new(Barrier::new(2));
        let mut p1 = pairs.clone();
        let bar1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            bar1.wait();
            LeaseBag::admit_multi_ledger(&mut p1, "multi_fwd").unwrap()
        });

        let mut p2 = rev_pairs.clone();
        let bar2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            bar2.wait();
            LeaseBag::admit_multi_ledger(&mut p2, "multi_rev").unwrap()
        });

        let bag1 = t1.join().unwrap();
        let bag2 = t2.join().unwrap();
        assert_eq!((bag1.len(), bag2.len()), (16, 16));
        for b in &budgets {
            assert_eq!(b.report().reserved_bytes, 256);
        }
        drop(bag1);
        drop(bag2);
        for b in &budgets {
            assert_eq!(b.report().reserved_bytes, 0);
        }
    }
}

#[test]
fn rollback_after_first_owner_keeps_peer_lease_intact_and_frees_sole_lease() {
    let budget = ar7_capped_budget_with_quantum(128, 64);
    let owner1 = OwnerDescriptor {
        owner_id: OwnerId::from_raw(10),
        ledger_id: None,
        chargeable_bytes: 64,
        excluded: false,
    };
    let owner2 = OwnerDescriptor {
        owner_id: OwnerId::from_raw(20),
        ledger_id: None,
        chargeable_bytes: 128,
        excluded: false,
    };

    // Peer holds owner1; T1 tries [owner1, owner2] and fails on owner2.
    let peer = LeaseBag::admit_owners([owner1], &budget, "peer").unwrap();
    assert_eq!(budget.report().reserved_bytes, 64);

    let err = LeaseBag::admit_owners([owner1, owner2], &budget, "t1").unwrap_err();
    assert!(matches!(
        err,
        VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap
    ));
    // T1 rolled back its ref cleanly while peer's lease on owner1 stays live & intact.
    assert_eq!(budget.report().reserved_bytes, 64);
    let check_dedup = admit_owner_on(owner1, &budget, "check").unwrap().unwrap();
    assert_eq!(budget.report().reserved_bytes, 64);
    drop(check_dedup);

    // Dropping peer refunds owner1 to 0.
    drop(peer);
    assert_eq!(budget.report().reserved_bytes, 0);

    // Sole acquirer failing on owner2 rolls back owner1 completely to 0.
    assert!(LeaseBag::admit_owners([owner1, owner2], &budget, "sole").is_err());
    assert_eq!(budget.report().reserved_bytes, 0);

    // Multi-ledger rollback: budget1 succeeds, budget2 fails -> peer on budget1 stays live.
    let budget1 = ar7_capped_budget_with_quantum(128, 64);
    let budget2 = ar7_capped_budget_with_quantum(64, 64);
    let peer_b1 = LeaseBag::admit_owners([owner1], &budget1, "peer_b1").unwrap();
    let mut pairs = vec![(budget1.clone(), owner1), (budget2.clone(), owner2)];
    assert!(LeaseBag::admit_multi_ledger(&mut pairs, "multi_fail").is_err());
    assert_eq!(budget1.report().reserved_bytes, 64);
    assert_eq!(budget2.report().reserved_bytes, 0);
    drop(peer_b1);
    assert_eq!(budget1.report().reserved_bytes, 0);
}

#[test]
fn dead_ephemeral_ledgers_prune_via_prune_dead_and_merge_from() {
    let live_budget = ar7_capped_budget_with_quantum(1024, 64);
    let other_live = ar7_capped_budget_with_quantum(1024, 64);
    let owner = OwnerDescriptor {
        owner_id: OwnerId::from_raw(500),
        ledger_id: None,
        chargeable_bytes: 64,
        excluded: false,
    };

    let mut live_bag = LeaseBag::admit_owners([owner], &live_budget, "live").unwrap();
    assert_eq!(live_bag.len(), 1);
    assert!(live_bag.as_slice()[0].is_ledger_live());

    // Ephemeral budget drops -> is_ledger_live() flips to false immediately.
    let ephemeral = ar7_capped_budget_with_quantum(1024, 64);
    let mut eph_bag = LeaseBag::admit_owners([owner], &ephemeral, "eph").unwrap();
    assert_eq!(eph_bag.len(), 1);
    assert!(eph_bag.as_slice()[0].is_ledger_live());
    drop(ephemeral);
    assert!(!eph_bag.as_slice()[0].is_ledger_live());

    // merge_from prunes dead ephemeral entries instead of retaining them.
    live_bag.merge_from(&eph_bag).unwrap();
    assert_eq!(live_bag.len(), 1);
    assert_eq!(live_bag.as_slice()[0].ledger_id(), live_budget.ledger_id());

    // prune_dead empties a bag containing only dead leases.
    eph_bag.prune_dead().unwrap();
    assert!(eph_bag.is_empty());

    // Repeated ephemeral merges never accumulate dead entries.
    for _ in 0..32 {
        let tmp = ar7_capped_budget_with_quantum(1024, 64);
        let tmp_bag = LeaseBag::admit_owners([owner], &tmp, "tmp").unwrap();
        drop(tmp);
        assert!(!tmp_bag.as_slice()[0].is_ledger_live());
        live_bag.merge_from(&tmp_bag).unwrap();
        assert_eq!(live_bag.len(), 1);
    }

    // replace_for_ledger and retain_other_ledgers preserve live foreign leases.
    let other_bag = LeaseBag::admit_owners([owner], &other_live, "other").unwrap();
    live_bag.merge_from(&other_bag).unwrap();
    assert_eq!(live_bag.len(), 2);

    let retained = live_bag.retain_other_ledgers(live_budget.ledger_id()).unwrap();
    assert_eq!(retained.len(), 1);
    assert_eq!(retained.as_slice()[0].ledger_id(), other_live.ledger_id());

    live_bag
        .replace_for_ledger(live_budget.ledger_id(), LeaseBag::empty())
        .unwrap();
    assert_eq!(live_bag.len(), 1);
    assert_eq!(live_bag.as_slice()[0].ledger_id(), other_live.ledger_id());
    assert_ar7_reclaimed(&live_budget, 64);

    drop(retained);
    drop(other_bag);
    drop(live_bag);
    assert_ar7_reclaimed(&other_live, 64);
}

#[test]
fn multithreaded_property_test_preserves_ledger_invariants() {
    for (cap, quantum) in [
        (256u64, 1u64),
        (512, 64),
        (1000, 64),
        (4096, 256),
        (128, 256), // quantum > cap clamps cleanly to cap
    ] {
        let budget = ar7_capped_budget_with_quantum(cap, quantum);
        let origin = ar7_tracked_budget();
        let origin_holds: Vec<MemoryHold> = [16u64, 48, 96, 160]
            .into_iter()
            .map(|sz| origin.try_reserve(u128::from(sz), "prop_origin").unwrap().into_hold().unwrap())
            .collect();
        let owners: Arc<Vec<OwnerDescriptor>> = Arc::new(
            [16u64, 48, 96, 160]
                .into_iter()
                .enumerate()
                .map(|(idx, sz)| OwnerDescriptor {
                    owner_id: OwnerId::from_raw(10_000 + idx as u64),
                    ledger_id: Some(origin.ledger_id()),
                    chargeable_bytes: sz,
                    excluded: false,
                })
                .collect(),
        );

        let barrier = Arc::new(Barrier::new(6));
        let mut threads = Vec::with_capacity(6);
        for tid in 0..6u64 {
            let b = budget.clone();
            let o = Arc::clone(&owners);
            let bar = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                let mut state = 0x9E37_79B9_7F4A_7C15u64
                    ^ (tid + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let mut next = || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                };

                let mut res = b.try_reserve(0, "prop_worker").unwrap();
                let mut holds: Vec<MemoryHold> = Vec::new();
                let mut leases: Vec<LeaseBag> = Vec::new();

                bar.wait();
                for step in 0..64u64 {
                    let r = next();
                    match r % 8 {
                        0 => {
                            let delta = (r >> 8) % (cap + 64);
                            let _ = res.try_grow(u128::from(delta), "prop_grow");
                        }
                        1 => {
                            let target = (r >> 8) % (cap + 32);
                            let _ = res.try_resize(u128::from(target), "prop_resize");
                        }
                        2 => {
                            let amt = (r >> 8) % (res.logical_bytes() + 32);
                            res.shrink(amt);
                        }
                        3 => {
                            let logical = res.logical_bytes();
                            let carve_amt = if logical == 0 {
                                0
                            } else {
                                (r >> 8) % (logical + 1)
                            };
                            if let Ok(carved) = res.carve_retained(carve_amt, "prop_carve") {
                                if let Ok(h) = carved.into_hold() {
                                    holds.push(h);
                                }
                            }
                            if holds.len() > 3 {
                                let _ = holds.remove(0);
                            }
                        }
                        4 => {
                            let idx = (r as usize >> 8) % o.len();
                            if let Ok(bag) = LeaseBag::admit_owners([o[idx]], &b, "prop_lease") {
                                leases.push(bag);
                            }
                            if leases.len() > 3 {
                                leases.remove(0);
                            }
                        }
                        5 => {
                            let req = (r >> 8) % (cap + 64);
                            if let Ok(tmp) = b.try_reserve(u128::from(req), "prop_tmp") {
                                assert_ar7_cap_bounded(&b);
                                drop(tmp);
                            }
                        }
                        6 => {
                            if step % 4 == 0 {
                                b.reset_peak();
                            }
                            assert_ar7_cap_bounded(&b);
                        }
                        _ => {
                            res.free();
                            holds.clear();
                            leases.clear();
                        }
                    }
                    assert_ar7_cap_bounded(&b);
                }
                drop(leases);
                drop(holds);
                drop(res);
            }));
        }

        for t in threads {
            t.join().unwrap();
        }
        assert_ar7_cap_bounded(&budget);
        assert_eq!(
            budget.report().reserved_bytes,
            0,
            "cap={cap}, quantum={quantum}: leaked reserved bytes after all threads joined"
        );
        drop(origin_holds);
        assert_eq!(origin.report().reserved_bytes, 0);
    }
}

// ---------------------------------------------------------------------------
// §8.2(d) Spill bridge (`try_spill_budget` & `LentSpill`, AR7 §6.4)
// ---------------------------------------------------------------------------

#[test]
fn lent_spill_reuses_credit_at_exact_loan_cap_without_double_charging() {
    let budget = ar7_capped_budget_with_quantum(256, 64);
    let mut res = budget.try_reserve(256, "operator").unwrap();
    assert_eq!(budget.report().reserved_bytes, 256);

    let lent = res.try_lend_spill(256, "lent_spill").unwrap();
    assert_eq!(res.held_bytes(), 0);
    assert_eq!(lent.lent_bytes(), 256);
    assert_eq!(lent.in_use_bytes(), 0);
    assert_eq!(budget.report().reserved_bytes, 256);

    // Repeatedly acquire & release the entire 256-byte cap with zero extra headroom.
    for round in 0..10u64 {
        let mut vec = SpillVec::<u64>::try_with_capacity(32, lent.spill_budget()).unwrap();
        for i in 0..32u64 {
            vec.try_push(round * 100 + i).unwrap();
        }
        assert_eq!(lent.in_use_bytes(), 256);
        assert_eq!(budget.report().reserved_bytes, 256);
        assert_eq!(budget.report().peak_reserved_bytes, 256);

        // Exceeding the lent allowance fails cleanly with SpillExhausted.
        assert_eq!(
            SpillVec::<u8>::try_with_capacity(1, lent.spill_budget()).unwrap_err(),
            SpillExhausted
        );
        assert_eq!(lent.in_use_bytes(), 256);

        drop(vec);
        assert_eq!(lent.in_use_bytes(), 0);
        // Lent credit remains reserved on the ledger for the next cycle.
        assert_eq!(budget.report().reserved_bytes, 256);
    }

    // Wide u128 overflow (> u64::MAX bytes) refuses cleanly without corrupting state.
    assert_eq!(
        SpillVec::<u64>::try_with_capacity(usize::MAX, lent.spill_budget()).unwrap_err(),
        SpillExhausted
    );
    assert_eq!(lent.in_use_bytes(), 0);

    drop(lent);
    drop(res);
    assert_ar7_reclaimed(&budget, 256);
    assert_eq!(budget.report().refusal_count, 0);
}

#[test]
fn dynamic_spill_budget_grows_shrinks_rolls_back_and_rejects_u128_overflow() {
    let budget = ar7_capped_budget_with_quantum(256, 64);
    let spill = budget.try_spill_budget("dynamic_spill").unwrap();
    assert_eq!(budget.report().reserved_bytes, 0);

    let v1 = SpillVec::<u64>::try_with_capacity(8, &spill).unwrap(); // 64 B
    assert_eq!(budget.report().reserved_bytes, 64);
    assert_eq!(spill.report().live_bytes, 64);

    let v2 = SpillVec::<u64>::try_with_capacity(16, &spill).unwrap(); // 128 B -> 192 B
    assert_eq!(budget.report().reserved_bytes, 192);
    assert_eq!(spill.report().live_bytes, 192);

    // Over-cap growth fails and rolls back cleanly without changing reserved bytes.
    assert_eq!(
        SpillVec::<u64>::try_with_capacity(16, &spill).unwrap_err(),
        SpillExhausted
    );
    assert_eq!(budget.report().reserved_bytes, 192);
    assert_eq!(budget.report().refusal_count, 1);
    assert_eq!(spill.report().live_bytes, 192);

    // u128 overflow (> u64::MAX bytes) refuses cleanly.
    assert_eq!(
        SpillVec::<u64>::try_with_capacity(usize::MAX, &spill).unwrap_err(),
        SpillExhausted
    );
    assert_eq!(budget.report().reserved_bytes, 192);
    assert_eq!(spill.report().live_bytes, 192);

    drop(v2);
    assert_eq!(budget.report().reserved_bytes, 64);
    assert_eq!(spill.report().live_bytes, 64);

    drop(v1);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(spill.report().live_bytes, 0);
    drop(spill);
    assert_ar7_reclaimed(&budget, 192);

    // spill_refusal_error formats ExplicitCap vs HostCap properly.
    let err_cap = budget.spill_refusal_error("limbs");
    assert!(budget.is_explicit_cap_refusal(&err_cap));
    let tracked = ar7_tracked_budget();
    let err_host = tracked.spill_refusal_error("limbs");
    assert!(matches!(
        err_host,
        VolasError::Memory(f) if f.origin == MemoryRefusalOrigin::HostCap
    ));
}

#[test]
fn spill_bridge_injected_oom_and_unwind_safety() {
    let budget = ar7_capped_budget_with_quantum(512, 64);

    // 1. Injected OOM on try_spill_budget returns VolasError::Memory(Allocator) with 0 leak.
    let (dyn_oom, fired) = refuse_nth_allocation(1, || budget.try_spill_budget("dyn_oom"));
    assert!(fired);
    assert!(matches!(
        dyn_oom,
        Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
    ));
    assert_eq!(budget.report().reserved_bytes, 0);

    // 2. Injected OOM on both allocations inside try_lend_spill leaks zero reservation.
    for ordinal in [1usize, 2usize] {
        let mut res = budget.try_reserve(128, "lend_oom").unwrap();
        let (lent_oom, fired) =
            refuse_nth_allocation(ordinal, || res.try_lend_spill(128, "lend_oom"));
        assert!(fired, "expected OOM injection at ordinal {ordinal}");
        assert!(matches!(
            lent_oom,
            Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
        ));
        drop(res);
        assert_eq!(budget.report().reserved_bytes, 0);
    }

    // 3. Non-panicking release during stack unwind for both dynamic and lent spill budgets.
    let dyn_budget = ar7_capped_budget_with_quantum(512, 64);
    let dyn_spill = dyn_budget.try_spill_budget("unwind_dyn").unwrap();

    let lent_budget = ar7_capped_budget_with_quantum(256, 64);
    let mut lent_res = lent_budget.try_reserve(256, "unwind_lent").unwrap();
    let lent = lent_res.try_lend_spill(256, "unwind_lent").unwrap();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _v_dyn = SpillVec::<u64>::try_with_capacity(16, &dyn_spill).unwrap();
        let _v_lent = SpillVec::<u64>::try_with_capacity(16, lent.spill_budget()).unwrap();
        assert_eq!(dyn_budget.report().reserved_bytes, 128);
        assert_eq!(lent.in_use_bytes(), 128);
        panic!("simulated unwind");
    }));
    assert!(panicked.is_err());

    assert_eq!(dyn_budget.report().reserved_bytes, 0);
    assert_eq!(dyn_spill.report().live_bytes, 0);
    assert_eq!(lent.in_use_bytes(), 0);
    assert_eq!(lent.spill_budget().report().live_bytes, 0);

    // Reusable after unwind without poisoning or panicking.
    let reuse = SpillVec::<u64>::try_with_capacity(32, lent.spill_budget()).unwrap();
    assert_eq!(lent.in_use_bytes(), 256);
    drop(reuse);
    drop(lent);
    drop(lent_res);
    assert_ar7_reclaimed(&lent_budget, 256);
    assert_ar7_reclaimed(&dyn_budget, 128);
}

#[test]
fn admit_owner_on_lease_node_oom_refunds_reservation_and_ledger_refcount() {
    let budget = ar7_capped_budget_with_quantum(512, 64);
    // Warm up the registry table so the next LeaseNode-layout allocation is `try_box(LeaseNode)`.
    let warmup = OwnerDescriptor {
        owner_id: OwnerId::from_raw(9_001),
        ledger_id: None,
        chargeable_bytes: 64,
        excluded: false,
    };
    drop(admit_owner_on(warmup, &budget, "warmup").unwrap().unwrap());
    assert_eq!(budget.report().reserved_bytes, 0);

    let before_refs = budget.share().strong_count();
    let desc = OwnerDescriptor {
        owner_id: OwnerId::from_raw(9_002),
        ledger_id: None,
        chargeable_bytes: 128,
        excluded: false,
    };
    let (res, fired) = refuse_next_layout(
        std::mem::size_of::<super::super::lease::LeaseNode>(),
        std::mem::align_of::<super::super::lease::LeaseNode>(),
        || admit_owner_on(desc, &budget, "lease_node_oom"),
    );
    assert!(fired, "expected OOM refusal on LeaseNode allocation");
    assert!(matches!(
        res,
        Err(VolasError::Memory(f)) if f.origin == MemoryRefusalOrigin::Allocator
    ));
    assert_eq!(budget.report().reserved_bytes, 0, "LeaseNode OOM must leak 0 reserved bytes");
    assert_eq!(
        budget.share().strong_count(),
        before_refs,
        "LeaseNode OOM must leak 0 LedgerInner refcount"
    );

    let lease = admit_owner_on(desc, &budget, "after_oom").unwrap().unwrap();
    assert_eq!(budget.report().reserved_bytes, 128);
    drop(lease);
    assert_eq!(budget.report().reserved_bytes, 0);
    assert_eq!(budget.share().strong_count(), before_refs);
}

#[test]
fn monotonic_owner_id_never_aliases_after_carrier_drop_and_realloc() {
    let origin = ar7_tracked_budget();
    let serving = ar7_capped_budget_with_quantum(4096, 64);

    let mut res1 = origin.try_reserve(0, "b1").unwrap();
    let mut v1 = crate::budget::try_alloc_exact_vec::<i64>(16, &mut res1, "b1").unwrap();
    v1.extend(0..16i64);
    let b1 = crate::Buffer::try_from_vec_with_reservation(v1, res1).unwrap();
    let desc1 = b1.owner_descriptor().unwrap();
    let lease1 = admit_owner_on(desc1, &serving, "lease1").unwrap().unwrap();
    assert_eq!(serving.report().reserved_bytes, 128);

    // Drop carrier `b1` while `lease1` stays live on `serving`.
    drop(b1);
    assert_eq!(serving.report().reserved_bytes, 128);

    // Allocate a new identically-sized carrier `b2` that may recycle `b1`'s heap slot.
    let mut res2 = origin.try_reserve(0, "b2").unwrap();
    let mut v2 = crate::budget::try_alloc_exact_vec::<i64>(16, &mut res2, "b2").unwrap();
    v2.extend(16..32i64);
    let b2 = crate::Buffer::try_from_vec_with_reservation(v2, res2).unwrap();
    let desc2 = b2.owner_descriptor().unwrap();
    assert_ne!(
        desc1.owner_id, desc2.owner_id,
        "monotonic OwnerId must stay distinct even across heap address recycling"
    );

    let lease2 = admit_owner_on(desc2, &serving, "lease2").unwrap().unwrap();
    assert_eq!(serving.report().reserved_bytes, 256);

    drop(lease1);
    assert_eq!(serving.report().reserved_bytes, 128);
    drop(lease2);
    assert_ar7_reclaimed(&serving, 256);
    drop(b2);
    assert_eq!(origin.report().reserved_bytes, 0);
}
