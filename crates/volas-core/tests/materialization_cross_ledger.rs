use volas_core::budget::{try_alloc_exact_vec, LeaseBag, TrackedHandle};
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};

#[test]
fn cross_ledger_admission_preserves_each_ledgers_bookkeeping_and_refunds_independently() {
    let source = MemoryBudget::tracked_with_quantum(1);
    let owner = {
        let mut res = source.try_reserve(0, "shared payload").unwrap();
        let vec = try_alloc_exact_vec::<u8>(256, &mut res, "shared payload").unwrap();
        TrackedHandle::try_new(vec, res, 256, "shared payload").unwrap()
    };

    // weaken-guard: allow AR7-19 M20 excludes lease bookkeeping from ledger cap; exact 256B payload charged
    let budget_a = MemoryBudget::tracked_with_quantum(1);
    let mut lease_a = LeaseBag::empty();
    owner.admit_on(&budget_a, &mut lease_a, "serving a").unwrap();
    let committed_a = budget_a.report().reserved_bytes;
    assert_eq!(committed_a, 256);

    // Admitting the same owner on ledger B must not reduce ledger A's reserved bytes,
    // and ledger B must carry the exact same debit as ledger A.
    let budget_b = MemoryBudget::tracked_with_quantum(1);
    let mut lease_b = LeaseBag::empty();
    owner.admit_on(&budget_b, &mut lease_b, "serving b").unwrap();
    assert_eq!(
        budget_a.report().reserved_bytes,
        committed_a,
        "admitting on ledger B must not drop ledger A's debit"
    );
    assert_eq!(
        budget_b.report().reserved_bytes,
        committed_a,
        "ledger B must carry its own identical debit"
    );

    // Admitting on a third ledger C must leave both A and B unchanged.
    let budget_c = MemoryBudget::tracked_with_quantum(1);
    let mut lease_c = LeaseBag::empty();
    owner.admit_on(&budget_c, &mut lease_c, "serving c").unwrap();
    assert_eq!(budget_a.report().reserved_bytes, committed_a);
    assert_eq!(budget_b.report().reserved_bytes, committed_a);
    assert_eq!(budget_c.report().reserved_bytes, committed_a);

    // A failed admission on a tight ledger D must roll back D without perturbing A, B, or C.
    let budget_d = MemoryBudget::with_cap_and_quantum(128, 1);
    let mut lease_d = LeaseBag::empty();
    assert!(matches!(
        owner.admit_on(&budget_d, &mut lease_d, "serving d"),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget_d.report().reserved_bytes, 0);
    assert!(budget_d.report().refusal_count >= 1);
    assert_eq!(budget_a.report().reserved_bytes, committed_a);
    assert_eq!(budget_b.report().reserved_bytes, committed_a);
    assert_eq!(budget_c.report().reserved_bytes, committed_a);

    // Dropping B's lease refunds only B.
    drop(lease_b);
    assert_eq!(budget_b.report().reserved_bytes, 0);
    assert_eq!(budget_a.report().reserved_bytes, committed_a);
    assert_eq!(budget_c.report().reserved_bytes, committed_a);

    // Dropping A's lease refunds only A, leaving C's reserved bytes intact.
    drop(lease_a);
    assert_eq!(budget_a.report().reserved_bytes, 0);
    assert_eq!(budget_c.report().reserved_bytes, committed_a);

    // Dropping everything returns all ledgers to 0.
    drop(lease_c);
    assert_eq!(budget_c.report().reserved_bytes, 0);
    drop(owner);
    assert_eq!(source.report().reserved_bytes, 0);
}

#[test]
fn cross_ledger_untracked_frame_admission_is_symmetric_and_isolated() {
    let index = Index::new(
        Some("t".into()),
        IndexKind::Datetime(vec![0, 60_000_000_000].into(), Tz::Utc),
    )
    .unwrap();
    let frame = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec!["a".repeat(256), "b".repeat(256)])],
        Some(index),
    )
    .unwrap();

    let mut owners = Vec::new();
    frame.collect_owners(&mut owners).unwrap();

    let budget_a = MemoryBudget::tracked_with_quantum(1);
    let lease_a = LeaseBag::admit_owners(owners.iter().copied(), &budget_a, "serving a").unwrap();
    let baseline_a = budget_a.report().reserved_bytes;
    assert!(baseline_a > 512);

    // Admitting the same untracked frame on ledger B must leave ledger A unchanged
    // and charge ledger B the exact same amount.
    let budget_b = MemoryBudget::tracked_with_quantum(1);
    let lease_b = LeaseBag::admit_owners(owners, &budget_b, "serving b").unwrap();
    assert_eq!(budget_a.report().reserved_bytes, baseline_a);
    assert_eq!(budget_b.report().reserved_bytes, baseline_a);

    // Dropping B's lease refunds only B; dropping A's lease and frame returns both to 0.
    drop(lease_b);
    assert_eq!(budget_b.report().reserved_bytes, 0);
    assert_eq!(budget_a.report().reserved_bytes, baseline_a);

    drop(lease_a);
    assert_eq!(budget_a.report().reserved_bytes, 0);
    drop(frame);
    assert_eq!(budget_a.report().reserved_bytes, 0);
    assert_eq!(budget_b.report().reserved_bytes, 0);
}
