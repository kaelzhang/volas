use volas_core::{BudgetLedgerHandle, Column, DataFrame, Index, IndexKind, MemoryBudget, Tz, VolasError};

#[test]
fn cross_ledger_admission_preserves_each_ledgers_bookkeeping_and_refunds_independently() {
    let mut source = MemoryBudget::tracked();
    let owner = {
        let mut scope = source.scope();
        let vec = scope.sink("shared payload").vec::<u8>(256).unwrap();
        scope.commit();
        vec.into_parts().1
    };

    let handle_a = BudgetLedgerHandle::tracked();
    let mut budget_a = handle_a.open_budget();
    let lease_a = {
        let mut scope = budget_a.scope();
        owner.admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    let committed_a = handle_a.committed();
    assert!(committed_a > 256);

    // Admitting the same owner on ledger B must not reduce ledger A's committed bytes,
    // and ledger B must carry the exact same bookkeeping debit as ledger A.
    let handle_b = BudgetLedgerHandle::tracked();
    let mut budget_b = handle_b.open_budget();
    let lease_b = {
        let mut scope = budget_b.scope();
        owner.admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    assert_eq!(
        handle_a.committed(),
        committed_a,
        "admitting on ledger B must not drop ledger A's bookkeeping debit"
    );
    assert_eq!(
        handle_b.committed(),
        committed_a,
        "ledger B must carry its own identical bookkeeping debit"
    );

    // Admitting on a third ledger C must leave both A and B unchanged.
    let handle_c = BudgetLedgerHandle::tracked();
    let mut budget_c = handle_c.open_budget();
    let lease_c = {
        let mut scope = budget_c.scope();
        owner.admit_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    assert_eq!(handle_a.committed(), committed_a);
    assert_eq!(handle_b.committed(), committed_a);
    assert_eq!(handle_c.committed(), committed_a);

    // A failed admission on a tight ledger D must roll back D without perturbing A, B, or C.
    let handle_d = BudgetLedgerHandle::with_cap(128);
    let mut budget_d = handle_d.open_budget();
    {
        let mut scope = budget_d.scope();
        assert!(matches!(owner.admit_in(&mut scope), Err(VolasError::Memory(_))));
    }
    assert_eq!(handle_d.committed(), 0);
    assert_eq!(handle_a.committed(), committed_a);
    assert_eq!(handle_b.committed(), committed_a);
    assert_eq!(handle_c.committed(), committed_a);

    // Dropping B's lease refunds only B.
    drop(lease_b);
    assert_eq!(handle_b.committed(), 0);
    assert_eq!(handle_a.committed(), committed_a);
    assert_eq!(handle_c.committed(), committed_a);

    // Dropping A's lease (the ledger that initialized Admissions) refunds only A,
    // leaving C's committed bytes intact.
    drop(lease_a);
    assert_eq!(handle_a.committed(), 0);
    assert_eq!(handle_c.committed(), committed_a);

    // Dropping everything returns all ledgers to 0.
    drop(lease_c);
    assert_eq!(handle_c.committed(), 0);
    drop(owner);
    assert_eq!(source.ledger().committed(), 0);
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

    let handle_a = BudgetLedgerHandle::tracked();
    let mut budget_a = handle_a.open_budget();
    let lease_a = {
        let mut scope = budget_a.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    let baseline_a = handle_a.committed();
    assert!(baseline_a > 512);

    // Admitting the same untracked frame (owners with original == None) on ledger B
    // must leave ledger A unchanged and charge ledger B the exact same amount.
    let handle_b = BudgetLedgerHandle::tracked();
    let mut budget_b = handle_b.open_budget();
    let lease_b = {
        let mut scope = budget_b.scope();
        frame.admit_storage_in(&mut scope).unwrap();
        scope.commit_leased().unwrap()
    };
    assert_eq!(handle_a.committed(), baseline_a);
    assert_eq!(handle_b.committed(), baseline_a);

    // Dropping B's lease refunds only B; dropping A's lease and frame returns both to 0.
    drop(lease_b);
    assert_eq!(handle_b.committed(), 0);
    assert_eq!(handle_a.committed(), baseline_a);

    drop(lease_a);
    assert_eq!(handle_a.committed(), 0);
    drop(frame);
    assert_eq!(handle_a.committed(), 0);
    assert_eq!(handle_b.committed(), 0);
}
