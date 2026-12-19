#![allow(dead_code)]

use volas_core::{BudgetLedgerHandle, MemoryBudget};

pub fn tracked_budget() -> (BudgetLedgerHandle, MemoryBudget) {
    let handle = BudgetLedgerHandle::tracked();
    let budget = handle.open_budget();
    (handle, budget)
}

pub fn capped_budget(max_bytes: u64) -> (BudgetLedgerHandle, MemoryBudget) {
    let handle = BudgetLedgerHandle::with_cap(max_bytes);
    let budget = handle.open_budget();
    (handle, budget)
}

pub fn unbounded_budget() -> MemoryBudget {
    MemoryBudget::unbounded()
}

pub fn assert_reclaimed(handle: &BudgetLedgerHandle, min_peak: u128) {
    let report = handle.report();
    assert_eq!(
        report.committed_bytes, 0,
        "expected all committed bytes to be reclaimed, still live: {}",
        report.committed_bytes
    );
    assert!(
        report.peak_committed_bytes >= min_peak,
        "expected peak committed bytes >= {min_peak}, observed {}",
        report.peak_committed_bytes
    );
}
