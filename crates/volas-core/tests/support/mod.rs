#![allow(dead_code)]

use volas_core::{BudgetLedgerHandle, MemoryBudget, Result};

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

pub fn assert_exact_cap_boundary<T>(op: impl Fn(&mut MemoryBudget) -> Result<T>) {
    let (track_h, mut track_budget) = tracked_budget();
    let result = op(&mut track_budget).expect("operation must succeed on tracked budget");
    let peak = track_h.report().peak_committed_bytes;
    drop(result);
    assert_reclaimed(&track_h, peak);

    let peak_u64 = u64::try_from(peak).expect("measured peak fits in u64");
    let (exact_h, mut exact_budget) = capped_budget(peak_u64);
    let exact_res = op(&mut exact_budget)
        .unwrap_or_else(|err| panic!("operation must succeed at exact peak cap {peak}: {err}"));
    drop(exact_res);
    assert_reclaimed(&exact_h, peak);

    if peak_u64 > 0 {
        let (tight_h, mut tight_budget) = capped_budget(peak_u64 - 1);
        let err = match op(&mut tight_budget) {
            Ok(_) => panic!("operation must refuse at cap {} (peak - 1)", peak_u64 - 1),
            Err(err) => err,
        };
        assert!(
            tight_h.is_explicit_cap_refusal(&err),
            "expected explicit cap refusal at cap {}, got: {err:?}",
            peak_u64 - 1
        );
        assert_eq!(
            tight_h.committed(),
            0,
            "refused operation at cap {} must roll back to 0 committed bytes",
            peak_u64 - 1
        );
    }
}
