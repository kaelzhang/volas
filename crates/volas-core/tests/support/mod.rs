#![allow(dead_code, unused_imports)]

pub use volas_core::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed, measure, measure_peak, refuse_nth_allocation, CountingAllocator,
};

pub fn tracked_budget() -> volas_core::MemoryBudget {
    volas_core::MemoryBudget::tracked_with_quantum(1)
}

pub fn capped_budget(cap: u64) -> volas_core::MemoryBudget {
    volas_core::MemoryBudget::with_cap_and_quantum(cap, 1)
}

pub fn assert_reclaimed(budget: &volas_core::MemoryBudget) {
    assert_eq!(budget.report().reserved_bytes, 0);
}
