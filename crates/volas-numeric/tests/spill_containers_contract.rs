//! Public contract tests for `SpillBudget::report`, `SpillVec`, `SpillDeque`,
//! and budgeted `SlidingWideSum::try_new`.

use volas_numeric::window::{SlidingWideSum, WideWindowError};
use volas_numeric::{SpillBudget, SpillDeque, SpillExhausted, SpillReport, SpillVec, Wide};

#[test]
fn sliding_wide_sum_try_new_refuses_over_budget_and_leaves_zero_live_bytes() {
    let window = 16;
    let compact = SlidingWideSum::compact_storage(window).expect("valid compact storage");
    let max_storage = SlidingWideSum::max_storage(window).expect("valid max storage");

    // Zero budget must refuse and leave live_bytes at 0 with refusal_count recorded.
    let zero = SpillBudget::new(0);
    assert!(matches!(
        SlidingWideSum::try_new(window, compact, &zero),
        Err(WideWindowError::Memory)
    ));
    let report = zero.report();
    assert_eq!(report.live_bytes, 0);
    assert_eq!(report.peak_bytes, 0);
    assert!(report.refusal_count >= 1);

    // Budget smaller than compact storage must refuse after rolling back any partial allocation.
    let too_small = SpillBudget::new((compact - 1) as u128);
    assert!(matches!(
        SlidingWideSum::try_new(window, compact, &too_small),
        Err(WideWindowError::Memory)
    ));
    assert_eq!(too_small.report().live_bytes, 0);
    assert!(too_small.report().refusal_count >= 1);

    // Budget smaller than max_storage when max_storage is requested must roll back values & sum.
    let partial = SpillBudget::new((compact + 1) as u128);
    assert!(matches!(
        SlidingWideSum::try_new(window, max_storage, &partial),
        Err(WideWindowError::Memory)
    ));
    assert_eq!(partial.report().live_bytes, 0);
    assert!(partial.report().refusal_count >= 1);

    // Sufficient budget succeeds, charges live_bytes, and returns to 0 on drop.
    let ample = SpillBudget::new(1 << 24);
    {
        let mut ring = SlidingWideSum::try_new(window, compact, &ample).expect("fits ample budget");
        assert!(ample.report().live_bytes >= compact as u128);
        assert_eq!(ample.report().refusal_count, 0);
        ring.try_push(Wide::of(1.5)).unwrap();
        ring.try_push(Wide::of(2.5)).unwrap();
        assert_eq!(ring.mean().value(), 2.0);
    }
    let after = ample.report();
    assert_eq!(after.live_bytes, 0);
    assert!(after.peak_bytes >= compact as u128);
    assert_eq!(after.refusal_count, 0);
}

#[test]
fn spill_vec_growth_and_reserve_failure_roll_back_cleanly() {
    let tight = SpillBudget::new(32);
    let mut vec = SpillVec::<u64>::try_with_capacity(4, &tight).expect("4 u64s fit in 32 bytes");
    for i in 0..4_u64 {
        vec.try_push(i + 10).unwrap();
    }
    assert_eq!(vec.len(), 4);
    assert!(!vec.is_empty());
    assert_eq!(vec.as_slice(), &[10, 11, 12, 13]);
    let before: SpillReport = tight.report();
    assert!(before.live_bytes > 0);
    assert_eq!(before.refusal_count, 0);

    // Pushing past capacity must fail without mutating elements or leaking bytes.
    assert_eq!(vec.try_push(99), Err(SpillExhausted));
    assert_eq!(vec.as_slice(), &[10, 11, 12, 13]);
    assert_eq!(tight.report().live_bytes, before.live_bytes);
    assert_eq!(tight.report().refusal_count, 1);

    // Reserving past budget must also fail cleanly and preserve slice contents.
    assert_eq!(vec.try_reserve_exact(1), Err(SpillExhausted));
    assert_eq!(vec.as_slice(), &[10, 11, 12, 13]);
    assert_eq!(tight.report().live_bytes, before.live_bytes);
    assert_eq!(tight.report().refusal_count, 2);

    // Mutating through as_mut_slice works in place without allocating.
    vec.as_mut_slice()[0] = 42;
    assert_eq!(vec.as_slice(), &[42, 11, 12, 13]);

    drop(vec);
    assert_eq!(tight.report().live_bytes, 0);
    tight.reset_peak();
    assert_eq!(tight.report().peak_bytes, 0);
}

#[test]
fn spill_deque_growth_failure_rolls_back_cleanly() {
    // Allow enough bytes for an initial 4-element deque, but not enough to double it.
    let initial_bytes = SpillDeque::<u64>::capacity_bytes(4) as u128;

    let tight = SpillBudget::new(initial_bytes);
    let mut deque = SpillDeque::<u64>::try_with_capacity(4, &tight).unwrap();
    assert!(deque.is_empty());
    assert_eq!(deque.front(), None);
    assert_eq!(deque.back(), None);

    // Fill to current capacity until the next push would require growth.
    let mut pushed = 0_u64;
    while deque.try_push_back(pushed).is_ok() {
        pushed += 1;
        assert!(pushed <= 16, "tight budget must eventually refuse growth");
    }
    let live_after_refusal = tight.report().live_bytes;
    assert_eq!(live_after_refusal, initial_bytes);
    assert_eq!(tight.report().refusal_count, 1);
    assert_eq!(deque.len(), pushed as usize);
    assert_eq!(deque.front(), Some(&0));
    assert_eq!(deque.back(), Some(&(pushed - 1)));

    // Existing elements are still intact in FIFO order.
    for expected in 0..pushed {
        assert_eq!(deque.pop_front(), Some(expected));
    }
    assert!(deque.is_empty());
    assert_eq!(deque.pop_front(), None);

    drop(deque);
    assert_eq!(tight.report().live_bytes, 0);
}

#[test]
fn spill_deque_refuses_below_published_capacity_and_accounts_within_cap() {
    // VecDeque rounds capacity 5 up to 8 u64s (64 B).
    assert_eq!(SpillDeque::<u64>::capacity_bytes(5), 64);
    let required = SpillDeque::<u64>::capacity_bytes(5) as u128;

    // One byte below the published capacity cost must be refused before allocating.
    let tight = SpillBudget::new(required - 1);
    assert_eq!(
        SpillDeque::<u64>::try_with_capacity(5, &tight).unwrap_err(),
        SpillExhausted
    );
    let report = tight.report();
    assert_eq!(report.live_bytes, 0);
    assert_eq!(report.peak_bytes, 0);
    assert_eq!(report.refusal_count, 1);

    // At the published capacity cost, allocation succeeds, holds 5 items without growing,
    // matches stdlib VecDeque's exact capacity, and returns live_bytes to 0 on drop.
    let exact = SpillBudget::new(required);
    let mut deque = SpillDeque::<u64>::try_with_capacity(5, &exact).unwrap();
    for v in 0..5_u64 {
        deque.try_push_back(v).unwrap();
    }
    let mut std_deque = std::collections::VecDeque::<u64>::new();
    std_deque.reserve_exact(5);
    let expected_live = (std_deque.capacity() * std::mem::size_of::<u64>()) as u128;
    let live = exact.report();
    assert_eq!(live.live_bytes, expected_live);
    assert_eq!(live.peak_bytes, 64);
    assert_eq!(live.refusal_count, 0);
    drop(deque);
    assert_eq!(exact.report().live_bytes, 0);
}
