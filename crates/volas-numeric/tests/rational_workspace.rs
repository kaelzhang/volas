use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{FixedWide, Wide};
use volas_numeric::window::SlidingQuotientSum;
use volas_numeric::{SpillAccount, SpillAccountHandle, SpillBudget, SpillExhausted};

#[path = "support/spill_account.rs"]
mod spill_account;
use spill_account::allowance;

thread_local! {
    static USAGE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static REFUSE_NEXT: Cell<bool> = const { Cell::new(false) };
}

struct MeasuringAllocator;

#[global_allocator]
static ALLOCATOR: MeasuringAllocator = MeasuringAllocator;

// SAFETY: every pointer and layout is forwarded to the same allocator.
unsafe impl GlobalAlloc for MeasuringAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if REFUSE_NEXT.try_with(|refuse| refuse.replace(false)).unwrap_or(false) {
            return std::ptr::null_mut();
        }
        // SAFETY: forwards the caller's layout unchanged to System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = USAGE.try_with(|usage| {
                if let Some((live, peak)) = usage.get() {
                    let live = live + layout.size();
                    usage.set(Some((live, live.max(peak))));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = USAGE.try_with(|usage| {
            if let Some((live, peak)) = usage.get() {
                usage.set(Some((live - layout.size(), peak)));
            }
        });
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure<T>(resident: u128, work: impl FnOnce() -> T) -> (T, u128) {
    let resident = usize::try_from(resident).unwrap();
    assert!(USAGE.replace(Some((resident, resident))).is_none());
    let result = work();
    let (_, peak) = USAGE.replace(None).unwrap();
    (result, peak as u128)
}

fn inputs(row: usize) -> (Wide, Wide) {
    const PRIMES: [f64; 6] = [
        1_000_000_007.0, 1_000_000_009.0, 1_000_000_021.0,
        1_000_000_033.0, 1_000_000_087.0, 1_000_000_093.0,
    ];
    let num = match row % 3 {
        0 => Wide::of(f64::MAX),
        1 => Wide::new(-1.0, -1074),
        _ => Wide::new(1.0, -800),
    };
    (num, Wide::of(PRIMES[row]))
}

fn term(row: usize, budget: &SpillBudget) -> Result<Option<QuotientSum<'_>>, SpillExhausted> {
    let (num, den) = inputs(row);
    let mut sum = QuotientSum::default();
    sum.try_add_weighted_ratio_in(num, den, Wide::of(1.0), budget)?;
    Ok(Some(sum))
}

#[test]
fn exact_division_admits_live_limbs_before_mutation() {
    let divisor = FixedWide::<1>::of(7.0);
    fn prepare(budget: &SpillBudget) -> SlidingQuotientSum<true, &SpillBudget> {
        let mut sum = SlidingQuotientSum::new(6, budget);
        for row in 0..4 {
            sum.try_step_in(row, term).unwrap();
        }
        sum
    }

    let step = SpillBudget::new(u128::MAX);
    let mut exact = prepare(&step);
    let before_bytes = exact.resident_bytes();
    let before = exact.try_divided_by_in(divisor.as_expansion()).unwrap().unwrap().to_bits();
    // Exact rational oracle: sum (i + 1) * numerator[i] / prime[i], then
    // divide by seven and round once. The tiny terms are over 1,800 binary
    // places below MAX, far below the distance to a rounding midpoint.
    assert_eq!(before, 0x7e08_8aec_64c5_1610);
    let (success, measured) = measure(before_bytes, || exact.try_step_in(4, term));
    success.unwrap();
    let peak = step.report().peak_bytes;
    assert!(peak > before_bytes);
    assert!(measured <= peak && peak * 10 <= measured * 11, "authorized {peak}, measured {measured}");

    let (short_step, account) = allowance(u128::MAX);
    let mut retry = prepare(&short_step);
    account.set_cap(peak - 1);
    let (refused, measured) = measure(before_bytes, || retry.try_step_in(4, term));
    assert_eq!(refused, Err(SpillExhausted));
    assert!(measured < peak, "refusal allocated {measured} bytes");
    assert_eq!(retry.resident_bytes(), before_bytes);
    account.set_cap(u128::MAX);
    assert_eq!(retry.try_divided_by_in(divisor.as_expansion()).unwrap().unwrap().to_bits(), before);

    account.set_cap(peak);
    retry.try_step_in(4, term).unwrap();
    account.set_cap(u128::MAX);

    step.reset_peak();
    let (projected, measured) = measure(exact.resident_bytes(), || exact.try_divided_by_in(divisor.as_expansion()));
    let bits = projected.unwrap().unwrap().to_bits();
    assert_eq!(bits, 0x7e08_8aec_64c5_1610);
    assert!(measured <= step.report().peak_bytes);
    account.set_cap(step.report().peak_bytes - 1);
    let (refused, observed) = measure(retry.resident_bytes(), || retry.try_divided_by_in(divisor.as_expansion()));
    assert_eq!(refused, Err(SpillExhausted));
    assert!(observed < step.report().peak_bytes);
    account.set_cap(u128::MAX);
    assert_eq!(bits, retry.try_divided_by_in(divisor.as_expansion()).unwrap().unwrap().to_bits());

    let oracle_budget = SpillBudget::new(1 << 20);
    let mut oracle = QuotientSum::default();
    for row in 0..=4 {
        let (num, den) = inputs(row);
        let two_words = FixedWide::<2>::from_terms([num, Wide::new(1.0, -4000)]);
        oracle
            .try_add_weighted_expansion_ratio_in(two_words.as_expansion(), FixedWide::<1>::from_wide(den).as_expansion(), Wide::of((row + 1) as f64), &oracle_budget)
            .unwrap();
        oracle.try_add_weighted_ratio_in(Wide::new(-1.0, -4000), den, Wide::of((row + 1) as f64), &oracle_budget).unwrap();
    }
    assert_eq!(bits, oracle.divided_by(Wide::of(7.0), &oracle_budget).unwrap().to_bits());
}

#[test]
fn quotient_window_growth_keeps_the_old_and_new_allocations_debited() {
    let (budget, account) = allowance(u128::MAX);
    let separate = SpillBudget::new(u128::MAX);
    let mut probe = SlidingQuotientSum::<false, _>::new(8, &separate);
    probe.try_step_in(0, |_, _| Ok(None)).unwrap();
    let initial = probe.resident_bytes();
    let (success, growth) = measure(initial, || probe.try_step_in(1, |_, _| Ok(None)));
    success.unwrap();
    let grown = probe.resident_bytes();
    assert!(growth > grown && grown > initial);
    drop(probe);

    let mut window = SlidingQuotientSum::<false, _>::new(8, &budget);
    let (first, single) = measure(0, || window.try_step_in(0, |_, _| Ok(None)));
    first.unwrap();
    assert_eq!(single, initial);
    assert_eq!(window.resident_bytes(), initial);
    assert_eq!(budget.report().live_bytes, initial);
    account.set_cap(growth - 1);
    let (refusal, measured) = measure(initial, || window.try_step_in(1, |_, _| Ok(None)));
    assert_eq!(refusal, Err(SpillExhausted));
    assert!(measured < growth);
    assert_eq!(budget.report().live_bytes, initial);
    account.set_cap(growth);
    budget.reset_peak();
    let (result, measured) = measure(initial, || window.try_step_in(1, |_, _| Ok(None)));
    result.unwrap();
    assert_eq!(measured, growth);
    assert_eq!(budget.report().peak_bytes, growth);
    assert_eq!(window.resident_bytes(), grown);
    assert_eq!(budget.report().live_bytes, grown);
    assert_eq!(window.try_divided_by_in(FixedWide::<1>::of(1.0).as_expansion()), Ok(None));
    drop(window);
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn allocator_refusal_refunds_the_parent_debit_for_retry() {
    use volas_numeric::exact::RecoveryBox;

    let payload = [17_u64, 23, 42];
    let (budget, _) = allowance(size_of_val(&payload) as u128);
    REFUSE_NEXT.with(|refuse| refuse.set(true));
    let refused = RecoveryBox::try_new(payload, &budget);
    REFUSE_NEXT.with(|refuse| assert!(!refuse.get()));
    assert!(matches!(refused, Err(SpillExhausted)));
    assert_eq!(budget.report().live_bytes, 0);

    let owned = RecoveryBox::try_new(payload, &budget).unwrap();
    assert_eq!(*owned, payload);
    drop(owned);
    assert_eq!(budget.report().live_bytes, 0);
}

#[test]
fn fixed_and_dynamic_quotients_agree_at_binary64_midpoints() {
    use volas_numeric::quotient::fixed::{round_ratio_f64, round_ratio_wide, FixedInt, FixedUint};
    use volas_numeric::quotient::interpolate_linear_gap;

    let budget = SpillBudget::new(4096);
    let two = FixedUint::<4>::from_word(2);
    for (steps, rounded) in [(1, 0), (3, 2), (5, 2), (7, 4)] {
        let mut dynamic = [f64::NAN];
        interpolate_linear_gap(0.0, f64::from_bits(steps), &mut dynamic, &budget).unwrap();
        let numerator = FixedInt::new(FixedUint::from_word(steps), false);
        assert_eq!(round_ratio_f64(&numerator, &two, -1074).to_bits(), rounded);
        assert_eq!(dynamic[0].to_bits(), rounded);
        let negative = FixedInt::new(numerator.magnitude, true);
        assert_eq!(round_ratio_f64(&negative, &two, -1074).to_bits(), (1 << 63) | rounded);
    }

    for (a, b, expected) in [(1.0_f64.next_down(), 1.0, 1.0), (f64::MAX.next_down(), f64::MAX, f64::MAX.next_down())] {
        let mut dynamic = [f64::NAN];
        interpolate_linear_gap(a, b, &mut dynamic, &budget).unwrap();
        assert_eq!(dynamic[0].to_bits(), expected.to_bits());
    }
    let carry = FixedInt::new(FixedUint::<4>::from_word((1 << 54) - 1), false);
    assert_eq!(round_ratio_f64(&carry, &FixedUint::ONE, -54), 1.0);
    assert_eq!(round_ratio_f64(&carry, &FixedUint::ONE, 970), f64::INFINITY);
    assert_eq!(round_ratio_wide(&carry, &FixedUint::ONE, -1454).parts(), (1.0, -1400));
    assert_eq!(budget.report().live_bytes, 0);
}
