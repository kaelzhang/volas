use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};
use volas_numeric::window::SlidingQuotientSum;
use volas_numeric::{SpillBudget, SpillExhausted};

thread_local! {
    static USAGE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct MeasuringAllocator;

#[global_allocator]
static ALLOCATOR: MeasuringAllocator = MeasuringAllocator;

// SAFETY: every pointer and layout is forwarded to the same allocator.
unsafe impl GlobalAlloc for MeasuringAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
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
    let divisor = WideSum::of(7.0);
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
    let before = exact.try_divided_by_in(&divisor).unwrap().unwrap().to_bits();
    // Exact rational oracle: sum (i + 1) * numerator[i] / prime[i], then
    // divide by seven and round once. The tiny terms are over 1,800 binary
    // places below MAX, far below the distance to a rounding midpoint.
    assert_eq!(before, 0x7e08_8aec_64c5_1610);
    let (success, measured) = measure(before_bytes, || exact.try_step_in(4, term));
    success.unwrap();
    let peak = step.peak_bytes();
    assert!(peak > before_bytes);
    assert!(measured <= peak && peak * 10 <= measured * 11, "authorized {peak}, measured {measured}");

    let short_step = SpillBudget::new(u128::MAX);
    let mut retry = prepare(&short_step);
    short_step.set_limit(peak - 1).unwrap();
    let (refused, measured) = measure(before_bytes, || retry.try_step_in(4, term));
    assert_eq!(refused, Err(SpillExhausted));
    assert!(measured < peak, "refusal allocated {measured} bytes");
    assert_eq!(retry.resident_bytes(), before_bytes);
    short_step.set_limit(u128::MAX).unwrap();
    assert_eq!(retry.try_divided_by_in(&divisor).unwrap().unwrap().to_bits(), before);

    short_step.set_limit(peak).unwrap();
    retry.try_step_in(4, term).unwrap();
    short_step.set_limit(u128::MAX).unwrap();

    step.reset_peak();
    let (projected, measured) = measure(exact.resident_bytes(), || exact.try_divided_by_in(&divisor));
    let bits = projected.unwrap().unwrap().to_bits();
    assert_eq!(bits, 0x7e08_8aec_64c5_1610);
    assert!(measured <= step.peak_bytes());
    short_step.set_limit(step.peak_bytes() - 1).unwrap();
    let (refused, observed) = measure(retry.resident_bytes(), || retry.try_divided_by_in(&divisor));
    assert_eq!(refused, Err(SpillExhausted));
    assert!(observed < step.peak_bytes());
    short_step.set_limit(u128::MAX).unwrap();
    assert_eq!(bits, retry.try_divided_by_in(&divisor).unwrap().unwrap().to_bits());

    let oracle_budget = SpillBudget::new(1 << 20);
    let mut oracle = QuotientSum::default();
    for row in 0..=4 {
        let (num, den) = inputs(row);
        let mut two_words = WideSum::from_wide(num);
        two_words.add(Wide::new(1.0, -4000));
        oracle
            .try_add_weighted_expansion_ratio_in(&two_words, &WideSum::from_wide(den), Wide::of((row + 1) as f64), &oracle_budget)
            .unwrap();
        oracle.try_add_weighted_ratio_in(Wide::new(-1.0, -4000), den, Wide::of((row + 1) as f64), &oracle_budget).unwrap();
    }
    assert_eq!(bits, oracle.divided_by(Wide::of(7.0), &oracle_budget).unwrap().to_bits());
}

#[test]
fn quotient_window_growth_keeps_the_old_and_new_allocations_debited() {
    let budget = SpillBudget::new(u128::MAX);
    let mut window = SlidingQuotientSum::<false, _>::new(8, &budget);
    let (first, single) = measure(0, || window.try_step_in(0, |_, _| Ok(None)));
    first.unwrap();
    // The first table contains one row and the implicit denominator
    // becomes one allocated u64. Growth doubles the one-row table.
    let denominator = size_of::<u64>() as u128;
    let row = single - denominator;
    assert!(row > 0);
    assert_eq!(window.resident_bytes(), row + denominator);
    assert_eq!(budget.live_bytes(), row + denominator);
    let growth = 3 * row + 2 * denominator;
    budget.set_limit(growth - 1).unwrap();
    let (refusal, measured) = measure(row + denominator, || window.try_step_in(1, |_, _| Ok(None)));
    assert_eq!(refusal, Err(SpillExhausted));
    assert!(measured < growth);
    assert_eq!(budget.live_bytes(), row + denominator);
    budget.set_limit(growth).unwrap();
    budget.reset_peak();
    let (result, measured) = measure(row + denominator, || window.try_step_in(1, |_, _| Ok(None)));
    result.unwrap();
    assert_eq!(measured, growth);
    assert_eq!(budget.peak_bytes(), growth);
    assert_eq!(window.resident_bytes(), 2 * row + denominator);
    assert_eq!(budget.live_bytes(), 2 * row + denominator);
    assert_eq!(window.try_divided_by_in(WideSum::of(1.0)), Ok(None));
    drop(window);
    assert_eq!(budget.live_bytes(), 0);
}
