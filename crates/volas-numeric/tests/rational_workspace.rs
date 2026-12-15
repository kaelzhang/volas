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
    let ample = SpillBudget::new(u128::MAX);
    let prepare = || {
        let mut sum = SlidingQuotientSum::<true>::new(6);
        for row in 0..4 {
            sum.try_step_in(row, &ample, |i| term(i, &ample)).unwrap();
        }
        sum
    };
    let mut exact = prepare();
    let mut retry = prepare();
    let before_bytes = retry.resident_bytes();
    let before = retry.try_divided_by_in(&divisor, &ample).unwrap().unwrap().to_bits();

    let step = SpillBudget::new(u128::MAX);
    let (success, measured) = measure(before_bytes, || exact.try_step_in(4, &step, |i| term(i, &step)));
    success.unwrap();
    let peak = step.peak_bytes();
    assert!(peak > before_bytes);
    assert!(measured <= peak && peak * 10 <= measured * 11, "authorized {peak}, measured {measured}");

    let short = SpillBudget::new(peak - 1);
    let (refused, measured) = measure(before_bytes, || retry.try_step_in(4, &short, |i| term(i, &short)));
    assert_eq!(refused, Err(SpillExhausted));
    assert!(measured < peak, "refusal allocated {measured} bytes");
    assert_eq!(retry.resident_bytes(), before_bytes);
    assert_eq!(retry.try_divided_by_in(&divisor, &ample).unwrap().unwrap().to_bits(), before);

    let just_enough = SpillBudget::new(peak);
    retry.try_step_in(4, &just_enough, |i| term(i, &just_enough)).unwrap();
    let read = SpillBudget::new(u128::MAX);
    let (projected, measured) = measure(exact.resident_bytes(), || exact.try_divided_by_in(&divisor, &read));
    let bits = projected.unwrap().unwrap().to_bits();
    assert!(measured <= read.peak_bytes());
    let short = SpillBudget::new(read.peak_bytes() - 1);
    let (refused, measured) = measure(retry.resident_bytes(), || retry.try_divided_by_in(&divisor, &short));
    assert_eq!(refused, Err(SpillExhausted));
    assert!(measured < read.peak_bytes());
    assert_eq!(bits, retry.try_divided_by_in(&divisor, &read).unwrap().unwrap().to_bits());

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
