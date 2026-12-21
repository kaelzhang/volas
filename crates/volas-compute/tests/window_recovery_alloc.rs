//! Standalone allocator-instrumented integration tests for window & indicator recovery peak memory.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};

use volas_compute::indicators::{self, IchimokuLine};
use volas_compute::window::{WindowMetric, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{
    ar7_capped_budget_with_quantum, assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use volas_core::{Column, VolasError};
use volas_compute::IndicatorOptions;

thread_local! {
    static USAGE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct PeakAllocator;

#[global_allocator]
static ALLOCATOR: PeakAllocator = PeakAllocator;

// SAFETY: Every operation forwards the caller's layout and pointer to System.
unsafe impl GlobalAlloc for PeakAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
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

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwards the caller's layout unchanged to System.
        let ptr = unsafe { System.alloc_zeroed(layout) };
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
                usage.set(Some((live.saturating_sub(layout.size()), peak)));
            }
        });
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: ptr and layout came from System; new_size satisfies GlobalAlloc::realloc.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            let _ = USAGE.try_with(|usage| {
                if let Some((live, peak)) = usage.get() {
                    let live = live.saturating_sub(layout.size()) + new_size;
                    usage.set(Some((live, live.max(peak))));
                }
            });
        }
        new_ptr
    }
}

struct PeakGuard {
    armed: bool,
}

impl PeakGuard {
    fn arm() -> Self {
        assert!(USAGE.replace(Some((0, 0))).is_none(), "nested peak allocation measurement");
        Self { armed: true }
    }

    fn finish(mut self) -> u128 {
        self.armed = false;
        let (_, peak) = USAGE.replace(None).unwrap();
        peak as u128
    }
}

impl Drop for PeakGuard {
    fn drop(&mut self) {
        if self.armed {
            USAGE.set(None);
        }
    }
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, u128) {
    let guard = PeakGuard::arm();
    let result = work();
    let peak = guard.finish();
    (result, peak)
}

fn check_col_bits(actual: &Column, expected: &Column) {
    assert_eq!(actual.len(), expected.len());
    for row in 0..actual.len() {
        assert_eq!(actual.is_valid(row), expected.is_valid(row), "validity at row {row}");
        if actual.is_valid(row) {
            assert_eq!(actual.get_f64(row).to_bits(), expected.get_f64(row).to_bits(), "row {row}");
        }
    }
}

#[test]
fn measure_alloc_peak_disarms_after_panic() {
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = measure(|| -> Vec<u8> {
            let _v = std::hint::black_box(Vec::<u8>::with_capacity(128));
            panic!("intentional unwind inside measure");
        });
    }));
    assert!(panicked.is_err());
    let (value, peak) = measure(|| 99usize);
    assert_eq!(value, 99);
    assert_eq!(peak, 0);
}

#[test]
fn restoring_a_window_spends_the_request_workspace() {
    let prices = Column::f64((0..72).map(|i| 2.0_f64.powi(-1020 + (i % 35) * 60)).collect());
    let period = 36;
    let rows = prices.len();
    let result_bytes = rows as u128 * size_of::<f64>() as u128;
    let expected = indicators::sum(&prices, period, 0, IndicatorOptions::default(), &mut MemoryBudget::tracked()).unwrap();
    let attempt = |cap| -> volas_core::Result<(Column, u128)> {
        let mut budget = ar7_capped_budget_with_quantum(cap, 1);
        let (values, measured) = measure(|| {
            indicators::sum(&prices, period, 0, IndicatorOptions::default(), &mut budget)
        });
        assert_ar7_cap_bounded(&budget);
        if values.is_err() {
            assert_ar7_reclaimed(&budget, 0);
        }
        assert!(measured <= u128::from(cap) + 640, "live allocations {measured} exceeded {cap} + 640");
        values.map(|values| (values, measured))
    };

    let mut low = result_bytes as u64;
    let mut high = 1 << 20;
    assert!(attempt(high).is_ok());
    while low < high {
        let middle = low + (high - low) / 2;
        if attempt(middle).is_ok() {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    assert!(high > result_bytes as u64);
    assert!(matches!(attempt(high - 1), Err(VolasError::Memory(_))));
    let (actual, _) = attempt(high).unwrap();
    check_col_bits(&actual, &expected);
}

#[test]
fn small_window_plans_track_live_storage() {
    for rows in [64, 256, 1024] {
        let make_pair = |extreme: bool| {
            let x: Vec<f64> = (0..rows).map(|i| {
                if extreme {
                    match i % 5 {
                        0 => f64::from_bits(1),
                        1 => f64::MAX,
                        2 => -f64::MAX,
                        3 => 2.0_f64.powi((i % 33) as i32 * 60 - 960),
                        _ => 1.0,
                    }
                } else {
                    (i % 19) as f64 - 9.0
                }
            }).collect();
            let y: Vec<_> = x.iter().rev().copied().collect();
            (Column::f64(x), Column::f64(y))
        };
        let ordinary_pair = make_pair(false);
        let extreme_pair = make_pair(true);
        let output_floor = (rows * size_of::<f64>()) as u64;
        for window in [8, 64, rows.min(300)] {
            for (name, metric) in [("skew", WindowMetric::Skew), ("kurt", WindowMetric::Kurt),
                ("cov", WindowMetric::Cov(1)), ("var", WindowMetric::Var(1))] {
                let request = WindowRequest::Trailing {
                    span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
                    min_periods: volas_compute::ObsCount(4),
                    center: false,
                    metric,
                    options: Default::default(),
                };
                let mut ordinary_admitted = None;
                for (extreme, (source, other)) in [(false, &ordinary_pair), (true, &extreme_pair)] {
                    let right = matches!(metric, WindowMetric::Cov(_)).then_some(other);
                    let run = |cap| {
                        let mut budget = ar7_capped_budget_with_quantum(cap, 1);
                        let (output, peak) = measure(|| request.run(source, right, &mut budget));
                        assert_ar7_cap_bounded(&budget);
                        if output.is_err() {
                            assert_ar7_reclaimed(&budget, 0);
                        }
                        (output, peak)
                    };
                    let mut low = output_floor;
                    let mut high = 1 << 20;
                    let (expected, _) = run(high);
                    let expected = expected.unwrap();
                    assert!(matches!(run(output_floor - 1).0, Err(VolasError::Memory(_))));
                    while low < high {
                        let mid = low + (high - low) / 2;
                        match run(mid).0 {
                            Ok(_) => high = mid,
                            Err(VolasError::Memory(_)) => low = mid + 1,
                            Err(error) => panic!("unexpected window refusal: {error}"),
                        }
                    }
                    assert!(matches!(run(high - 1).0, Err(VolasError::Memory(_))));
                    if !extreme {
                        ordinary_admitted = Some(high);
                    } else if matches!(metric, WindowMetric::Skew) {
                        assert!(
                            high > ordinary_admitted.unwrap(),
                            "extreme skewness should need conditional recovery beyond ordinary peak {}",
                            ordinary_admitted.unwrap()
                        );
                    }
                    let (output, measured) = run(high);
                    let admitted = u128::from(high);
                    eprintln!("rows {rows}, window {window}, {name}, extreme {extreme}: admitted {admitted}, measured {measured}");
                    assert!(measured <= admitted + 1024 && admitted * 10 <= (measured + 1024) * 11,
                        "rows {rows}, window {window}, extreme {extreme}, admitted {admitted}, measured {measured}");
                    check_col_bits(&output.unwrap(), &expected);
                }
            }
        }
    }
}

#[test]
fn trima_near_zero_projects_within_the_fused_workset() {
    let period = 2_048;
    let price = 2.0_f64.powi(1006);
    let mut raw = vec![0.0; 8_192];
    raw[..period].fill(price);
    raw[period..2 * period].fill(-price);
    let data = Column::f64(raw);
    let plan_bytes = (data.len() + period / 2 + 1) as u128 * size_of::<f64>() as u128;
    let bitmap_bytes = data.len().div_ceil(64) as u128 * size_of::<u64>() as u128;
    let mut budget = MemoryBudget::tracked();
    let (values, peak) = measure(|| {
        indicators::trima(&data, period, 0, IndicatorOptions::default(), &mut budget).unwrap()
    });
    assert!(
        peak <= plan_bytes + bitmap_bytes + 512,
        "TRIMA peak {peak} exceeded fused workset {plan_bytes} (+ bitmap {bitmap_bytes})",
    );
    let last = values.len() - 1;
    assert!(values.is_valid(last));
    assert_eq!(values.get_f64(last).to_bits(), 0);
}

#[test]
fn ichimoku_senkou_a_releases_extrema_before_shifting() {
    let n = 4096;
    let high = Column::f64((0..n).map(|i| 105.0 + (i % 17) as f64).collect());
    let low = Column::f64((0..n).map(|i| 95.0 - (i % 13) as f64).collect());
    let mut budget = MemoryBudget::tracked();
    let (values, peak) = measure(|| {
        indicators::ichimoku(
            &high, &low, &high, 9, 26, 52, IchimokuLine::SenkouA, 0, IndicatorOptions::default(), &mut budget,
        ).unwrap()
    });
    assert_eq!(values.len(), n);
    let five_lines = 5 * n as u128 * size_of::<f64>() as u128;
    assert!(peak < five_lines, "SenkouA peak {peak} reached five full lines ({five_lines})");
}
