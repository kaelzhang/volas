use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

use volas_compute::window::{WindowMetric, WindowRequest};
use volas_compute::{ObsCount, RowSpan, WindowSpan};
use volas_core::materialization::{AllocLayout, ValidityLayout, VecLayout};
use volas_core::{Column, MemoryBudget, ReductionOptions, VolasError};

fn validity_bytes(n: usize) -> u128 { ValidityLayout::new(n).exact_bytes().unwrap() }
fn vec_bytes<T>(n: usize) -> u128 { VecLayout::<T>::new(n).exact_bytes().unwrap() }

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct MeasureLive;

#[global_allocator]
static ALLOCATOR: MeasureLive = MeasureLive;

fn allocated(bytes: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((live, peak)) = state.get() {
            let live = live + bytes;
            state.set(Some((live, live.max(peak))));
        }
    });
}

fn freed(bytes: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((live, peak)) = state.get() {
            state.set(Some((live - bytes, peak)));
        }
    });
}

unsafe impl GlobalAlloc for MeasureLive {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forward the allocator's layout to System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        freed(layout.size());
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let Ok(replacement) = Layout::from_size_align(size, layout.align()) else {
            return ptr::null_mut();
        };
        // SAFETY: the new layout carries the original alignment.
        let next = unsafe { self.alloc(replacement) };
        if !next.is_null() {
            // SAFETY: the blocks are disjoint and the copy fits both layouts.
            unsafe {
                ptr::copy_nonoverlapping(ptr, next, layout.size().min(size));
                self.dealloc(ptr, layout);
            }
        }
        next
    }
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, u128) {
    LIVE.with(|state| assert!(state.replace(Some((0, 0))).is_none()));
    let value = work();
    let (_, peak) = LIVE.with(|state| state.replace(None)).unwrap();
    (value, peak as u128)
}

fn assert_plan_bounds_peak(label: &str, request: WindowRequest, source: &Column) {
    let plan = request.planned_bytes(source, None);

    let cap = u64::try_from(plan).unwrap();
    let (short_h, mut short) = volas_core::test_support::capped_budget(cap - 1);
    let (refused, refusal_peak) = measure(|| request.run(source, None, &mut short));
    assert!(
        matches!(refused, Err(VolasError::Memory(_))),
        "{label}: expected refusal at cap {}",
        cap - 1
    );
    assert_eq!(short_h.committed(), 0);
    assert!(
        refusal_peak < 4096,
        "{label}: refusal allocated {refusal_peak} bytes"
    );

    let (exact_h, mut exact) = volas_core::test_support::capped_budget(cap);
    let (output, measured_peak) = measure(|| request.run(source, None, &mut exact));
    assert!(output.is_ok(), "{label}: run failed at plan cap {plan}");
    let admitted_peak = exact_h.report().peak_committed_bytes;
    assert!(
        admitted_peak <= plan,
        "{label}: admitted peak {admitted_peak} exceeds plan {plan}"
    );
    assert!(
        measured_peak <= plan,
        "{label}: measured heap peak {measured_peak} exceeds plan {plan}"
    );
    assert!(
        plan * 100 <= (measured_peak + 1024) * 105,
        "{label}: plan {plan} is not tight against measured heap peak {measured_peak}"
    );
}

fn dense_float_column(n: usize) -> Column {
    Column::f64((0..n).map(|i| (i as f64) * 0.5).collect())
}

#[test]
fn centered_count_and_nunique_plans_bound_measured_peak() {
    let n = 65_536;
    let source = dense_float_column(n);

    let centered_count = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(4)),
        min_periods: ObsCount(4),
        center: true,
        metric: WindowMetric::Count,
        options: ReductionOptions { min_count: 0, ..ReductionOptions::default() },
    };
    assert_plan_bounds_peak("centered count(4)", centered_count, &source);

    let centered_nunique = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(3)),
        min_periods: ObsCount(3),
        center: true,
        metric: WindowMetric::Nunique,
        options: ReductionOptions::default(),
    };
    assert_plan_bounds_peak("centered nunique(3)", centered_nunique, &source);

    let centered_nunique_wide = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(16_384)),
        min_periods: ObsCount(16_384),
        center: true,
        metric: WindowMetric::Nunique,
        options: ReductionOptions::default(),
    };
    assert_plan_bounds_peak("centered nunique(16384)", centered_nunique_wide, &source);

    let centered_first = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(4)),
        min_periods: ObsCount(4),
        center: true,
        metric: WindowMetric::First,
        options: ReductionOptions::default(),
    };
    assert_plan_bounds_peak("centered first(4)", centered_first, &source);
}

#[test]
fn non_trailing_null_paths_do_not_inflate_plan_with_bitmap() {
    let n = 65_536;
    let source = dense_float_column(n);
    let bitmap_bytes = validity_bytes(n);

    let trailing_count = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(4)),
        min_periods: ObsCount(4),
        center: false,
        metric: WindowMetric::Count,
        options: ReductionOptions { min_count: 0, ..ReductionOptions::default() },
    };
    let centered_count_min1 = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(4)),
        min_periods: ObsCount(1),
        center: true,
        metric: WindowMetric::Count,
        options: ReductionOptions { min_count: 0, ..ReductionOptions::default() },
    };
    let trailing_nunique = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(3)),
        min_periods: ObsCount(3),
        center: false,
        metric: WindowMetric::Nunique,
        options: ReductionOptions::default(),
    };

    for (label, req) in [
        ("trailing count(4)", trailing_count),
        ("centered count(4, min_periods=1)", centered_count_min1),
        ("trailing nunique(3)", trailing_nunique),
    ] {
        assert_plan_bounds_peak(label, req, &source);
        let plan = req.planned_bytes(&source, None);
        let raw_values = vec_bytes::<i64>(n);
        assert!(
            plan < raw_values + bitmap_bytes,
            "{label}: plan {plan} inflated by bitmap ({raw_values} + {bitmap_bytes})"
        );
    }
}

#[test]
fn centered_nunique_all_nan_succeeds_at_its_exact_admitted_peak() {
    let n = 65_536;
    let source = Column::f64(vec![f64::NAN; n]);
    let request = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(3)),
        min_periods: ObsCount(3),
        center: true,
        metric: WindowMetric::Nunique,
        options: ReductionOptions::default(),
    };

    let planned = request.planned_bytes(&source, None);
    let mut exact = MemoryBudget::with_cap(u64::try_from(planned).unwrap());
    assert!(request.run(&source, None, &mut exact).is_ok());
}
