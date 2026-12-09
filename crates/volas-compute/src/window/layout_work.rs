//! Instrumentation for window request preparation.

use std::cell::Cell;

thread_local! {
    static WINDOW_LAYOUT: Cell<Option<[usize; 3]>> = const { Cell::new(None) };
}

/// Record layout classifications and the rows visited by domain checks.
pub(super) fn count_window_layout_work(layouts: usize, domain_rows: usize) {
    WINDOW_LAYOUT.with(|count| {
        if let Some([classified, checked, _]) = count.get() {
            count.set(Some([classified + layouts, checked + domain_rows, 0]));
        }
    });
}

/// Measure completed window layout classifications, domain checks and span scans.
#[cfg(test)]
fn measure_window_layout_work<T>(f: impl FnOnce() -> T) -> (T, [usize; 3]) {
    struct Restore(Option<[usize; 3]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            WINDOW_LAYOUT.set(self.0);
        }
    }
    let _restore = Restore(WINDOW_LAYOUT.replace(Some([0; 3])));
    let output = f();
    (output, WINDOW_LAYOUT.get().unwrap())
}

#[cfg(test)]
mod tests {
    use super::measure_window_layout_work;
    use crate::window::{WindowMetric, WindowRequest};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::ptr;
    use volas_core::{Column, DType, DataFrame, MemoryBudget, VolasError};

    #[test]
    fn window_layout_work_belongs_to_the_window_executor() {
        let source = Column::i64(vec![1, 3, 5, 7]);
        let request = WindowRequest::Trailing {
            window: 3, min_periods: 1, center: false, metric: WindowMetric::Mean,
            options: Default::default(),
        };
        let (quote, work) = measure_window_layout_work(|| request.peak_bytes(&source, None));
        assert!(quote.is_ok());
        assert_eq!(work, [1, source.len(), 0]);

        let ordinary = Column::f64(vec![1.0; 4]);
        let mixed = Column::f64(vec![f64::from_bits(1), f64::MAX, -0.0, -f64::MAX]);
        let with_nan = Column::f64(vec![f64::from_bits(1), f64::MAX, f64::NAN, -f64::MAX]);
        let (ordinary_bytes, ordinary_work) = measure_window_layout_work(|| request.peak_bytes(&ordinary, None));
        let (mixed_bytes, mixed_work) = measure_window_layout_work(|| request.peak_bytes(&mixed, None));
        let ordinary_bytes = ordinary_bytes.unwrap();
        assert_eq!(ordinary_bytes, mixed_bytes.unwrap());
        assert_eq!(ordinary_work, [1, 0, 0]);
        assert_eq!(mixed_work, ordinary_work);
        let (nan_bytes, nan_work) = measure_window_layout_work(|| request.peak_bytes(&with_nan, None));
        assert!(nan_bytes.unwrap() > ordinary_bytes);
        assert_eq!(nan_work, ordinary_work);
    }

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
            // Count concurrent old and new blocks for a moving reallocation.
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

    fn check_values(actual: &Column, expected: &[f64]) {
        assert_eq!(actual.dtype(), DType::F64);
        assert_eq!(actual.len(), expected.len());
        let actual = (0..actual.len()).map(|i| {
            if actual.is_valid(i) { actual.get_f64(i) } else { f64::NAN }
        });
        for (row, (got, &want)) in actual.zip(expected).enumerate() {
            assert!(got.is_nan() && want.is_nan() || got.to_bits() == want.to_bits(), "row {row}: {got} vs {want}");
        }
    }

    #[test]
    fn frame_layout_is_prepared_once_per_column() {
        let frame = DataFrame::new(
            vec!["narrow".into(), "wide".into(), "int".into()],
            vec![Column::i32(vec![1, 2, 3, 4]), Column::f64(vec![1.0, f64::NAN, -3.0, 0.0]),
                 Column::i64(vec![1, 2, 3, 4])],
            None,
        ).unwrap();
        let request = WindowRequest::Trailing {
            window: 5, min_periods: 1, center: true, metric: WindowMetric::Mean, options: volas_core::ReductionOptions::default(),
        };
        let run = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = request.run_frame(&frame, &mut budget);
            if result.is_err() {
                assert_eq!(budget.committed(), 0);
            }
            result
        };
        let mut low = 0;
        let mut high = 1 << 20;
        while low < high {
            let mid = low + (high - low) / 2;
            if run(mid).is_ok() {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        assert!(matches!(run(high - 1), Err(VolasError::Memory(_))));
        let ((output, work), measured) = measure(|| measure_window_layout_work(|| run(high)));
        let output = output.unwrap();
        assert!(measured <= u128::from(high));
        assert_eq!(work, [3, frame.height(), 0]);
        for (original, column) in frame.columns().iter().zip(output.columns()) {
            let standalone = request.run(original, None, &mut MemoryBudget::host_default()).unwrap();
            assert!((0..frame.height()).all(|i| column.is_valid(i) == standalone.is_valid(i)));
            let expected = (0..frame.height()).map(|i| {
                if standalone.is_valid(i) { standalone.get_f64(i) } else { f64::NAN }
            }).collect::<Vec<_>>();
            check_values(column, &expected);
        }
        let empty = DataFrame::new(Vec::new(), Vec::new(), None).unwrap();
        let (output, work) = measure_window_layout_work(|| {
            request.run_frame(&empty, &mut MemoryBudget::with_cap(Some(0)))
        });
        let output = output.unwrap();
        assert_eq!(work, [0; 3]);
        assert_eq!((output.height(), output.width()), (0, 0));

        let invalid = DataFrame::new(
            vec!["first".into(), "invalid".into()],
            vec![Column::i32(vec![2]), Column::i64(vec![1 << 54])], None,
        ).unwrap();
        let mut budget = MemoryBudget::host_default();
        budget.charge_persistent(1, 8, "resident data").unwrap();
        assert!(matches!(request.run_frame(&invalid, &mut budget), Err(VolasError::Overflow(_))));
        assert_eq!(budget.committed(), 8);
        assert_eq!(invalid.columns()[1].as_i64().unwrap(), &[1 << 54]);
    }
}
