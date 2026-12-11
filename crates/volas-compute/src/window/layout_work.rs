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

#[cfg(test)]
mod tests {
    use super::WINDOW_LAYOUT;
    use crate::window::{WindowMetric, WindowRequest};
    use volas_core::{Column, DataFrame, MemoryBudget};

    /// Measure completed window layout classifications, domain checks and span scans.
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

    #[test]
    fn frame_layout_is_prepared_once_per_column() {
        let frame = DataFrame::new(
            vec!["narrow".into(), "wide".into(), "int".into()],
            vec![
                Column::i32(vec![1, 2, 3, 4]),
                Column::f64(vec![1.0, f64::NAN, -3.0, 0.0]),
                Column::i64(vec![1, 2, 3, 4]),
            ],
            None,
        ).unwrap();
        let request = WindowRequest::Trailing {
            window: 5, min_periods: 1, center: true, metric: WindowMetric::Mean,
            options: volas_core::ReductionOptions::default(),
        };
        let (output, work) = measure_window_layout_work(|| {
            request.run_frame(&frame, &mut MemoryBudget::host_default())
        });
        assert!(output.is_ok());
        assert_eq!(work, [3, frame.height(), 0]);

        let empty = DataFrame::new(Vec::new(), Vec::new(), None).unwrap();
        let (output, work) = measure_window_layout_work(|| {
            request.run_frame(&empty, &mut MemoryBudget::with_cap(Some(0)))
        });
        let output = output.unwrap();
        assert_eq!(work, [0; 3]);
        assert_eq!((output.height(), output.width()), (0, 0));
    }
}
