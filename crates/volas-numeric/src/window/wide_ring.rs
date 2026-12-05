//! Removable exact sums of extended values with a bounded rolling history.

use std::collections::VecDeque;

use crate::wide::{Wide, WideSum};

use super::{charge, shifted::NonFinite};

/// Exact sum of the most recent values, with removable IEEE special values.
/// A sum read is valid for the window after the last push or indexed step.
pub struct SlidingWideSum {
    window: usize,
    values: VecDeque<Wide>,
    sum: WideSum,
    special: NonFinite,
    next: Option<usize>,
}

impl SlidingWideSum {
    /// Create an empty accumulator for a positive window length.
    pub fn new(window: usize) -> Self {
        assert!(window > 0);
        Self { window, values: VecDeque::new(), sum: WideSum::default(), special: NonFinite::default(), next: None }
    }

    /// Add one value and discard the oldest when the window is full.
    pub fn push(&mut self, value: Wide) {
        charge(1);
        if self.values.len() == self.window {
            let old = self.values.pop_front().unwrap();
            if old.is_finite() {
                self.sum.add_bounded(-old);
            } else {
                self.special.sub(old.value());
            }
        }
        if value.is_finite() {
            self.sum.add_bounded(value);
        } else {
            self.special.add(value.value());
        }
        self.values.push_back(value);
    }

    /// Add one float64 value without rescaling it.
    pub fn push_f64(&mut self, value: f64) {
        self.push(Wide::of(value));
    }

    /// Bring the window to the given row, replaying only available new rows
    /// or rebuilding once when the gap is as large as the window.
    pub fn step(&mut self, row: usize, at: impl FnMut(usize) -> Wide) {
        if self.next == Some(row + 1) {
            return;
        }
        let start = (row + 1).saturating_sub(self.window);
        let from = match self.next {
            Some(next) if (start..=row).contains(&next) => next,
            _ => {
                self.reset();
                start
            }
        };
        for value in (from..=row).map(at) {
            self.push(value);
        }
        self.next = Some(row + 1);
    }

    /// Exact expansion of the finite members of the current window.
    pub fn sum(&self) -> &WideSum {
        &self.sum
    }

    /// Read the mean using the current window length and IEEE special values.
    pub fn mean(&self) -> Wide {
        if self.special.any() {
            Wide::of(self.special.special())
        } else {
            self.sum.mean(self.len())
        }
    }

    /// Read the extended sum with the rounding of a wide sequential mean.
    pub fn total(&self) -> Wide {
        self.ordered_read(1)
    }

    pub(super) fn ordered_mean(&self) -> Wide {
        self.ordered_read(self.len())
    }

    fn ordered_read(&self, count: usize) -> Wide {
        if self.special.any() {
            Wide::of(self.special.special())
        } else {
            self.sum.ordered_mean(count)
        }
    }

    /// Whether the retained window has any infinite or NaN values.
    pub fn has_nonfinite(&self) -> bool {
        self.special.any()
    }

    /// Number of values currently retained.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the window has received any values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Discard the window and reuse its buffer.
    pub fn reset(&mut self) {
        self.values.clear();
        self.sum = WideSum::default();
        self.special = NonFinite::default();
        self.next = None;
    }
}
