//! Working sets for column windows.

use super::operation::{WindowMetric, bytes, distinct_bytes, distinct_capacity};
use super::{order, pair};

#[derive(Clone, Copy, Default)]
pub(super) struct KernelLayout {
    storage: u128,
    moment_present: usize,
    moment_normalized: usize,
}

impl KernelLayout {
    pub(super) fn new(metric: WindowMetric, rows: usize, window: usize) -> Self {
        use WindowMetric::*;

        let active = rows.min(window);
        if active == 0 {
            return Self::default();
        }
        let storage = match metric {
            Median | Quantile { .. } | Rank { .. } | Mode => {
                order::scratch_bytes(rows, window, matches!(metric, Mode))
            }
            Dev => order::dev_scratch_bytes(rows, window),
            Min | Max => bytes::<usize>(active),
            Nunique => distinct_bytes(distinct_capacity(rows, window)),
            Skew | Kurt => 2 * bytes::<f64>(active),
            Cov(_) | Corr => pair::recovery_bytes(rows, window, false),
            _ => 0,
        };
        let moments = if matches!(metric, Skew | Kurt) { active } else { 0 };
        Self { storage, moment_present: moments, moment_normalized: moments }
    }

    pub(super) fn dense_moments(mut self, input: &volas_core::Column) -> Self {
        self.moment_present = 0;
        // Distinct binary64 values in this band differ by at least 2^-76.
        // Even a single such pair in a usize-sized window keeps the nonzero
        // second moment above 2^-240. The upper bound keeps it below 2^240.
        const LOW: f64 = f64::from_bits((1023 - 24) << 52);
        const HIGH: f64 = f64::from_bits((1023 + 64) << 52);
        if (0..input.len()).map(|row| input.get_f64(row)).all(|x| x == 0.0 || (LOW..=HIGH).contains(&x.abs())) {
            self.moment_normalized = 0;
        }
        self.storage = bytes::<f64>(self.moment_normalized);
        self
    }

    pub(super) fn dense_pair(mut self, rows: usize, window: usize) -> Self {
        self.storage = pair::recovery_bytes(rows, window, true);
        self
    }

    pub(super) fn moment_buffers(self) -> (usize, usize) {
        (self.moment_present, self.moment_normalized)
    }

    pub(super) fn bytes(self) -> u128 {
        self.storage
    }
}
