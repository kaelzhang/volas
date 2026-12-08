//! Bytes held by a kernel while it produces its result.

use crate::pass::{self, StateSink};

#[cfg(test)]
#[path = "working_set_tests.rs"]
mod tests;

#[derive(Clone, Copy)]
pub struct KernelWorkset {
    pub retained_bytes: u128,
    pub peak_bytes: u128,
}

impl KernelWorkset {
    /// One materialized f64 result, with no heap-allocated intermediate rows.
    pub fn values(rows: usize) -> Self {
        Self::buffer::<f64>(rows)
    }

    pub fn then(self, next: Self) -> Self {
        Self {
            retained_bytes: self.retained_bytes.saturating_add(next.retained_bytes),
            peak_bytes: self.peak_bytes.max(self.retained_bytes.saturating_add(next.peak_bytes)),
        }
    }

    pub(crate) fn buffer<T>(count: usize) -> Self {
        let bytes = count as u128 * size_of::<T>() as u128;
        Self { retained_bytes: bytes, peak_bytes: bytes }
    }

    /// Value and scratch lifetime with a fixed-width checkpoint schedule.
    pub fn with_capture(self, marks: usize, kernel_words: usize) -> crate::pass::KernelCaptureLayout {
        let (retained, peak) = crate::pass::KernelPoints::uniform_capture_bytes(marks, kernel_words);
        let terminal = Self::buffer::<f64>(kernel_words).retained_bytes.saturating_mul(2);
        crate::pass::KernelCaptureLayout {
            kernel_words,
            retained_bytes: self.retained_bytes.saturating_add(retained).saturating_add(terminal),
            peak_bytes: self.peak_bytes.saturating_add(peak).saturating_add(terminal),
        }
    }

    pub(crate) fn with_scratch<T>(rows: usize, count: usize) -> Self {
        let output = Self::buffer::<f64>(rows);
        let live = Self::buffer::<T>(count).then(output);
        Self { retained_bytes: output.retained_bytes, peak_bytes: live.peak_bytes }
    }
}

/// Write rows and snapshots from the same transition used by one-row replay.
pub(crate) fn row_pass<'a>(
    rows: usize, states: &mut impl StateSink, previous: &'a mut [f64], next: &'a mut [f64], live: u128,
    mut step: impl FnMut(usize, &[f64], &mut [f64]) -> Option<f64>,
) -> Vec<f64> {
    try_row_pass(rows, states, previous, next, live, |row, prev, next, _| Ok(step(row, prev, next)))
}

/// A row pass which can decline a scratch allocation without publishing its rows.
pub(crate) fn try_row_pass<'a>(
    rows: usize, states: &mut impl StateSink, previous: &'a mut [f64], next: &'a mut [f64], live: u128,
    mut step: impl FnMut(usize, &[f64], &mut [f64], u128) -> volas_core::Result<Option<f64>>,
) -> Vec<f64> {
    try_row_pass_with_recovery(rows, states, previous, next, live, |row, previous, next, resident, _| {
        step(row, previous, next, resident)
    })
}

pub(crate) fn try_row_pass_with_recovery<'a>(
    rows: usize, states: &mut impl StateSink, previous: &'a mut [f64], next: &'a mut [f64], live: u128,
    mut step: impl FnMut(usize, &[f64], &mut [f64], u128, &mut u128) -> volas_core::Result<Option<f64>>,
) -> Vec<f64> {
    states.fused(rows, |states| states.with_resident(live, |states| {
        let Some(mut values) = states.output(rows, f64::NAN) else { return Vec::new(); };
        let (mut previous, mut next) = (previous, next);
        let mut start = 0;
        let mut recovery_bytes = 0;
        while start < rows {
            let end = states.next_end(start + 1, rows);
            let resident = pass::output_resident(states, &values);
            for (row, value) in (start..end).zip(&mut values[start..end]) {
                *value = match step(row, previous, next, resident, &mut recovery_bytes) {
                    Ok(Some(computed)) => computed,
                    Ok(None) => {
                        states.allocation_failed(volas_core::VolasError::Value("kernel state rejected".into()));
                        return Vec::new();
                    }
                    Err(error) => {
                        states.allocation_failed(error);
                        return Vec::new();
                    }
                };
                std::mem::swap(&mut previous, &mut next);
            }
            if recovery_bytes == 0 {
                states.record_sized(end - 1, rows, previous.len(), |words| words.extend_from_slice(previous));
            } else {
                states.with_resident(recovery_bytes, |states| {
                    states.record_sized(end - 1, rows, previous.len(), |words| words.extend_from_slice(previous));
                });
            }
            start = end;
        }
        values
    }))
}
