//! Bytes held by a kernel while it produces its result.

use volas_core::materialization::AdmittedWorkspace;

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

    pub(crate) fn with_scratch<T>(rows: usize, count: usize) -> Self {
        let output = Self::buffer::<f64>(rows);
        let live = Self::buffer::<T>(count).then(output);
        Self { retained_bytes: output.retained_bytes, peak_bytes: live.peak_bytes }
    }
}

/// A row pass which propagates any scratch allocation or state rejection error.
pub(crate) fn try_row_pass<'a>(
    rows: usize,
    workspace: &AdmittedWorkspace,
    previous: &'a mut [f64],
    next: &'a mut [f64],
    live: u128,
    mut step: impl FnMut(usize, &[f64], &mut [f64], u128) -> volas_core::Result<Option<f64>>,
) -> volas_core::Result<Vec<f64>> {
    try_row_pass_with_recovery(rows, workspace, previous, next, live, |row, previous, next, resident, _| {
        step(row, previous, next, resident)
    })
}

pub(crate) fn try_row_pass_with_recovery<'a>(
    rows: usize,
    workspace: &AdmittedWorkspace,
    previous: &'a mut [f64],
    next: &'a mut [f64],
    live: u128,
    mut step: impl FnMut(usize, &[f64], &mut [f64], u128, &mut u128) -> volas_core::Result<Option<f64>>,
) -> volas_core::Result<Vec<f64>> {
    let mut values = crate::pass::alloc_filled(workspace, rows, f64::NAN, live)?;
    let (mut previous, mut next) = (previous, next);
    let mut recovery_bytes = 0;
    let resident = live + values.capacity() as u128 * 8;
    for (row, value) in values.iter_mut().enumerate() {
        *value = match step(row, previous, next, resident, &mut recovery_bytes)? {
            Some(computed) => computed,
            None => return Err(volas_core::VolasError::Value("kernel state rejected".into())),
        };
        std::mem::swap(&mut previous, &mut next);
    }
    Ok(values)
}
