//! Configuration shared by indicator kernels and window geometry.

use volas_core::{Result, VolasError};

pub(crate) fn validate_period(value: usize) -> Result<()> {
    if value == 0 {
        return Err(VolasError::Value("rolling window must be >= 1".into()));
    }
    Ok(())
}

pub fn check_mavp_periods(min_period: usize, max_period: usize) -> Result<()> {
    if min_period == 0 || max_period < min_period {
        return Err(VolasError::Value(format!(
            "invalid MAVP period bounds: min_period ({min_period}) must be >= 1 and <= max_period ({max_period})"
        )));
    }
    Ok(())
}

/// Apply the selector's truncation and clipping rule. A NaN selects no average.
pub(crate) fn mavp_period(value: f64, min_period: usize, max_period: usize) -> Option<usize> {
    (!value.is_nan()).then(|| (value as usize).clamp(min_period, max_period))
}
