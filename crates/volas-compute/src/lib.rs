//! volas-compute: numeric `kernels` (rolling windows, EWMA, diff) and the
//! technical `indicators`, as pure functions over `f64` / `bool` slices.
//!
//! A missing (NaN) input affects exactly the outputs whose definition reads it (see
//! [`missing`]). A finite-window function applies that itself, in [`raw`]: a per-row
//! term that reads a missing input is missing, and a window holding a missing row is
//! missing. A row where any input is missing does not exist for a recursive
//! computation: it outputs NaN, and the recursion continues from the last complete row.
//! [`indicators`] and [`kernels`] apply that rule at every public recursive function —
//! full computations, carried-state captures and resumes alike — and hand finite-window
//! functions through; [`raw`] holds the recursive functions without it (TA-Lib's
//! semantics: a NaN propagates).
//!
//! The crate depends on `volas-core`. Inputs are borrowed slices; outputs are owned
//! `Vec`s. Array interoperability belongs to the caller.

#![doc = include_str!("../README.md")]

mod buf;
mod guard;
pub use guard::decode_state_count;
pub mod indicators;
pub mod kernels;
pub mod missing;
pub mod pass;
#[cfg(test)]
mod window_scale_tests;
#[cfg(test)]
mod window_work;
pub mod raw;
pub mod window;

use volas_core::{Result, materialization::AdmittedWorkspace};

/// Advance the sum checkpoint within the consuming request's workspace.
#[doc(hidden)]
pub fn sum_step(
    source: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
    workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    raw::indicators::sum_step_in(source, period, row, state, next, workspace, resident)
}

/// Advance the CCI checkpoint within the consuming request's workspace.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cci_step(
    high: &[f64], low: &[f64], close: &[f64], period: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    raw::indicators::cci_step_in(high, low, close, period, row, state, next, workspace, resident)
}

/// Advance the money-flow checkpoint within the consuming request's workspace.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cmf_step_in(
    high: &[f64], low: &[f64], close: &[f64], volume: &[f64], n: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    raw::indicators::cmf_step_in(high, low, close, volume, n, row, state, next, workspace, resident)
}

/// Advance the volume-ratio checkpoint within the consuming request's workspace.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vr_step(
    close: &[f64], volume: &[f64], n: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    raw::indicators::vr_step_in(close, volume, n, row, state, next, workspace, resident)
}

/// Advance the Coppock checkpoint within the consuming request's workspace.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn coppock_step(
    close: &[f64], w: usize, roc_long: usize, roc_short: usize, row: usize,
    state: &[f64], next: &mut [f64], workspace: Option<&AdmittedWorkspace>, resident: u128,
) -> Result<Option<f64>> {
    raw::indicators::coppock_step_in(close, w, roc_long, roc_short, row, state, next, workspace, resident)
}
