//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! Numeric windows and technical indicators over validated columns.
//!
//! `volas-core` provides the input columns, their validity, and the memory
//! admission and allocation APIs used by these kernels.
//!
//! The indicator and kernel APIs preserve validity independently of the
//! payload. The resume module owns the live arithmetic and checkpoint format.
//! The raw module supplies contiguous kernels and numerical recovery.

mod buf;
mod column_kernel;
pub mod coords;
mod guard;
mod missing;
pub use missing::validate_f64_inputs_in_range;
mod options;
pub(crate) mod params;
mod pass;
mod raw;
#[cfg(test)]
#[path = "raw/indicator_boundary_tests.rs"]
mod indicator_boundary_tests;
mod state_words;

#[cfg(test)]
use volas_core::test_support as test_allocation;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: volas_core::test_support::CountingAllocator =
    volas_core::test_support::CountingAllocator;

pub mod indicators;
pub mod kernels;
pub mod metadata;
pub mod resume;
pub mod window;

pub use coords::{ObsCount, RowSpan, WindowSpan};
pub use options::{Clock, IndicatorOptions};

/// Smallest period for a rolling least-squares fit.
pub const LINEAR_REGRESSION_MIN_PERIOD: usize = 2;

pub use raw::indicators::generic_ma_type;
pub use resume::{
    CapturePlan, CaptureRequest, HistoryNeed, IndicatorCodec, IndicatorInput, IndicatorKernel,
    IndicatorState, IndicatorStep, KernelSpec, KERNEL_SPECS,
};
