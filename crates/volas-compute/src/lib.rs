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

mod admission;
mod buf;
mod column_kernel;
mod guard;
mod missing;
mod options;
mod pass;
mod raw;
mod state_words;

pub mod indicators;
pub mod kernels;
pub mod metadata;
pub mod resume;
pub mod ring;
pub mod window;

pub use guard::decode_state_count;
pub use options::{Clock, IndicatorOptions};
pub use resume::{
    IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState, RetentionPolicy,
    write_ring_state,
};
pub use state_words::{StateWordArena, StateWordWriter, StateWords};

#[cfg(all(test, volas_test_work))]
mod window_scale_tests;
#[cfg(all(test, volas_test_work))]
mod window_work;
