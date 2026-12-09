//! Numeric windows and technical indicators over validated columns.
//!
//! `volas-core` provides the input columns, their validity, and the memory
//! admission and allocation APIs used by these kernels.
//!
//! The indicator and kernel APIs preserve validity independently of the
//! payload. The resume module owns the live arithmetic and checkpoint format.
//! The raw module supplies contiguous kernels and numerical recovery.

#![doc = include_str!("../README.md")]

mod buf;
mod column_kernel;
mod guard;
pub use guard::decode_state_count;
pub mod indicators;
pub mod kernels;
pub mod missing;
pub mod pass;
pub mod resume;
pub use resume::{IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState, write_ring_state};
#[cfg(test)]
mod window_scale_tests;
#[cfg(test)]
mod window_work;
pub mod raw;
pub mod window;
