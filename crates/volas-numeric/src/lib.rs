//! Exact and extended-exponent floating-point arithmetic, decimal rounding,
//! and runtime FMA dispatch for `volas`.
//!
//! This crate has no internal `volas-*` dependencies.

pub mod algebra;
pub mod decimal;
pub mod exact;
pub mod ieee;
pub mod isa;
pub mod moments;
pub mod product;
pub mod quotient;
pub mod scale;
pub mod wide;
pub mod window;

#[cfg(any(test, feature = "test-work"))]
#[doc(hidden)]
pub use exact::work::count_window_layout_work;

#[cfg(not(any(test, feature = "test-work")))]
#[doc(hidden)]
#[inline(always)]
pub fn count_window_layout_work(_: usize, _: usize, _: usize) {}

mod partials;
pub use partials::{SpillBudget, SpillExhausted};
mod state_words;
