//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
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
pub use moments::{validate_quantile, InvalidQuantile, QuantileMethod};
pub mod product;
pub mod quotient;
pub mod scale;
pub mod wide;
pub use wide::Wide;
pub mod window;

mod partials;
pub use partials::{SpillAccount, SpillBudget, SpillExhausted};
pub mod state_words;
