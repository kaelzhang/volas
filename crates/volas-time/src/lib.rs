//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! OHLCV time-frame cumulation (resampling) over the volas data model. Groups
//! fine bars on a `DatetimeIndex` into coarser periods and aggregates each
//! (open=first, high=max, low=min, close=last, volume=sum). An aggregation spec
//! carries the reduction options and per-column operations. Count returns the
//! number of valid source cells as I64.
//!
//! Depends on `volas-core` only — a sibling of `volas-io` / `volas-directive`
//! with no cross-sibling coupling.

mod agg;
mod cumulate;
mod fold_input;
mod fold_plan;
mod forming_bar;
mod time_frame;

pub use agg::{Agg, AggSpec, AggSpecSnapshot};
pub use cumulate::{aggregate_period, cumulate, Cumulator};
pub use forming_bar::{FoldOutcome, FormingBar, FormingBarSnapshot, RestoredOpenMeta};
pub use time_frame::{Span, TimeFrame};

#[cfg(test)]
mod cumulate_regression_tests;
