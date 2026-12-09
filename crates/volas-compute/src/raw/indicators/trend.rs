//! Trend-following indicators — moving averages (SMA/EMA/SMMA/WMA/BBI), the
//! cascaded EMA MAs (DEMA/TEMA/TRIMA/T3), KAMA, Parabolic SAR / SAREXT, and MACD
//! — plus true-range volatility (TR/ATR/NATR). Each family lives in its own
//! cohesive submodule; everything is re-exported flat so the public path stays
//! `indicators::<name>` (and `indicators::trend::<name>`).

mod cascade;
pub(super) mod finite_linear;
pub use finite_linear::FiniteComposition;
pub(crate) use finite_linear::{mixed_average_difference, wide_window_sum};
pub(crate) use finite_linear::{exact_linear_window, exact_pair_moments, exact_window_moment, PowerSums};
#[cfg(any(debug_assertions, feature = "test-work"))]
pub use finite_linear::measure_finite_composition_work;
mod generic;
mod stage;
pub use stage::{FiniteMeanRecovery, MaSnapshots, MaStage, RecursivePpo, finite_ppo_in_place, finite_ppo_row};
mod kama;
mod ma;
mod macd;
mod sar;
mod volatility;

pub use cascade::*;
pub use generic::*;
pub use kama::*;
pub use ma::*;
pub use macd::*;
pub use sar::*;
pub use volatility::*;

#[cfg(test)]
mod tests;
