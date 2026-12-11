//! Trend-following indicators — moving averages (SMA/EMA/SMMA/WMA/BBI), the
//! cascaded EMA MAs (DEMA/TEMA/TRIMA/T3), KAMA, Parabolic SAR / SAREXT, and MACD
//! — plus true-range volatility (TR/ATR/NATR). Each family lives in its own
//! cohesive submodule; everything is re-exported flat so the public path stays
//! `indicators::<name>` (and `indicators::trend::<name>`).

mod cascade;
pub(super) mod finite_linear;
#[cfg(test)]
pub(crate) use finite_linear::measure_finite_composition_work;
pub use finite_linear::FiniteComposition;
pub(crate) use finite_linear::{
    exact_linear_window, exact_pair_moments, exact_window_moment, PowerSums,
};
pub(crate) use finite_linear::{mixed_average_difference, wide_window_sum};
mod generic;
mod stage;
#[cfg(test)]
pub use stage::{finite_ppo_in_place, FiniteMeanRecovery};
pub use stage::{MaStage, RecursivePpo};
mod kama;
mod ma;
mod macd;
mod sar;
pub(crate) mod volatility;

pub use cascade::*;
pub use generic::*;
pub use kama::*;
pub use ma::*;
pub use macd::*;
pub(crate) use sar::*;
pub use volatility::*;

#[cfg(test)]
mod tests;
