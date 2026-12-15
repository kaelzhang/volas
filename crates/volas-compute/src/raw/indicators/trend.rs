//! Trend-following indicators — moving averages (SMA/EMA/SMMA/WMA/BBI), the
//! cascaded EMA MAs (DEMA/TEMA/TRIMA/T3), KAMA, Parabolic SAR / SAREXT, and MACD
//! — plus true-range volatility (TR/ATR/NATR). Each family lives in its own
//! cohesive submodule; everything is re-exported flat so the public path stays
//! `indicators::<name>` (and `indicators::trend::<name>`).

mod cascade;
pub(crate) mod finite_linear;
pub use finite_linear::FiniteComposition;
pub(crate) use finite_linear::{
    exact_linear_window, exact_pair_moments, exact_window_moment, PowerSums,
};
pub(crate) use finite_linear::{mixed_average_difference, wide_window_sum};
mod generic;
mod stage;
pub use stage::{MaStage, RecursivePpo};
mod kama;
mod ma;
mod macd;
mod sar;
pub(crate) mod volatility;

pub use cascade::*;
pub use generic::{
    generic_ma_lookback, generic_ma_type, is_recursive_generic_ma, percent_oscillator, FiniteKind,
    MaKind, RecursiveKind,
};
pub use kama::*;
pub use ma::*;
pub use macd::*;
pub(crate) use sar::*;
pub use volatility::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use stage::t3_activity;
