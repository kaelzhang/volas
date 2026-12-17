//! Public indicator metadata types and constants.

pub use crate::column_kernel::gain_loss::{GainLossActivity, GainLossCodec};
pub use crate::column_kernel::hilbert::HilbertActivity;
pub use crate::raw::indicators::{
    generic_ma_lookback, generic_ma_type, is_recursive_generic_ma, oscillator_order,
    wilder_seed_bar, BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, HilbertLine,
    KdjLine, LinregLine, MaKind, MaStage, Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
    CANDLE_PATTERNS,
};

#[doc(hidden)]
pub use crate::raw::indicators::ema;
pub use crate::raw::kernels::sma_pass;
