//! Public indicator metadata types, constants, and workspace scratch pricing.

pub use crate::column_kernel::gain_loss::{GainLossActivity, GainLossCodec};
pub use crate::column_kernel::hilbert::HilbertActivity;
pub use crate::raw::indicators::{
    generic_ma_lookback, generic_ma_type, is_recursive_generic_ma, oscillator_order,
    wilder_seed_bar, BollLine, CumulativeVolume, DirectionalLine, FiniteComposition, HilbertLine,
    KdjLine, LinregLine, MaKind, MaStage, Momentum, RecursivePpo, SmoothingCodec, VolatilityCodec,
    CANDLE_PATTERNS, MASS_EMA_PERIOD,
};

#[doc(hidden)]
pub use crate::raw::indicators::ema;
pub use crate::raw::kernels::sma_pass;

/// Upper-bound scratch bytes required to evaluate `kernel` over `rows` rows.
///
/// Covers operand adapter lanes, row-classification tables, intermediate
/// column storage, and fixed orchestration overhead.
pub fn indicator_scratch_bytes(kernel: &crate::resume::IndicatorKernel, rows: usize) -> u128 {
    use crate::resume::IndicatorKernel as K;

    let rows = rows as u128;
    let inputs = kernel.inputs() as u128;
    let adapter = rows
        .saturating_add(1)
        .saturating_mul(inputs * 8 + 3 * std::mem::size_of::<usize>() as u128 + 1);
    let per_row: u128 = match kernel {
        K::ConnorsRsi { .. } | K::Kdj { .. } | K::FiniteComposition(_) => 96,
        K::CommodityChannel { .. } => 64,
        _ => 40,
    };
    adapter
        .saturating_add(rows.saturating_mul(per_row))
        .saturating_add(2048)
}
