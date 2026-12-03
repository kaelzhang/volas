//! Carried-state decoders for the rolling regression and dispersion kernels.

use crate::accum::Csum;
use crate::guard::{decode_state_count, Order, Slide};

#[doc(hidden)]
pub fn linreg_state_admits(period: usize, state: &[f64]) -> bool {
    period > 0
        && state.len() == super::LINREG_STATE
        && Csum::from_state(&state[..2]).is_some()
        && Csum::from_state(&state[2..4]).is_some()
        && matches!(
            (decode_state_count(state[4]), decode_state_count(state[5]), decode_state_count(state[6])),
            (Some(bad), Some(seen), Some(_)) if seen <= period && bad <= seen
        )
}

#[doc(hidden)]
pub fn var_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<2>::admits(state, Order::AddReadDrop, period)
}

#[doc(hidden)]
pub fn correl_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<5>::admits(state, Order::DropAdd, period)
}
