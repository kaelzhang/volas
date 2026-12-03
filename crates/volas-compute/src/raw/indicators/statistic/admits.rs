//! Carried-state decoders for the rolling regression and dispersion kernels.

use crate::accum::Csum;
use crate::guard::{decode_state_count, Slide};

#[doc(hidden)]
pub fn linreg_state_admits(state: &[f64]) -> bool {
    state.len() == super::LINREG_STATE
        && Csum::from_state(&state[..2]).is_some()
        && Csum::from_state(&state[2..4]).is_some()
        && decode_state_count(state[4]).is_some()
        && decode_state_count(state[5]).is_some()
        && decode_state_count(state[6]).is_some()
}

#[doc(hidden)]
pub fn var_state_admits(state: &[f64]) -> bool { Slide::<2>::from_state(state).is_some() }

#[doc(hidden)]
pub fn correl_state_admits(state: &[f64]) -> bool { Slide::<5>::from_state(state).is_some() }

#[doc(hidden)]
pub fn beta_state_admits(state: &[f64]) -> bool { Slide::<4>::from_state(state).is_some() }
