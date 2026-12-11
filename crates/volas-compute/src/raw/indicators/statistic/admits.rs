//! Carried-state decoders for the rolling regression and dispersion kernels.


#[cfg(test)]
use crate::guard::{Order, Slide};
#[cfg(test)]
pub fn linreg_state_admits(period: usize, state: &[f64]) -> bool {
    super::read_linreg_state(period, state).is_some()
}

#[cfg(test)]
#[allow(dead_code)]
pub fn var_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<2>::from_state_for(Order::AddReadDrop, period, state).is_some()
}

#[cfg(test)]
#[allow(dead_code)]
pub fn correl_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<5>::from_state_for(Order::DropAdd, period, state).is_some()
}
