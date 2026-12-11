//! EFI (Elder Force Index): the EMA of each bar's force, with continuation state.
use volas_numeric::wide::Wide;

#[inline(always)]
pub(crate) fn efi_force(close: f64, prev: f64, volume: f64) -> f64 {
    let force = (close - prev) * volume;
    if force.is_nan() && volume == 0.0 && close.is_finite() && prev.is_finite() {
        // Only a finite difference that overflowed can reach this branch.
        1.0f64.copysign(close - prev) * volume
    } else {
        force
    }
}

pub(crate) fn efi_wide_force(close: f64, prev: f64, volume: f64, force: f64) -> Wide {
    if force.is_finite() || ![close, prev, volume].iter().all(|x| x.is_finite()) {
        Wide::of(force)
    } else {
        Wide::difference(close, prev) * Wide::of(volume)
    }
}

