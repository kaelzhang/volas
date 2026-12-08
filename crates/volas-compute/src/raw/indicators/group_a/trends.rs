//! The per-bar terms of the running volume trends.

use volas_numeric::algebra::{product_needs_recovery, ratio_needs_recovery};
use volas_numeric::exact::Exact;
use volas_numeric::scale::Total;
use volas_numeric::wide::Wide;

#[inline(always)]
pub(super) fn pvt_term(close: f64, prev: f64, volume: f64, scale: f64) -> f64 {
    let difference = close - prev;
    let ratio = difference / prev;
    // Evaluate genuine IEEE exceptions before scaling away any nonzero volume.
    if prev == 0.0 || !close.is_finite() || !prev.is_finite() || !volume.is_finite() {
        return ratio * volume;
    }
    let scaled_volume = volume * scale;
    let term = ratio * scaled_volume;
    if !difference.is_finite() || ratio_needs_recovery(ratio, difference, prev)
        || product_needs_recovery(scaled_volume, volume, scale)
        || product_needs_recovery(term, ratio, scaled_volume)
    {
        pvt_term_exact(close, prev, volume, scale)
    } else {
        term
    }
}

#[cold]
#[inline(never)]
fn pvt_term_exact(close: f64, prev: f64, volume: f64, scale: f64) -> f64 {
    let difference = close - prev;
    if difference == 0.0 || volume == 0.0 {
        return (difference.signum() / prev.signum()) * volume;
    }
    let volume = Wide::of(if prev.is_sign_negative() { -volume } else { volume }) * Wide::of(scale);
    let mut numerator = Exact::default();
    numerator.add_wide_product(Wide::of(close), volume);
    numerator.add_wide_product(Wide::of(-prev), volume);
    numerator.divided_by(Wide::of(prev.abs()))
}

#[inline(always)]
pub(in crate::raw::indicators) fn pvt_add(total: &mut Total, close: f64, prev: f64, volume: f64) {
    total.advance(|[total], scale| [total + pvt_term(close, prev, volume, scale)]);
}

/// Keep the ordinary multiplication order while the index and ratio fit.
#[inline(always)]
pub(in crate::raw::indicators) fn index_advance(index: Wide, close: f64, prev: f64) -> Wide {
    let ratio = close / prev;
    let current = index.value();
    if close == 0.0 || prev == 0.0 || !close.is_finite() || !prev.is_finite()
        || !index.is_finite()
    {
        // A wide finite carry still denotes a finite nonzero value for IEEE
        // rules involving a genuine zero or infinity.
        let representative = if index.is_finite() && !index.is_zero() { index.parts().0 } else { current };
        return Wide::of(representative * ratio);
    }
    if index.is_zero() {
        return Wide::of(volas_numeric::algebra::ratio_product(close, prev, current));
    }
    let product = current * ratio;
    if current.is_normal() && index.parts().1 >= -1022 && !ratio_needs_recovery(ratio, close, prev)
        && !product_needs_recovery(product, current, ratio)
    {
        return Wide::of(product);
    }
    index * (Wide::of(close) / Wide::of(prev))
}
