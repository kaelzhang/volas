//! The per-bar terms of the running volume trends (PVT, NVI / PVI): relative price
//! changes, formed in range where finite prices overflow their difference.

use crate::range::{ratio_product, Total};

/// Add PVT's flow at the running total's scale. If the relative change itself
/// overflows, apply the total's scale to the price difference. A difference
/// large enough to overflow its quotient stays normal under this scaling.
#[inline(always)]
pub(super) fn pvt_add(total: &mut Total, close: f64, prev: f64, volume: f64) {
    let change = close - prev;
    let plain = change / prev;
    let ratio = if plain.is_finite() { plain } else { pvt_change_wide(close, prev) };
    total.advance(|[total], scale| {
        let term = if ratio.is_infinite() && change.is_finite() && prev != 0.0 {
            ratio_product(change * scale, prev, volume)
        } else {
            ratio * (volume * scale)
        };
        [total + term]
    });
}

#[cold]
#[inline(never)]
fn pvt_change_wide(close: f64, prev: f64) -> f64 {
    crate::range::widened([close, prev], 0, |[c, p]| (c - p) / p)
}

/// Advance NVI / PVI by the ratio of adjacent closes. Form the ratio directly
/// so a sharp drop cannot cancel it against 1. Preserve the quotient's scale
/// through multiplication if it cannot be represented as a normal float.
#[inline(always)]
pub(super) fn index_advance(index: f64, close: f64, prev: f64) -> f64 {
    let ratio = close / prev;
    if (f64::MIN_POSITIVE..=f64::MAX).contains(&ratio.abs()) {
        index * ratio
    } else {
        index_advance_wide(index, close, prev)
    }
}

#[cold]
#[inline(never)]
fn index_advance_wide(index: f64, close: f64, prev: f64) -> f64 {
    ratio_product(close, prev, index)
}
