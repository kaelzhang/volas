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

/// Advance NVI / PVI by its growth `1 + (close − prev)/prev` on a triggered bar.
/// When that growth is infinite for finite prices, recover `index · close/prev`
/// without the overflowing quotient. Keep the usual operation order otherwise.
#[inline(always)]
pub(super) fn index_advance(index: f64, close: f64, prev: f64) -> f64 {
    let value = index_growth(close, prev);
    if value.is_finite() { index * value } else { index_advance_wide(index, close, prev) }
}

/// The growth factor in ordinary arithmetic.
#[inline(always)]
pub(super) fn index_growth(close: f64, prev: f64) -> f64 {
    1.0 + (close - prev) / prev
}

#[cold]
#[inline(never)]
fn index_advance_wide(index: f64, close: f64, prev: f64) -> f64 {
    let growth = crate::range::widened([close, prev], 0, |[c, p]| index_growth(c, p));
    if growth.is_infinite() && prev != 0.0 && close.is_finite() {
        ratio_product(close, prev, index)
    } else {
        index * growth
    }
}
