//! Price transforms share the same per-row term in batch and scalar evaluation. Each is
//! a linear form of the bar's prices — non-finite wherever a price is missing — so its
//! values are their own witness ([`volas_numeric::algebra::compose`]); a bar of finite prices
//! whose sum overflows is formed from them scaled into range ([`volas_numeric::scale::widened`]).
use crate::missing;

// Expand the formula where columns are read. A scalar call evaluates all its
// arguments before doing the arithmetic; this keeps the batch loop's loads
// interleaved with its additions, without duplicating the scalar formula.
macro_rules! price_ieee {
    (avgprice, $o:expr, $h:expr, $l:expr, $c:expr) => { ($o + $h + $l + $c) / 4.0 };
    (medprice, $h:expr, $l:expr) => { ($h + $l) / 2.0 };
    (typprice, $h:expr, $l:expr, $c:expr) => { ($h + $l + $c) / 3.0 };
    (wclprice, $h:expr, $l:expr, $c:expr) => { ($h + $l + 2.0 * $c) / 4.0 };
}

/// Average price: `(open + high + low + close) / 4`.
pub fn avgprice(open: &[f64], high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    avgprice_with(open, high, low, close, false)
}

/// Batch price with its inputs known bounded when `bounded` is true.
pub fn avgprice_with(open: &[f64], high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[open, high, low, close]) { return Vec::new(); }
    let reads = |i: usize| [open[i], high[i], low[i], close[i]];
    volas_numeric::algebra::compose(close.len(), 0, bounded, |i| avgprice_of(reads(i)), |i| missing::term(&reads(i), volas_numeric::scale::widened(reads(i), 1, avgprice_of)))
}

/// Average price of one bar, missing when an input is missing.
#[inline]
pub fn avgprice_value(open: f64, high: f64, low: f64, close: f64) -> f64 {
    let value = avgprice_of([open, high, low, close]);
    if value.is_finite() { value } else { missing::nonfinite_term4(open, high, low, close, volas_numeric::scale::widened([open, high, low, close], 1, avgprice_of)) }
}

#[inline(always)]
fn avgprice_of([open, high, low, close]: [f64; 4]) -> f64 {
    price_ieee!(avgprice, open, high, low, close)
}

/// Median price: `(high + low) / 2`.
pub fn medprice(high: &[f64], low: &[f64]) -> Vec<f64> {
    medprice_with(high, low, false)
}

/// Batch price with its inputs known bounded when `bounded` is true.
pub fn medprice_with(high: &[f64], low: &[f64], bounded: bool) -> Vec<f64> {
    if high.len() != low.len() { return Vec::new(); }
    if bounded {
        let high = &high[..low.len()];
        return high.iter().zip(low).map(|(&h, &l)| medprice_of([h, l])).collect();
    }
    let reads = |i: usize| [high[i], low[i]];
    volas_numeric::algebra::compose(low.len(), 0, false, |i| medprice_of(reads(i)), |i| missing::term(&reads(i), volas_numeric::scale::widened(reads(i), 1, medprice_of)))
}

/// Median price of one bar, missing when an input is missing.
#[inline]
pub fn medprice_value(high: f64, low: f64) -> f64 {
    let value = medprice_of([high, low]);
    if value.is_finite() { value } else { missing::nonfinite_term2(high, low, volas_numeric::scale::widened([high, low], 1, medprice_of)) }
}

#[inline(always)]
fn medprice_of([high, low]: [f64; 2]) -> f64 {
    price_ieee!(medprice, high, low)
}

/// Typical price: `(high + low + close) / 3`.
pub fn typprice(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    typprice_with(high, low, close, false)
}

/// Batch price with its inputs known bounded when `bounded` is true.
pub fn typprice_with(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let reads = |i: usize| [high[i], low[i], close[i]];
    volas_numeric::algebra::compose(close.len(), 0, bounded, |i| typprice_of(reads(i)), |i| missing::term(&reads(i), volas_numeric::scale::widened(reads(i), 1, typprice_of)))
}

/// Typical price of one bar, missing when an input is missing.
#[inline]
pub fn typprice_value(high: f64, low: f64, close: f64) -> f64 {
    let value = typprice_of([high, low, close]);
    if value.is_finite() { value } else { missing::nonfinite_term3(high, low, close, volas_numeric::scale::widened([high, low, close], 1, typprice_of)) }
}

#[inline(always)]
pub(super) fn typprice_of([high, low, close]: [f64; 3]) -> f64 {
    price_ieee!(typprice, high, low, close)
}

/// Weighted close price: `(high + low + 2*close) / 4`.
pub fn wclprice(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    wclprice_with(high, low, close, false)
}

/// Batch price with its inputs known bounded when `bounded` is true.
pub fn wclprice_with(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let reads = |i: usize| [high[i], low[i], close[i]];
    volas_numeric::algebra::compose(close.len(), 0, bounded, |i| wclprice_of(reads(i)), |i| missing::term(&reads(i), volas_numeric::scale::widened(reads(i), 1, wclprice_of)))
}

/// Weighted close of one bar, missing when an input is missing.
#[inline]
pub fn wclprice_value(high: f64, low: f64, close: f64) -> f64 {
    let value = wclprice_of([high, low, close]);
    if value.is_finite() { value } else { missing::nonfinite_term3(high, low, close, volas_numeric::scale::widened([high, low, close], 1, wclprice_of)) }
}

#[inline(always)]
pub(super) fn wclprice_of([high, low, close]: [f64; 3]) -> f64 {
    price_ieee!(wclprice, high, low, close)
}
