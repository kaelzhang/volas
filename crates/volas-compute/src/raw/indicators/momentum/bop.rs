use volas_numeric::wide::Wide;
use crate::raw::indicators::volume::range_flow_plain;

/// Balance of Power of one bar, shared by batch recovery and continuation.
#[inline]
pub fn bop_value(open: f64, high: f64, low: f64, close: f64) -> f64 {
    let (change, width) = (close - open, high - low);
    if (change + width).is_finite() {
        range_flow_plain(change, width, 1.0)
    } else {
        recover([open, high, low, close])
    }
}

#[cold]
#[inline(never)]
fn recover([o, h, l, c]: [f64; 4]) -> f64 {
    if [o, h, l, c].iter().any(|value| value.is_nan()) { f64::NAN }
    else if h - l <= 0.0 { 0.0 }
    else if [o, h, l, c].iter().any(|value| value.is_infinite()) {
        (c - o) / (h - l)
    }
    else { (Wide::difference(c, o) / Wide::difference(h, l)).value() }
}
