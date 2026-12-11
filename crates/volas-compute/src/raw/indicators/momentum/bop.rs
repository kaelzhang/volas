use volas_numeric::wide::Wide;
use crate::raw::indicators::volume::range_flow_plain;

/// Balance of Power: `(close − open)/(high − low)` (TA-Lib BOP). A bar with
/// a nonpositive range yields zero. Lookback 0.
#[cfg(test)]
pub fn bop(open: &[f64], high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    if !crate::missing::same_len(&[open, high, low, close]) { return Vec::new(); }
    (0..close.len()).map(|i| bop_value(open[i], high[i], low[i], close[i])).collect()
}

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
