#[cfg(test)]
use crate::missing;
#[cfg(test)]
use volas_numeric::algebra::{relative_change, relative_change_rounded};
// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------


/// Candlestick style. Parsing the DSL string (`"bullish"` / `"bearish"`) is the
/// directive layer's job — this numeric kernel takes a typed value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// close > open.
    Bullish,
    /// close < open.
    Bearish,
}

/// Whether each candle matches `style` (`Bullish` => close > open); missing when
/// either price is.
#[cfg(test)]
pub fn style(style: Style, open: &[f64], close: &[f64]) -> Vec<Option<bool>> {
    if open.len() != close.len() { return Vec::new(); }
    let want = match style {
        Style::Bullish => std::cmp::Ordering::Greater,
        Style::Bearish => std::cmp::Ordering::Less,
    };
    (0..open.len()).map(|i| {
        if missing::any_of(&[open[i], close[i]]) { None }
        else { close[i].partial_cmp(&open[i]).map(|o| o == want) }
    }).collect()
}

/// Percentage change over `period`, computed as `(current - prior) / prior`.
#[cfg(test)]
pub fn change(data: &[f64], period: usize) -> Vec<f64> {
    let Some(shift) = period.checked_sub(1).filter(|&shift| shift < data.len()) else {
        return vec![f64::NAN; data.len()];
    };
    let reads = |i| [data[i], data[i - shift]];
    let mut result = missing::map_terms_in(data.len(), shift, false, None, 0, reads, |_, [current, prior]| {
        std::hint::select_unpredictable(prior == 0.0, f64::NAN, relative_change_rounded(current, prior) + 0.0)
    })
    .expect("change allocation");
    if volas_core::missing::any_nonfinite(&result[shift..]) {
        volas_numeric::algebra::settle(&mut result, shift, |i| {
            let [current, prior] = reads(i);
            if prior == 0.0 { f64::NAN } else { missing::term(&[current, prior], relative_change(current, prior) + 0.0) }
        });
    }
    result
}
