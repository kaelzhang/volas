// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

// The boolean tools return truths that carry presence: `None` is a
// missing truth — a comparison with a missing (NaN) operand, or a window reaching
// before the series start — and windows combine them with Kleene logic.

/// Kleene AND of each row's last `k` truths: `false` as soon as one present `false`
/// is in the window, `true` when the window is full and every truth in it is `true`,
/// missing otherwise (rows before the series start are missing). `k == 0` has no
/// window: every row is missing (the directive boundary rejects it).
use crate::missing;
use volas_numeric::algebra::{relative_change, relative_change_rounded};
pub fn all_of_last(truths: &[Option<bool>], k: usize) -> Vec<Option<bool>> {
    (0..truths.len())
        .map(|i| {
            let window = &truths[(i + 1).saturating_sub(k)..=i];
            if k == 0 {
                None
            } else if window.contains(&Some(false)) {
                Some(false)
            } else if i + 1 >= k && window.iter().all(|t| *t == Some(true)) {
                Some(true)
            } else {
                None
            }
        })
        .collect()
}

/// Whether values strictly increase (`direction > 0`) / decrease (`< 0`) over each
/// row's last `repeat` steps (the last `repeat + 1` values): the Kleene AND of the
/// steps, a step with a missing value being missing. `direction == 0` never holds.
pub fn increase(data: &[f64], repeat: usize, direction: i32) -> Vec<Option<bool>> {
    let want = match direction.signum() {
        1 => Some(std::cmp::Ordering::Greater),
        -1 => Some(std::cmp::Ordering::Less),
        _ => None,
    };
    let steps: Vec<Option<bool>> = (0..data.len())
        .map(|j| {
            let prev = data.get(j.wrapping_sub(1))?; // the first value has no step
            if missing::any_of(&[data[j], *prev]) { None }
            else { data[j].partial_cmp(prev).map(|o| Some(o) == want) }
        })
        .collect();
    all_of_last(&steps, repeat)
}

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

/// Whether a boolean condition holds for `repeat` consecutive periods (the Kleene
/// AND of [`all_of_last`]).
pub fn repeat(data: &[Option<bool>], repeat: usize) -> Vec<Option<bool>> {
    all_of_last(data, repeat)
}

/// Percentage change over `period`, computed as `(current - prior) / prior`.
pub fn change(data: &[f64], period: usize) -> Vec<f64> {
    let Some(shift) = period.checked_sub(1).filter(|&shift| shift < data.len()) else {
        return vec![f64::NAN; data.len()];
    };
    let reads = |i| [data[i], data[i - shift]];
    let mut result = missing::map_terms(data.len(), shift, false, reads, |_, [current, prior]| {
        std::hint::select_unpredictable(prior == 0.0, f64::NAN, relative_change_rounded(current, prior) + 0.0)
    });
    if volas_core::missing::any_nonfinite(&result[shift..]) {
        volas_numeric::algebra::settle(&mut result, shift, |i| {
            let [current, prior] = reads(i);
            if prior == 0.0 { f64::NAN } else { missing::term(&[current, prior], relative_change(current, prior) + 0.0) }
        });
    }
    result
}
