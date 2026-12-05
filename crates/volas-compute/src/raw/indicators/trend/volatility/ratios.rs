//! The normalized true-range projections keep decaying ATR and EMA terms live.

use volas_numeric::scale::ScaledState;
use volas_numeric::wide::Wide;
use super::{Atr, VolatilityCodec, kcw_value, natr_value};

impl Atr {
    #[inline]
    pub(super) fn natr(self, close: f64) -> f64 {
        if self.scale().exponent() <= 0 {
            return self.read_ratio(close, [100.0, 1.0], natr_value);
        }
        if close == 0.0 && !self.stored().is_nan() { return 0.0; }
        ((self.wide() / Wide::of(close)) * Wide::of(100.0)).value()
    }

    #[inline]
    pub(super) fn kcw(self, ema: ScaledState<1>, mult: f64) -> f64 {
        let [value] = ema.words();
        if self.scale().exponent() <= 0 && ema.scale().is_plain() {
            return self.read_ratio(value, [mult, 2.0], |a, e| kcw_value(e, a, mult));
        }
        if value == 0.0 { return f64::NAN; }
        ((self.wide() * Wide::new(mult, 1)) / ema.scale().to_wide(value)).value()
    }
}

/// Normalized average true range, `100·ATR / close`.
pub fn natr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    VolatilityCodec::natr(period).pass([high, low, close], false, &mut ())
}

/// The Wilder state and binary scale after the last complete NATR row.
pub fn natr_final_state(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Option<Vec<f64>> {
    VolatilityCodec::natr(period).raw_state([high, low, close])
}

/// Keltner width, `2·mult·ATR / EMA(close)`, before rounding the two stages.
pub fn kcw(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64) -> Vec<f64> {
    VolatilityCodec::width(ep, ap, mult).pass([high, low, close], false, &mut ())
}

/// Both active averages after their seeds.
pub fn kcw_final_state(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize) -> Option<Vec<f64>> {
    VolatilityCodec::width(ep, ap, 0.0).raw_state([high, low, close])
}

/// Append the new normalized range values and return the continued state.
pub fn natr_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    VolatilityCodec::natr(period).raw_resume([high, low, close], from, state, out)
}

/// One normalized range value and its new state.
pub fn natr_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    VolatilityCodec::natr(period).raw_step([high, low, close], row, state, next)
}

/// Append the new Keltner widths and snapshot both stages.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume(
    close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64,
    from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    VolatilityCodec::width(ep, ap, mult).raw_resume([high, low, close], from, state, out)
}

/// One Keltner width and its new state.
#[allow(clippy::too_many_arguments)]
pub fn kcw_resume_one(
    close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64,
    row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    VolatilityCodec::width(ep, ap, mult).raw_step([high, low, close], row, state, next)
}

#[doc(hidden)]
pub fn natr_state_admits(state: &[f64]) -> bool {
    VolatilityCodec::natr(1).decode::<true>(state, 0.0).is_some()
}

#[doc(hidden)]
pub fn kcw_state_admits(state: &[f64]) -> bool {
    VolatilityCodec::width(1, 1, 0.0).decode::<true>(state, 0.0).is_some()
}
