//! The normalized true-range projections keep decaying ATR and EMA terms live.

#[cfg(test)]
use super::VolatilityCodec;
use volas_numeric::scale::ScaledState;
use volas_numeric::wide::Wide;
use super::{Atr, kcw_value, natr_value};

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
    pub(crate) fn kcw(self, ema: ScaledState<1>, mult: f64) -> f64 {
        let [value] = ema.words();
        if self.scale().exponent() <= 0 && ema.scale().is_plain() {
            return self.read_ratio(value, [mult, 2.0], |a, e| kcw_value(e, a, mult));
        }
        if value == 0.0 { return f64::NAN; }
        ((self.wide() * Wide::new(mult, 1)) / ema.scale().to_wide(value)).value()
    }
}

/// Normalized average true range, `100·ATR / close`.
#[cfg(test)]
pub fn natr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    VolatilityCodec::natr(period).pass([high, low, close], false, &mut ())
}

/// Keltner width, `2·mult·ATR / EMA(close)`, before rounding the two stages.
#[cfg(test)]
pub fn kcw(close: &[f64], high: &[f64], low: &[f64], ep: usize, ap: usize, mult: f64) -> Vec<f64> {
    VolatilityCodec::width(ep, ap, mult).pass([high, low, close], false, &mut ())
}
