use super::{FiniteKind, MaKind, MaStage};
use crate::raw::indicators::trend::cascade::trima_windows;
use volas_numeric::wide::{Wide, WideSum};
use volas_numeric::window::SlidingWideSum;

/// Finite smoothing over intermediate values whose float64 projections can overflow.
/// NaN retains its missing-value meaning. A finite result is returned once the
/// entire window is present, with the same inner and outer rounding as the stage.
pub struct FiniteMeanRecovery {
    period: usize,
    input_len: usize,
    input: SlidingWideSum,
    outer: Option<SlidingWideSum>,
    weighted: Option<WideSum>,
}

impl FiniteMeanRecovery {
    /// Create the accumulator for the given finite stage.
    pub fn new(stage: MaStage) -> Option<Self> {
        let MaKind::Finite(kind) = stage.kind else { return None; };
        let (input_len, outer) = match kind {
            FiniteKind::Trima => {
                let (a, b) = trima_windows(stage.period);
                (a, Some(SlidingWideSum::new(b)))
            }
            _ => (stage.period, None),
        };
        Some(Self {
            period: stage.period,
            input_len,
            input: SlidingWideSum::new(input_len),
            outer,
            weighted: matches!(kind, FiniteKind::Wma).then(WideSum::default),
        })
    }

    /// Push the next intermediate. Only infinite values read the scaled word.
    pub fn push(&mut self, plain: f64, scaled: f64, shift: i32) -> Option<Wide> {
        let value = if plain.is_infinite() {
            Wide::new(scaled, i64::from(shift))
        } else {
            Wide::of(plain)
        };
        if let Some(weighted) = &mut self.weighted {
            let len = self.input.len();
            if len == self.period {
                weighted.add_signed_sum(self.input.finite_expansion().expect("compact input domain"), -1.0);
            }
            let weight = (len + 1).min(self.period) as f64;
            if value.is_finite() {
                weighted.add_float_product_bounded(value, Wide::of(weight));
            }
        }
        self.input.push(value);
        if self.input.len() < self.input_len {
            return None;
        }
        let mean = if let Some(outer) = &mut self.outer {
            outer.push(self.input.mean());
            if outer.len() < self.period + 1 - self.input_len || outer.has_nonfinite() {
                return None;
            }
            outer.mean()
        } else if self.input.has_nonfinite() {
            return None;
        } else if let Some(weighted) = &self.weighted {
            let denom = Wide::of(self.period as f64) * Wide::of((self.period + 1) as f64) * Wide::of(0.5);
            weighted.mean(1) / denom
        } else {
            self.input.mean()
        };
        Some(mean)
    }
}
