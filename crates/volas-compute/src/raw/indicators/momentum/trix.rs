//! TRIX keeps the three EMA stages in the units of their rate of change.


#[cfg(test)]
use volas_numeric::ieee::near_decay;
#[cfg(test)]
use std::num::NonZeroUsize;
#[cfg(test)]
use volas_numeric::scale::{ScalePower, ScaledState};
#[cfg(test)]
use volas_numeric::wide::Wide;
#[cfg(test)]
use crate::raw::kernels;
#[cfg(test)]
use super::roc_internal_value;

/// TRIX (TA-Lib): the one-row percent change of a triple SMA-seeded EMA.
/// Lookback is `3·(period-1) + 1`.
#[cfg(test)]
pub fn trix(close: &[f64], period: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; close.len()];
    if let Some((seed, mut trix, period)) = seed_trix(close, period) {
        for (&input, slot) in close[seed + 1..].iter().zip(&mut out[seed + 1..]) {
            *slot = trix.step(input, period);
        }
    }
    out
}

#[cfg(test)]
fn seed_trix(close: &[f64], period: usize) -> Option<(usize, Trix, NonZeroUsize)> {
    let period = NonZeroUsize::new(period)?;
    let k = crate::raw::smoothing::ema_k(period.get());
    let (row, ema) = kernels::cascade_warmup_f64::<3>(close, period.get(), false, |prev, x| {
        crate::raw::smoothing::ema(prev, x, k)
    })?;
    if period.get() == 1 || !close[..=row].iter().chain(&ema).copied().any(near_decay) {
        return Some((row, Trix { ema, scale: ScalePower::PLAIN }, period));
    }
    let (row, values) = crate::raw::kernels::cascade_warmup_wide(close.iter().copied().map(Wide::of), [period.get(); 3], false)?;
    let state = ScaledState::from_wide_decay(values);
    Some((row, Trix { ema: state.words(), scale: state.scale() }, period))
}

#[cfg(test)]
struct Trix {
    ema: [f64; 3],
    scale: ScalePower,
}

#[cfg(test)]
impl Trix {
    #[inline]
    #[cfg(test)]
    fn step(&mut self, input: f64, period: NonZeroUsize) -> f64 {
        let old_scale = self.scale;
        let prior = self.ema[2];
        if period.get() == 1 {
            kernels::ema_cascade_step(&mut self.ema, input, period);
            return roc_internal_value(self.ema[2], prior);
        }
        let mut state = ScaledState::scaled(self.ema, old_scale);
        state.advance_signed_decay(input, || volas_numeric::scale::lower(input), |mut words, x| {
            kernels::ema_cascade_step(&mut words, x, period);
            words
        });
        self.ema = state.words();
        self.scale = state.scale();
        if self.scale == old_scale || prior == 0.0 {
            roc_internal_value(self.ema[2], prior)
        } else {
            let quotient = ScalePower::ratio(self.ema[2], self.scale, prior, old_scale).value();
            roc_internal_value(quotient, 1.0)
        }
    }
}
