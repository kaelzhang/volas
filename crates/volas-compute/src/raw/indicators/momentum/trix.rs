//! TRIX keeps the three EMA stages in the units of their rate of change.

use volas_numeric::ieee::near_decay;
use std::num::NonZeroUsize;
use volas_numeric::scale::{ScalePower, ScaledState};
use volas_numeric::wide::Wide;
use crate::raw::kernels;
use super::roc_internal_value;

const WORDS: usize = 3 + ScalePower::WORDS;

/// TRIX (TA-Lib): the one-row percent change of a triple SMA-seeded EMA.
/// Lookback is `3·(period-1) + 1`.
pub fn trix(close: &[f64], period: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; close.len()];
    if let Some((seed, mut trix, period)) = seed_trix(close, period) {
        for (&input, slot) in close[seed + 1..].iter().zip(&mut out[seed + 1..]) {
            *slot = trix.step(input, period);
        }
    }
    out
}

/// The three cascaded EMA stages and their common binary scale, if seeded.
pub fn trix_final_state(close: &[f64], period: usize) -> Option<Vec<f64>> {
    let (seed, mut trix, period) = seed_trix(close, period)?;
    for &input in &close[seed + 1..] {
        trix.step(input, period);
    }
    Some(trix.words().to_vec())
}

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

struct Trix {
    ema: [f64; 3],
    scale: ScalePower,
}

impl Trix {
    fn read_in<const COMPLETE: bool>(state: &[f64]) -> Option<Self> {
        let &[a, b, c, lo, hi] = state else { return None; };
        if COMPLETE && (!a.is_finite() || !b.is_finite() || !c.is_finite()) { return None; }
        let scale = ScalePower::decode(&[lo, hi])?;
        (scale.is_decay() || scale == ScalePower::LOWERED).then_some(Self { ema: [a, b, c], scale })
    }

    fn words(&self) -> [f64; WORDS] {
        let [a, b, c] = self.ema;
        let [lo, hi] = self.scale.encode();
        [a, b, c, lo, hi]
    }

    #[inline]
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

/// Append only the new rows of TRIX and return the continued state.
pub fn trix_resume(
    close: &[f64], period: usize, from: usize, state: &[f64; WORDS], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let period = NonZeroUsize::new(period)?;
    let tail = close.get(from..)?;
    let mut trix = Trix::read_in::<false>(state)?;
    out.reserve(tail.len());
    for &input in tail {
        out.push(trix.step(input, period));
    }
    Some(trix.words().to_vec())
}

/// Scalar continuation with the same state as the batch resume.
pub fn trix_resume_one(close: &[f64], period: usize, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    let period = NonZeroUsize::new(period)?;
    let mut trix = Trix::read_in::<false>(state)?;
    let next: &mut [f64; WORDS] = next.try_into().ok()?;
    let value = trix.step(*close.get(row)?, period);
    *next = trix.words();
    Some(value)
}

/// Validate the scale and layout of a persisted TRIX state.
#[doc(hidden)]
pub fn trix_state_admits(state: &[f64]) -> bool {
    Trix::read_in::<true>(state).is_some()
}
