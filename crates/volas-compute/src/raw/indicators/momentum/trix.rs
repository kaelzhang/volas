//! TRIX keeps the three EMA stages in the units of their rate of change.

use volas_numeric::ieee::near_decay;
use std::num::NonZeroUsize;
use volas_numeric::scale::{ScalePower, Magnitude};
use crate::raw::kernels;
use super::{roc_internal_value, roc_with};

const WORDS: usize = 3 + ScalePower::WORDS;

/// TRIX (TA-Lib): the one-row percent change of a triple SMA-seeded EMA.
/// Lookback is `3·(period-1) + 1`.
pub fn trix(close: &[f64], period: usize) -> Vec<f64> {
    let e3 = kernels::ema_cascade::<3>(close, period);
    if period > 1 && needs_scale(close, &e3) {
        return wide_series(close, period).0;
    }
    roc_with::<true, true>(&e3, 1)
}

fn needs_scale(close: &[f64], e3: &[f64]) -> bool {
    close.iter().chain(e3).copied().any(near_decay)
}

/// The three cascaded EMA stages and their common binary scale, if seeded.
pub fn trix_final_state(close: &[f64], period: usize) -> Option<Vec<f64>> {
    let e = if period == 1 {
        kernels::ema_cascade_final::<3>(close, period)?
    } else {
        let (values, state) = kernels::ema_cascade_with_state::<3>(close, period);
        if needs_scale(close, &values) {
            return wide_series(close, period).1;
        }
        state?
    };
    Some(Trix { ema: e, scale: ScalePower::PLAIN }.words().to_vec())
}

#[cold]
#[inline(never)]
fn wide_series(close: &[f64], period: usize) -> (Vec<f64>, Option<Vec<f64>>) {
    let mut out = vec![f64::NAN; close.len()];
    let Some(period) = NonZeroUsize::new(period) else { return (out, None); };
    let lead = close.iter().take_while(|x| x.is_nan()).count();
    let end = lead.saturating_add(3_usize.saturating_mul(period.get() - 1)).saturating_add(1);
    let Some(seed) = close.get(..end) else { return (out, None); };
    let scale = ScalePower::PLAIN.for_step(Magnitude::ZERO, Magnitude::peak(seed));
    let scaled: Vec<_> = seed.iter().map(|&x| scale.input(x)).collect();
    let Some(ema) = kernels::ema_cascade_final(&scaled, period.get()) else { return (out, None); };
    let mut trix = Trix { ema, scale };
    for (&input, slot) in close[end..].iter().zip(&mut out[end..]) {
        *slot = trix.step(input, period);
    }
    (out, Some(trix.words().to_vec()))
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
        scale.is_decay().then_some(Self { ema: [a, b, c], scale })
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
        if period.get() > 1 {
            self.scale = old_scale.for_step(Magnitude::peak(&self.ema), Magnitude::of(input));
        }
        if self.scale == old_scale {
            kernels::ema_cascade_step(&mut self.ema, self.scale.input(input), period);
            roc_internal_value(self.ema[2], prior)
        } else {
            self.step_rescaled(old_scale, prior, input, period)
        }
    }

    #[cold]
    #[inline(never)]
    fn step_rescaled(&mut self, old_scale: ScalePower, prior: f64, input: f64, period: NonZeroUsize) -> f64 {
        self.ema = self.ema.map(|value| self.scale.convert(value, old_scale));
        kernels::ema_cascade_step(&mut self.ema, self.scale.input(input), period);
        if prior == 0.0 {
            roc_internal_value(self.ema[2], 0.0)
        } else {
            let quotient = (self.scale.to_wide(self.ema[2]) / old_scale.to_wide(prior)).value();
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
    if trix.scale == ScalePower::PLAIN
        && (period.get() == 1 || tail.iter().copied().all(ScalePower::ordinary_input))
    {
        for &input in tail {
            let prior = trix.ema[2];
            kernels::ema_cascade_step(&mut trix.ema, input, period);
            out.push(roc_internal_value(trix.ema[2], prior));
        }
    } else {
        for &input in tail {
            out.push(trix.step(input, period));
        }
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
