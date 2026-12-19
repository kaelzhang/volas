//! Exponentially weighted means and moments on present rows. The fast recurrence
//! uses native floats and transfers the live state to a wider exponent range
//! before tiny weights, out-of-band observations or decay can erase a moment.

use std::ops::Div;

use super::{validate_alpha, validate_pair};
use crate::missing::{KernelRow, ObservationPlan, is_nan};
use volas_core::missing::{CellFact, JointCellFact, joint_cell_fact};
use crate::Clock;
use volas_numeric::exact::{Center, Compensated, StepWeights};
use volas_numeric::ieee::{is_ordinary, two_sum};
use volas_numeric::wide::Wide;

// The mean can carry another weight before it enters the moment update.
const MIN_MOMENT_WEIGHT: f64 = f64::from_bits((1023 - 100) << 52);
const MIN_MEAN_WEIGHT: f64 = f64::from_bits((1023 - 156) << 52);
// The smallest nonzero 1 - alpha. The native moment guard allows for this
// much decay of a carried moment in one update.
const MIN_DECAY: f64 = f64::from_bits((1023 - 53) << 52);

#[derive(Clone, Copy)]
struct Weights {
    decay: (f64, f64),
    new: f64,
    adjust: bool,
    ignore_na: bool,
    minimum: usize,
}

impl Weights {
    fn new(alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize) -> Self {
        Self { decay: two_sum(1.0, -alpha), new: if adjust { 1.0 } else { alpha },
            adjust, ignore_na, minimum: min_periods.max(1) }
    }

    #[inline(always)]
    fn decayed<T: Number>(self, weight: T) -> T {
        weight * T::from(self.decay.0)
    }

    #[inline(always)]
    fn decayed_pair<T: Number>(self, weight: (T, T)) -> (T, T) {
        StepWeights::mul_pair(weight, (T::from(self.decay.0), T::from(self.decay.1)))
    }

    #[inline(always)]
    fn decays_gap(self, observations: usize) -> bool {
        !self.ignore_na && observations != 0
    }

    #[inline(always)]
    fn mean_new_weight<T: Number>(self, old: T) -> T {
        // pandas' recursive mean with com=1 assigns the decayed weight's
        // complement to the new observation. Moments use the fixed alpha.
        if !self.adjust && self.new == 0.5 { T::from(1.0) - old } else { T::from(self.new) }
    }
}

/// Closed compile-time moment modes (eliminates invalid `(PAIRED=false, CORRELATION=true)` states).
trait MomentMode {
    const PAIRED: bool;
    const CORRELATION: bool;
    const DEVIATION: bool;
}

struct VarianceMode;
impl MomentMode for VarianceMode {
    const PAIRED: bool = false;
    const CORRELATION: bool = false;
    const DEVIATION: bool = false;
}

struct DeviationMode;
impl MomentMode for DeviationMode {
    const PAIRED: bool = false;
    const CORRELATION: bool = false;
    const DEVIATION: bool = true;
}

struct CovarianceMode;
impl MomentMode for CovarianceMode {
    const PAIRED: bool = true;
    const CORRELATION: bool = false;
    const DEVIATION: bool = false;
}

struct CorrelationMode;
impl MomentMode for CorrelationMode {
    const PAIRED: bool = true;
    const CORRELATION: bool = true;
    const DEVIATION: bool = false;
}

struct State<T> {
    means: [Center<T>; 2],
    cov: T,
    // Paired moments keep a correction even when their ordinary read is safe.
    cross: (T, T),
    cross_bound: T,
    vx: T,
    vy: T,
    weight: (T, T),
    // Sum of products of distinct weights, counting each pair once. Computing
    // it from the difference of two squares would lose small weights.
    cross_weight: T,
    observations: usize,
}

impl<T: Number> State<T> {
    fn new() -> Self {
        Self { means: [Center::default(); 2], cov: T::default(),
            cross: (T::default(), T::default()), cross_bound: T::default(), vx: T::default(), vy: T::default(),
            weight: (T::from(1.0), T::default()), cross_weight: T::default(), observations: 0 }
    }

    #[inline(always)]
    fn seed<M: MomentMode>(&mut self, x: f64, y: f64) {
        let x = T::from(x);
        let y = if M::PAIRED { T::from(y) } else { x };
        self.means = [Center::exact(x), Center::exact(y)];
        self.observations = 1;
    }

    #[inline(always)]
    fn ratio_pair(weight: (T, T), total: (T, T), ratio: T, inv: T) -> (T, T) {
        let residual = T::mul_add(-ratio, total.1, T::mul_add(-ratio, total.0, weight.0) + weight.1);
        (ratio, residual * inv)
    }

    #[inline(always)]
    fn deviation_pair(value: T, center: Center<T>) -> (T, T) {
        let (hi, lo) = T::two_diff(value, center.high());
        T::two_sum(hi, lo - center.low())
    }

    #[inline(always)]
    fn observe<M: MomentMode, const ADJUST: bool>(&mut self, x: f64, y: f64, w: Weights) -> bool {
        let x = T::from(x);
        let y = if M::PAIRED { T::from(y) } else { x };
        let [mx, my] = self.means;
        let old = w.decayed_pair(self.weight);
        let new = T::from(w.new);
        let total = StepWeights::add_nonneg(old, new);
        let inv = T::from(1.0) / total.0;
        let (old_ratio, new_ratio) = (old.0 * inv, new * inv);
        let dx_exact = mx.exact_deviation(x);
        let dy_exact = if M::PAIRED { my.exact_deviation(y) } else { dx_exact };
        let (dx, dy) = (dx_exact.value(), dy_exact.value());
        if !T::deviations_fit::<M>(dx, dy) {
            return false;
        }
        let anchor_value = old.0.le_nonneg(new);
        let step = StepWeights::new(old, new, total, inv, old_ratio, new_ratio, anchor_value);
        self.observations += 1;
        let factor = old_ratio * new_ratio;
        let weighted_prior = old_ratio * self.cov;
        let weighted_delta = factor * (dx * dy);
        let plain = weighted_prior + weighted_delta;
        self.cov = plain;
        if M::PAIRED {
            let old_step = Self::ratio_pair(old, total, old_ratio, inv);
            let new_step = Self::ratio_pair((new, T::default()), total, new_ratio, inv);
            let pair_weight = StepWeights::mul_pair(old_step, new_step);
            let delta = StepWeights::mul_pair(Self::deviation_pair(x, mx), Self::deviation_pair(y, my));
            let prior = StepWeights::mul_pair(old_step, self.cross);
            let term = StepWeights::mul_pair(pair_weight, delta);
            let (hi, lo) = T::two_sum(prior.0, term.0);
            self.cross = T::two_sum(hi, (lo + prior.1) + term.1);

            let local = (weighted_prior.abs() + weighted_delta.abs()) * T::from(8.0 * f64::EPSILON);
            self.cross_bound = old_ratio * self.cross_bound + local;
            if plain.abs().le_nonneg(self.cross_bound) {
                self.cov = self.cross.0 + self.cross.1;
            }
        }
        if M::CORRELATION {
            self.vx = old_ratio * self.vx + factor * (dx * dx);
            self.vy = old_ratio * self.vy + factor * (dy * dy);
        }
        self.means[0] = mx.weighted_step(x, dx_exact, step);
        if M::PAIRED {
            self.means[1] = my.weighted_step(y, dy_exact, step);
        }
        self.cross_weight = self.cross_weight * T::from(w.decay.0 * w.decay.0) + old.0 * new;
        if ADJUST {
            self.weight = total;
        } else {
            self.cross_weight = self.cross_weight / (total.0 * total.0);
            self.weight = (T::from(1.0), T::default());
        }
        true
    }

    #[inline(always)]
    fn decay(&mut self, w: Weights) {
        self.cross_weight = self.cross_weight * T::from(w.decay.0 * w.decay.0);
        self.weight = w.decayed_pair(self.weight);
    }

    #[inline(always)]
    fn skip(&mut self, w: Weights) {
        if w.decays_gap(self.observations) {
            self.decay(w);
        }
    }

    #[inline]
    fn read<M: MomentMode>(&self, bias: bool, w: Weights) -> f64 {
        if self.observations < w.minimum {
            return f64::NAN;
        }
        if M::CORRELATION {
            // The variances come from the same paired observations as the covariance.
            // Dividing separately keeps the deviation product out of the calculation.
            if !self.vx.positive() || !self.vy.positive() {
                return f64::NAN;
            }
            let corr = if self.vx == self.vy { self.cov / self.vx }
                else { (self.cov / self.vx.sqrt()) / self.vy.sqrt() };
            return corr.to_float().clamp(-1.0, 1.0);
        }
        let cov = if bias {
            self.cov
        } else {
            if !self.cross_weight.positive() {
                return f64::NAN;
            }
            let numerator = self.weight.0 * self.weight.0;
            let denominator = self.cross_weight + self.cross_weight;
            (numerator / denominator) * self.cov
        };
        if M::DEVIATION { cov.sqrt().to_float() } else { cov.to_float() }
    }
}

impl From<State<f64>> for State<Wide> {
    fn from(s: State<f64>) -> Self {
        Self { means: s.means.map(|c| c.map(Wide::from)), cov: s.cov.into(),
            cross: (s.cross.0.into(), s.cross.1.into()), cross_bound: s.cross_bound.into(),
            vx: s.vx.into(), vy: s.vy.into(), weight: (s.weight.0.into(), s.weight.1.into()),
            cross_weight: s.cross_weight.into(), observations: s.observations }
    }
}

volas_numeric::fma_dispatch! {
    #[inline(never)]
    fn run[M: MomentMode, const ADJUST: bool]::[M, ADJUST](
        x: &[f64], y: &[f64], w: Weights, bias: bool, out: &mut [f64],
    ) {
        if w.new < MIN_MOMENT_WEIGHT {
            extend::<M>(out, x, y, State::new(), w, bias, f64::NAN);
            return;
        }

        let mut state = State::<f64>::new();
        let mut last = f64::NAN;
        let mut start = 0;
        for (row, ((slot, &xi), &yi)) in out.iter_mut().zip(x).zip(y).enumerate() {
            let present = if M::PAIRED { is_ordinary(xi) & is_ordinary(yi) } else { is_ordinary(xi) };
            if present {
                state.seed::<M>(xi, yi);
                last = state.read::<M>(bias, w);
                *slot = last;
                start = row + 1;
                break;
            }
            if is_nan(xi) || (M::PAIRED && is_nan(yi)) {
                *slot = f64::NAN;
                start = row + 1;
                continue;
            }
            extend::<M>(&mut out[row..], &x[row..], &y[row..], state.into(), w, bias, f64::NAN);
            return;
        }

        for (offset, ((slot, &xi), &yi)) in out[start..].iter_mut().zip(&x[start..]).zip(&y[start..]).enumerate() {
            let present = if M::PAIRED { is_ordinary(xi) & is_ordinary(yi) } else { is_ordinary(xi) };
            if present && (w.decay.0 == 0.0 || !state.near_underflow::<M>())
                && state.observe::<M, ADJUST>(xi, yi, w)
            {
                last = state.read::<M>(bias, w);
                *slot = last;
                continue;
            }
            if !present {
                if let Some((weight, cross_weight)) = skip_native_gap::<M>(
                    xi, yi, state.weight, state.cross_weight, state.observations, w,
                ) {
                    state.weight = weight;
                    state.cross_weight = cross_weight;
                    *slot = last;
                    continue;
                }
            }
            let row = start + offset;
            extend::<M>(&mut out[row..], &x[row..], &y[row..], state.into(), w, bias, last);
            break;
        }
    }
}

#[cold]
#[inline(never)]
fn skip_native_gap<M: MomentMode>(
    x: f64, y: f64, weight: (f64, f64), cross_weight: f64, observations: usize, w: Weights,
) -> Option<((f64, f64), f64)> {
    let missing = is_nan(x) || (M::PAIRED && is_nan(y));
    if !missing || !gap_fits_native(weight.0, observations, w) {
        return None;
    }
    let next = if w.decays_gap(observations) {
        (w.decayed_pair(weight), cross_weight * (w.decay.0 * w.decay.0))
    } else {
        (weight, cross_weight)
    };
    Some(next)
}

#[cold]
#[inline(never)]
fn gap_fits_native(weight: f64, observations: usize, w: Weights) -> bool {
    // Check the old weight at the next observation. Pass scalars so the native
    // moment state can stay in registers across ordinary rows.
    !w.decays_gap(observations) || w.decay.0 == 0.0 || weight * (w.decay.0 * w.decay.0) >= MIN_DECAY
}

impl State<f64> {
    #[inline(always)]
    fn near_underflow<M: MomentMode>(&self) -> bool {
        // A nonzero decay is at least 2^-53. Change units while the
        // carried moments still have a full significand before the next step.
        const MOMENT_FLOOR: f64 = f64::from_bits((1023 - 958) << 52);
        volas_numeric::ieee::below_floor(self.cov, MOMENT_FLOOR)
            | (M::CORRELATION && (volas_numeric::ieee::below_floor(self.vx, MOMENT_FLOOR) | volas_numeric::ieee::below_floor(self.vy, MOMENT_FLOOR)))
    }
}

#[cold]
#[inline(never)]
fn extend<M: MomentMode>(
    out: &mut [f64], x: &[f64], y: &[f64], mut state: State<Wide>, w: Weights, bias: bool, mut last: f64,
) {
    for ((slot, &x), &y) in out.iter_mut().zip(x).zip(y) {
        if is_nan(x) || (M::PAIRED && is_nan(y)) {
            state.skip(w);
            // A gap preserves the previous result while the weights decay.
            *slot = last;
        } else {
            if state.observations == 0 {
                state.seed::<M>(x, y);
            } else if w.adjust {
                state.observe::<M, true>(x, y, w);
            } else {
                state.observe::<M, false>(x, y, w);
            }
            last = state.read::<M>(bias, w);
            *slot = last;
        }
    }
}

struct MeanState<T> {
    mean: T,
    weight: T,
    observations: usize,
}

impl From<MeanState<f64>> for MeanState<Wide> {
    fn from(s: MeanState<f64>) -> Self {
        Self { mean: s.mean.into(), weight: s.weight.into(), observations: s.observations }
    }
}

impl<T: Number> MeanState<T> {
    #[inline(always)]
    fn skip(&mut self, w: Weights) {
        if w.decays_gap(self.observations) {
            self.weight = w.decayed(self.weight);
        }
    }

    #[inline(always)]
    fn read(&self, w: Weights) -> f64 {
        if self.observations >= w.minimum { self.mean.to_float() } else { f64::NAN }
    }
}

fn mean_into(data: &[f64], w: Weights, out: &mut [f64]) {
    if w.new < MIN_MEAN_WEIGHT {
        tiny_weight_mean(data, w, out);
        return;
    }

    let mut state = MeanState { mean: f64::NAN, weight: 1.0, observations: 0 };
    let mut out_value = f64::NAN;
    for (row, &x) in data.iter().enumerate() {
        if !is_nan(x) {
            if state.observations == 0 {
                state.mean = x;
                state.observations = 1;
            } else {
                let old = w.decayed(state.weight);
                if state.mean != x {
                    let new = w.mean_new_weight(old);
                    let om = old * state.mean;
                    let nx = new * x;
                    let num = om + nx;
                    let next = num / (old + new);
                    if !next.is_finite() {
                        // The weighted sum can overflow even when the mean fits.
                        state.mean = volas_numeric::scale::widened(
                            [state.mean, x], 1, |[mean, x]| (old * mean + new * x) / (old + new),
                        );
                    } else if (om.abs() < f64::MIN_POSITIVE && state.mean != 0.0)
                        || (nx.abs() < f64::MIN_POSITIVE && x != 0.0)
                        || (next.abs() < f64::MIN_POSITIVE && num != 0.0)
                    {
                        extend_mean(&mut out[row..], &data[row..], state.into(), w, out_value);
                        break;
                    } else {
                        state.mean = next;
                    }
                }
                state.observations += 1;
                state.weight = if w.adjust { old + w.new } else { 1.0 };
            }
        } else if w.decays_gap(state.observations) {
            if !gap_fits_native(state.weight, state.observations, w) {
                extend_mean(&mut out[row..], &data[row..], state.into(), w, out_value);
                break;
            }
            state.skip(w);
        }
        out_value = state.read(w);
        out[row] = out_value;
    }
}

#[cold]
#[inline(never)]
fn extend_mean(out: &mut [f64], data: &[f64], mut state: MeanState<Wide>, w: Weights, mut value: f64) {
    for (slot, &x) in out.iter_mut().zip(data) {
        if is_nan(x) {
            state.skip(w);
        } else {
            state.observations += 1;
            let x = Wide::from(x);
            let old = w.decayed(state.weight);
            let new = w.mean_new_weight(old);
            let total = old + new;
            if state.mean != x {
                state.mean = (old * state.mean + new * x) / total;
            }
            state.weight = if w.adjust { total } else { Wide::from(1.0) };
            value = state.read(w);
        }
        *slot = value;
    }
}

/// A recursive mean whose new weight may be too small to accumulate in float64.
#[cold]
#[inline(never)]
fn tiny_weight_mean(data: &[f64], w: Weights, out: &mut [f64]) {
    let weight = Wide::from(w.new);
    let mut mean = Wide::default();
    let mut count = 0;
    for (slot, &x) in out.iter_mut().zip(data) {
        if !is_nan(x) {
            let x = Wide::from(x);
            // The decay across any missing row rounds to 1 at this weight.
            mean = if count == 0 { x } else { mean + weight * (x - mean) };
            count += 1;
        }
        *slot = if count >= w.minimum { mean.to_float() } else { f64::NAN };
    }
}

fn moments_into<M: MomentMode>(x: &[f64], y: &[f64], w: Weights, bias: bool, out: &mut [f64]) {
    if w.adjust {
        run::<M, true>(x, y, w, bias, out);
    } else {
        run::<M, false>(x, y, w, bias, out);
    }
}

/// Exponentially weighted moving (EWM) statistic to compute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EwmMetric {
    /// Exponentially weighted sum.
    Sum,
    /// Exponentially weighted mean.
    Mean,
    /// Exponentially weighted variance (`bias = true` omits the finite-sample bias correction).
    Var { bias: bool },
    /// Exponentially weighted standard deviation (`bias = true` omits the finite-sample bias correction).
    Std { bias: bool },
    /// Pairwise exponentially weighted covariance (`bias = true` omits the finite-sample bias correction).
    Cov { bias: bool },
    /// Pairwise exponentially weighted correlation.
    Corr,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ewm_into(
    x: &[f64],
    y: Option<&[f64]>,
    alpha: f64,
    adjust: bool,
    ignore_na: bool,
    min_periods: usize,
    metric: EwmMetric,
    out: &mut [f64],
) -> volas_core::Result<()> {
    validate_alpha(alpha)?;
    validate_pair(x, y.unwrap_or(x))?;
    validate_pair(x, out)?;
    let y = y.unwrap_or(x);
    let w = Weights::new(alpha, adjust, ignore_na, min_periods);
    match metric {
        EwmMetric::Sum => sum_into(x, alpha, ignore_na, min_periods, out),
        EwmMetric::Mean => mean_into(x, w, out),
        EwmMetric::Var { bias } => moments_into::<VarianceMode>(x, x, w, bias, out),
        EwmMetric::Std { bias } => moments_into::<DeviationMode>(x, x, w, bias, out),
        EwmMetric::Cov { bias } => moments_into::<CovarianceMode>(x, y, w, bias, out),
        EwmMetric::Corr => moments_into::<CorrelationMode>(x, y, w, false, out),
    }
    Ok(())
}

impl EwmMetric {
    pub(super) fn paired(self) -> bool {
        matches!(self, Self::Cov { .. } | Self::Corr)
    }

    fn mathematical_minimum(self, alpha: f64) -> usize {
        let unbiased = matches!(self, Self::Cov { bias: false } | Self::Var { bias: false } | Self::Std { bias: false });
        if unbiased && alpha == 1.0 { usize::MAX }
        else if unbiased || matches!(self, Self::Corr) { 2 }
        else { 1 }
    }

    pub(super) fn first_present(self, minimum: usize, alpha: f64) -> Option<usize> {
        let required = self.mathematical_minimum(alpha);
        (required != usize::MAX).then_some(minimum.max(required) - 1)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate(
    x: &[f64], y: &[f64], rows: &ObservationPlan,
    alpha: f64, adjust: bool, clock: Clock, minimum: usize, metric: EwmMetric,
    out: &mut [f64], validity: &mut volas_core::AdmittedValidityBuilder<'_, '_>,
) -> volas_core::Result<()> {
    let paired = metric.paired();
    let finite = (0..x.len()).find(|&row| match rows.row(row) {
        KernelRow::Gap => false,
        KernelRow::NaN => true,
        KernelRow::Value => matches!(
            joint_cell_fact([x[row], if paired { y[row] } else { x[row] }]
                .map(|value| CellFact::of_f64(Some(value)))),
            JointCellFact::PositiveInfinity | JointCellFact::NegativeInfinity | JointCellFact::MixedInfinity
        ),
    }).unwrap_or(x.len());
    let observations = clock == Clock::Observations;
    ewm_into(
        &x[..finite], paired.then_some(&y[..finite]), alpha, adjust, observations,
        minimum, metric, &mut out[..finite],
    )?;
    let moment = !matches!(metric, EwmMetric::Mean | EwmMetric::Sum);
    let mathematical = metric.mathematical_minimum(alpha);
    let options = volas_core::ReductionOptions { min_count: minimum.max(1), ..Default::default() };
    let mut has_nan = false;
    let mut count = 0;
    let mut special = f64::NAN;
    let mut poisoned = false;
    for (row, slot) in out.iter_mut().enumerate() {
        let class = rows.row(row);
        if class != KernelRow::Gap {
            count += 1;
        }
        has_nan |= class == KernelRow::NaN;
        if row >= finite {
            if class == KernelRow::NaN || (moment && class != KernelRow::Gap) {
                poisoned = true;
            }
            if !poisoned {
                if row == finite {
                    special = x[row];
                } else if class == KernelRow::Value {
                    special = crate::raw::smoothing::weighted_special(special, x[row], alpha)
                        .expect("a non-finite weighted recurrence");
                    poisoned = special.is_nan();
                } else if !observations && alpha == 1.0 && matches!(metric, EwmMetric::Sum) {
                    poisoned = true;
                }
            }
            *slot = if poisoned { f64::NAN } else { special };
        }
        let result = super::classify::float_special(count, false, has_nan, options, mathematical)?;
        if let Some(Some(value)) = result { *slot = value; }
        validity.push(result != Some(None))?;
    }
    Ok(())
}

fn sum_into(data: &[f64], alpha: f64, ignore_na: bool, min_periods: usize, out: &mut [f64]) {
    let decay = 1.0 - alpha;
    let minimum = min_periods.max(1);
    let mut s = f64::NAN;
    let mut nobs = 0usize;
    for (&x, slot) in data.iter().zip(out.iter_mut()) {
        let is_obs = !crate::missing::is_nan(x);
        nobs += is_obs as usize;
        if !s.is_nan() {
            if is_obs || !ignore_na {
                s *= decay;
                if is_obs {
                    s += x;
                }
            }
        } else if is_obs {
            s = x;
        }
        *slot = if nobs >= minimum { s } else { f64::NAN };
    }
    // Nonzero decay cannot clear a plain infinity. Zero decay cannot create one.
    if s.is_infinite() {
        ewm_sum_recover(data, decay, ignore_na, minimum, out);
    }
}

#[cold]
#[inline(never)]
fn ewm_sum_recover(data: &[f64], decay: f64, ignore_na: bool, minimum: usize, out: &mut [f64]) {
    let wide_decay = Wide::of(decay);
    let mut wide = Wide::of(0.0);
    let mut sum = f64::NAN;
    let mut nobs = 0;
    for (&x, slot) in data.iter().zip(out) {
        let is_obs = !crate::missing::is_nan(x);
        nobs += is_obs as usize;
        if is_obs || !ignore_na {
            if sum.is_infinite() {
                wide = wide * wide_decay;
                if is_obs {
                    wide = wide + Wide::of(x);
                }
                sum = wide.value();
            } else if !sum.is_nan() {
                sum *= decay;
                if is_obs {
                    let next = sum + x;
                    if next.is_infinite() {
                        wide = Wide::of(sum) + Wide::of(x);
                    }
                    sum = next;
                }
            } else if is_obs {
                sum = x;
            }
        }
        *slot = if nobs >= minimum { sum } else { f64::NAN };
    }
}

trait Number: Compensated + PartialEq + From<f64> + Div<Output = Self> {
    fn deviations_fit<M: MomentMode>(dx: Self, dy: Self) -> bool;
    fn le_nonneg(self, other: Self) -> bool;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn positive(self) -> bool;
    fn to_float(self) -> f64;
}

impl Number for f64 {
    #[inline(always)]
    fn deviations_fit<M: MomentMode>(dx: Self, dy: Self) -> bool {
        // Check before forming products: 2^-100 * (2^-450)^2 is still normal.
        const FLOOR: f64 = f64::from_bits((1023 - 450) << 52);
        !volas_numeric::ieee::below_floor(dx, FLOOR) && (!M::PAIRED || !volas_numeric::ieee::below_floor(dy, FLOOR))
    }

    #[inline(always)]
    fn le_nonneg(self, other: Self) -> bool { self <= other }

    fn abs(self) -> Self { self.abs() }
    fn sqrt(self) -> Self { self.sqrt() }
    fn positive(self) -> bool { self > 0.0 }
    fn to_float(self) -> f64 { self }
}

impl Number for Wide {
    #[inline(always)]
    fn deviations_fit<M: MomentMode>(_: Self, _: Self) -> bool { true }

    fn le_nonneg(self, other: Self) -> bool { self <= other }
    fn abs(self) -> Self { Wide::abs(self) }
    fn sqrt(self) -> Self { Wide::sqrt(self) }
    fn positive(self) -> bool { self.parts().0 > 0.0 }
    fn to_float(self) -> f64 { self.value() }
}
