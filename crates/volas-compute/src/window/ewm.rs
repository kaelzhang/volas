//! Exponentially weighted means and moments on present rows. The fast recurrence
//! uses native floats and transfers the live state to a wider exponent range
//! before tiny weights, out-of-band observations or decay can erase a moment.

use std::ops::{Add, Div, Mul, Sub};

use super::{validate_alpha, validate_pair, WindowError};
use crate::missing::is_missing;
use volas_core::float::NormalizedPairs;

// The mean can carry another weight before it enters the moment update.
const MIN_MOMENT_WEIGHT: f64 = f64::from_bits((1023 - 100) << 52);
const MIN_MEAN_WEIGHT: f64 = f64::from_bits((1023 - 156) << 52);
const MIN_OBSERVATION: f64 = f64::from_bits((1023 - 380) << 52);
// The smallest nonzero 1 - alpha. The native moment guard allows for this
// much decay of a carried moment in one update.
const MIN_DECAY: f64 = f64::from_bits((1023 - 53) << 52);

#[derive(Clone, Copy)]
struct Weights {
    decay: f64,
    new: f64,
    adjust: bool,
    ignore_na: bool,
    minimum: usize,
}

impl Weights {
    fn new(alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize) -> Self {
        Self { decay: 1.0 - alpha, new: if adjust { 1.0 } else { alpha },
            adjust, ignore_na, minimum: min_periods.max(1) }
    }

    #[inline(always)]
    fn decayed<T: Number>(self, weight: T) -> T {
        weight * T::from(self.decay)
    }

    #[inline(always)]
    fn decays_gap(self, observations: usize) -> bool {
        !self.ignore_na && observations != 0
    }

    #[inline(always)]
    fn mean_new_weight<T: Number>(self, old: T) -> T {
        // pandas uses the complement for its com=1 recursive mean.
        if self.new == 0.5 { T::from(1.0) - old } else { T::from(self.new) }
    }
}

#[derive(Clone, Copy)]
enum Moment {
    Covariance { bias: bool },
    Deviation { bias: bool },
    Correlation,
}

struct State<T> {
    means: [T; 2],
    cov: T,
    vx: T,
    vy: T,
    weight: T,
    // Sum of products of distinct weights, counting each pair once. Computing
    // it from the difference of two squares would lose small weights.
    cross_weight: T,
    observations: usize,
}

impl<T: Number> State<T> {
    fn new() -> Self {
        Self { means: [T::default(); 2], cov: T::default(), vx: T::default(), vy: T::default(),
            weight: T::from(1.0), cross_weight: T::default(), observations: 0 }
    }

    #[inline(always)]
    fn observe<const CORRELATION: bool>(&mut self, x: f64, y: f64, w: Weights) -> bool {
        let (x, y) = (T::from(x), T::from(y));
        if self.observations == 0 {
            self.means = [x, y];
            self.observations = 1;
            return true;
        }
        let [mx, my] = self.means;
        let (old, new) = (w.decayed(self.weight), T::from(w.new));
        let total = old + new;
        let normalize = total.normalizer();
        let mean = |before, value| {
            if before == value { before } else { normalize(old * before + new * value) }
        };
        let (next_x, next_y) = (mean(mx, x), mean(my, y));
        let (dx, dy, ex, ey) = (mx - next_x, my - next_y, x - next_x, y - next_y);
        if !T::deviations_fit([dx, dy, ex, ey]) {
            return false;
        }
        self.observations += 1;
        let update = |moment, dx, dy, ex, ey| normalize(old * (moment + dx * dy) + new * ex * ey);
        self.cov = update(self.cov, dx, dy, ex, ey);
        if CORRELATION {
            self.vx = update(self.vx, dx, dx, ex, ex);
            self.vy = update(self.vy, dy, dy, ey, ey);
        }
        self.means = [next_x, next_y];
        self.cross_weight = self.cross_weight * T::from(w.decay * w.decay) + old * new;
        self.weight = total;
        if !w.adjust {
            self.cross_weight = self.cross_weight / (total * total);
            self.weight = T::from(1.0);
        }
        true
    }

    #[inline(always)]
    fn decay(&mut self, w: Weights) {
        self.cross_weight = self.cross_weight * T::from(w.decay * w.decay);
        self.weight = w.decayed(self.weight);
    }

    #[inline(always)]
    fn skip(&mut self, w: Weights) {
        if w.decays_gap(self.observations) {
            self.decay(w);
        }
    }

    #[inline]
    fn read(&self, moment: Moment, w: Weights) -> f64 {
        if self.observations < w.minimum {
            return f64::NAN;
        }
        match moment {
            Moment::Correlation => {
                // The variances come from the same paired observations as the covariance.
                // Dividing separately keeps the deviation product out of the calculation.
                if !self.vx.positive() || !self.vy.positive() {
                    return f64::NAN;
                }
                let corr = if self.vx == self.vy { self.cov / self.vx }
                    else { (self.cov / self.vx.sqrt()) / self.vy.sqrt() };
                corr.to_float().clamp(-1.0, 1.0)
            }
            Moment::Covariance { bias } | Moment::Deviation { bias } => {
                let cov = if bias {
                    self.cov
                } else {
                    if !self.cross_weight.positive() {
                        return f64::NAN;
                    }
                    let numerator = self.weight * self.weight;
                    let denominator = self.cross_weight + self.cross_weight;
                    (numerator / denominator) * self.cov
                };
                if matches!(moment, Moment::Deviation { .. }) { cov.sqrt().to_float() }
                else { cov.to_float() }
            }
        }
    }
}

impl From<State<f64>> for State<Wide> {
    fn from(s: State<f64>) -> Self {
        Self { means: s.means.map(Wide::from), cov: s.cov.into(),
            vx: s.vx.into(), vy: s.vy.into(), weight: s.weight.into(),
            cross_weight: s.cross_weight.into(), observations: s.observations }
    }
}

/// An ordinary observation leaves headroom for the weighted mean and for two
/// deviations to be multiplied. The band excludes non-finite values too.
#[inline(always)]
fn ordinary(value: f64) -> bool {
    const LOW: u64 = MIN_OBSERVATION.to_bits();
    const HIGH: u64 = (1023 + 480) << 52;
    let magnitude = value.abs().to_bits();
    (magnitude == 0) | (magnitude.wrapping_sub(LOW) <= HIGH - LOW)
}

fn run<const CORRELATION: bool>(x: &[f64], y: &[f64], w: Weights, moment: Moment) -> Vec<f64> {
    run_at_scale::<CORRELATION>(x, y, w, moment, true)
}

fn run_at_scale<const CORRELATION: bool>(
    x: &[f64], y: &[f64], w: Weights, moment: Moment, can_rescale: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    if w.new < MIN_MOMENT_WEIGHT {
        extend::<CORRELATION>(&mut out, x, y, State::new(), w, moment);
        return out;
    }

    let mut state = State::<f64>::new();
    for (row, (&xi, &yi)) in x.iter().zip(y).enumerate() {
        let present = ordinary(xi) & ordinary(yi);
        if present && (w.decay == 0.0 || !state.near_underflow::<CORRELATION>())
            && state.observe::<CORRELATION>(xi, yi, w)
        {
            out.push(state.read(moment, w));
            continue;
        }
        let missing = !present && (is_missing(xi) || is_missing(yi));
        if missing && gap_fits_native(state.weight, state.observations, w) {
            state.skip(w);
            out.push(out.last().copied().unwrap_or(f64::NAN));
            continue;
        }
        if can_rescale && !present && !missing {
            if let Some(mut scaled) = rescale::<CORRELATION>(x, y, w, moment) {
                scaled[..row].copy_from_slice(&out);
                return scaled;
            }
        }
        extend::<CORRELATION>(&mut out, &x[row..], &y[row..], state.into(), w, moment);
        break;
    }
    out
}

#[cold]
#[inline(never)]
fn rescale<const CORRELATION: bool>(
    x: &[f64], y: &[f64], w: Weights, moment: Moment,
) -> Option<Vec<f64>> {
    let pairs = x.iter().copied().zip(y.iter().copied()).map(|(x, y)| {
        if is_missing(x) || is_missing(y) { (f64::NAN, f64::NAN) } else { (x, y) }
    });
    let NormalizedPairs { rows, scales: [x_scale, y_scale] } = NormalizedPairs::new(pairs)?;
    if rows.iter().any(|&(x, y)| !(x.is_nan() || ordinary(x) && ordinary(y))) {
        return None;
    }
    let (x, y): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let mut out = run_at_scale::<CORRELATION>(&x, &y, w, moment, false);
    match moment {
        Moment::Correlation => {}
        Moment::Covariance { .. } => {
            let scale = x_scale.product(y_scale);
            out.iter_mut().for_each(|v| *v = scale.restore(*v, 1));
        }
        Moment::Deviation { .. } => out.iter_mut().for_each(|v| *v = x_scale.restore(*v, 1)),
    }
    Some(out)
}

#[cold]
#[inline(never)]
fn gap_fits_native(weight: f64, observations: usize, w: Weights) -> bool {
    // Check the old weight at the next observation. Pass scalars so the native
    // moment state can stay in registers across ordinary rows.
    !w.decays_gap(observations) || w.decay == 0.0 || weight * (w.decay * w.decay) >= MIN_DECAY
}

// Test a nonzero magnitude against the floor with one unsigned comparison.
#[inline(always)]
fn below_floor(value: f64, floor: f64) -> bool {
    value.abs().to_bits().wrapping_sub(1) < floor.to_bits() - 1
}

impl State<f64> {
    #[inline(always)]
    fn near_underflow<const CORRELATION: bool>(&self) -> bool {
        // A nonzero decay is at least 2^-53. Change units while the
        // carried moments still have a full significand before the next step.
        const MOMENT_FLOOR: f64 = f64::from_bits((1023 - 958) << 52);
        below_floor(self.means[0], MIN_OBSERVATION)
            | below_floor(self.means[1], MIN_OBSERVATION)
            | below_floor(self.cov, MOMENT_FLOOR)
            | (CORRELATION && (below_floor(self.vx, MOMENT_FLOOR) | below_floor(self.vy, MOMENT_FLOOR)))
    }
}

#[cold]
#[inline(never)]
fn extend<const CORRELATION: bool>(out: &mut Vec<f64>, x: &[f64], y: &[f64], mut state: State<Wide>, w: Weights, moment: Moment) {
    for (&x, &y) in x.iter().zip(y) {
        if is_missing(x) || is_missing(y) {
            state.skip(w);
            // A gap preserves the previous result while the weights decay.
            out.push(out.last().copied().unwrap_or(f64::NAN));
        } else {
            state.observe::<CORRELATION>(x, y, w);
            out.push(state.read(moment, w));
        }
    }
}

/// pandas `ewm(...).mean()` in both adjustment and missing-row modes.
/// When gaps count, retain the decayed weight until it can be applied to the
/// prior mean, even if the weight alone is outside the float64 range.
pub fn ewm_mean(data: &[f64], alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_alpha(alpha)?;
    let w = Weights::new(alpha, adjust, ignore_na, min_periods);
    if w.new < MIN_MEAN_WEIGHT {
        return Ok(tiny_weight_mean(data, w));
    }

    let mut out = Vec::with_capacity(data.len());
    let (mut mean, mut weight, mut observations) = (f64::NAN, 1.0, 0);
    for (row, &x) in data.iter().enumerate() {
        if !is_missing(x) {
            observations += 1;
            if observations == 1 {
                mean = x;
            } else {
                let old = w.decayed(weight);
                if mean != x {
                    let new = w.mean_new_weight(old);
                    let weighted = |[mean, x]: [f64; 2]| (old * mean + new * x) / (old + new);
                    let next = weighted([mean, x]);
                    // The weighted sum can overflow even when the mean fits.
                    mean = if next.is_finite() { next } else { crate::range::widened([mean, x], 1, weighted) };
                }
                weight = if w.adjust { old + w.new } else { 1.0 };
            }
        } else if w.decays_gap(observations) {
            if !gap_fits_native(weight, observations, w) {
                extend_mean(&mut out, &data[row..], mean.into(), weight.into(), observations, w);
                break;
            }
            weight = w.decayed(weight);
        }
        out.push(if observations >= w.minimum { mean } else { f64::NAN });
    }
    Ok(out)
}

#[cold]
#[inline(never)]
fn extend_mean(out: &mut Vec<f64>, data: &[f64], mut mean: Wide, mut weight: Wide, mut observations: usize, w: Weights) {
    // Promotion occurs on a counted gap after at least one observation.
    let mut value = out[out.len() - 1];
    for &x in data {
        if is_missing(x) {
            weight = w.decayed(weight);
        } else {
            observations += 1;
            let x = Wide::from(x);
            let old = w.decayed(weight);
            let new = w.mean_new_weight(old);
            let total = old + new;
            if mean != x {
                mean = (old * mean + new * x) / total;
            }
            weight = if w.adjust { total } else { Wide::from(1.0) };
            value = if observations >= w.minimum { mean.to_float() } else { f64::NAN };
        }
        out.push(value);
    }
}

/// A recursive mean whose new weight may be too small to accumulate in float64.
#[cold]
#[inline(never)]
fn tiny_weight_mean(data: &[f64], w: Weights) -> Vec<f64> {
    let weight = Wide::from(w.new);
    let mut mean = Wide::default();
    let mut count = 0;
    data.iter().map(|&x| {
        if !is_missing(x) {
            let x = Wide::from(x);
            // The decay across any missing row rounds to 1 at this weight.
            mean = if count == 0 { x } else { mean + weight * (x - mean) };
            count += 1;
        }
        if count >= w.minimum { mean.to_float() } else { f64::NAN }
    }).collect()
}

fn moments(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize, moment: Moment) -> Result<Vec<f64>, WindowError> {
    validate_alpha(alpha)?;
    validate_pair(x, y)?;
    let w = Weights::new(alpha, adjust, ignore_na, min_periods);
    Ok(if matches!(moment, Moment::Correlation) { run::<true>(x, y, w, moment) }
        else { run::<false>(x, y, w, moment) })
}

/// pandas `ewm(...).cov(other)`. `bias=false` applies the debiasing factor.
#[allow(clippy::too_many_arguments)]
pub fn ewm_cov(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments(x, y, alpha, adjust, ignore_na, min_periods, Moment::Covariance { bias })
}

/// pandas `ewm(...).var(bias)`.
pub fn ewm_var(x: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    ewm_cov(x, x, alpha, adjust, ignore_na, bias, min_periods)
}

/// pandas `ewm(...).std(bias)`: take the root before narrowing the variance.
pub fn ewm_std(x: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments(x, x, alpha, adjust, ignore_na, min_periods, Moment::Deviation { bias })
}

/// pandas `ewm(...).corr(other)`, using biased moments on the pairwise-present rows.
pub fn ewm_corr(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments(x, y, alpha, adjust, ignore_na, min_periods, Moment::Correlation)
}

trait Number: Copy + Default + PartialEq + From<f64> + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    fn normalizer(self) -> impl Fn(Self) -> Self;
    fn deviations_fit(values: [Self; 4]) -> bool;
    fn sqrt(self) -> Self;
    fn positive(self) -> bool;
    fn to_float(self) -> f64;
}

impl Number for f64 {
    #[inline(always)]
    fn deviations_fit(values: [Self; 4]) -> bool {
        // A nonzero deviation can be much smaller than either observation
        // after rounding the weighted mean. Check before forming products:
        // 2^-100 * (2^-450)^2 is still normal.
        values.into_iter().all(|v| !below_floor(v, f64::from_bits((1023 - 450) << 52)))
    }

    fn normalizer(self) -> impl Fn(Self) -> Self {
        // Reuse the reciprocal for both means and all moments in this update.
        let reciprocal = 1.0 / self;
        move |value| value * reciprocal
    }

    fn sqrt(self) -> Self { self.sqrt() }
    fn positive(self) -> bool { self > 0.0 }
    fn to_float(self) -> f64 { self }
}

/// One f64 significand and a separate binary exponent. The recurrence's two
/// means and three moments can differ by thousands of binades, so each carries
/// its own scale and can follow decay even after its public value overflows.
#[derive(Clone, Copy, Default, PartialEq)]
struct Wide {
    mantissa: f64,
    exponent: i64,
}

impl Wide {
    fn new(mantissa: f64, exponent: i64) -> Self {
        if mantissa == 0.0 {
            return Self { mantissa, exponent: 0 };
        }
        let mut shift = volas_core::float::exponent(mantissa);
        if shift == -1023 {
            shift = volas_core::float::exponent(volas_core::float::shift(mantissa, 54)) - 54;
        }
        Self { mantissa: volas_core::float::shift(mantissa, -shift), exponent: exponent.saturating_add(i64::from(shift)) }
    }
}

impl From<f64> for Wide {
    fn from(value: f64) -> Self { Self::new(value, 0) }
}

impl Add for Wide {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        if self.mantissa == 0.0 { return other; }
        if other.mantissa == 0.0 { return self; }
        let exponent = self.exponent.max(other.exponent);
        let align = |x: Self| volas_core::float::shift(x.mantissa, x.exponent.saturating_sub(exponent).max(-64) as i32);
        // A significand more than 64 binades away cannot affect a rounded sum.
        Self::new(align(self) + align(other), exponent)
    }
}

impl Sub for Wide {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + Self { mantissa: -other.mantissa, exponent: other.exponent }
    }
}

impl Mul for Wide {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::new(self.mantissa * other.mantissa, self.exponent.saturating_add(other.exponent))
    }
}

impl Div for Wide {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        Self::new(self.mantissa / other.mantissa, self.exponent.saturating_sub(other.exponent))
    }
}

impl Number for Wide {
    #[inline(always)]
    fn deviations_fit(_: [Self; 4]) -> bool { true }

    fn normalizer(self) -> impl Fn(Self) -> Self {
        move |value| value / self
    }

    fn sqrt(self) -> Self {
        let mantissa = if self.exponent % 2 == 0 { self.mantissa } else { self.mantissa * 2.0 };
        Self::new(mantissa.sqrt(), self.exponent.div_euclid(2))
    }
    fn positive(self) -> bool { self.mantissa > 0.0 }
    fn to_float(self) -> f64 {
        // A normalized mantissa below this binade is strictly less than
        // half the smallest subnormal. At the boundary, shift rounds ties.
        if self.exponent < -1075 {
            0.0_f64.copysign(self.mantissa)
        } else {
            volas_core::float::shift(self.mantissa, self.exponent.min(1024) as i32)
        }
    }
}
