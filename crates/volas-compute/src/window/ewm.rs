//! Exponentially weighted means and moments on present rows. The fast recurrence
//! uses native floats and transfers the live state to a wider exponent range
//! before tiny weights, out-of-band observations or decay can erase a moment.

use std::mem::MaybeUninit;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::{validate_alpha, validate_pair, WindowError};
use crate::buf::build_f64;
use crate::missing::is_missing;
use volas_core::float::{Center, Compensated, StepWeights};

// The mean can carry another weight before it enters the moment update.
const MIN_MOMENT_WEIGHT: f64 = f64::from_bits((1023 - 100) << 52);
const MIN_MEAN_WEIGHT: f64 = f64::from_bits((1023 - 156) << 52);
const MIN_OBSERVATION: f64 = f64::from_bits((1023 - 380) << 52);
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
        Self { decay: volas_core::float::two_sum(1.0, -alpha), new: if adjust { 1.0 } else { alpha },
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
    means: [Center<T>; 2],
    cov: T,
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
        Self { means: [Center::default(); 2], cov: T::default(), vx: T::default(), vy: T::default(),
            weight: (T::from(1.0), T::default()), cross_weight: T::default(), observations: 0 }
    }

    #[inline(always)]
    fn seed<const PAIRED: bool>(&mut self, x: f64, y: f64) {
        let x = T::from(x);
        let y = if PAIRED { T::from(y) } else { x };
        self.means = [Center::exact(x), Center::exact(y)];
        self.observations = 1;
    }

    #[inline(always)]
    fn observe<const PAIRED: bool, const CORRELATION: bool, const ADJUST: bool>(
        &mut self, x: f64, y: f64, w: Weights,
    ) -> bool {
        let x = T::from(x);
        let y = if PAIRED { T::from(y) } else { x };
        let [mx, my] = self.means;
        let old = w.decayed_pair(self.weight);
        let new = T::from(w.new);
        let total = StepWeights::add_nonneg(old, new);
        let inv = T::from(1.0) / total.0;
        let (old_ratio, new_ratio) = (old.0 * inv, new * inv);
        let dx_exact = mx.exact_deviation(x);
        let dy_exact = if PAIRED { my.exact_deviation(y) } else { dx_exact };
        let (dx, dy) = (dx_exact.value(), dy_exact.value());
        if !T::deviations_fit::<PAIRED>(dx, dy) {
            return false;
        }
        let anchor_value = old.0.le_nonneg(new);
        let step = StepWeights::new(old, new, total, inv, old_ratio, new_ratio, anchor_value);
        self.observations += 1;
        let factor = old_ratio * new_ratio;
        self.cov = old_ratio * self.cov + factor * (dx * dy);
        if CORRELATION {
            self.vx = old_ratio * self.vx + factor * (dx * dx);
            self.vy = old_ratio * self.vy + factor * (dy * dy);
        }
        self.means[0] = mx.weighted_step(x, dx_exact, step);
        if PAIRED {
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
    fn read<const PAIRED: bool>(&self, moment: Moment, w: Weights) -> f64 {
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
                    let numerator = self.weight.0 * self.weight.0;
                    let denominator = self.cross_weight + self.cross_weight;
                    (numerator / denominator) * self.cov
                };
                if !PAIRED && matches!(moment, Moment::Deviation { .. }) { cov.sqrt().to_float() }
                else { cov.to_float() }
            }
        }
    }
}

impl From<State<f64>> for State<Wide> {
    fn from(s: State<f64>) -> Self {
        Self { means: s.means.map(|c| c.map(Wide::from)), cov: s.cov.into(),
            vx: s.vx.into(), vy: s.vy.into(), weight: (s.weight.0.into(), s.weight.1.into()),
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

volas_core::fma_dispatch! {
    #[inline(never)]
    fn run[const PAIRED: bool, const CORRELATION: bool, const ADJUST: bool]::[PAIRED, CORRELATION, ADJUST](
        x: &[f64], y: &[f64], w: Weights, moment: Moment,
    ) -> Vec<f64> {
        build_f64(x.len(), |out| {
            if w.new < MIN_MOMENT_WEIGHT {
                extend::<PAIRED, CORRELATION>(out, x, y, State::new(), w, moment, f64::NAN);
                return;
            }

            let mut state = State::<f64>::new();
            let mut last = f64::NAN;
            let mut start = 0;
            for (row, ((slot, &xi), &yi)) in out.iter_mut().zip(x).zip(y).enumerate() {
                let present = if PAIRED { ordinary(xi) & ordinary(yi) } else { ordinary(xi) };
                if present {
                    state.seed::<PAIRED>(xi, yi);
                    last = state.read::<PAIRED>(moment, w);
                    slot.write(last);
                    start = row + 1;
                    break;
                }
                if is_missing(xi) || (PAIRED && is_missing(yi)) {
                    slot.write(f64::NAN);
                    start = row + 1;
                    continue;
                }
                extend::<PAIRED, CORRELATION>(&mut out[row..], &x[row..], &y[row..], state.into(), w, moment, f64::NAN);
                return;
            }

            for (offset, ((slot, &xi), &yi)) in out[start..].iter_mut().zip(&x[start..]).zip(&y[start..]).enumerate() {
                let present = if PAIRED { ordinary(xi) & ordinary(yi) } else { ordinary(xi) };
                if present && (w.decay.0 == 0.0 || !state.near_underflow::<CORRELATION>())
                    && state.observe::<PAIRED, CORRELATION, ADJUST>(xi, yi, w)
                {
                    last = state.read::<PAIRED>(moment, w);
                    slot.write(last);
                    continue;
                }
                if !present {
                    if let Some((weight, cross_weight)) = skip_native_gap::<PAIRED>(
                        xi, yi, state.weight, state.cross_weight, state.observations, w,
                    ) {
                        state.weight = weight;
                        state.cross_weight = cross_weight;
                        slot.write(last);
                        continue;
                    }
                }
                let row = start + offset;
                extend::<PAIRED, CORRELATION>(&mut out[row..], &x[row..], &y[row..], state.into(), w, moment, last);
                break;
            }
        })
    }
}

#[cold]
#[inline(never)]
fn skip_native_gap<const PAIRED: bool>(
    x: f64, y: f64, weight: (f64, f64), cross_weight: f64, observations: usize, w: Weights,
) -> Option<((f64, f64), f64)> {
    let missing = is_missing(x) || (PAIRED && is_missing(y));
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
        below_floor(self.cov, MOMENT_FLOOR)
            | (CORRELATION && (below_floor(self.vx, MOMENT_FLOOR) | below_floor(self.vy, MOMENT_FLOOR)))
    }
}

#[cold]
#[inline(never)]
fn extend<const PAIRED: bool, const CORRELATION: bool>(
    out: &mut [MaybeUninit<f64>], x: &[f64], y: &[f64], mut state: State<Wide>, w: Weights, moment: Moment, mut last: f64,
) {
    for ((slot, &x), &y) in out.iter_mut().zip(x).zip(y) {
        if is_missing(x) || (PAIRED && is_missing(y)) {
            state.skip(w);
            // A gap preserves the previous result while the weights decay.
            slot.write(last);
        } else {
            if state.observations == 0 {
                state.seed::<PAIRED>(x, y);
            } else if w.adjust {
                state.observe::<PAIRED, CORRELATION, true>(x, y, w);
            } else {
                state.observe::<PAIRED, CORRELATION, false>(x, y, w);
            }
            last = state.read::<PAIRED>(moment, w);
            slot.write(last);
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
                    let om = old * mean;
                    let nx = new * x;
                    let num = om + nx;
                    let next = num / (old + new);
                    if !next.is_finite() {
                        // The weighted sum can overflow even when the mean fits.
                        mean = crate::range::widened([mean, x], 1, |[mean, x]| (old * mean + new * x) / (old + new));
                    } else if (om.abs() < f64::MIN_POSITIVE && mean != 0.0)
                        || (nx.abs() < f64::MIN_POSITIVE && x != 0.0)
                        || (next.abs() < f64::MIN_POSITIVE && num != 0.0)
                    {
                        extend_mean(&mut out, &data[row..], mean.into(), weight.into(), observations - 1, w);
                        break;
                    } else {
                        mean = next;
                    }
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
            if w.decays_gap(observations) {
                weight = w.decayed(weight);
            }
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

fn moments<const PAIRED: bool>(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize, moment: Moment) -> Result<Vec<f64>, WindowError> {
    validate_alpha(alpha)?;
    if PAIRED {
        validate_pair(x, y)?;
    }
    let w = Weights::new(alpha, adjust, ignore_na, min_periods);
    Ok(match (matches!(moment, Moment::Correlation), adjust) {
        (true, true) => run::<PAIRED, true, true>(x, y, w, moment),
        (true, false) => run::<PAIRED, true, false>(x, y, w, moment),
        (false, true) => run::<PAIRED, false, true>(x, y, w, moment),
        (false, false) => run::<PAIRED, false, false>(x, y, w, moment),
    })
}

/// pandas `ewm(...).cov(other)`. `bias=false` applies the debiasing factor.
#[allow(clippy::too_many_arguments)]
pub fn ewm_cov(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments::<true>(x, y, alpha, adjust, ignore_na, min_periods, Moment::Covariance { bias })
}

/// pandas `ewm(...).var(bias)`.
pub fn ewm_var(x: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments::<false>(x, x, alpha, adjust, ignore_na, min_periods, Moment::Covariance { bias })
}

/// pandas `ewm(...).std(bias)`: take the root before narrowing the variance.
pub fn ewm_std(x: &[f64], alpha: f64, adjust: bool, ignore_na: bool, bias: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments::<false>(x, x, alpha, adjust, ignore_na, min_periods, Moment::Deviation { bias })
}

/// pandas `ewm(...).corr(other)`, using biased moments on the pairwise-present rows.
pub fn ewm_corr(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    moments::<true>(x, y, alpha, adjust, ignore_na, min_periods, Moment::Correlation)
}

trait Number: Compensated + PartialEq + From<f64> + Div<Output = Self> {
    fn deviations_fit<const PAIRED: bool>(dx: Self, dy: Self) -> bool;
    fn le_nonneg(self, other: Self) -> bool;
    fn sqrt(self) -> Self;
    fn positive(self) -> bool;
    fn to_float(self) -> f64;
}

impl Number for f64 {
    #[inline(always)]
    fn deviations_fit<const PAIRED: bool>(dx: Self, dy: Self) -> bool {
        // Check before forming products: 2^-100 * (2^-450)^2 is still normal.
        const FLOOR: f64 = f64::from_bits((1023 - 450) << 52);
        !below_floor(dx, FLOOR) && (!PAIRED || !below_floor(dy, FLOOR))
    }

    #[inline(always)]
    fn le_nonneg(self, other: Self) -> bool { self <= other }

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

impl Neg for Wide {
    type Output = Self;
    fn neg(self) -> Self {
        Self { mantissa: -self.mantissa, exponent: self.exponent }
    }
}

impl Add for Wide {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        if self.mantissa == 0.0 {
            return Self { mantissa: self.mantissa + other.mantissa, exponent: other.exponent };
        }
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
        self + (-other)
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

impl Compensated for Wide {
    fn two_sum(a: Self, b: Self) -> (Self, Self) {
        if a.mantissa == 0.0 {
            return (Self { mantissa: a.mantissa + b.mantissa, exponent: b.exponent }, Self::default());
        }
        if b.mantissa == 0.0 {
            return (a, Self::default());
        }
        let (big, small) = if a.exponent >= b.exponent { (a, b) } else { (b, a) };
        let diff = big.exponent.saturating_sub(small.exponent);
        if diff > 54 {
            return (big, small);
        }
        let aligned = volas_core::float::shift(small.mantissa, -(diff as i32));
        let (sum, error) = volas_core::float::two_sum(big.mantissa, aligned);
        (Self::new(sum, big.exponent), Self::new(error, big.exponent))
    }

    fn two_diff(a: Self, b: Self) -> (Self, Self) {
        Self::two_sum(a, -b)
    }

    #[cold]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let p = a.mantissa * b.mantissa;
        let e = a.mantissa.mul_add(b.mantissa, -p);
        let exp = a.exponent.saturating_add(b.exponent);
        (Self::new(p, exp), Self::new(e, exp))
    }

    #[cold]
    fn mul_add(a: Self, b: Self, c: Self) -> Self {
        if a.mantissa == 0.0 || b.mantissa == 0.0 {
            return Self { mantissa: a.mantissa * b.mantissa, exponent: 0 } + c;
        }
        if c.mantissa == 0.0 {
            return a * b;
        }
        let exp = a.exponent.saturating_add(b.exponent);
        let diff = c.exponent.saturating_sub(exp);
        if diff > 108 {
            return c;
        }
        let aligned = volas_core::float::shift(c.mantissa, diff.max(-900) as i32);
        Self::new(a.mantissa.mul_add(b.mantissa, aligned), exp)
    }
}

impl Number for Wide {
    #[inline(always)]
    fn deviations_fit<const PAIRED: bool>(_: Self, _: Self) -> bool { true }

    fn le_nonneg(self, other: Self) -> bool {
        self.mantissa == 0.0 || (self.exponent, self.mantissa) <= (other.exponent, other.mantissa)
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
