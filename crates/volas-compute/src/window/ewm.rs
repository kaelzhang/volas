//! Exponentially weighted moments on pairwise-present rows. The fast recurrence
//! uses native floats and transfers the live state to a wider exponent range
//! before tiny weights, out-of-band observations or decay can erase a moment.

use std::ops::{Add, Div, Mul, Sub};

use super::{validate_alpha, validate_pair, WindowError};
use crate::missing::is_missing;

// At the bottom of the ordinary input band, a distinct float can be 2^-433
// away. Two such deviations weighted by at least 2^-156 have a normal
// product, since -156 - 2*433 = -1022.
pub(super) const MIN_MOMENT_WEIGHT: f64 = f64::from_bits((1023 - 156) << 52);

#[derive(Clone, Copy)]
struct Weights {
    decay: f64,
    new: f64,
    adjust: bool,
    ignore_na: bool,
    minimum: usize,
}

#[derive(Clone, Copy)]
enum Moment {
    Covariance { bias: bool },
    Deviation { bias: bool },
    Correlation,
}

struct State<T> {
    means: Option<[T; 2]>,
    cov: T,
    vx: T,
    vy: T,
    weight: f64,
    sum: f64,
    sum_sq: f64,
    observations: usize,
}

impl<T: Number> State<T> {
    fn new() -> Self {
        Self { means: None, cov: T::default(), vx: T::default(), vy: T::default(),
            weight: 1.0, sum: 1.0, sum_sq: 1.0, observations: 0 }
    }

    #[inline(always)]
    fn step<const CORRELATION: bool>(&mut self, x: f64, y: f64, present: bool, w: Weights) {
        self.observations += usize::from(present);
        if let Some([mx, my]) = self.means {
            if present || !w.ignore_na {
                self.sum *= w.decay;
                self.sum_sq *= w.decay * w.decay;
                self.weight *= w.decay;
                if present {
                    let (x, y) = (T::from(x), T::from(y));
                    let (old, new, total) = (T::from(self.weight), T::from(w.new), T::from(self.weight + w.new));
                    let mean = |before, value| {
                        if before == value { before } else { (old * before + new * value) / total }
                    };
                    let (next_x, next_y) = (mean(mx, x), mean(my, y));
                    let (dx, dy, ex, ey) = (mx - next_x, my - next_y, x - next_x, y - next_y);
                    let update = |moment, dx, dy, ex, ey| (old * (moment + dx * dy) + new * ex * ey) / total;
                    self.cov = update(self.cov, dx, dy, ex, ey);
                    if CORRELATION {
                        self.vx = update(self.vx, dx, dx, ex, ex);
                        self.vy = update(self.vy, dy, dy, ey, ey);
                    }
                    self.means = Some([next_x, next_y]);
                    self.sum += w.new;
                    self.sum_sq += w.new * w.new;
                    self.weight += w.new;
                    if !w.adjust {
                        self.sum /= self.weight;
                        self.sum_sq /= self.weight * self.weight;
                        self.weight = 1.0;
                    }
                }
            }
        } else if present {
            self.means = Some([T::from(x), T::from(y)]);
        }
    }

    #[inline]
    fn read<const TINY_WEIGHT: bool>(&self, moment: Moment, w: Weights) -> f64 {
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
                    let numerator = self.sum * self.sum;
                    let denominator = if TINY_WEIGHT {
                        // The leading weight rounds to 1. Even over usize::MAX rows,
                        // products between the tiny weights are below the precision
                        // of the cross-weight sum 2 * (observations - 1) * new.
                        2.0 * (self.observations - 1) as f64 * w.new
                    } else {
                        numerator - self.sum_sq
                    };
                    if denominator <= 0.0 {
                        return f64::NAN;
                    }
                    if TINY_WEIGHT {
                        // Apply the correction at the moment's scale: the factor
                        // alone can exceed float64 even when the result fits.
                        self.cov / T::from(denominator)
                    } else {
                        T::from(numerator / denominator) * self.cov
                    }
                };
                if matches!(moment, Moment::Deviation { .. }) { cov.sqrt().to_float() }
                else { cov.to_float() }
            }
        }
    }
}

impl From<State<f64>> for State<Wide> {
    fn from(s: State<f64>) -> Self {
        Self { means: s.means.map(|m| m.map(Wide::from)), cov: s.cov.into(),
            vx: s.vx.into(), vy: s.vy.into(), weight: s.weight, sum: s.sum,
            sum_sq: s.sum_sq, observations: s.observations }
    }
}

/// An ordinary observation leaves headroom for the weighted mean and for two
/// deviations to be multiplied. The band excludes non-finite values too.
#[inline(always)]
fn ordinary(value: f64) -> bool {
    const LOW: u64 = (1023 - 380) << 52;
    const HIGH: u64 = (1023 + 480) << 52;
    let magnitude = value.abs().to_bits();
    (magnitude == 0) | (magnitude.wrapping_sub(LOW) <= HIGH - LOW)
}

fn run<const CORRELATION: bool>(x: &[f64], y: &[f64], w: Weights, moment: Moment) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    if w.new < MIN_MOMENT_WEIGHT {
        extend::<CORRELATION, true>(&mut out, x, y, State::new(), w, moment);
        return out;
    }

    let mut state = State::<f64>::new();
    for (row, (&xi, &yi)) in x.iter().zip(y).enumerate() {
        let present = ordinary(xi) & ordinary(yi);
        if (!present && !is_missing(xi) && !is_missing(yi))
            || (present && w.decay != 0.0 && state.near_underflow::<CORRELATION>())
        {
            extend::<CORRELATION, false>(&mut out, &x[row..], &y[row..], state.into(), w, moment);
            return out;
        }
        state.step::<CORRELATION>(xi, yi, present, w);
        out.push(state.read::<false>(moment, w));
    }
    out
}

impl State<f64> {
    #[inline(always)]
    fn near_underflow<const CORRELATION: bool>(&self) -> bool {
        // A nonzero decay is at least 2^-53. Change units while the
        // carried moments still have a full significand before the next step.
        let small = |x: f64| x != 0.0 && x.abs() < f64::from_bits((1023 - 958) << 52);
        small(self.cov) || (CORRELATION && (small(self.vx) || small(self.vy)))
    }
}

#[cold]
#[inline(never)]
fn extend<const CORRELATION: bool, const TINY_WEIGHT: bool>(out: &mut Vec<f64>, x: &[f64], y: &[f64], mut state: State<Wide>, w: Weights, moment: Moment) {
    for (&x, &y) in x.iter().zip(y) {
        state.step::<CORRELATION>(x, y, !is_missing(x) && !is_missing(y), w);
        out.push(state.read::<TINY_WEIGHT>(moment, w));
    }
}

/// A recursive mean whose new weight may be too small to accumulate in float64.
#[cold]
#[inline(never)]
pub(super) fn tiny_weight_mean(data: &[f64], alpha: f64, min_periods: usize) -> Vec<f64> {
    let weight = Wide::from(alpha);
    let minimum = min_periods.max(1);
    let mut mean = Wide::default();
    let mut count = 0;
    data.iter().map(|&x| {
        if !is_missing(x) {
            let x = Wide::from(x);
            // The decay across any missing row rounds to 1 at this weight.
            mean = if count == 0 { x } else { mean + weight * (x - mean) };
            count += 1;
        }
        if count >= minimum { mean.to_float() } else { f64::NAN }
    }).collect()
}

fn moments(x: &[f64], y: &[f64], alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize, moment: Moment) -> Result<Vec<f64>, WindowError> {
    validate_alpha(alpha)?;
    validate_pair(x, y)?;
    let w = Weights { decay: 1.0 - alpha, new: if adjust { 1.0 } else { alpha },
        adjust, ignore_na, minimum: min_periods.max(1) };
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
    fn sqrt(self) -> Self;
    fn positive(self) -> bool;
    fn to_float(self) -> f64;
}

impl Number for f64 {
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
    exponent: i32,
}

impl Wide {
    fn new(mantissa: f64, exponent: i32) -> Self {
        if mantissa == 0.0 {
            return Self { mantissa, exponent: 0 };
        }
        let mut shift = crate::range::exponent(mantissa);
        if shift == -1023 {
            shift = crate::range::exponent(crate::range::shift(mantissa, 54)) - 54;
        }
        Self { mantissa: crate::range::shift(mantissa, -shift), exponent: exponent.saturating_add(shift) }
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
        let align = |x: Self| crate::range::shift(x.mantissa, x.exponent.saturating_sub(exponent).max(-64));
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
            crate::range::shift(self.mantissa, self.exponent.min(1024))
        }
    }
}
