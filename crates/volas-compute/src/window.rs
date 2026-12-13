//! Position-based rolling, expanding and exponentially weighted column windows.

pub(crate) mod classify;
mod ewm;
#[cfg(any(test, volas_test_work))]
mod layout_work;
mod moments;
mod operation;
mod order;
mod pair;
mod params;
mod range;
pub(crate) mod scratch;
mod sliding_reduction;
pub use ewm::EwmMetric;
pub use operation::{WindowMetric, WindowRequest};
use params::validate_pair;
pub(crate) use params::WindowError;
pub use params::{
    resolve_alpha, validate_alpha, validate_quantile, validate_rank, validate_window,
};
use volas_core::{Column, MemoryBudget, NanPolicy, QuantileInterpolation, RankMethod, ReductionOptions};
use crate::Clock;

use std::collections::HashMap;
use volas_numeric::exact::Center;
use volas_numeric::exact::{square_terms, try_comoment, Csum};
use volas_numeric::{SpillBudget, SpillExhausted};

/// The trailing window over `i`: `[start, i]`.
#[inline]
fn win_start(i: usize, window: usize) -> usize {
    (i + 1).saturating_sub(window)
}

// --- count / sum / mean (sliding O(n)) ---------------------------------------

/// Slide finite operands from a contiguous column, with NaN padding only. Read each
/// window with at least `min_periods` present values, otherwise emit NaN. The
/// running sums are the exact ones of [`volas_numeric::exact`], re-summed once whenever one
/// goes inexact, so each window's sums are the correctly rounded sums of its own terms
/// (`math.fsum`), however long the slide — and depend on the window's values alone,
/// not on where the series starts. Whenever a sum stays inexact (overflow or > 2 words)
/// or `read` signals a doubted window (`None`), control hands off once to `finish`
/// (`volas_numeric::window`), which completes the remaining rows in amortized `O(n)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn present_sums_at<const K: usize>(
    data: (usize, impl Fn(usize) -> f64),
    window: usize,
    min_periods: usize,
    (terms, recovery_terms): (impl Fn(f64) -> [f64; K], impl Fn(f64) -> [f64; K]),
    mut read: impl FnMut(usize, &[Csum; K], usize) -> Result<Option<f64>, SpillExhausted>,
    finish: impl FnOnce(usize, &mut Vec<f64>) -> Result<(), SpillExhausted>,
    mut out: Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    let (len, at) = data;
    let rolling = window != usize::MAX;
    let mut sums = [Csum::default(); K];
    let mut count = 0usize;
    for i in 0..len {
        if rolling && i >= window {
            let x = at(i - window);
            if !crate::missing::is_nan(x) {
                count -= 1;
                for (s, t) in sums.iter_mut().zip(terms(x)) {
                    s.sub(t);
                }
            }
        }
        let x = at(i);
        if !crate::missing::is_nan(x) {
            count += 1;
            for (s, t) in sums.iter_mut().zip(terms(x)) {
                s.add(t);
            }
        }
        if !sums.iter().all(Csum::is_exact) {
            let rows = (win_start(i, window)..=i).map(&at);
            sums = Csum::try_of_rows(
                rows.filter(|&x| !crate::missing::is_nan(x))
                    .map(&recovery_terms),
                budget,
            )?;
            if !sums.iter().all(Csum::is_exact) {
                finish(i, &mut out)?;
                return Ok(out);
            }
        }
        if count >= min_periods {
            match read(i, &sums, count)? {
                Some(v) => out.push(v),
                None => {
                    finish(i, &mut out)?;
                    return Ok(out);
                }
            }
        } else {
            out.push(f64::NAN);
        }
    }
    Ok(out)
}

fn sum_into(
    data: &[f64],
    window: usize,
    min_periods: usize,
    out: Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    present_sums_at(
        (data.len(), |row| data[row]),
        window,
        min_periods,
        (|x| [x], |x| [x]),
        |_, [s], _| Ok(Some(s.value())),
        |start, out| range::finish_sum(data, window, min_periods, start, out, budget),
        out,
        budget,
    )
}

volas_numeric::fma_dispatch! {
fn mean_into(
    data: &[f64], window: usize, min_periods: usize, out: Vec<f64>, budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    present_sums_at(
        (data.len(), |row| data[row]),
        window,
        min_periods,
        (|x| [x], |x| [x]),
        |_, [s], n| {
            let mean = s.mean(n as f64);
            // present rows are finite: only a sum past the f64 range reads non-finite
            Ok(mean.is_finite().then_some(mean))
        },
        |start, out| range::finish_mean(data, window, min_periods, start, out, budget),
        out,
        budget,
    )
}
}

// --- min / max (monotonic deque, O(n)) ---------------------------------------

fn extremum(
    data: &[f64],
    window: usize,
    min_periods: usize,
    is_min: bool,
    mut out: Vec<f64>,
    mut deque: std::collections::VecDeque<usize>,
) -> Vec<f64> {
    let n = data.len();
    out.resize(n, f64::NAN);
    let better = |a: f64, b: f64| if is_min { a <= b } else { a >= b };
    let mut nobs = 0usize;
    for i in 0..n {
        if window != usize::MAX && i >= window && !data[i - window].is_nan() {
            nobs -= 1;
        }
        if let Some(&front) = deque.front() {
            if window != usize::MAX && i >= window && front <= i - window {
                deque.pop_front();
            }
        }
        if !data[i].is_nan() {
            nobs += 1;
            while let Some(&back) = deque.back() {
                if better(data[i], data[back]) {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back(i);
        }
        if nobs >= min_periods.max(1) {
            if let Some(&front) = deque.front() {
                out[i] = data[front];
            }
        }
    }
    out
}

// --- dispersion / moments -----------------------------------------------------

/// Whether every value in a (non-empty) window is the same — a constant window.
/// `0.0 == -0.0`, so signed zeros are one value.
fn is_constant(b: &[f64]) -> bool {
    b.iter().all(|&x| x == b[0])
}

#[inline(always)]
fn try_window_center(rows: &[f64], budget: Option<&SpillBudget>) -> Result<Center, SpillExhausted> {
    let sum = Csum::try_of(rows.iter().copied(), budget)?;
    Ok(Center::from_sum(sum.words(), rows.len() as f64))
}

/// The same exact formula reads both the running sums and recovered rows.
#[inline(always)]
fn variance_moment(
    sums: &[Csum; 3],
    n: usize,
    budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let sum = sums[0].words();
    try_comoment(n as f64, sum, sum, &sums[1..], budget)
}

// Exact re-summing calls its iterator from a separately compiled function.
volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn recovery_square_terms(x: f64) -> [f64; 3] {
    square_terms(x)
}
}

volas_numeric::fma_dispatch! {
/// The variance with `ddof` degrees of freedom of each window's present values, from
/// their exact sums `[Σx, Σx²]` ([`square_terms`]): `(n·Σx² − (Σx)²) / (n·(n − ddof))`
/// by [`volas_numeric::exact::comoment`] — within an ulp or two of the exact variance however the window's
/// level dwarfs its spread, exactly zero for a constant window, NaN when the window
/// holds no more than `ddof` values. A function of the window's values alone (no shift
/// by an absolute position: this API is a stateless snapshot). Amortized `O(n)` across
/// both ordinary and extreme-magnitude inputs: windows whose sums leave the trusted
/// range ([`volas_numeric::window`]: squares that overflowed, or underflowed) either prove
/// constant in amortized `O(1)` or hand off to segment-amortized scaled / wide sliding
/// sums ([`volas_numeric::window`]), rebuilding at most once per window length
/// (doubling segments for expanding windows). `read(variance, count)` is the statistic,
/// of degree `degree` in the data (2 a variance, 1 a standard deviation or error).
#[allow(clippy::too_many_arguments)]
fn present_var(
    data: (usize, impl Fn(usize) -> f64), window: usize, min_periods: usize, ddof: usize, degree: u8,
    read: impl Fn(f64, usize) -> f64, out: Vec<f64>, budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    let (len, at) = data;
    let mut run = volas_numeric::window::FlatRun::default();
    present_sums_at(
        (len, &at),
        window,
        min_periods,
        (square_terms, recovery_square_terms),
        |i, sums, n| {
            if n <= ddof {
                return Ok(Some(f64::NAN));
            }
            let nf = n as f64;
            let s = sums[0].words();
            let moment = variance_moment(sums, n, budget)?;
            // Present rows are finite: a moment that is not a trusted number is an
            // overflowed or underflowed sum, or a constant window — never rounding noise.
            if !volas_numeric::ieee::trusted(moment) {
                if moment.is_finite() && range::is_constant_window(&at, window, i, s.0 / nf, &mut run) {
                    return Ok(Some(read(0.0, n)));
                }
                return Ok(None);
            }
            Ok(Some(read(moment / (nf * (n - ddof) as f64), n)))
        },
        |start, out| range::finish_var((len, &at), window, min_periods, (ddof, degree), start, &read, out, budget),
        out,
        budget,
    )
}
}

#[inline(always)]
fn abs_dev(rows: &[f64], budget: Option<&SpillBudget>) -> Result<f64, SpillExhausted> {
    let count = rows.len() as f64;
    let total = Csum::try_of(rows.iter().copied(), budget)?;
    if !total.is_exact() {
        return range::abs_dev_of(rows, budget);
    }
    let center = Center::from_sum(total.words(), count);
    match crate::raw::kernels::certified_absolute_deviations(
        rows.iter().copied(),
        center,
        Some(total),
        budget,
    )? {
        Some(sum) => Ok(sum.mean(count)),
        None => range::abs_dev_of(rows, budget),
    }
}

// --- order statistics ----------------------------------------------------------

/// `q`-quantile of a SORTED buffer under a pandas interpolation mode.
fn sorted_quantile(sorted: &order::Order<'_>, q: f64, interpolation: QuantileInterpolation) -> f64 {
    let n = sorted.len();
    let pos = q * (n - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let frac = pos - lo as f64;
    match interpolation {
        QuantileInterpolation::Lower => sorted.select(lo),
        QuantileInterpolation::Higher => sorted.select(hi),
        // a .5 tie rounds to the EVEN index (pandas/numpy 'nearest')
        QuantileInterpolation::Nearest => {
            sorted.select(if frac > 0.5 || (frac == 0.5 && lo % 2 == 1) {
                hi
            } else {
                lo
            })
        }
        QuantileInterpolation::Midpoint => {
            volas_numeric::algebra::midpoint(sorted.select(lo), sorted.select(hi))
        }
        QuantileInterpolation::Linear => lerp(sorted.select(lo), sorted.select(hi), frac),
    }
}

/// `a + t·(b − a)` for sorted `a <= b`, `t ∈ [0, 1]` — without overflowing when
/// the span `b − a` of two finite values exceeds `f64::MAX` although the result is
/// representable (`[-1e308, 1e308]` has median `0`). The plain form (pandas's
/// arithmetic) is kept whenever the span is finite; the weighted form
/// `(1−t)·a + t·b` takes over only past it.
#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    if t == 0.0 || a == b {
        return a;
    }
    if t == 1.0 {
        return b;
    }
    if a.is_infinite() || b.is_infinite() {
        return (1.0 - t) * a + t * b;
    }
    let span = b - a;
    if span.is_finite() || !(a.is_finite() && b.is_finite()) {
        a + t * span
    } else {
        (1.0 - t) * a + t * b
    }
}

fn rank_value(s: &order::Order<'_>, x: f64, method: RankMethod, ascending: bool, pct: bool) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let (below, through) = s.ranks(x);
    let (lo, hi) = if ascending {
        (below + 1, through)
    } else {
        (s.len() - through + 1, s.len() - below)
    };
    let r = match method {
        RankMethod::Min => lo as f64,
        RankMethod::Max => hi as f64,
        RankMethod::Average => (lo + hi) as f64 / 2.0,
        RankMethod::First | RankMethod::Dense => unreachable!("validated rolling rank method"),
    };
    if pct {
        r / s.len() as f64
    } else {
        r
    }
}

fn nunique_into(
    rows: usize,
    window: usize,
    forward: usize,
    get: impl Fn(usize) -> Option<f64>,
    out: &mut Vec<i64>,
    mut counts: HashMap<u64, usize>,
) {
    for i in 0..rows {
        if let Some(leaving) = i.checked_sub(window).and_then(&get) {
            let k = volas_core::missing::float_key(leaving);
            let c = counts.get_mut(&k).expect("leaving value was inserted");
            *c -= 1;
            if *c == 0 {
                counts.remove(&k);
            }
        }
        if let Some(value) = get(i) {
            *counts
                .entry(volas_core::missing::float_key(value))
                .or_insert(0) += 1;
        }
        if i >= forward {
            out.push(counts.len() as i64);
        }
    }
}

macro_rules! trailing {
    ($name:ident, $metric:expr $(, $arg:ident: $ty:ty)*) => {
        /// Compute a trailing rolling window reduction over `data` within `budget`.
        ///
        /// # Errors
        ///
        /// Returns an error if window or metric parameters are invalid, input conversion or
        /// NaN policy fails, or `budget` refuses an allocation.
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            data: &Column, window: usize, min_periods: usize, $($arg: $ty,)*
            options: ReductionOptions, budget: &mut MemoryBudget,
        ) -> volas_core::Result<Column> {
            WindowRequest::Trailing { window, min_periods, center: false, metric: $metric, options }
                .run(data, None, budget)
        }
    };
}

/// Count valid values in each rolling (or centered) window over `data` within `budget`.
///
/// # Errors
///
/// Returns an error if `window`/`min_periods` are invalid, `data` is non-numeric, or `budget`
/// refuses an allocation.
pub fn count(
    data: &Column,
    window: usize,
    min_periods: usize,
    center: bool,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    WindowRequest::Trailing {
        window,
        min_periods,
        center,
        metric: WindowMetric::Count,
        options: ReductionOptions {
            min_count: 0,
            ..ReductionOptions::default()
        },
    }
    .run(data, None, budget)
}

trailing!(sum, WindowMetric::Sum);
trailing!(mean, WindowMetric::Mean);
trailing!(min, WindowMetric::Min);
trailing!(max, WindowMetric::Max);
trailing!(dev, WindowMetric::Dev);
trailing!(mode, WindowMetric::Mode);
trailing!(skew, WindowMetric::Skew);
trailing!(kurt, WindowMetric::Kurt);
trailing!(median, WindowMetric::Median);
trailing!(nunique, WindowMetric::Nunique);
trailing!(var, WindowMetric::Var(ddof), ddof: usize);
trailing!(std, WindowMetric::Std(ddof), ddof: usize);
trailing!(sem, WindowMetric::Sem(ddof), ddof: usize);
trailing!(quantile, WindowMetric::Quantile { q, interpolation }, q: f64, interpolation: QuantileInterpolation);
trailing!(rank, WindowMetric::Rank { method, ascending, pct }, method: RankMethod, ascending: bool, pct: bool);

/// Compute trailing rolling sample covariance between `x` and `y` within `budget`.
///
/// # Errors
///
/// Returns an error if parameters are invalid, `x` and `y` differ in length or dtype support,
/// NaN policy rejects input, or `budget` refuses an allocation.
pub fn cov(
    x: &Column,
    y: &Column,
    window: usize,
    min_periods: usize,
    ddof: usize,
    options: ReductionOptions,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    WindowRequest::Trailing {
        window,
        min_periods,
        center: false,
        metric: WindowMetric::Cov(ddof),
        options,
    }
    .run(x, Some(y), budget)
}

/// Compute trailing rolling Pearson correlation between `x` and `y` within `budget`.
///
/// # Errors
///
/// Returns an error if parameters are invalid, `x` and `y` differ in length or dtype support,
/// NaN policy rejects input, or `budget` refuses an allocation.
pub fn corr(
    x: &Column,
    y: &Column,
    window: usize,
    min_periods: usize,
    options: ReductionOptions,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    WindowRequest::Trailing {
        window,
        min_periods,
        center: false,
        metric: WindowMetric::Corr,
        options,
    }
    .run(x, Some(y), budget)
}

macro_rules! ewm_request {
    ($name:ident, $metric:expr, $data:ident $(, $bias:ident)?) => {
        /// Compute an exponentially weighted moving window reduction within `budget`.
        ///
        /// # Errors
        ///
        /// Returns an error if `alpha` is outside `(0, 1]`, input conversion or NaN policy
        /// fails, or `budget` refuses an allocation.
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            $data: &Column, alpha: f64, adjust: bool, clock: Clock, $($bias: bool,)*
            min_periods: usize, nan_policy: NanPolicy, budget: &mut MemoryBudget,
        ) -> volas_core::Result<Column> {
            WindowRequest::Ewm { alpha, adjust, clock, min_periods, metric: $metric, nan_policy }
                .run($data, None, budget)
        }
    };
}

ewm_request!(ewm_mean, EwmMetric::Mean, data);
ewm_request!(ewm_var, EwmMetric::Var { bias }, x, bias);
ewm_request!(ewm_std, EwmMetric::Std { bias }, x, bias);

/// Compute exponentially weighted moving covariance between `x` and `y` within `budget`.
///
/// # Errors
///
/// Returns an error if `alpha` is outside `(0, 1]`, `x` and `y` differ in length or dtype
/// support, NaN policy rejects input, or `budget` refuses an allocation.
#[allow(clippy::too_many_arguments)]
pub fn ewm_cov(
    x: &Column,
    y: &Column,
    alpha: f64,
    adjust: bool,
    clock: Clock,
    bias: bool,
    min_periods: usize,
    nan_policy: NanPolicy,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    WindowRequest::Ewm {
        alpha,
        adjust,
        clock,
        min_periods,
        metric: EwmMetric::Cov { bias },
        nan_policy,
    }
    .run(x, Some(y), budget)
}

/// Compute exponentially weighted moving correlation between `x` and `y` within `budget`.
///
/// # Errors
///
/// Returns an error if `alpha` is outside `(0, 1]`, `x` and `y` differ in length or dtype
/// support, NaN policy rejects input, or `budget` refuses an allocation.
#[allow(clippy::too_many_arguments)]
pub fn ewm_corr(
    x: &Column,
    y: &Column,
    alpha: f64,
    adjust: bool,
    clock: Clock,
    min_periods: usize,
    nan_policy: NanPolicy,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    WindowRequest::Ewm {
        alpha,
        adjust,
        clock,
        min_periods,
        metric: EwmMetric::Corr,
        nan_policy,
    }
    .run(x, Some(y), budget)
}

/// Compute exponentially weighted moving sum over `data` within `budget`.
///
/// # Errors
///
/// Returns an error if `alpha` is outside `(0, 1]`, input conversion or NaN policy fails, or
/// `budget` refuses an allocation.
pub fn ewm_sum(
    data: &Column,
    alpha: f64,
    clock: Clock,
    min_periods: usize,
    nan_policy: NanPolicy,
    budget: &mut MemoryBudget,
) -> volas_core::Result<Column> {
    WindowRequest::Ewm {
        alpha,
        adjust: true,
        clock,
        min_periods,
        metric: EwmMetric::Sum,
        nan_policy,
    }
    .run(data, None, budget)
}

#[cfg(test)]
mod tests;
