//! Position-based rolling, expanding and exponentially weighted column windows.

pub(crate) mod classify;
mod ewm;
mod moments;
mod operation;
mod order;
mod pair;
mod params;
mod range;
mod sliding_reduction;
pub use ewm::EwmMetric;
pub use operation::{WindowMetric, WindowPlan, WindowRequest};
use params::validate_pair;
pub(crate) use params::WindowError;
pub use params::{
    resolve_alpha, validate_alpha, validate_quantile, validate_rank, validate_window,
};
use std::collections::VecDeque;

use volas_core::budget::{MemoryBudget, MemoryReservation};
use volas_core::{Column, NanPolicy, RankMethod, ReductionOptions};
use volas_numeric::QuantileMethod;
use crate::{Clock, ObsCount, RowSpan, WindowSpan};

use volas_numeric::exact::Center;
use volas_numeric::exact::Csum;
use volas_numeric::moments::{Dispersion, SlidingDispersion};
use volas_numeric::{SpillBudget, SpillExhausted};

#[inline]
fn window_span(window: usize) -> WindowSpan {
    if window == usize::MAX {
        WindowSpan::Expanding
    } else {
        WindowSpan::Fixed(RowSpan(window))
    }
}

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
    finish: impl FnOnce(usize, &mut [f64]) -> Result<(), SpillExhausted>,
    out: &mut [f64],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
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
                finish(i, out)?;
                return Ok(());
            }
        }
        if count >= min_periods {
            match read(i, &sums, count)? {
                Some(v) => out[i] = v,
                None => {
                    finish(i, out)?;
                    return Ok(());
                }
            }
        } else {
            out[i] = f64::NAN;
        }
    }
    Ok(())
}

fn sum_into(
    data: &[f64],
    window: usize,
    min_periods: usize,
    out: &mut [f64],
    budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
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
    data: &[f64], window: usize, min_periods: usize, out: &mut [f64], budget: &SpillBudget,
) -> Result<(), SpillExhausted> {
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
    out: &mut [f64],
    deque: &mut VecDeque<usize>,
    res: &mut MemoryReservation,
) -> volas_core::Result<()> {
    let n = data.len();
    out.fill(f64::NAN);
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
            crate::buf::try_push_back_exact_deque(deque, i, res, "window extremum deque")?;
        }
        if nobs >= min_periods.max(1) {
            if let Some(&front) = deque.front() {
                out[i] = data[front];
            }
        }
    }
    Ok(())
}

// --- dispersion / moments -----------------------------------------------------

/// Whether every value in a (non-empty) window is the same — a constant window.
/// `0.0 == -0.0`, so signed zeros are one value.
fn is_constant(b: &[f64]) -> bool {
    b.iter().all(|&x| x == b[0])
}

#[inline(always)]
fn try_window_center(rows: &[f64], budget: &SpillBudget) -> Result<Center, SpillExhausted> {
    let sum = Csum::try_of(rows.iter().copied(), budget)?;
    Ok(Center::from_sum(sum.words(), rows.len() as f64))
}

/// Read dispersion from the exact state of the selected finite sample.
fn present_var(
    (len, at): (usize, impl Fn(usize) -> f64), window: usize, min_periods: usize,
    ddof: usize, kind: Dispersion, out: &mut [f64],
) {
    volas_numeric::fma_dispatch! {
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
    fn run(
        len: usize,
        at: impl Fn(usize) -> f64,
        window: usize,
        min_periods: usize,
        ddof: usize,
        kind: Dispersion,
        out: &mut [f64],
    ) {
        let mut moments = SlidingDispersion::new();
        let mut count = 0usize;
        let mut infinite = 0usize;
        let mut flat_finite = 0usize;
        let mut last_finite = 0.0_f64;
        for (row, slot) in out.iter_mut().take(len).enumerate() {
            let leaving = if row >= window {
                let old = at(row - window);
                if old.is_finite() {
                    count -= 1;
                    Some(old)
                } else {
                    if old.is_infinite() {
                        infinite -= 1;
                    }
                    None
                }
            } else {
                None
            };
            let value = at(row);
            let entering = if value.is_finite() {
                count += 1;
                if flat_finite != 0 && value == last_finite {
                    flat_finite = flat_finite.saturating_add(1);
                } else {
                    last_finite = value;
                    flat_finite = 1;
                }
                Some(value)
            } else {
                if value.is_infinite() {
                    infinite += 1;
                }
                None
            };
            if count == 0 {
                if leaving.is_some() {
                    moments.reset();
                }
            } else {
                moments.update(leaving, entering);
            }
            *slot = if infinite == 0 && count >= min_periods && count > ddof {
                if flat_finite >= count {
                    0.0
                } else {
                    let start = win_start(row, window);
                    moments.project_certified(count, ddof, kind, |f| {
                        for i in start..=row {
                            let v = at(i);
                            if v.is_finite() {
                                f(v);
                            }
                        }
                    })
                }
            } else {
                f64::NAN
            };
        }
    }
    }
    run(len, at, window, min_periods, ddof, kind, out);
}

#[inline(always)]
fn abs_dev(rows: &[f64], budget: &SpillBudget) -> Result<f64, SpillExhausted> {
    let count = rows.len() as f64;
    let total = Csum::try_of(rows.iter().copied(), budget)?;
    if !total.is_exact() {
        return range::abs_dev_of(rows, budget);
    }
    let center = Center::from_sum(total.words(), count);
    match volas_numeric::certified_absolute_deviations(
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

#[inline(always)]
fn rank_from_bounds(
    len: usize,
    below: usize,
    through: usize,
    method: RankMethod,
    ascending: bool,
    pct: bool,
) -> f64 {
    let (lo, hi) = if ascending {
        (below + 1, through)
    } else {
        (len - through + 1, len - below)
    };
    let r = match method {
        RankMethod::Min => lo as f64,
        RankMethod::Max => hi as f64,
        RankMethod::Average => (lo + hi) as f64 / 2.0,
        RankMethod::First | RankMethod::Dense => unreachable!("validated rolling rank method"),
    };
    if pct {
        r / len as f64
    } else {
        r
    }
}

fn rank_value(s: &order::Order<'_>, x: f64, method: RankMethod, ascending: bool, pct: bool) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let (below, through) = s.ranks(x);
    rank_from_bounds(s.len(), below, through, method, ascending, pct)
}

#[inline(always)]
fn rank_value_sorted(
    sorted: &[f64],
    x: f64,
    method: RankMethod,
    ascending: bool,
    pct: bool,
) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let (below, through) = order::sorted_ranks(sorted, x);
    rank_from_bounds(sorted.len(), below, through, method, ascending, pct)
}

/// Fixed-size open-addressed frequency table with backward-shift deletion
/// (zero tombstones, zero rehashing, deterministic memory footprint).
struct DistinctCounts<'a> {
    slots: &'a mut [(u64, usize)],
    mask: usize,
    len: usize,
}

impl<'a> DistinctCounts<'a> {
    fn from_slots(slots: &'a mut [(u64, usize)]) -> Self {
        slots.fill((0, 0));
        let buckets = slots.len();
        Self {
            slots,
            mask: buckets.saturating_sub(1),
            len: 0,
        }
    }

    #[inline]
    fn hash(key: u64, mask: usize) -> usize {
        let mut h = key ^ (key >> 30);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        ((h ^ (h >> 31)) as usize) & mask
    }

    #[inline]
    fn increment(&mut self, key: u64) {
        let slots = &mut *self.slots;
        let mut idx = Self::hash(key, self.mask);
        loop {
            let slot = &mut slots[idx];
            if slot.1 == 0 {
                *slot = (key, 1);
                self.len += 1;
                return;
            }
            if slot.0 == key {
                slot.1 += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn decrement(&mut self, key: u64) {
        let slots = &mut *self.slots;
        let mut idx = Self::hash(key, self.mask);
        loop {
            let slot = &mut slots[idx];
            debug_assert!(slot.1 != 0, "leaving value was inserted");
            if slot.0 == key {
                slot.1 -= 1;
                if slot.1 == 0 {
                    self.len -= 1;
                    let mut hole = idx;
                    let mut next = (hole + 1) & self.mask;
                    while slots[next].1 != 0 {
                        let ideal = Self::hash(slots[next].0, self.mask);
                        let dist_hole = hole.wrapping_sub(ideal) & self.mask;
                        let dist_next = next.wrapping_sub(ideal) & self.mask;
                        if dist_hole < dist_next {
                            slots[hole] = slots[next];
                            hole = next;
                        }
                        next = (next + 1) & self.mask;
                    }
                    slots[hole] = (0, 0);
                }
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

fn nunique_into(
    rows: usize,
    window: usize,
    forward: usize,
    get: impl Fn(usize) -> Option<f64>,
    out: &mut [i64],
    counts: &mut DistinctCounts<'_>,
) {
    for i in 0..rows {
        if let Some(leaving) = i.checked_sub(window).and_then(&get) {
            counts.decrement(volas_core::missing::float_key(leaving));
        }
        if let Some(value) = get(i) {
            counts.increment(volas_core::missing::float_key(value));
        }
        if i >= forward {
            out[i - forward] = counts.len as i64;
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
            WindowRequest::Trailing {
                span: window_span(window),
                min_periods: ObsCount(min_periods),
                center: false,
                metric: $metric,
                options,
            }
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
        span: window_span(window),
        min_periods: ObsCount(min_periods),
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
trailing!(quantile, WindowMetric::Quantile { q, interpolation }, q: f64, interpolation: QuantileMethod);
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
        span: window_span(window),
        min_periods: ObsCount(min_periods),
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
        span: window_span(window),
        min_periods: ObsCount(min_periods),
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
            WindowRequest::Ewm {
                alpha,
                adjust,
                clock,
                min_periods: ObsCount(min_periods),
                metric: $metric,
                nan_policy,
            }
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
        min_periods: ObsCount(min_periods),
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
        min_periods: ObsCount(min_periods),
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
        min_periods: ObsCount(min_periods),
        metric: EwmMetric::Sum,
        nan_policy,
    }
    .run(data, None, budget)
}

#[cfg(test)]
mod tests;
