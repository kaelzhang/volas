//! pandas-semantics windowed aggregations — the single kernel source for the
//! python `rolling` / `expanding` / `ewm` API surface.
//!
//! Distinct from [`crate::raw::indicators`] (TA-Lib semantics: a NaN poisons its
//! window): here NaN and ±inf mean *missing* and is skipped, and a row emits a value
//! once the window holds at least `min_periods` present values — exactly
//! pandas's window model. `window == usize::MAX` is an expanding window.
//!
//! All kernels take `&[f64]` (the python layer funnels int/bool, and routes the
//! dtype-preserving members `first` / `last` / `count` / `nunique` through the
//! position / count kernels instead).

mod moments;
mod order;
mod pair;
mod params;
mod range;
mod ewm;
pub use ewm::{ewm_corr, ewm_cov, ewm_mean, ewm_std, ewm_var};
pub use params::{validate_alpha, validate_window, WindowError};
use params::{validate_pair, validate_quantile, validate_rank};

use volas_core::float::Exact;
use crate::accum::{comoment, square_terms, Csum};
use std::collections::HashMap;

/// The trailing window over `i`: `[start, i]`.
#[inline]
fn win_start(i: usize, window: usize) -> usize {
    (i + 1).saturating_sub(window)
}

/// Independent direct-window oracle used by the higher-moment tests.
#[cfg(test)]
fn per_window(
    data: &[f64],
    window: usize,
    min_periods: usize,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    let mut buf: Vec<f64> = Vec::with_capacity(window.min(n));
    for i in 0..n {
        buf.clear();
        #[cfg(test)]
        tests::count_work(i + 1 - win_start(i, window));
        for &x in &data[win_start(i, window)..=i] {
            if !crate::missing::is_missing(x) {
                buf.push(x);
            }
        }
        if buf.len() >= min_periods.max(1) {
            out[i] = f(&buf);
        }
    }
    out
}

// --- count / sum / mean (sliding O(n)) ---------------------------------------

/// Present-value count per window (pandas `count`). pandas implements count
/// as `notna().rolling(...).sum()` over the DENSE 0/1 mask, so `min_periods`
/// gates on the number of rows the window COVERS (NaN rows included), not on
/// the present count — a window full of NaN emits `0`, a not-yet-full head
/// window emits NaN. `center=true` uses the clipped centered bounds.
pub fn count(
    data: &[f64],
    window: usize,
    min_periods: usize,
    center: bool,
) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok({
        let n = data.len();
        let fwd = if center { window - window / 2 - 1 } else { 0 };
        let back = window.saturating_sub(fwd + 1);
        (0..n)
            .map(|i| {
                let end = std::cmp::min(i + fwd, n - 1);
                let start = if window == usize::MAX { 0 } else { i.saturating_sub(back) };
                let covered = end - start + 1;
                if covered < min_periods.max(1) {
                    return f64::NAN;
                }
                data[start..=end].iter().filter(|&&x| !crate::missing::is_missing(x)).count() as f64
            })
            .collect()
    })
}

/// Slide finite present values, skipping NaN and both infinity signs. Read each
/// window with at least `min_periods` present values, otherwise emit NaN. The
/// running sums are the exact ones of [`crate::accum`], re-summed whenever one went
/// inexact, so each window's sums are the correctly rounded sums of its own terms
/// (`math.fsum`), however long the slide — and depend on the window's values alone,
/// not on where the series starts. An expanding window never drops a value: its sums
/// are kept exactly by [`Exact`] expansions once the compensated form can no longer
/// hold them — after an extreme value (its magnitude far from the rest's), every later
/// row is added to the expansion and rounded from it, an `O(expansion words)` step with
/// inline storage for common expansions instead of the compensated add, for the rest of that series.
/// `read(sums, count)`.
#[inline(always)]
fn present_sums_at<const K: usize>(
    data: &[f64],
    window: usize,
    min_periods: usize,
    terms: impl Fn(f64) -> [f64; K],
    read: impl FnMut(usize, &[Csum; K], usize) -> f64,
) -> Vec<f64> {
    let mut read = read;
    let rolling = window != usize::MAX;
    let mut sums = [Csum::default(); K];
    let mut expansion: Option<[Exact; K]> = None;
    let mut count = 0usize;
    let mut out = Vec::with_capacity(data.len());
    for i in 0..data.len() {
        if rolling && i >= window {
            let x = data[i - window];
            if !crate::missing::is_missing(x) {
                count -= 1;
                {
                    for (s, t) in sums.iter_mut().zip(terms(x)) {
                        s.sub(t);
                    }
                }
            }
        }
        let x = data[i];
        if !crate::missing::is_missing(x) {
            count += 1;
            if let Some(e) = &mut expansion {
                for (e, t) in e.iter_mut().zip(terms(x)) {
                    e.add(t);
                }
            } else {
                for (s, t) in sums.iter_mut().zip(terms(x)) {
                    s.add(t);
                }
            }
        }
        if expansion.is_none() && !sums.iter().all(Csum::is_exact) {
            let rows = &data[win_start(i, window)..=i];
            sums = Csum::of_rows(rows.iter().filter(|&&x| !crate::missing::is_missing(x)).map(|&x| terms(x)));
            if !rolling && !sums.iter().all(Csum::is_exact) {
                let mut e: [Exact; K] = std::array::from_fn(|_| Exact::default());
                for &x in rows.iter().filter(|&&x| !crate::missing::is_missing(x)) {
                    for (e, t) in e.iter_mut().zip(terms(x)) {
                        e.add(t);
                    }
                }
                expansion = Some(e);
            }
        }
        if let Some(e) = &expansion {
            sums = std::array::from_fn(|j| Csum::from_exact(&e[j]));
        }
        out.push(if count >= min_periods { read(i, &sums, count) } else { f64::NAN });
    }
    out
}

/// Rolling / expanding sum of the present values (pandas `sum`): the exact sum of the
/// finite ones; missing inputs are skipped.
pub fn sum(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_sums_at(data, window, min_periods, |x| [x], |_, [s], _| s.value()))
}

volas_core::fma_dispatch! {
/// Rolling / expanding mean of the present values (pandas `mean`): the exact sum over
/// the count ([`Csum::mean`] — a flat window has its value as mean).
pub fn mean(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_sums_at(data, window, min_periods, |x| [x], |i, [s], n| {
        let mean = s.mean(n as f64);
        // present rows are finite: only a sum past the f64 range reads non-finite
        if mean.is_finite() { mean } else { range::mean_at(data, window, i) }
    }))
}
}

// --- min / max (monotonic deque, O(n)) ---------------------------------------

fn extremum(data: &[f64], window: usize, min_periods: usize, is_min: bool) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    let mut deque: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let better = |a: f64, b: f64| if is_min { a <= b } else { a >= b };
    let mut nobs = 0usize;
    for i in 0..n {
        if window != usize::MAX && i >= window && !crate::missing::is_missing(data[i - window]) {
            nobs -= 1;
        }
        if let Some(&front) = deque.front() {
            if window != usize::MAX && i >= window && front <= i - window {
                deque.pop_front();
            }
        }
        if !crate::missing::is_missing(data[i]) {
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

/// Rolling / expanding minimum (pandas `min`).
pub fn min(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(extremum(data, window, min_periods, true))
}

/// Rolling / expanding maximum (pandas `max`).
pub fn max(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(extremum(data, window, min_periods, false))
}

// --- dispersion / moments -----------------------------------------------------

/// Whether every value in a (non-empty) window is the same — a constant window.
/// `0.0 == -0.0`, so signed zeros are one value.
fn is_constant(b: &[f64]) -> bool {
    b.iter().all(|&x| x == b[0])
}

/// The window mean as the center of every deviation-based statistic: the exact sum of
/// the window ([`Csum::of`]) over its count. A constant window's mean is its value
/// EXACTLY — a rounded `sum / n` would leave a residue (`101.37 × 20 / 20 ≠ 101.37`)
/// that the deviations then mistake for dispersion.
#[inline(always)]
fn window_mean(b: &[f64]) -> f64 {
    let mean = Csum::of(b.iter().copied()).mean(b.len() as f64);
    // the rows are finite: only a sum past the f64 range reads non-finite
    if mean.is_finite() || b.is_empty() { mean } else { range::mean_of(b) }
}

/// The same exact formula reads both the running sums and recovered rows.
#[inline(always)]
fn variance_moment(sums: &[Csum; 3], n: usize) -> f64 {
    let sum = sums[0].words();
    comoment(n as f64, sum, sum, &sums[1..])
}

volas_core::fma_dispatch! {
/// The variance with `ddof` degrees of freedom of each window's present values, from
/// their exact sums `[Σx, Σx²]` ([`square_terms`]): `(n·Σx² − (Σx)²) / (n·(n − ddof))`
/// by [`comoment`] — within an ulp or two of the exact variance however the window's
/// level dwarfs its spread, exactly zero for a constant window, NaN when the window
/// holds no more than `ddof` values. A function of the window's values alone (no shift
/// by an absolute position: this API is a stateless snapshot). O(n): one exact sliding
/// pass, no per-window rescan — but for a window whose sums left the trusted range
/// ([`crate::range`]: squares that overflowed, or underflowed), which is a constant
/// window or is read from its own rows ([`range`]): `read(variance, count)` is the
/// statistic, of degree `degree` in the data (2 a variance, 1 a standard deviation or
/// error).
fn present_var(data: &[f64], window: usize, min_periods: usize, ddof: usize, degree: u8, read: impl Fn(f64, usize) -> f64) -> Vec<f64> {
    let mut run = crate::range::Flat::default();
    present_sums_at(data, window, min_periods, square_terms, |i, sums, n| {
        if n <= ddof {
            return f64::NAN;
        }
        let nf = n as f64;
        let s = sums[0].words();
        let moment = variance_moment(sums, n);
        // Present rows are finite: a moment that is not a trusted number is an
        // overflowed or underflowed sum, or a constant window — never rounding noise.
        if !crate::range::trusted(moment) {
            return range::var_at(data, window, i, (ddof, degree), (moment, s.0 / nf, n), &mut run, &read);
        }
        read(moment / (nf * (n - ddof) as f64), n)
    })
}
}

/// Rolling / expanding sample variance (pandas `var`, default ddof=1).
pub fn var(data: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_var(data, window, min_periods, ddof, 2, |v, _| v))
}

/// Rolling / expanding standard deviation (pandas `std`).
pub fn std(data: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_var(data, window, min_periods, ddof, 1, |v, _| v.sqrt()))
}

/// Standard error of the mean (pandas `sem`): `std(ddof) / sqrt(count)`.
pub fn sem(data: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_var(data, window, min_periods, ddof, 1, |v, n| (v / n as f64).sqrt()))
}

volas_core::fma_dispatch! {
/// Mean absolute deviation about the window mean (TradingView `ta.dev`):
/// `mean(|x - mean(x)|)` over the present values — the dispersion measure CCI
/// is built on, and the one statistic missing from var/std/sem.
pub fn dev(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(order::dev(data, window, min_periods))
}
}

#[inline(always)]
fn abs_dev(rows: &[f64]) -> f64 {
    let mean = window_mean(rows);
    rows.iter().map(|x| (x - mean).abs()).sum::<f64>() / rows.len() as f64
}

/// Rolling mode (TradingView `ta.mode`): the most frequent present value; ties
/// resolve to the SMALLEST value; NA cells are ignored. Values are counted by numeric
/// equality, so `-0.0` and `+0.0` are one value (as pandas counts them), and a zero mode
/// is `+0.0` whichever signed zeros the window holds.
pub fn mode(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(order::slide::<true, false>(data, window, min_periods, |order, _| order.mode()))
}

/// Bias-corrected sample skewness (pandas `skew`; needs >= 3 present values).
pub fn skew(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(moments::slide::<false>(data, window, min_periods))
}

/// Bias-corrected excess kurtosis (pandas `kurt`; needs >= 4 present values).
pub fn kurt(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(moments::slide::<true>(data, window, min_periods))
}

// --- order statistics ----------------------------------------------------------

/// `q`-quantile of a SORTED buffer under a pandas interpolation mode.
fn sorted_quantile(sorted: &order::Order, q: f64, interpolation: &str) -> f64 {
    let n = sorted.len();
    let pos = q * (n - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let frac = pos - lo as f64;
    match interpolation {
        "lower" => sorted.select(lo),
        "higher" => sorted.select(hi),
        // a .5 tie rounds to the EVEN index (pandas/numpy 'nearest')
        "nearest" => sorted.select(if frac > 0.5 || (frac == 0.5 && lo % 2 == 1) { hi } else { lo }),
        "midpoint" => crate::range::midpoint(sorted.select(lo), sorted.select(hi)),
        // "linear" (validated by the caller)
        _ => lerp(sorted.select(lo), sorted.select(hi), frac),
    }
}

/// `a + t·(b − a)` for sorted `a <= b`, `t ∈ [0, 1]` — without overflowing when
/// the span `b − a` of two finite values exceeds `f64::MAX` although the result is
/// representable (`[-1e308, 1e308]` has median `0`). The plain form (pandas's
/// arithmetic) is kept whenever the span is finite; the weighted form
/// `(1−t)·a + t·b` takes over only past it.
#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let span = b - a;
    if span.is_finite() || !(a.is_finite() && b.is_finite()) {
        a + t * span
    } else {
        (1.0 - t) * a + t * b
    }
}

/// Rolling / expanding median (pandas `median`).
pub fn median(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(order::slide::<false, false>(data, window, min_periods, |s, _| {
        sorted_quantile(s, 0.5, "linear")
    }))
}

/// Rolling / expanding quantile (pandas `quantile(q, interpolation)`).
pub fn quantile(
    data: &[f64],
    window: usize,
    min_periods: usize,
    q: f64,
    interpolation: &str,
) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    validate_quantile(q, interpolation)?;
    Ok(order::slide::<false, false>(data, window, min_periods, |s, _| {
        sorted_quantile(s, q, interpolation)
    }))
}

/// Rank of the CURRENT row's value within its trailing window (pandas `rank`):
/// `method` is `average` / `min` / `max`, ties handled accordingly; `pct`
/// scales by the present count; a missing current value stays NaN.
pub fn rank(
    data: &[f64],
    window: usize,
    min_periods: usize,
    method: &str,
    ascending: bool,
    pct: bool,
) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    validate_rank(method)?;
    rank_padded(data, window, min_periods, method, ascending, pct, data.len())
}

/// [`rank`] over data whose rows from `data_len` on are trailing padding (a
/// centered window's forward reach): every window ranks its LAST DATA row — the
/// window's own last value, pandas's rank target — so a window ending in padding
/// ranks row `data_len - 1`, never a padding cell. `data_len = data.len()` is
/// [`rank`].
#[allow(clippy::too_many_arguments)]
pub fn rank_padded(
    data: &[f64],
    window: usize,
    min_periods: usize,
    method: &str,
    ascending: bool,
    pct: bool,
    data_len: usize,
) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    validate_rank(method)?;
    if data_len > data.len() || (data_len == 0 && !data.is_empty()) { return Err(WindowError::Padding); }
    Ok(order::slide::<false, false>(data, window, min_periods, |s, i| {
        let x = data[i.min(data_len.saturating_sub(1))];
        if crate::missing::is_missing(x) {
            return f64::NAN;
        }
        let (below, through) = s.ranks(x);
        let (lo, hi) = if ascending {
            (below + 1, through)
        } else {
            (s.len() - through + 1, s.len() - below)
        };
        let r = match method {
            "min" => lo as f64,
            "max" => hi as f64,
            _ => (lo + hi) as f64 / 2.0, // "average" (validated by the caller)
        };
        if pct {
            r / s.len() as f64
        } else {
            r
        }
    }))
}

/// The hash key of a present value under NUMERIC equality: `0.0` and `-0.0` are
/// one value (their bit patterns differ). NaN never reaches a key (it is missing).
#[inline]
fn value_key(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Count of distinct present values per window (pandas `nunique`).
pub fn nunique(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok({
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        let mut counts: HashMap<u64, usize> = HashMap::new();
        let mut nobs = 0usize;
        for i in 0..n {
            if window != usize::MAX && i >= window {
                let leaving = data[i - window];
                if !crate::missing::is_missing(leaving) {
                    nobs -= 1;
                    let k = value_key(leaving);
                    let c = counts.get_mut(&k).expect("leaving value was inserted");
                    *c -= 1;
                    if *c == 0 {
                        counts.remove(&k);
                    }
                }
            }
            let x = data[i];
            if !crate::missing::is_missing(x) {
                nobs += 1;
                *counts.entry(value_key(x)).or_insert(0) += 1;
            }
            if nobs >= min_periods {
                out[i] = counts.len() as f64;
            }
        }
        out
    })
}

/// Position of the first / last PRESENT value in each window (`None` below
/// min_periods or for an all-missing window). The caller gathers from the
/// original column, so `first` / `last` preserve the source dtype.
pub fn edge_positions(
    valid: &[bool],
    window: usize,
    min_periods: usize,
    last: bool,
) -> Result<Vec<Option<usize>>, WindowError> {
    validate_window(window, min_periods)?;
    Ok({
        let n = valid.len();
        let mut out = vec![None; n];
        for i in 0..n {
            let start = win_start(i, window);
            let nobs = valid[start..=i].iter().filter(|&&v| v).count();
            if nobs >= min_periods {
                out[i] = if last {
                    (start..=i).rev().find(|&k| valid[k])
                } else {
                    (start..=i).find(|&k| valid[k])
                };
            }
        }
        out
    })
}

// --- two-series ---------------------------------------------------------------

/// Rolling / expanding sample covariance of two series (pandas `cov`).
pub fn cov(x: &[f64], y: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    validate_pair(x, y)?;
    Ok(pair::slide(x, y, window, min_periods, pair::Statistic::Covariance(ddof)))
}

/// Rolling / expanding Pearson correlation of two series (pandas `corr`).
pub fn corr(x: &[f64], y: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    validate_pair(x, y)?;
    Ok(pair::slide(x, y, window, min_periods, pair::Statistic::Correlation))
}

// --- exponentially weighted ----------------------------------------------------

/// pandas `ewm(...).sum()` — the un-normalized weighted sum
/// (`adjust=True` only; pandas raises for `adjust=False`, and so does the caller).
pub fn ewm_sum(data: &[f64], alpha: f64, ignore_na: bool, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_alpha(alpha)?;
    let decay = 1.0 - alpha;
    let minimum = min_periods.max(1);
    let mut s = f64::NAN;
    let mut nobs = 0usize;
    let mut out: Vec<_> = data.iter().map(|&x| {
        let is_obs = !crate::missing::is_missing(x);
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
        if nobs >= minimum { s } else { f64::NAN }
    }).collect();
    // Nonzero decay cannot clear a plain infinity. Zero decay cannot create one.
    if s.is_infinite() {
        ewm_sum_recover(data, decay, ignore_na, minimum, &mut out);
    }
    Ok(out)
}

#[cold]
#[inline(never)]
fn ewm_sum_recover(data: &[f64], decay: f64, ignore_na: bool, minimum: usize, out: &mut [f64]) {
    use volas_core::float::Wide;

    let wide_decay = Wide::of(decay);
    let mut wide = Wide::of(0.0);
    let mut sum = f64::NAN;
    let mut nobs = 0;
    for (&x, slot) in data.iter().zip(out) {
        let is_obs = !crate::missing::is_missing(x);
        nobs += is_obs as usize;
        if is_obs || !ignore_na {
            if sum.is_infinite() {
                wide = wide.mul(wide_decay);
                if is_obs {
                    wide = wide.add(Wide::of(x));
                }
                sum = wide.value();
            } else if !sum.is_nan() {
                sum *= decay;
                if is_obs {
                    let next = sum + x;
                    if next.is_infinite() {
                        wide = Wide::of(sum).add(Wide::of(x));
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

#[cfg(test)]
mod tests;
