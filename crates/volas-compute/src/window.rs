//! pandas-semantics windowed aggregations — the single kernel source for the
//! python `rolling` / `expanding` / `ewm` API surface.
//!
//! Distinct from [`crate::raw::indicators`] (TA-Lib semantics: a NaN poisons its
//! window): here NaN and ±inf mean *missing* and is skipped, and a row emits a value
//! once the window holds at least `min_periods` present values — exactly
//! pandas's window model. `window == usize::MAX` is an expanding window.
//!
//! Slice kernels are shared with the admitted column requests.

#[cfg(any(test, feature = "test-work"))]
mod layout_work;
#[cfg(any(test, feature = "test-work"))]
#[doc(hidden)]
pub use layout_work::measure_window_layout_work;
mod moments;
mod operation;
mod order;
mod pair;
mod params;
mod range;
pub(crate) mod scratch;
mod ewm;
pub use ewm::{EwmMetric, ewm_corr, ewm_cov, ewm_mean, ewm_std, ewm_sum, ewm_var};
pub use operation::{WindowMetric, WindowRequest};
pub use params::{validate_alpha, validate_quantile, validate_rank, validate_window, WindowError};
pub use scratch::F64WindowPlan;
use params::validate_pair;

use volas_numeric::exact::Center;
use volas_numeric::exact::{try_comoment, square_terms, Csum};
use volas_numeric::{SpillBudget, SpillExhausted};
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
        tests::count_statistic_work(i + 1 - win_start(i, window));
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
/// running sums are the exact ones of [`volas_numeric::exact`], re-summed once whenever one
/// goes inexact, so each window's sums are the correctly rounded sums of its own terms
/// (`math.fsum`), however long the slide — and depend on the window's values alone,
/// not on where the series starts. Whenever a sum stays inexact (overflow or > 2 words)
/// or `read` signals a doubted window (`None`), control hands off once to `finish`
/// (`volas_numeric::window`), which completes the remaining rows in amortized `O(n)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn present_sums_at<const K: usize>(
    data: &[f64],
    window: usize,
    min_periods: usize,
    terms: impl Fn(f64) -> [f64; K],
    mut read: impl FnMut(usize, &[Csum; K], usize) -> Result<Option<f64>, SpillExhausted>,
    finish: impl FnOnce(usize, &mut Vec<f64>) -> Result<(), SpillExhausted>,
    mut out: Vec<f64>,
    budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    let rolling = window != usize::MAX;
    let mut sums = [Csum::default(); K];
    let mut count = 0usize;
    for i in 0..data.len() {
        if rolling && i >= window {
            let x = data[i - window];
            if !crate::missing::is_missing(x) {
                count -= 1;
                for (s, t) in sums.iter_mut().zip(terms(x)) {
                    s.sub(t);
                }
            }
        }
        let x = data[i];
        if !crate::missing::is_missing(x) {
            count += 1;
            for (s, t) in sums.iter_mut().zip(terms(x)) {
                s.add(t);
            }
        }
        if !sums.iter().all(Csum::is_exact) {
            let rows = &data[win_start(i, window)..=i];
            sums = Csum::try_of_rows(rows.iter().filter(|&&x| !crate::missing::is_missing(x)).map(|&x| terms(x)), budget)?;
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

/// Rolling / expanding sum of the present values (pandas `sum`): the exact sum of the
/// finite ones; missing inputs are skipped.
pub fn sum(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(sum_into(data, window, min_periods, Vec::with_capacity(data.len()), None)
        .expect("ordinary window expansion can grow"))
}

fn sum_into(
    data: &[f64], window: usize, min_periods: usize, out: Vec<f64>, budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    present_sums_at(
        data,
        window,
        min_periods,
        |x| [x],
        |_, [s], _| Ok(Some(s.value())),
        |start, out| range::finish_sum(data, window, min_periods, start, out, budget),
        out,
        budget,
    )
}

/// Rolling / expanding mean of the present values (pandas `mean`): the exact sum over
/// the count ([`Csum::mean`] — a flat window has its value as mean).
pub fn mean(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(mean_into(data, window, min_periods, Vec::with_capacity(data.len()), None)
        .expect("ordinary window expansion can grow"))
}

volas_numeric::fma_dispatch! {
fn mean_into(
    data: &[f64], window: usize, min_periods: usize, out: Vec<f64>, budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    present_sums_at(
        data,
        window,
        min_periods,
        |x| [x],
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
    Ok(extremum(data, window, min_periods, true, Vec::with_capacity(data.len()), Default::default()))
}

/// Rolling / expanding maximum (pandas `max`).
pub fn max(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(extremum(data, window, min_periods, false, Vec::with_capacity(data.len()), Default::default()))
}

// --- dispersion / moments -----------------------------------------------------

/// Whether every value in a (non-empty) window is the same — a constant window.
/// `0.0 == -0.0`, so signed zeros are one value.
fn is_constant(b: &[f64]) -> bool {
    b.iter().all(|&x| x == b[0])
}

/// The window mean including its quotient residual, in the rows' binary units.
#[cfg(test)]
#[inline(always)]
fn window_center(rows: &[f64]) -> Center {
    try_window_center(rows, None).expect("ordinary window expansion can grow")
}

#[inline(always)]
fn try_window_center(rows: &[f64], budget: Option<&SpillBudget>) -> Result<Center, SpillExhausted> {
    let sum = Csum::try_of(rows.iter().copied(), budget)?;
    Ok(Center::from_sum(sum.words(), rows.len() as f64))
}

/// The same exact formula reads both the running sums and recovered rows.
#[inline(always)]
fn variance_moment(sums: &[Csum; 3], n: usize, budget: Option<&SpillBudget>) -> Result<f64, SpillExhausted> {
    let sum = sums[0].words();
    try_comoment(n as f64, sum, sum, &sums[1..], budget)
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
    data: &[f64], window: usize, min_periods: usize, ddof: usize, degree: u8,
    read: impl Fn(f64, usize) -> f64, out: Vec<f64>, budget: Option<&SpillBudget>,
) -> Result<Vec<f64>, SpillExhausted> {
    let mut run = volas_numeric::window::FlatRun::default();
    present_sums_at(
        data,
        window,
        min_periods,
        square_terms,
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
                if moment.is_finite() && range::is_constant_window(data, window, i, s.0 / nf, &mut run) {
                    return Ok(Some(read(0.0, n)));
                }
                return Ok(None);
            }
            Ok(Some(read(moment / (nf * (n - ddof) as f64), n)))
        },
        |start, out| range::finish_var(data, window, min_periods, (ddof, degree), start, &read, out, budget),
        out,
        budget,
    )
}
}

/// Rolling / expanding sample variance (pandas `var`, default ddof=1).
pub fn var(data: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_var(data, window, min_periods, ddof, 2, |v, _| v, Vec::with_capacity(data.len()), None)
        .expect("ordinary window expansion can grow"))
}

/// Rolling / expanding standard deviation (pandas `std`).
pub fn std(data: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_var(data, window, min_periods, ddof, 1, |v, _| v.sqrt(), Vec::with_capacity(data.len()), None)
        .expect("ordinary window expansion can grow"))
}

/// Standard error of the mean (pandas `sem`): `std(ddof) / sqrt(count)`.
pub fn sem(data: &[f64], window: usize, min_periods: usize, ddof: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(present_var(data, window, min_periods, ddof, 1, |v, n| (v / n as f64).sqrt(), Vec::with_capacity(data.len()), None)
        .expect("ordinary window expansion can grow"))
}

/// Mean absolute deviation about the window mean (TradingView `ta.dev`):
/// `mean(|x - mean(x)|)` over the present values — the dispersion measure CCI
/// is built on, and the one statistic missing from var/std/sem.
pub fn dev(data: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    Ok(order::dev(data, window, min_periods))
}

#[inline(always)]
fn abs_dev(rows: &[f64], budget: Option<&SpillBudget>) -> Result<f64, SpillExhausted> {
    let count = rows.len() as f64;
    let total = Csum::try_of(rows.iter().copied(), budget)?;
    if !total.is_exact() {
        return range::abs_dev_of(rows, budget);
    }
    let center = Center::from_sum(total.words(), count);
    match certified_absolute_deviations(rows.iter().copied(), center, Some(total), budget)? {
        Some(sum) => Ok(sum.mean(count)),
        None => range::abs_dev_of(rows, budget),
    }
}

/// Sum deviations only when the supplied center certifies the rounded quotient.
pub(crate) fn checked_absolute_deviations(
    values: impl Iterator<Item = f64>,
    center: Center,
) -> Option<Csum> {
    certified_absolute_deviations(values, center, None, None).expect("ordinary expansion can grow")
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn certified_absolute_deviations(
    values: impl Iterator<Item = f64>, center: Center, total: Option<Csum>, budget: Option<&SpillBudget>,
) -> Result<Option<Csum>, SpillExhausted> {
    use volas_numeric::ieee::two_diff;
    use volas_numeric::wide::{Wide, WideExpansion};

    let mut sum = Csum::default();
    let mut input = total.unwrap_or_default();
    let mut count = 0usize;
    for value in values {
        if total.is_none() {
            input.add(value);
        }
        let (diff, err) = two_diff(value, center.high());
        let (deviation, tail) = two_diff(diff, center.low());
        let (deviation, residual) = two_diff(deviation, -err);
        let mut delta = Csum::from_parts(deviation, residual, true);
        delta.add(tail);
        if !delta.is_exact() || !delta.is_finite() {
            return Ok(None);
        }
        let sign = 1.0_f64.copysign(delta.value());
        let (high, low) = delta.words();
        sum.add(sign * high);
        sum.add(sign * low);
        count += 1;
    }
    if count == 0 || !sum.is_exact() || !sum.is_finite() || !input.is_exact() || !input.is_finite() {
        return Ok(None);
    }
    // An exact sum of nonnegative terms is zero only when every row equals
    // the supplied center, which is then also the exact mean.
    if sum.value() == 0.0 {
        return Ok(Some(sum));
    }

    // Each |x - center| changes by at most the center error. Multiplying
    // that error by the count gives the residual of the exact input sum.
    let count = count as f64;
    let (high, low) = input.words();
    let mut error = WideExpansion::with_budget(budget);
    error.try_add_f64(high)?;
    error.try_add_f64(low)?;
    for word in [center.high(), center.low()] {
        error.try_add_float_product(Wide::of(word), Wide::of(-count))?;
    }
    // Form the endpoints exactly and round each quotient once. The true MAD
    // is nonnegative, so a negative lower endpoint can be clipped to zero.
    let (high, low) = sum.words();
    let mut upper = WideExpansion::with_budget(budget);
    upper.try_add_f64(high)?;
    upper.try_add_f64(low)?;
    let mut lower = upper.try_clone()?;
    let sign = if error.is_negative() { -1.0 } else { 1.0 };
    lower.try_add_signed_sum(&error, -sign)?;
    upper.try_add_signed_sum(&error, sign)?;
    let divisor = Wide::of(count);
    let lo = lower.try_divided_by_wide(divisor)?.max(0.0);
    let hi = upper.try_divided_by_wide(divisor)?;
    let rounded = sum.mean(count);
    Ok((lo.to_bits() == hi.to_bits() && lo.to_bits() == rounded.to_bits()).then_some(sum))
}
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
fn sorted_quantile(sorted: &order::Order<'_>, q: f64, interpolation: &str) -> f64 {
    let n = sorted.len();
    let pos = q * (n - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let frac = pos - lo as f64;
    match interpolation {
        "lower" => sorted.select(lo),
        "higher" => sorted.select(hi),
        // a .5 tie rounds to the EVEN index (pandas/numpy 'nearest')
        "nearest" => sorted.select(if frac > 0.5 || (frac == 0.5 && lo % 2 == 1) { hi } else { lo }),
        "midpoint" => volas_numeric::algebra::midpoint(sorted.select(lo), sorted.select(hi)),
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
    Ok(order::slide::<false, false>(data, window, min_periods, |s, _| s.median()))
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
        rank_value(s, data[i.min(data_len.saturating_sub(1))], method, ascending, pct)
    }))
}

fn rank_value(s: &order::Order<'_>, x: f64, method: &str, ascending: bool, pct: bool) -> f64 {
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
    Ok(nunique_into(data, window, min_periods, Vec::with_capacity(data.len()), HashMap::new()))
}

fn nunique_into(
    data: &[f64], window: usize, min_periods: usize, mut out: Vec<f64>, mut counts: HashMap<u64, usize>,
) -> Vec<f64> {
    let n = data.len();
    out.resize(n, f64::NAN);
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
    Ok(pair::slide(x, y, window, min_periods, volas_numeric::window::PairStatistic::Covariance(ddof)))
}

/// Rolling / expanding Pearson correlation of two series (pandas `corr`).
pub fn corr(x: &[f64], y: &[f64], window: usize, min_periods: usize) -> Result<Vec<f64>, WindowError> {
    validate_window(window, min_periods)?;
    validate_pair(x, y)?;
    Ok(pair::slide(x, y, window, min_periods, volas_numeric::window::PairStatistic::Correlation))
}

#[cfg(test)]
mod tests;
