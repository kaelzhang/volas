use crate::guard::{all_finite, state_after, Order, Slide, Window};
use volas_numeric::exact::{Center, Csum};
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};

#[inline(always)]
fn cci_low_limit(period: usize) -> f64 {
    (f64::MIN_POSITIVE / 0.015) * period as f64
}

#[inline(always)]
fn cci_window_overflows(center: Center, sum_dev: f64, period: usize) -> bool {
    !((period as f64) * center.high().abs() + sum_dev).is_finite()
}

/// Commodity Channel Index (TA-Lib CCI): `(tp − SMA(tp)) / (0.015 · meanDev)` over
/// `period`, where `tp = (high+low+close)/3` and `meanDev` is the mean absolute
/// deviation of `tp` from its average. A zero numerator or zero deviation yields 0
/// (TA-Lib's guard). Row 0 is at absolute position `origin`. Lookback `period-1`.
/// O(n·period), as in TA-Lib.
pub fn cci(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize) -> Vec<f64> {
    cci_pass(high, low, close, period, origin, &mut ())
}

/// CCI batch pass with terminal-state publication.
pub fn cci_pass(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    cci_pass_with(high, low, close, period, origin, false, states)
}

volas_numeric::fma_dispatch! {
/// CCI batch pass. `bounded` requires all three inputs to be finite and within
/// the input magnitude limit.
pub fn cci_pass_with(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize, bounded: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let n = close.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return vec![f64::NAN; n];
    }
    let bars = [high, low, close];
    let prices = |i: usize| [high[i], low[i], close[i]];
    let plain = |i| typical_of(prices(i));
    let mut tp = volas_numeric::algebra::compose(n, 0, bounded, plain, |i| {
        typical_price_exact(prices(i))
    });
    if high.iter().chain(low).chain(close).any(|&x| x < 0.0) {
        settle_mixed_typical(&mut tp, bars);
    }
    cci_slide(bars, &tp, period, origin, states)
}
}

/// CCI's sliding pass over the typical prices `tp`, each window read by [`cci_value`].
#[inline(always)]
fn cci_slide(bars: [&[f64]; 3], tp: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = tp.len();
    // The window mean is a sliding sum (add the entering bar, drop the leaving one) — O(1)
    // per bar instead of re-summing the window. The mean-absolute-deviation still scans the
    // window (each `|x - avg|` depends on the just-computed mean, so it cannot slide). The
    // sliding sum is exact ([`Csum`], re-summed where it could not hold its sum), so a window's
    // mean is its own however long the slide. The value at row `i` from its window mean.
    let mut sum = Csum::default();
    for (i, &x) in tp[..period - 1].iter().enumerate() {
        sum.add(x);
        states.record(i, n, |out| Slide::append_components(out, [sum], 0, origin + i + 1));
    }
    let mut out = crate::buf::OutBuf::warmup(n, period - 1);
    let mut clean = true;
    for i in (period - 1)..n {
        sum.add(tp[i]);
        if !sum.is_exact() {
            clean &= sum.value().is_finite();
            if !clean {
                break;
            }
            sum = Csum::of(tp[i + 1 - period..=i].iter().copied());
            if !sum.is_exact() {
                clean = false;
                break;
            }
        }
        // SAFETY: `i < n`, the buffer's length.
        let prices = tp[i + 1 - period..=i].iter().copied();
        unsafe { out.set(i, cci_value(bars, prices, period, i, &sum)) };
        sum.sub(tp[i + 1 - period]);
        states.record(i, n, |out| Slide::append_components(out, [sum], 0, origin + i + 1));
    }
    if clean && sum.value().is_finite() {
        return out.finish();
    }
    cci_nonfinite(bars, tp, period, origin, states)
}

volas_numeric::fma_dispatch! {
#[cold]
#[inline(never)]
fn cci_nonfinite(bars: [&[f64]; 3], tp: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = tp.len();
    states.restart();
    let mut out = vec![f64::NAN; n];
    let mut sum = Csum::default();
    let mut bad = 0usize;
    let mut amort: Option<volas_numeric::window::SlidingSum> = None;
    let row = |j: usize| tp[j];
    let pf = period as f64;
    for i in 0..n {
        let x = tp[i];
        if !crate::missing::is_missing(x) {
            if amort.is_none() {
                sum.add(x);
            }
        } else {
            bad += 1;
        }
        let full = i + 1 >= period;
        if let Some(a) = &mut amort {
            a.step(i, period, n, &row);
        } else if full && !sum.is_exact() {
            sum = Csum::of(tp[i + 1 - period..=i].iter().copied().filter(|&v| !crate::missing::is_missing(v)));
            if !sum.is_exact() {
                let mut a = volas_numeric::window::SlidingSum::default();
                a.step(i, period, n, &row);
                amort = Some(a);
            }
        }
        let leaving = if full { tp[i + 1 - period] } else { f64::NAN };
        if full {
            if bad == 0 {
                let prices = tp[i + 1 - period..=i].iter().copied();
                let cur_sum = amort.as_ref().map_or(sum, volas_numeric::window::SlidingSum::csum_state);
                out[i] = cci_value_with(bars, prices, period, i, &cur_sum, |unit| {
                    let a = amort.get_or_insert_with(|| {
                        let mut fresh = volas_numeric::window::SlidingSum::default();
                        fresh.step(i, period, n, &row);
                        fresh
                    });
                    a.scaled_center_at(unit, pf)
                });
            }
            if !crate::missing::is_missing(leaving) {
                if amort.is_none() {
                    sum.sub(leaving);
                }
            } else {
                bad -= 1;
            }
        }
        states.record(i, n, |buf| {
            let state_sum = amort.as_ref().map_or(sum, |a| a.csum_state_without(leaving));
            Slide::append_components(buf, [state_sum], bad, origin + i + 1);
        });
    }
    out
}
}

/// One row of [`cci`] over the typical prices `tp`, resumed from `slide` (add, read,
/// drop) — the careful slide, which the fast loop follows on clean windows.
fn cci_row(bars: [&[f64]; 3], slide: &mut Slide<1>, period: usize, i: usize, tp: impl Fn(usize) -> f64) -> f64 {
    match slide.row(Order::AddReadDrop, period, i, |j| all_finite([tp(j)])) {
        Window::Partial | Window::Bad => f64::NAN,
        Window::Sums([sum]) => cci_value(bars, (i + 1 - period..=i).map(&tp), period, i, &sum),
    }
}

/// The typical price `(high + low + close) / 3` at `i`.
#[inline]
fn typical(high: &[f64], low: &[f64], close: &[f64], i: usize) -> f64 {
    typical_checked([high[i], low[i], close[i]])
}

/// [`typical`] in plain arithmetic.
#[inline(always)]
fn typical_of([h, l, c]: [f64; 3]) -> f64 {
    (h + l + c) / 3.0
}

/// [`typical`] in plain arithmetic, recovering overflow or mixed-sign cancellation.
#[inline(always)]
pub(super) fn typical_checked(prices @ [h, l, c]: [f64; 3]) -> f64 {
    let value = typical_of(prices);
    if !value.is_finite() || ((h.min(l).min(c) < 0.0) & (h.max(l).max(c) > 0.0)) {
        typical_price_exact(prices)
    } else {
        value
    }
}

/// Recompute only bars whose three prices have opposite signs, keeping the hot
/// batch typical-price pass branchless and vectorizable on positive prices.
#[cold]
#[inline(never)]
fn settle_mixed_typical(tp: &mut [f64], [high, low, close]: [&[f64]; 3]) {
    for (i, slot) in tp.iter_mut().enumerate() {
        let prices @ [h, l, c] = [high[i], low[i], close[i]];
        if (h.min(l).min(c) < 0.0) & (h.max(l).max(c) > 0.0) {
            *slot = typical_price_exact(prices);
        }
    }
}

/// CCI of the last price in a nonempty window and its exact sum.
#[inline(always)]
fn cci_value(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    sum: &Csum,
) -> f64 {
    let center = Center::from_sum(sum.words(), period as f64);
    let (num, sum_dev) = cci_parts(prices.clone(), center);
    if !cci_parts_trusted(num, sum_dev, center, period)
        || sum_dev < cci_low_limit(period)
    {
        return cci_cold(bars, prices, period, row, center, sum_dev);
    }
    num / (0.015 * (sum_dev / period as f64))
}

/// Careful/amortized companion to [`cci_value`]: applies the exact same per-window
/// trust and rescaling decision, using `scaled_center(unit)` when rescaling is needed.
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn cci_value_with(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    sum: &Csum,
    scaled_center: impl FnOnce(i32) -> Center,
) -> f64 {
    let center = Center::from_sum(sum.words(), period as f64);
    if !center.high().is_finite() {
        let unit = volas_numeric::window::window_max_exp(prices.clone());
        return cci_read_scaled(bars, prices, period, row, unit, scaled_center(unit));
    }
    let (num, sum_dev) = cci_parts(prices.clone(), center);
    if !cci_parts_trusted(num, sum_dev, center, period)
        || sum_dev < cci_low_limit(period)
    {
        if !cci_window_overflows(center, sum_dev, period) {
            return cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row);
        }
        let unit = volas_numeric::window::window_max_exp(prices.clone());
        return cci_read_scaled(bars, prices, period, row, unit, scaled_center(unit));
    }
    num / (0.015 * (sum_dev / period as f64))
}

#[cold]
#[inline(never)]
fn cci_cold(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    center: Center,
    sum_dev: f64,
) -> f64 {
    // A small deviation can expose bits already lost in the typical prices.
    // Recover those bits from the original bars before taking the ratio.
    if !cci_window_overflows(center, sum_dev, period) {
        return cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row);
    }
    let (unit, center) = volas_numeric::window::window_scaled_center(prices.clone(), period as f64);
    cci_read_scaled(bars, prices, period, row, unit, center)
}

#[inline]
fn cci_read_scaled(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    unit: i32,
    center: Center,
) -> f64 {
    let (num, sum_dev) = cci_parts(prices.map(|p| volas_numeric::ieee::shift(p, -unit)), center);
    cci_finish_scaled(bars, period, row, center, num, sum_dev)
}

#[inline]
fn cci_finish_scaled(
    bars: [&[f64]; 3],
    period: usize,
    row: usize,
    center: Center,
    num: f64,
    sum_dev: f64,
) -> f64 {
    if !cci_parts_trusted(num, sum_dev, center, period)
        || sum_dev < cci_low_limit(period)
    {
        cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row)
    } else {
        num / (0.015 * (sum_dev / period as f64))
    }
}

/// CCI's numerator and the summed absolute deviations of a nonempty window.
#[inline(always)]
fn cci_parts(mut prices: impl DoubleEndedIterator<Item = f64>, center: Center) -> (f64, f64) {
    let num = center.deviation(prices.next_back().unwrap());
    let earlier: f64 = prices.map(|price| center.deviation(price).abs()).sum();
    (num, earlier + num.abs())
}

/// [`cci`]'s state after the rows: the [`Slide`] of the typical-price sum.
pub fn cci_state(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    state_after(Slide::<1>::initial(origin), close.len(), |row, prev, next| {
        cci_step(high, low, close, period, row, prev, next)
    })
}

volas_numeric::fma_dispatch! {
/// One row of [`cci`] at `row` (add, read, drop), from `state` into `next`.
pub fn cci_step(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    if period == 0 || row >= close.len() || next.len() != Slide::<1>::STATE {
        return None;
    }
    let tp = |j: usize| typical(high, low, close, j);
    let mut slide = Slide::<1>::from_state(state)?.counting(Order::AddReadDrop, period, row, |j| !crate::missing::is_missing(tp(j)))?;
    let value = cci_row([high, low, close], &mut slide, period, row, tp);
    slide.write_state(next);
    Some(value)
}
}

#[doc(hidden)]
pub fn cci_state_admits(period: usize, state: &[f64]) -> bool {
    Slide::<1>::from_state_for(Order::AddReadDrop, period, state).is_some()
}

/// Exact `(h + l + c) / 3` when plain summation overflows or mixed-sign terms cancel.
#[cold]
#[inline(never)]
fn typical_price_exact(prices: [f64; 3]) -> f64 {
    if prices.iter().any(|x| !x.is_finite()) {
        return (prices[0] + prices[1] + prices[2]) / 3.0;
    }
    let mut sum = WideSum::default();
    for x in prices {
        sum.add(Wide::of(x));
    }
    sum.divided_by(Wide::of(3.0))
}

/// Whether CCI's rounded numerator and summed deviation both clear the
/// `(H + L + C) / 3` rounding-error margin of the window's price level.
#[inline(always)]
fn cci_parts_trusted(num: f64, sum_dev: f64, center: Center, period: usize) -> bool {
    // Each typical price `(H + L + C) / 3` rounds by at most `3u·|tp|`, and
    // `Σ|tp| ≤ n·|mean| + Σ|tp - mean|`. Requiring both `sum_dev` and `n·|num|`
    // to exceed `2^-20` of that bound keeps the relative error of both parts
    // below `~1e-9` and prevents sign flips or false zeros on wide windows
    // whose last bar lies near the mean.
    const TRUST_RATIO: f64 = f64::from_bits((1023 - 20) << 52);
    let n = period as f64;
    let bound = TRUST_RATIO * (n * center.high().abs() + sum_dev);
    sum_dev > bound && n * num.abs() > bound
}

/// Exact CCI over one finite window without rounding `(h + l + c) / 3` or its window mean.
/// Uses `Δ_j = n·(H_j + L_j + C_j) - Σ_k (H_k + L_k + C_k)` and evaluates
/// `(n · Δ_last) / (0.015 · Σ_j |Δ_j|)` in exact expansions.
#[cold]
#[inline(never)]
fn cci_exact_window(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    rows: std::ops::RangeInclusive<usize>,
) -> f64 {
    if rows.clone().any(|j| crate::missing::any_of(&[high[j], low[j], close[j]])) {
        return f64::NAN;
    }
    let last = *rows.end();
    let (lh, ll, lc) = (high[last], low[last], close[last]);
    if rows.clone().all(|j| high[j] == lh && low[j] == ll && close[j] == lc) {
        return 0.0;
    }
    let period = rows.clone().count();
    let pf = period as f64;
    let mut total = WideSum::default();
    for j in rows.clone() {
        total.add(Wide::of(high[j]));
        total.add(Wide::of(low[j]));
        total.add(Wide::of(close[j]));
    }
    let neg_total = total.negated();
    let mut sum_dev = WideSum::default();
    let mut num = WideSum::default();
    let p_wide = Wide::of(pf);
    for j in rows {
        let mut dev = neg_total.clone();
        dev.add_float_product(p_wide, Wide::of(high[j]));
        dev.add_float_product(p_wide, Wide::of(low[j]));
        dev.add_float_product(p_wide, Wide::of(close[j]));
        sum_dev.add_abs(&dev);
        if j == last {
            num = dev;
        }
    }
    if num.is_empty() || sum_dev.is_empty() {
        0.0
    } else {
        QuotientSum::ratio_of_sums(num.scaled(pf), sum_dev.scaled(0.015))
    }
}
