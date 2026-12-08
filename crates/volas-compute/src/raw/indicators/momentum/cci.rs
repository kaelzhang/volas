use crate::guard::{all_finite, state_after, Order, Slide, Window};
use volas_numeric::exact::{Center, Csum};
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideSum};

#[inline(always)]
fn cci_low_limit(period: usize) -> f64 {
    (f64::MIN_POSITIVE / 0.015) * period as f64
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
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let n = close.len();
    if period == 0 || period > n || origin.checked_add(n).is_none() {
        return states.output(n, f64::NAN).unwrap_or_default();
    }
    let bars = [high, low, close];
    let prices = |i: usize| [high[i], low[i], close[i]];
    let live = states.resident_bytes();
    let Some(mut tp) = crate::pass::scratch::<f64>(states, n, live) else { return Vec::new(); };
    tp.extend((0..n).map(|i| {
        let bar = prices(i);
        let value = typical_of(bar);
        if bounded || value.is_finite() { value } else { typical_price_exact(bar) }
    }));
    if high.iter().chain(low).chain(close).any(|&x| x < 0.0) {
        settle_mixed_typical(&mut tp, bars);
    }
    states.with_resident(tp.capacity() as u128 * 8, |states| cci_slide(bars, &tp, period, origin, states))
}
}

/// The typical prices and CCI output.
#[doc(hidden)]
pub fn cci_workset(rows: usize, period: usize) -> crate::raw::KernelWorkset {
    let terms = if (1..=rows).contains(&period) { rows } else { 0 };
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, terms)
}

#[doc(hidden)]
pub const CCI_STATE_WORDS: usize = Slide::<1>::STATE;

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
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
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
        let prices = tp[i + 1 - period..=i].iter().copied();
        out[i] = cci_value(bars, prices, period, i, &sum);
        sum.sub(tp[i + 1 - period]);
        states.record(i, n, |out| Slide::append_components(out, [sum], 0, origin + i + 1));
    }
    if clean && sum.value().is_finite() {
        return out;
    }
    drop(out);
    cci_nonfinite(bars, tp, period, origin, states)
}

volas_numeric::fma_dispatch! {
#[cold]
#[inline(never)]
fn cci_nonfinite(bars: [&[f64]; 3], tp: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = tp.len();
    states.restart();
    let Some(mut out) = states.output(n, f64::NAN) else { return Vec::new(); };
    let mut sum = Csum::default();
    let mut bad = 0usize;
    let scratch = std::cell::OnceCell::new();
    let mut amort: Option<volas_numeric::window::SlidingSumState<'_>> = None;
    let recovery = |live| {
        if scratch.get().is_none() {
            let grant = crate::window::scratch::sum_recovery_budget(tp, period, live)?;
            let _ = scratch.set(grant);
        }
        Ok::<_, volas_core::VolasError>(scratch.get())
    };
    let memory = |_| volas_core::VolasError::Memory("cannot reserve deviation recovery".into());
    let result = (|| -> volas_core::Result<()> {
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
                a.try_step(i, period, n, &row).map_err(memory)?;
            } else if full && !sum.is_exact() {
                let budget = recovery(states.resident_bytes() + out.capacity() as u128 * 8)?;
                sum = Csum::try_of(
                    tp[i + 1 - period..=i].iter().copied().filter(|&v| !crate::missing::is_missing(v)), budget,
                ).map_err(memory)?;
                if !sum.is_exact() {
                    let mut a = volas_numeric::window::SlidingSumState::with_budget(budget);
                    a.try_step(i, period, n, &row).map_err(memory)?;
                    amort = Some(a);
                }
            }
            let leaving = if full { tp[i + 1 - period] } else { f64::NAN };
            if full {
                if bad == 0 {
                    let prices = tp[i + 1 - period..=i].iter().copied();
                    let cur_sum = amort.as_ref().map_or(Ok(sum), |a| a.try_csum_state()).map_err(memory)?;
                    let live = states.resident_bytes() + out.capacity() as u128 * 8;
                    out[i] = cci_value_with(bars, prices, period, i, &cur_sum, |unit| {
                        if amort.is_none() {
                            let mut fresh = volas_numeric::window::SlidingSumState::with_budget(recovery(live)?);
                            fresh.try_step(i, period, n, &row).map_err(memory)?;
                            amort = Some(fresh);
                        }
                        amort.as_ref().expect("recovery was initialized").try_scaled_center_at(unit, pf).map_err(memory)
                    })?;
                }
                if !crate::missing::is_missing(leaving) {
                    if amort.is_none() {
                        sum.sub(leaving);
                    }
                } else {
                    bad -= 1;
                }
            }
            let mut error = None;
            states.record(i, n, |buf| {
                let result = amort.as_ref().map_or(Ok(sum), |a| a.try_csum_state_without(leaving));
                match result {
                    Ok(state_sum) => Slide::append_components(buf, [state_sum], bad, origin + i + 1),
                    Err(failure) => error = Some(memory(failure)),
                }
            });
            if let Some(error) = error {
                return Err(error);
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => out,
        Err(error) => {
            states.allocation_failed(error);
            Vec::new()
        }
    }
}
}

volas_numeric::fma_dispatch! {
/// One row of [`cci`] over the typical prices `tp`, resumed from `slide` (add, read,
/// drop) — the careful slide, which the fast loop follows on clean windows.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
fn cci_row(bars: [&[f64]; 3], slide: &mut Slide<1>, period: usize, i: usize, tp: impl Fn(usize) -> f64) -> f64 {
    match slide.row(Order::AddReadDrop, period, i, |j| all_finite([tp(j)])) {
        Window::Partial | Window::Bad => f64::NAN,
        Window::Sums([sum]) => cci_value(bars, (i + 1 - period..=i).map(&tp), period, i, &sum),
    }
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
    if !center.high().is_finite() {
        let (unit, center) = volas_numeric::window::window_scaled_center(prices.clone(), period as f64);
        return cci_read_scaled(bars, prices, period, row, unit, center);
    }
    if sum.is_exact() {
        if let Some(value) = cci_parts(prices.clone(), center, period) {
            return value;
        }
    }
    let scaled = |_| Ok::<_, std::convert::Infallible>(volas_numeric::window::window_scaled_center(prices.clone(), period as f64).1);
    match cci_settle(bars, prices.clone(), period, row, center, scaled) {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

/// Careful/amortized companion to [`cci_value`]: applies the exact same per-window
/// trust and rescaling decision, using `scaled_center(unit)` when rescaling is needed.
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn cci_value_with<E>(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    sum: &Csum,
    scaled_center: impl FnOnce(i32) -> std::result::Result<Center, E>,
) -> std::result::Result<f64, E> {
    let center = Center::from_sum(sum.words(), period as f64);
    if !center.high().is_finite() {
        let unit = volas_numeric::window::window_max_exp(prices.clone());
        return Ok(cci_read_scaled(bars, prices, period, row, unit, scaled_center(unit)?));
    }
    if sum.is_exact() {
        if let Some(value) = cci_parts(prices.clone(), center, period) {
            return Ok(value);
        }
    }
    cci_settle(bars, prices, period, row, center, scaled_center)
}

/// A window whose parts are not trusted: one near the top of the range is read
/// in binary units of its largest price, so its rounding is the ordinary read's
/// at every scale; any other is the exact window.
#[cold]
#[inline(never)]
fn cci_settle<E>(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    center: Center,
    scaled_center: impl FnOnce(i32) -> std::result::Result<Center, E>,
) -> std::result::Result<f64, E> {
    let peak = prices.clone().fold(0.0_f64, |peak, price| peak.max(price.abs()));
    if !((period as f64) * (peak + center.high().abs())).is_finite() {
        let unit = volas_numeric::window::window_max_exp(prices.clone());
        return Ok(cci_read_scaled(bars, prices, period, row, unit, scaled_center(unit)?));
    }
    Ok(cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row))
}

/// A window near the top of the range read in binary units of its largest price.
#[cold]
#[inline(never)]
fn cci_read_scaled(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    unit: i32,
    center: Center,
) -> f64 {
    cci_parts(prices.map(|p| volas_numeric::ieee::shift(p, -unit)), center, period)
        .unwrap_or_else(|| cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row))
}

/// Project CCI when both the centered numerator and deviation sum are trustworthy.
#[inline(always)]
fn cci_parts(
    prices: impl DoubleEndedIterator<Item = f64> + Clone, center: Center, period: usize,
) -> Option<f64> {
    let num = center.exact_deviation(prices.clone().next_back().unwrap()).value();
    let sum = crate::window::checked_absolute_deviations(prices, center)?;
    let total = sum.value();
    if cci_parts_trusted(num, total, center, period) && total >= cci_low_limit(period) {
        Some(num / (0.015 * sum.mean(period as f64)))
    } else {
        None
    }
}

/// [`cci`]'s state after the rows: the [`Slide`] of the typical-price sum.
pub fn cci_state(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    if !crate::missing::same_len(&[high, low, close]) { return None; }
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
    if !crate::missing::same_len(&[high, low, close]) { return None; }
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
    // Scaled before the sum, so the bound of a window near the top of the
    // range is itself finite.
    let n = period as f64;
    let bound = TRUST_RATIO * n * center.high().abs() + TRUST_RATIO * sum_dev;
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
