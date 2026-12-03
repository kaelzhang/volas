use crate::accum::Csum;
use crate::guard::{all_finite, state_after, Order, Slide, Window};
use volas_core::float::Center;

const NARROW_RATIO: f64 = f64::from_bits((1023 - 20) << 52);

#[inline(always)]
fn cci_low_limit(period: usize) -> f64 {
    (f64::MIN_POSITIVE / 0.015) * period as f64
}

#[inline(always)]
fn cci_is_narrow(sum_dev: f64, period: usize, center: Center) -> bool {
    sum_dev <= (period as f64) * NARROW_RATIO * center.high().abs()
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

volas_core::fma_dispatch! {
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
    let (mut tp, mut top) = if bounded {
        // A typical price of three admitted inputs is itself within the input
        // bound, which is smaller than MAX / (4·period) even for usize::MAX.
        (crate::range::compose_rows(n, 0, plain), volas_core::missing::INPUT_MAGNITUDE_LIMIT)
    } else {
        crate::range::compose_top(n, 0, plain, |i| crate::range::centered::typical_price_exact(prices(i)))
    };
    if high.iter().chain(low).chain(close).any(|&x| x < 0.0) {
        top = settle_mixed_typical(&mut tp, bars, top);
    }
    // Typical prices below `MAX / (4·period)` cannot carry a window's summed deviations
    // (each at most twice the largest) past the range: their windows read plainly.
    if top < f64::MAX / (4.0 * period as f64) {
        cci_slide::<false>(bars, &tp, period, origin, states)
    } else {
        cci_slide::<true>(bars, &tp, period, origin, states)
    }
}
}

/// CCI's sliding pass over the typical prices `tp`, each window read by [`cci_value`]
/// (`CHECKED`) or, where the typical prices bound its deviations, plainly.
#[inline(always)]
fn cci_slide<const CHECKED: bool>(bars: [&[f64]; 3], tp: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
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
        unsafe { out.set(i, cci_value::<CHECKED>(bars, prices, period, i, &sum)) };
        sum.sub(tp[i + 1 - period]);
        states.record(i, n, |out| Slide::append_components(out, [sum], 0, origin + i + 1));
    }
    if clean && sum.value().is_finite() {
        return out.finish();
    }
    cci_nonfinite(bars, tp, period, origin, states)
}

#[cold]
#[inline(never)]
fn cci_nonfinite(bars: [&[f64]; 3], tp: &[f64], period: usize, origin: usize, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = tp.len();
    states.restart();
    let mut out = vec![f64::NAN; n];
    let mut sum = Csum::default();
    let mut bad = 0usize;
    let mut amort: Option<crate::range::amortized::AmortizedSum> = None;
    let row = |j: usize| tp[j];
    let pf = period as f64;
    let low_limit = cci_low_limit(period);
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
                let mut a = crate::range::amortized::AmortizedSum::default();
                a.step(i, period, n, &row);
                amort = Some(a);
            }
        }
        let leaving = if full { tp[i + 1 - period] } else { f64::NAN };
        if full {
            if bad == 0 {
                let prices = tp[i + 1 - period..=i].iter().copied();
                let read_amort = |a: &mut Option<crate::range::amortized::AmortizedSum>| {
                    let a = a.get_or_insert_with(|| {
                        let mut fresh = crate::range::amortized::AmortizedSum::default();
                        fresh.step(i, period, n, &row);
                        fresh
                    });
                    let (unit, center) = a.scaled_center(pf);
                    let (num, sum_dev) = cci_parts(prices.clone().map(|p| volas_core::float::shift(p, -unit)), center);
                    cci_finish_scaled(bars, period, i, center, num, sum_dev)
                };
                out[i] = if amort.is_some() {
                    read_amort(&mut amort)
                } else {
                    let center = Center::from_sum(sum.words(), pf);
                    let (num, sum_dev) = cci_parts(prices.clone(), center);
                    if !sum_dev.is_finite() || (sum_dev != 0.0 && sum_dev < low_limit) {
                        read_amort(&mut amort)
                    } else if cci_is_narrow(sum_dev, period, center) {
                        crate::range::centered::cci_exact_window(bars[0], bars[1], bars[2], i + 1 - period..=i)
                    } else {
                        cci_of(num, sum_dev, period)
                    }
                };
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

/// One row of [`cci`] over the typical prices `tp`, resumed from `slide` (add, read,
/// drop) — the careful slide, which the fast loop follows on clean windows.
fn cci_row(bars: [&[f64]; 3], slide: &mut Slide<1>, period: usize, i: usize, tp: impl Fn(usize) -> f64) -> f64 {
    match slide.row(Order::AddReadDrop, period, i, |j| all_finite([tp(j)])) {
        Window::Partial | Window::Bad => f64::NAN,
        Window::Sums([sum]) => cci_value::<true>(bars, (i + 1 - period..=i).map(&tp), period, i, &sum),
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
        crate::range::centered::typical_price_exact(prices)
    } else {
        value
    }
}

/// Recompute only bars whose three prices have opposite signs, keeping the hot
/// batch typical-price pass branchless and vectorizable on positive prices.
#[cold]
#[inline(never)]
fn settle_mixed_typical(tp: &mut [f64], [high, low, close]: [&[f64]; 3], mut top: f64) -> f64 {
    for (i, slot) in tp.iter_mut().enumerate() {
        let prices @ [h, l, c] = [high[i], low[i], close[i]];
        if (h.min(l).min(c) < 0.0) & (h.max(l).max(c) > 0.0) {
            *slot = crate::range::centered::typical_price_exact(prices);
            top = top.max(slot.abs());
        }
    }
    top
}

/// CCI of the last price in a nonempty window and its exact sum.
#[inline(always)]
fn cci_value<const CHECKED: bool>(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    sum: &Csum,
) -> f64 {
    let center = Center::from_sum(sum.words(), period as f64);
    let (num, sum_dev) = cci_parts(prices.clone(), center);
    let narrow = cci_is_narrow(sum_dev, period, center);
    if narrow
        || (CHECKED && !sum_dev.is_finite())
        || (sum_dev != 0.0 && sum_dev < cci_low_limit(period))
    {
        return cci_cold(bars, prices, period, row, narrow && sum_dev.is_finite());
    }
    cci_of(num, sum_dev, period)
}

#[cold]
#[inline(never)]
fn cci_cold(
    bars: [&[f64]; 3],
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    row: usize,
    narrow_finite: bool,
) -> f64 {
    if narrow_finite {
        return crate::range::centered::cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row);
    }
    let (unit, center) = crate::range::amortized::window_scaled_center(prices.clone(), period as f64);
    let (num, sum_dev) = cci_parts(prices.map(|p| volas_core::float::shift(p, -unit)), center);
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
    if !sum_dev.is_finite()
        || cci_is_narrow(sum_dev, period, center)
        || (sum_dev != 0.0 && sum_dev < cci_low_limit(period))
    {
        crate::range::centered::cci_exact_window(bars[0], bars[1], bars[2], row + 1 - period..=row)
    } else {
        cci_of(num, sum_dev, period)
    }
}

/// CCI's numerator and the summed absolute deviations of a nonempty window.
#[inline(always)]
fn cci_parts(mut prices: impl DoubleEndedIterator<Item = f64>, center: Center) -> (f64, f64) {
    let num = center.deviation(prices.next_back().unwrap());
    let earlier: f64 = prices.map(|price| center.deviation(price).abs()).sum();
    (num, earlier + num.abs())
}

/// CCI from its parts: `num / (0.015 · sum_dev / period)`, 0 where either is zero.
#[inline(always)]
fn cci_of(num: f64, sum_dev: f64, period: usize) -> f64 {
    if num != 0.0 && sum_dev != 0.0 {
        num / (0.015 * (sum_dev / period as f64))
    } else {
        0.0
    }
}

/// [`cci`]'s state after the rows: the [`Slide`] of the typical-price sum.
pub fn cci_state(high: &[f64], low: &[f64], close: &[f64], period: usize, origin: usize) -> Option<Vec<f64>> {
    if period == 0 { return None; }
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    state_after(Slide::<1>::initial(origin), close.len(), |row, prev, next| {
        cci_step(high, low, close, period, row, prev, next)
    })
}

volas_core::fma_dispatch! {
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
