//! TTM Squeeze momentum and channel containment.
use volas_numeric::ieee::{shift, unbiased_exponent};
use volas_numeric::wide::{Wide, WideSum};
use volas_numeric::window::SlidingWideSum;
use crate::raw::{indicators as ind, kernels};

/// TTM Squeeze momentum = `linregₙ( C − ((HHₙ + LLₙ)/2 + SMAₙ(C)) / 2 )` (John Carter /
/// thinkorswim). Source: John Carter / StockCharts — TTM Squeeze.
pub fn ttm_squeeze_momentum(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    ttm_squeeze_momentum_with(high, low, close, n, origin, false)
}

volas_numeric::fma_dispatch! {
/// TTM momentum with a proof that the inputs are finite and within the input magnitude limit.
pub fn ttm_squeeze_momentum_with(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let len = high.len();
    if n == 0 || n > len || origin.checked_add(len).is_none() { return vec![f64::NAN; len]; }
    let hh = ind::hhv(high, n);
    let ll = ind::llv(low, n);
    let warmup = n - 1;
    let (mut delta, start, bounded) = if bounded && n >= 2 {
        // Extrema and means stay within the prices' 2^400 bound. The difference
        // can reach 2^401, still inside the regression's arithmetic range:
        // even its cubic-in-period numerator stays below 2^600 on 64-bit hosts.
        (squeeze_delta_bounded(close, &hh, &ll, n), warmup, true)
    } else {
        squeeze_delta_checked(close, &hh, &ll, n)
    };
    if start < len {
        let rows = &delta[start..];
        let sub = if !bounded && rows.iter().any(|x| x.is_infinite()) {
            repair_regression(rows, n, origin + start, |j, sums| {
                let i = start + j;
                squeeze_wide_delta(close, [&hh, &ll], n, i, -64, sums)
            })
        } else {
            ind::linreg_pass_with(rows, n, ind::LinregLine::Value, origin + start, bounded, &mut ())
        };
        delta[start..].copy_from_slice(&sub);
    }
    delta
}
}

#[cold]
#[inline(never)]
fn repair_regression(
    delta: &[f64], n: usize, origin: usize,
    mut wide_delta: impl FnMut(usize, &mut SlidingWideSum) -> f64,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; delta.len()];
    let mut from = 0;
    // A full window outside the affected region is wholly in one of these slices.
    // Pass the absolute origin through so its fitting anchor is unchanged.
    for end in (0..delta.len()).filter(|&i| delta[i].is_infinite()).chain(std::iter::once(delta.len())) {
        if end - from >= n {
            let plain = ind::linreg_pass_with(&delta[from..end], n, ind::LinregLine::Value, origin + from, false, &mut ());
            out[from..end].copy_from_slice(&plain);
        }
        from = end + 1;
    }
    let mut sums = SlidingWideSum::new(n);
    let lowered: Vec<_> = delta.iter().enumerate().map(|(i, &value)| {
        if value.is_infinite() { wide_delta(i, &mut sums) } else { volas_numeric::scale::lower(value) }
    }).collect();
    let fit = ind::linreg_pass_with(&lowered, n, ind::LinregLine::Value, origin, false, &mut ());
    let mut last_wide = None;
    for (i, value) in out.iter_mut().enumerate() {
        if delta[i].is_infinite() {
            last_wide = Some(i);
        }
        if i + 1 >= n && last_wide.is_some_and(|j| i - j < n) {
            *value = volas_numeric::scale::raise(fit[i]);
        }
    }
    out
}

#[cold]
#[inline(never)]
fn squeeze_wide_delta(
    close: &[f64], [hh, ll]: [&[f64]; 2], n: usize, i: usize, shift: i32, sums: &mut SlidingWideSum,
) -> f64 {
    sums.step(i, |j| Wide::of(close[j]));
    // The input witness admits only complete finite windows. Lowered
    // recovery is requested only for differences that overflowed in those
    // same windows.
    volas_numeric::algebra::value_minus_window_midpoint_mean_wide(close[i], hh[i], ll[i], n, sums.sum(), shift)
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn squeeze_delta_bounded(close: &[f64], hh: &[f64], ll: &[f64], n: usize) -> Vec<f64> {
    use volas_numeric::exact::Csum;
    let len = close.len();
    let (hh, ll) = (&hh[..len], &ll[..len]);
    let mut sum = Csum::default();
    let mut wide = SlidingWideSum::new(n);
    for &x in &close[..n - 1] {
        sum.add(x);
    }
    macro_rules! value_at {
        ($i:ident) => {{
            sum.add(close[$i]);
            if $i >= n {
                sum.sub(close[$i - n]);
            }
            if !sum.is_exact() {
                sum = Csum::of(close[$i + 1 - n..=$i].iter().copied());
            }
            volas_numeric::algebra::value_minus_window_midpoint_mean(
                close[$i], hh[$i], ll[$i], &sum, n,
                || squeeze_wide_delta(close, [hh, ll], n, $i, 0, &mut wide),
            )
        }};
    }
    // On x86 Vec::extend can outline the value closure as baseline ISA code.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mut delta = Vec::with_capacity(len);
        delta.resize(n - 1, f64::NAN);
        for i in n - 1..len {
            delta.push(value_at!(i));
        }
        delta
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    volas_numeric::algebra::compose_rows(len, n - 1, |i| value_at!(i))
}

#[cold]
#[inline(never)]
fn squeeze_delta_checked(close: &[f64], hh: &[f64], ll: &[f64], n: usize) -> (Vec<f64>, usize, bool) {
    use crate::guard::{NonFiniteRows, RowGuard};
    use volas_numeric::window::SlidingShiftedSums;

    let len = close.len();
    let mut slide = SlidingShiftedSums::<1>::default();
    let mut guard = NonFiniteRows::default();
    let mut maximum = 0_u64;
    let mut wide = SlidingWideSum::new(n);
    let term = |i: usize| close[i].is_finite().then_some([close[i]]);
    let delta: Vec<f64> = (0..len).map(|i| {
        let entering = guard.enter(close[i].is_finite()).then_some([close[i]]);
        let leaving = if i >= n && guard.leave(close[i - n].is_finite()) { Some([close[i - n]]) } else { None };
        let full = i + 1 >= n;
        slide.step_add_drop(false, full, (i + 1).saturating_sub(n)..=i, leaving, entering, term);
        if !full || !guard.clean() {
            return f64::NAN;
        }
        // Only finite input values are accumulated, so these are the
        // completed window's sum words even after wide promotion.
        let [sum] = slide.state_sums();
        let value = volas_numeric::algebra::value_minus_window_midpoint_mean(
            close[i], hh[i], ll[i], &sum, n, || squeeze_wide_delta(close, [hh, ll], n, i, 0, &mut wide));
        maximum = maximum.max(value.abs().to_bits());
        value
    }).collect();
    // Missing inputs can extend the leading NaN run. Linear regression starts
    // at the first available difference, at its original absolute position.
    let start = delta.iter().position(|x| !x.is_nan()).unwrap_or(len);
    (delta, start, maximum <= volas_core::missing::INPUT_MAGNITUDE_LIMIT.to_bits())
}

/// TTM Squeeze on/off: `1.0` when the Bollinger Bands (n, `bb_mult`·σ) sit inside the Keltner
/// Channels (n, `kc_mult`·SMAₙ(TR)), else `0.0`; NaN until both warm up. Source: John Carter /
/// StockCharts — TTM Squeeze (Carter's original SMA-of-range Keltner).
pub fn ttm_squeeze_on(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    bb_mult: f64,
    kc_mult: f64,
    origin: usize,
) -> Vec<f64> {
    ttm_squeeze_on_with([high, low, close], n, [bb_mult, kc_mult], origin, false)
}

/// Channel containment with an optional proof that the finite prices are within the magnitude band.
pub fn ttm_squeeze_on_with(
    [high, low, close]: [&[f64]; 3],
    n: usize,
    [bb_mult, kc_mult]: [f64; 2],
    origin: usize,
    within_band: bool,
) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let len = high.len();
    let tr = ind::tr_with(high, low, close, within_band);
    let atr = kernels::sma_internal(&tr, n, origin); // SMA of TR (skips the leading-NaN tr[0])
    let floor = volas_core::missing::INPUT_MAGNITUDE_FLOOR;
    let limit = volas_core::missing::INPUT_MAGNITUDE_LIMIT;
    let mult_in_band = |m: f64| m == 0.0 || (floor..=limit).contains(&m.abs());
    if within_band && n > 0 && mult_in_band(bb_mult) && mult_in_band(kc_mult) {
        let (_, sd) = kernels::rolling_mean_std(close, n, 0, origin);
        // Both bands share the same center `sma[i]`, so containment holds iff
        // `bb_mult * sd[i] < kc_mult * atr[i]`. Within the band both half-widths
        // stay normal (or exact zero) with no basis-cancellation loss.
        return volas_numeric::algebra::compose_rows(len, n, |i| {
            f64::from(u8::from(bb_mult * sd[i] < kc_mult * atr[i]))
        });
    }
    const TINY_FLOOR: f64 = f64::from_bits((1023 - 960) << 52);
    let sma = ind::ma(close, n, origin);
    let sd = ind::stddev(close, n, 1.0, origin);
    let mut flat_tr = volas_numeric::window::FlatRun::default();
    let mut flat_close = volas_numeric::window::FlatRun::default();
    (0..len).map(|i| {
        if sma[i].is_nan() || sd[i].is_nan() || atr[i].is_nan() || bb_mult.is_nan() || kc_mult.is_nan() {
            return f64::NAN;
        }
        let bb = bb_mult * sd[i];
        let kc = kc_mult * atr[i];
        let needs_wide = atr[i].is_infinite()
            || sd[i].is_infinite()
            || !bb.is_finite()
            || !kc.is_finite()
            || (atr[i] < TINY_FLOOR && !flat_tr.equal(i, n, 0.0, |j| tr[j]))
            || (sd[i] < TINY_FLOOR && !flat_close.equal(i, n, close[i], |j| close[j]))
            || (bb.abs() <= f64::MIN_POSITIVE && bb_mult != 0.0 && sd[i] != 0.0)
            || (kc.abs() <= f64::MIN_POSITIVE && kc_mult != 0.0 && atr[i] != 0.0);
        if needs_wide {
            squeeze_on_wide_row([high, low, close], n, i, sd[i], atr[i], [bb_mult, kc_mult])
        } else {
            f64::from(u8::from(bb < kc))
        }
    }).collect()
}

#[cold]
#[inline(never)]
fn squeeze_on_wide_row(
    [high, low, close]: [&[f64]; 3],
    n: usize,
    i: usize,
    sd_plain: f64,
    atr_plain: f64,
    [bb_mult, kc_mult]: [f64; 2],
) -> f64 {
    const TINY_FLOOR: f64 = f64::from_bits((1023 - 960) << 52);
    let sd = if sd_plain.is_finite()
        && (sd_plain >= TINY_FLOOR || close[i + 1 - n..=i].iter().all(|&c| c == close[i]))
    {
        Wide::of(sd_plain)
    } else {
        wide_window_stddev(&close[i + 1 - n..=i])
    };
    let atr = if atr_plain.is_finite() && atr_plain >= TINY_FLOOR {
        Wide::of(atr_plain)
    } else {
        wide_window_atr([high, low, close], i + 1 - n..=i, n)
    };
    // Both bands share a basis: compare unrounded half-widths directly.
    let bb = Wide::of(bb_mult) * sd;
    let kc = Wide::of(kc_mult) * atr;
    if bb.is_nan() || kc.is_nan() { f64::NAN } else { f64::from(u8::from(bb < kc)) }
}

fn window_max_exponent(win: &[f64]) -> i32 {
    win.iter()
        .copied()
        .filter_map(unbiased_exponent)
        .max()
        .unwrap_or(0)
}

fn wide_window_stddev(win: &[f64]) -> Wide {
    let max_exp = window_max_exponent(win);
    let scaled: Vec<f64> = win.iter().map(|&x| shift(x, -max_exp)).collect();
    let sd = ind::stddev(&scaled, win.len(), 1.0, 0)[win.len() - 1];
    Wide::new(sd, i64::from(max_exp))
}

fn wide_window_atr([high, low, close]: [&[f64]; 3], rows: std::ops::RangeInclusive<usize>, n: usize) -> Wide {
    let mut sum = WideSum::default();
    for j in rows {
        sum.add(ind::tr_wide([high[j], low[j], close[j - 1]]));
    }
    sum.mean(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subnormal_window_max_exponent_reaches_true_unbiased_exponent() {
        let min_sub = f64::from_bits(1);
        assert_eq!(window_max_exponent(&[min_sub, 2.0 * min_sub]), -1073);
        let sd = wide_window_stddev(&[min_sub, 3.0 * min_sub]);
        assert_eq!(sd.value(), min_sub);
    }
}

