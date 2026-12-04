//! TTM Squeeze momentum and channel containment.
use volas_numeric::ieee::{shift, unbiased_exponent};
use volas_numeric::wide::{Wide, WideSum};
use crate::range;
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
        squeeze_delta_checked(close, &hh, &ll, n, origin)
    };
    if start < len {
        let rows = &delta[start..];
        let mut sub = ind::linreg_pass_with(rows, n, ind::LinregLine::Value, origin + start, bounded, &mut ());
        if !bounded && rows.iter().any(|x| x.is_infinite()) {
            repair_regression(&mut sub, rows, n, origin + start, |j| {
                let i = start + j;
                volas_numeric::algebra::value_minus_window_midpoint_mean_wide(
                    close[i], hh[i], ll[i], n, &close[i + 1 - n..=i], -64,
                )
            });
        }
        delta[start..].copy_from_slice(&sub);
    }
    delta
}
}

#[cold]
#[inline(never)]
fn repair_regression(out: &mut [f64], delta: &[f64], n: usize, origin: usize, wide_delta: impl Fn(usize) -> f64) {
    let mut window = Vec::with_capacity(n.min(out.len()));
    let mut last_wide = None;
    for (i, value) in out.iter_mut().enumerate() {
        if delta[i].is_infinite() { last_wide = Some(i); }
        if i + 1 < n || last_wide.is_none_or(|j| i - j >= n) { continue; }
        let first = i + 1 - n;
        window.clear();
        window.extend((first..=i).map(|j| {
            if delta[j].is_infinite() { wide_delta(j) } else { volas_numeric::scale::lower(delta[j]) }
        }));
        let fit = ind::linreg_pass_with(&window, n, ind::LinregLine::Value, origin + first, false, &mut ());
        *value = volas_numeric::scale::raise(fit[n - 1]);
    }
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn squeeze_delta_bounded(close: &[f64], hh: &[f64], ll: &[f64], n: usize) -> Vec<f64> {
    use volas_numeric::exact::Csum;
    let len = close.len();
    let (hh, ll) = (&hh[..len], &ll[..len]);
    let mut sum = Csum::default();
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
                close[$i], hh[$i], ll[$i], &sum, n, &close[$i + 1 - n..=$i],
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
    range::compose_rows(len, n - 1, |i| value_at!(i))
}

#[cold]
#[inline(never)]
fn squeeze_delta_checked(close: &[f64], hh: &[f64], ll: &[f64], n: usize, origin: usize) -> (Vec<f64>, usize, bool) {
    use crate::guard::{Order, Slide, Window};
    let len = close.len();
    let mut slide = Slide::<1>::at(origin);
    let mut maximum = 0_u64;
    let delta: Vec<f64> = (0..len).map(|i| {
        match slide.row(Order::AddDrop, n, i, |j| {
            let x = close[j];
            ([x], !crate::missing::is_missing(x))
        }) {
            Window::Partial | Window::Bad => f64::NAN,
            Window::Sums([sum]) => {
                let value = volas_numeric::algebra::value_minus_window_midpoint_mean(
                    close[i], hh[i], ll[i], &sum, n, &close[i + 1 - n..=i],
                );
                maximum = maximum.max(value.abs().to_bits());
                value
            }
        }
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
        return range::compose_rows(len, n, |i| {
            f64::from(u8::from(bb_mult * sd[i] < kc_mult * atr[i]))
        });
    }
    const TINY_FLOOR: f64 = f64::from_bits((1023 - 960) << 52);
    let sma = ind::ma(close, n, origin);
    let sd = ind::stddev(close, n, 1.0, origin);
    let mut flat_tr = range::Flat::default();
    let mut flat_close = range::Flat::default();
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

