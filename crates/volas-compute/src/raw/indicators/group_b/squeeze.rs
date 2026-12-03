//! TTM Squeeze momentum and channel containment.
use volas_core::float::Wide;
use crate::range;
use crate::raw::{indicators as ind, kernels};

/// TTM Squeeze momentum = `linregₙ( C − ((HHₙ + LLₙ)/2 + SMAₙ(C)) / 2 )` (John Carter /
/// thinkorswim). Source: John Carter / StockCharts — TTM Squeeze.
pub fn ttm_squeeze_momentum(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    ttm_squeeze_momentum_with(high, low, close, n, origin, false)
}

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
                range::centered::value_minus_midpoint_mean_wide(
                    close[i], hh[i], ll[i], n, &close[i + 1 - n..=i], -64,
                )
            });
        }
        delta[start..].copy_from_slice(&sub);
    }
    delta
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
            if delta[j].is_infinite() { wide_delta(j) } else { range::lower(delta[j]) }
        }));
        let fit = ind::linreg_pass_with(&window, n, ind::LinregLine::Value, origin + first, false, &mut ());
        *value = range::raise(fit[n - 1]);
    }
}

fn squeeze_delta_bounded(close: &[f64], hh: &[f64], ll: &[f64], n: usize) -> Vec<f64> {
    use crate::accum::Csum;
    let len = close.len();
    let (hh, ll) = (&hh[..len], &ll[..len]);
    let mut sum = Csum::default();
    for &x in &close[..n - 1] {
        sum.add(x);
    }
    range::compose_rows(len, n - 1, |i| {
        sum.add(close[i]);
        if i >= n {
            sum.sub(close[i - n]);
        }
        if !sum.is_exact() {
            sum = Csum::of(close[i + 1 - n..=i].iter().copied());
        }
        range::centered::value_minus_midpoint_mean(close[i], hh[i], ll[i], &sum, n, &close[i + 1 - n..=i])
    })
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
                let value = range::centered::value_minus_midpoint_mean(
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
    let limit = volas_core::missing::INPUT_MAGNITUDE_LIMIT;
    if within_band && n > 0 && bb_mult.abs() <= limit && kc_mult.abs() <= limit {
        let (sma, sd) = kernels::rolling_mean_std(close, n, 0, origin);
        // The price bound carries through both window statistics. Both
        // multipliers, both widths and all four rounded edges fit.
        return range::compose_rows(len, n, |i| {
            squeeze_inside(squeeze_edges(sma[i], bb_mult * sd[i], kc_mult * atr[i]))
        });
    }
    let sma = ind::ma(close, n, origin);
    let sd = ind::stddev(close, n, 1.0, origin);
    (0..len).map(|i| {
        if atr[i].is_infinite() {
            let (tr, scale) = ind::tr_window_sum([high, low, close], i + 1 - n..=i);
            let atr = Wide::of(tr.mean(n as f64)).div(Wide::of(scale));
            if sma[i].is_nan() || sd[i].is_nan() { f64::NAN }
            else { squeeze_on_wide(sd[i], atr, [bb_mult, kc_mult]) }
        } else {
            squeeze_on_value([sma[i], sd[i], atr[i]], [bb_mult, kc_mult])
        }
    }).collect()
}

#[inline]
fn squeeze_on_value([basis, sd, mean_tr]: [f64; 3], [bb_mult, kc_mult]: [f64; 2]) -> f64 {
    let edges @ [_, bb_u, _, kc_u] = squeeze_edges(basis, bb_mult * sd, kc_mult * mean_tr);
    if bb_u.is_nan() || kc_u.is_nan() {
        f64::NAN
    } else if edges.iter().any(|x| x.is_infinite()) {
        squeeze_on_wide(sd, Wide::of(mean_tr), [bb_mult, kc_mult])
    } else {
        squeeze_inside(edges)
    }
}

#[inline(always)]
fn squeeze_edges(basis: f64, bb: f64, kc: f64) -> [f64; 4] {
    [basis - bb, basis + bb, basis - kc, basis + kc]
}

#[inline(always)]
fn squeeze_inside([bb_l, bb_u, kc_l, kc_u]: [f64; 4]) -> f64 {
    f64::from(u8::from((bb_l > kc_l) & (bb_u < kc_u)))
}

#[cold]
#[inline(never)]
fn squeeze_on_wide(sd: f64, atr: Wide, [bb_mult, kc_mult]: [f64; 2]) -> f64 {
    // Both bands share a basis. Compare their unrounded half widths when a
    // boundary cannot be represented.
    let bb = Wide::of(bb_mult).mul(Wide::of(sd));
    let kc = Wide::of(kc_mult).mul(atr);
    if bb.is_nan() || kc.is_nan() { f64::NAN } else { f64::from(u8::from(bb.less_than(kc))) }
}

