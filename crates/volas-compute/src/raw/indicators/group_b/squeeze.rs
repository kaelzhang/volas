//! TTM Squeeze momentum and channel containment.
use volas_numeric::ieee::MOMENT_LOWEST;
use volas_numeric::wide::Wide;
use volas_numeric::window::{FlatRun, SlidingVariance, SlidingWideSum};
use crate::raw::{indicators as ind, kernels};

/// TTM Squeeze momentum = `linregₙ( C − ((HHₙ + LLₙ)/2 + SMAₙ(C)) / 2 )` (John Carter /
/// thinkorswim). Source: John Carter / StockCharts — TTM Squeeze.
pub fn ttm_squeeze_momentum(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    ttm_squeeze_momentum_with(high, low, close, n, origin, false)
}

/// TTM momentum with a proof that the inputs are finite and within the input magnitude limit.
pub fn ttm_squeeze_momentum_with(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, bounded: bool) -> Vec<f64> {
    ttm_squeeze_fit([high, low, close], n, origin, bounded, None)
}

pub(crate) fn ttm_squeeze_momentum_selected(bars: [&[f64]; 3], n: usize, origin: usize, positions: &[usize]) -> Vec<f64> {
    ttm_squeeze_fit(bars, n, origin, false, Some(positions))
}

volas_numeric::fma_dispatch! {
fn ttm_squeeze_fit(bars: [&[f64]; 3], n: usize, origin: usize, bounded: bool, positions: Option<&[usize]>) -> Vec<f64> {
    let [high, low, close] = bars;
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let len = high.len();
    let reach = positions.and_then(|rows| rows.last()).map_or(len, |last| last.saturating_add(1));
    if n == 0 || n > len || origin.checked_add(reach).is_none() { return vec![f64::NAN; len]; }
    let hh = ind::hhv(high, n);
    let ll = ind::llv(low, n);
    let unusual = |j: usize| [high[j], low[j], close[j]].iter()
        .any(|&x| x.is_finite() && x != 0.0 && !volas_numeric::ieee::is_ordinary(x));
    let first_unusual = if n > 1 { (0..len).find(|&j| unusual(j)) } else { None };
    let warmup = n - 1;
    let mut delta = if bounded && n >= 2 {
        // Extrema and means stay within the prices' 2^400 bound. The difference
        // can reach 2^401, still inside the regression's arithmetic range:
        // even its cubic-in-period numerator stays below 2^600 on 64-bit hosts.
        squeeze_delta_bounded(close, &hh, &ll, n)
    } else {
        squeeze_delta_checked(close, &hh, &ll, n)
    };
    // The residual's support fixes its start and projection. An IEEE NaN
    // remains a residual slot and cannot select the fit used by other windows.
    if warmup < len {
        let sub = if let Some(positions) = positions {
            ind::statistic::linreg_residuals(&delta[warmup..], n, origin, &positions[warmup..], false)
        } else {
            ind::linreg_pass_with(&delta[warmup..], n, ind::LinregLine::Value, origin + warmup, false, &mut ())
        };
        delta[warmup..].copy_from_slice(&sub);
    }
    if let Some(first) = first_unusual {
        settle_unusual_windows(&mut delta, close, &hh, &ll, n, first, unusual);
    }
    delta
}
}

/// A momentum whose rows (its residual windows and their regression, `2n - 1`
/// rows) hold a price outside the ordinary range is read exactly. Every other
/// row keeps the ordinary read, so a later extreme price leaves the published
/// prefix unchanged.
#[cold]
#[inline(never)]
fn settle_unusual_windows(
    delta: &mut [f64], close: &[f64], hh: &[f64], ll: &[f64], n: usize, first: usize,
    unusual: impl Fn(usize) -> bool,
) {
    let wide = squeeze_momentum_wide(close, hh, ll, n);
    let reach = 2 * n - 1;
    let mut last = None;
    for i in first..delta.len() {
        if unusual(i) {
            last = Some(i);
        }
        if last.is_some_and(|j| i - j < reach) {
            delta[i] = wide[i];
        }
    }
}

/// Fit the residual numerators before dividing by their common 4n unit.
#[cold]
#[inline(never)]
fn squeeze_momentum_wide(close: &[f64], hh: &[f64], ll: &[f64], n: usize) -> Vec<f64> {
    use std::collections::VecDeque;
    use crate::raw::indicators::statistic::linreg_recovery::linreg_exact_with_unit;
    use volas_numeric::wide::WideSum;

    let mut out = vec![f64::NAN; close.len()];
    let mut close_sum = SlidingWideSum::new(n);
    let mut residuals = VecDeque::<Option<WideSum>>::new();
    let (mut total, mut ages) = (WideSum::default(), WideSum::default());
    let mut missing = 0;
    let n_float = n as f64;
    for i in n - 1..close.len() {
        close_sum.step(i, |j| Wide::of(close[j]));
        let residual = if [close[i], hh[i], ll[i]].iter().all(|x| x.is_finite()) && close_sum.total().is_finite() {
            let mut residual = WideSum::default();
            residual.add_float_product_bounded(Wide::of(close[i]), Wide::of(4.0 * n_float));
            residual.add_float_product_bounded(Wide::of(hh[i]), Wide::of(-n_float));
            residual.add_float_product_bounded(Wide::of(ll[i]), Wide::of(-n_float));
            residual.add_scaled_bounded(close_sum.finite_expansion().expect("compact input domain"), -2.0);
            Some(residual)
        } else {
            None
        };
        ages.add_scaled_bounded(&total, 1.0);
        if residuals.len() == n {
            match residuals.pop_front().unwrap() {
                Some(old) => {
                    ages.add_scaled_bounded(&old, -n_float);
                    total.add_scaled_bounded(&old, -1.0);
                }
                None => missing -= 1,
            }
        }
        if let Some(value) = &residual {
            total.add_scaled_bounded(value, 1.0);
        } else {
            missing += 1;
        }
        residuals.push_back(residual);
        if residuals.len() == n && missing == 0 {
            out[i] = linreg_exact_with_unit(&total, &ages, n, ind::LinregLine::Value, 4.0 * n_float);
        }
    }
    out
}

#[cold]
#[inline(never)]
fn squeeze_wide_delta(
    close: &[f64], [hh, ll]: [&[f64]; 2], n: usize, i: usize, sums: &mut SlidingWideSum,
) -> f64 {
    sums.step(i, |j| Wide::of(close[j]));
    // The input witness admits only complete finite source windows.
    volas_numeric::algebra::value_minus_window_midpoint_mean_wide(close[i], hh[i], ll[i], n, sums.finite_expansion().expect("compact input domain"), 0)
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
                || squeeze_wide_delta(close, [hh, ll], n, $i, &mut wide),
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
fn squeeze_delta_checked(close: &[f64], hh: &[f64], ll: &[f64], n: usize) -> Vec<f64> {
    use crate::guard::{NonFiniteRows, RowGuard};
    use volas_numeric::window::SlidingShiftedSums;

    let len = close.len();
    let mut slide = SlidingShiftedSums::<1>::default();
    let mut guard = NonFiniteRows::default();
    let mut wide = SlidingWideSum::new(n);
    let term = |i: usize| close[i].is_finite().then_some([close[i]]);
    (0..len).map(|i| {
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
        volas_numeric::algebra::value_minus_window_midpoint_mean(
            close[i], hh[i], ll[i], &sum, n, || squeeze_wide_delta(close, [hh, ll], n, i, &mut wide))
    }).collect()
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
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let len = high.len();
    if n == 0 || n >= len { return vec![f64::NAN; len]; }
    let tr = ind::tr_with(high, low, close, within_band);
    let atr = kernels::sma_internal(&tr, n, origin); // SMA of TR (skips the leading-NaN tr[0])
    let floor = volas_core::missing::INPUT_MAGNITUDE_FLOOR;
    let limit = volas_core::missing::INPUT_MAGNITUDE_LIMIT;
    let mult_in_band = |m: f64| m == 0.0 || (floor..=limit).contains(&m.abs());
    if within_band && mult_in_band(bb_mult) && mult_in_band(kc_mult) {
        let (_, sd) = kernels::rolling_mean_std(close, n, 0, origin);
        // Both bands share the same center `sma[i]`, so containment holds iff
        // `bb_mult * sd[i] < kc_mult * atr[i]`. Within the band both half-widths
        // stay normal (or exact zero) with no basis-cancellation loss.
        return volas_numeric::algebra::compose_rows(len, n, |i| {
            f64::from(u8::from(bb_mult * sd[i] < kc_mult * atr[i]))
        });
    }
    let sma = ind::ma(close, n, origin);
    let sd = ind::stddev(close, n, 1.0, origin);
    let mut flat_tr = FlatRun::default();
    let mut flat_close = FlatRun::default();
    let mut wide = None;
    (0..len).map(|i| {
        if sma[i].is_nan() || sd[i].is_nan() || atr[i].is_nan() || bb_mult.is_nan() || kc_mult.is_nan() {
            return f64::NAN;
        }
        let bb = bb_mult * sd[i];
        let kc = kc_mult * atr[i];
        let recover_sd = sd[i].is_infinite()
            || (sd[i] < MOMENT_LOWEST && !flat_close.equal(i, n, close[i] + 0.0, |j| close[j]));
        let needs_wide = atr[i].is_infinite()
            || recover_sd
            || !bb.is_finite()
            || !kc.is_finite()
            || (atr[i] < MOMENT_LOWEST && !flat_tr.equal(i, n, 0.0, |j| tr[j]))
            || (bb.abs() <= f64::MIN_POSITIVE && bb_mult != 0.0 && sd[i] != 0.0)
            || (kc.abs() <= f64::MIN_POSITIVE && kc_mult != 0.0 && atr[i] != 0.0);
        if needs_wide {
            let wide = wide.get_or_insert_with(|| SqueezeWidths {
                deviation: SlidingVariance::new(len),
                range: SlidingWideSum::new(n),
            });
            wide.compare([high, low, close], n, i, [sd[i], atr[i]], [bb_mult, kc_mult], recover_sd)
        } else {
            f64::from(u8::from(bb < kc))
        }
    }).collect()
}

struct SqueezeWidths {
    deviation: SlidingVariance,
    range: SlidingWideSum,
}

impl SqueezeWidths {
    #[cold]
    #[inline(never)]
    fn compare(
        &mut self, [high, low, close]: [&[f64]; 3], n: usize, i: usize, [sd, atr]: [f64; 2],
        [bb_mult, kc_mult]: [f64; 2], recover_sd: bool,
    ) -> f64 {
        let sd = if recover_sd {
            self.deviation.step(i, n, &|j| close[j]);
            self.deviation.population_std_wide()
        } else {
            Wide::of(sd)
        };
        let atr = if atr.is_finite() && atr >= MOMENT_LOWEST {
            Wide::of(atr)
        } else {
            self.range.step(i, |j| ind::tr_wide([high[j], low[j], close[j - 1]]));
            self.range.mean()
        };
        // Both bands share a basis: compare unrounded half-widths directly.
        let mut bb = Wide::of(bb_mult) * sd;
        let kc = Wide::of(kc_mult) * atr;
        // The shifted statistic used at the band boundary has its own
        // rounding. Keep that read when its error bound can straddle the
        // comparison, including the rounding of both widths.
        if recover_sd && bb.is_finite() && kc.is_finite() && !bb.is_zero() && !kc.is_zero() {
            let bound = Wide::of((64.0 * n as f64 + 128.0) * f64::EPSILON);
            if (bb - kc).abs() <= bb.abs().max(kc.abs()) * bound {
                bb = Wide::of(bb_mult) * scaled_deviation_at_boundary(&close[i + 1 - n..=i]);
            }
        }
        if bb.is_nan() || kc.is_nan() { f64::NAN } else { f64::from(u8::from(bb < kc)) }
    }
}

#[cold]
#[inline(never)]
fn scaled_deviation_at_boundary(window: &[f64]) -> Wide {
    #[cfg(test)]
    volas_numeric::exact::work::count_work(window.len());
    let power = volas_numeric::window::window_max_exp(window.iter().copied());
    let scaled: Vec<_> = window.iter().map(|&x| volas_numeric::ieee::shift(x, -power)).collect();
    let period = window.len();
    Wide::new(ind::stddev(&scaled, period, 1.0, 0)[period - 1], i64::from(power))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subnormal_window_max_exponent_reaches_true_unbiased_exponent() {
        let min_sub = f64::from_bits(1);
        assert_eq!(volas_numeric::window::window_max_exp([min_sub, 2.0 * min_sub].into_iter()), -1073);
        let data = [min_sub, 3.0 * min_sub];
        let mut variance = SlidingVariance::new(data.len());
        variance.step(1, 2, &|i| data[i]);
        let sd = variance.population_std_wide();
        assert_eq!(sd.value(), min_sub);
    }
}

