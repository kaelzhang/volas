//! Group B indicators: convention-sensitive market
//! indicators. Each kernel pins ONE authoritative convention, cited inline and matched
//! bit-for-shape by the source-pinned oracle (`test/oracle_reference.py`). Sliding
//! accumulators publish their continuation states from the batch pass; recursive
//! members carry a `*_final_state` / `*_resume` pair like Group A.

use crate::missing;
use volas_numeric::ieee::ratio_operands_need_tail_recovery;
use volas_numeric::wide::Wide;
use volas_numeric::window::{SlidingQuotientSum, SlidingWideSum};
use volas_numeric::scale::Total;
use crate::raw::kernels;

mod resume;
mod rvi;
mod levels;
mod swing;
mod squeeze;
pub use levels::*;
pub use swing::*;
pub use squeeze::*;
pub use resume::*;
pub use rvi::*;
use resume::vr_volumes;

/// The ratio `Σa / Σb` of two `n`-bar window sums read as their means `a`, `b` times
/// `n` (the SMA's sum), with the sums fitted into
/// range (the means times `n·`[`volas_numeric::algebra::fit`]`(n)`): no window sum of finite
/// terms overflows there, and the ratio does not see the exact scaling.
#[inline(always)]
fn sum_ratio<const PERCENT: bool>(a: f64, b: f64, n: usize) -> f64 {
    let n = n as f64 * volas_numeric::algebra::fit(n);
    let (a, b) = (a * n, b * n);
    if PERCENT { volas_numeric::algebra::ratio_product(a, b, 100.0) } else { a / b }
}

/// A quotient of two normal window means needs neither overflowed terms nor a
/// rounded-away subnormal window reconstructed. A later percentage factor also
/// requires the quotient itself to be normal. Skip the predictable warm-up.
fn normal_ratio_operands<const PERCENT: bool>(values: &[[f64; 2]], first: usize) -> bool {
    let (lower, upper) = if PERCENT {
        // A span of 1000 binary exponents leaves headroom on both sides.
        ((1023_u64 - 500) << 52, (1023_u64 + 500) << 52)
    } else {
        (f64::MIN_POSITIVE.to_bits(), f64::INFINITY.to_bits())
    };
    values[first.min(values.len())..].as_flattened().chunks(16).all(|block| {
        block.iter().fold(true, |ok, x| {
            let magnitude = x.to_bits() & (i64::MAX as u64);
            ok & (magnitude.wrapping_sub(lower) < upper - lower)
        })
    })
}

#[cold]
fn ratio_of_terms(
    sums: &mut Option<[SlidingWideSum; 2]>,
    period: usize,
    row: usize,
    scale: f64,
    terms: impl Fn(usize) -> [Wide; 2],
) -> f64 {
    let [a, b] = sums.get_or_insert_with(|| std::array::from_fn(|_| SlidingWideSum::new(period)));
    a.step(row, |i| terms(i)[0]);
    b.step(row, |i| terms(i)[1]);
    ((a.total() / b.total()) * Wide::of(scale)).value()
}

/// Vortex Indicator (+VI / −VI): `+VM = |high − prev low|`, `−VM = |low − prev high|`;
/// `+VI = Σₙ(+VM) / Σₙ(TR)`, `−VI = Σₙ(−VM) / Σₙ(TR)`. `plus` selects the +VI line.
/// Source: StockCharts ChartSchool / Wikipedia — Vortex Indicator.
pub fn vortex(high: &[f64], low: &[f64], close: &[f64], n: usize, plus: bool, origin: usize) -> Vec<f64> {
    vortex_with([high, low, close], n, plus, origin, false)
}

/// Vortex from prices with an optional proof that inputs are finite.
pub fn vortex_with([high, low, close]: [&[f64]; 3], n: usize, plus: bool, origin: usize, complete: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let len = high.len();
    let (current, prior) = if plus { (high, low) } else { (low, high) };
    let mut terms = Vec::with_capacity(len);
    if len != 0 {
        terms.push([f64::NAN; 2]);
    }
    if complete {
        terms.extend((1..len).map(|i| [
            (current[i] - prior[i - 1]).abs(),
            super::tr_value([high[i], low[i], close[i - 1]]),
        ]));
    } else {
        terms.extend((1..len).map(|i| [
            vortex_movement(high, low, i, plus, 1.0),
            super::tr_at(high, low, close, i),
        ]));
    }
    let means = kernels::sma_internal_pair(&terms, n, origin, 1, &mut (), |pair| pair);
    if !normal_ratio_operands::<false>(&means, n) && !vortex_terms_in_range(&terms) {
        return vortex_settle(means, terms, [high, low, close], n, plus);
    }
    means.into_iter().map(|[vm, tr]| sum_ratio::<false>(vm, tr, n)).collect()
}

#[cold]
#[inline(never)]
fn vortex_terms_in_range(terms: &[[f64; 2]]) -> bool {
    // Both terms are nonnegative. If all nonzero terms are in this band, a
    // usize-sized window cannot overflow its sum or round a positive mean
    // to a subnormal. Two zero means then describe a genuinely flat window.
    volas_numeric::ieee::within(terms[1..].as_flattened(), -900, 900)
}

#[cold]
#[inline(never)]
fn vortex_settle(means: Vec<[f64; 2]>, terms: Vec<[f64; 2]>, [high, low, close]: [&[f64]; 3], n: usize, plus: bool) -> Vec<f64> {
    // A missing term makes its whole window missing. In a complete window
    // the same NaN can come from normalizing finite sum words past MAX.
    let mut last_missing = 0;
    let mut sums = None;
    let mut fitted = None;
    means.into_iter().zip(terms).enumerate().map(|(i, ([vm, tr], [movement, range]))| {
        if movement.is_nan() || range.is_nan() {
            last_missing = i;
        }
        if n == 0 || i < n || i - n < last_missing {
            f64::NAN
        } else if !(vm.is_finite() && tr.is_finite()) {
            vortex_wide([high, low, close], i, n, plus, &mut fitted)
        } else if ratio_operands_need_tail_recovery(vm, tr) {
            ratio_of_terms(&mut sums, n, i, 1.0, |j| {
                [vortex_movement(high, low, j, plus, 1.0), super::tr_scaled([high[j], low[j], close[j - 1]], 1.0)]
                    .map(Wide::of)
            })
        } else {
            sum_ratio::<false>(vm, tr, n)
        }
    }).collect()
}

#[inline(always)]
fn vortex_movement(high: &[f64], low: &[f64], i: usize, plus: bool, scale: f64) -> f64 {
    let [a, b] = if plus { [high[i], low[i - 1]] } else { [low[i], high[i - 1]] };
    missing::term(&[a, b], (a * scale - b * scale).abs())
}

#[cold]
#[inline(never)]
fn vortex_wide(
    [high, low, close]: [&[f64]; 3],
    row: usize,
    n: usize,
    plus: bool,
    sums: &mut Option<[SlidingWideSum; 2]>,
) -> f64 {
    use volas_numeric::algebra::fit;
    let scale = fit(n.saturating_mul(2));
    let [vm, tr] = sums.get_or_insert_with(|| std::array::from_fn(|_| SlidingWideSum::new(n)));
    vm.step(row, |i| Wide::of(vortex_movement(high, low, i, plus, scale)));
    tr.step(row, |i| Wide::of(super::tr_scaled([high[i], low[i], close[i - 1]], scale)));
    let mean = |sum: &SlidingWideSum| {
        let (hi, lo, exact) = sum.finite_expansion().expect("compact input domain").csum_words();
        volas_numeric::exact::Csum::from_parts(hi, lo, exact).mean(n as f64)
    };
    sum_ratio::<false>(mean(vm), mean(tr), n)
}

/// BRAR — AR (人气指标) = `Σₙ(H − O) / Σₙ(O − L) × 100`. `H − O` and `O − L` are always ≥ 0.
/// Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub fn brar_ar(open: &[f64], high: &[f64], low: &[f64], n: usize, origin: usize) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[open, high, low]) { return Vec::new(); }
    brar::<false>(high.len(), n, origin, |i| [high[i], low[i], open[i]])
}

/// BRAR — BR (意愿指标) = `Σₙ max(0, H − Cᵧ) / Σₙ max(0, Cᵧ − L) × 100`, `Cᵧ` = prior close.
/// The `max(0, …)` clamp is the 通达信 convention (a high below — or low above — the prior
/// close contributes nothing). Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub fn brar_br(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    brar::<true>(high.len(), n, origin, |i| [high[i], low[i], close[i - 1]])
}

fn brar<const CLAMP: bool>(len: usize, n: usize, origin: usize, prices: impl Fn(usize) -> [f64; 3]) -> Vec<f64> {
    let start = usize::from(CLAMP);
    let inputs: Vec<_> = (0..len).map(|i| {
        if i < start { return [f64::NAN; 2]; }
        let [high, low, base] = prices(i);
        let clamp = |x: f64| if CLAMP { x.max(0.0) } else { x };
        [missing::term(&[high, base], clamp(high - base)), missing::term(&[base, low], clamp(base - low))]
    }).collect();
    let means = kernels::sma_internal_pair(&inputs, n, origin, start, &mut (), |pair| pair);
    if normal_ratio_operands::<true>(&means, start.saturating_add(n.saturating_sub(1))) {
        return means.into_iter().map(|[a, b]| sum_ratio::<false>(a, b, n) * 100.0).collect();
    }
    brar_settle::<CLAMP>(means, n, prices)
}

#[cold]
#[inline(never)]
fn brar_settle<const CLAMP: bool>(means: Vec<[f64; 2]>, n: usize, prices: impl Fn(usize) -> [f64; 3]) -> Vec<f64> {
    let start = usize::from(CLAMP);
    let mut sums = None;
    means.into_iter().enumerate().map(|(i, [a, b])| {
        if a.is_finite() && b.is_finite() && !ratio_operands_need_tail_recovery(a, b) {
            return sum_ratio::<true>(a, b, n);
        }
        if n == 0 || i + 1 < n || i + 1 - n < start {
            return f64::NAN;
        }
        // Form the differences before any fitting can erase their tiny
        // remainder, and retain their exponents through the two sums.
        ratio_of_terms(&mut sums, n, i, 100.0, |j| {
            let [high, low, base] = prices(j);
            let delta = |a, b| {
                if missing::is_missing(a) || missing::is_missing(b) {
                    Wide::of(f64::NAN)
                } else if CLAMP && a < b {
                    Wide::of(0.0)
                } else {
                    Wide::difference(a, b)
                }
            };
            [delta(high, base), delta(base, low)]
        })
    }).collect()
}

/// VR 成交量比率 = `(UVS + ½·PVS) / (DVS + ½·PVS) × 100` over `n` bars, where UVS / DVS / PVS
/// are the summed volumes of up- / down- / flat-close days (vs the prior close).
/// Source: MBA智库 — 成交量比率 (VR).
pub fn vr(close: &[f64], volume: &[f64], n: usize, origin: usize) -> Vec<f64> {
    vr_pass(close, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn vr_pass<S: crate::pass::StateSink>(close: &[f64], volume: &[f64], n: usize, origin: usize, states: &mut S) -> Vec<f64> {
    vr_pass_with(close, volume, n, origin, false, states)
}

/// Batch VR with the finiteness guarantee of its original inputs when available.
pub fn vr_pass_with<S: crate::pass::StateSink>(close: &[f64], volume: &[f64], n: usize, origin: usize, complete: bool, states: &mut S) -> Vec<f64> {
    if close.len() != volume.len() { return Vec::new(); }
    let len = close.len();
    let (mut uv, mut dv, mut pv) = (vec![f64::NAN; len], vec![f64::NAN; len], vec![f64::NAN; len]);
    if complete {
        for i in 1..len {
            [uv[i], dv[i], pv[i]] = vr_volumes::<true>(close, volume, i);
        }
    } else {
        for i in 1..len {
            [uv[i], dv[i], pv[i]] = vr_volumes::<false>(close, volume, i);
        }
    }
    let (mut a, mut b, mut c) = (states.child(), states.child(), states.child());
    let mut muv = kernels::sma_internal_pass(&uv, n, origin, &mut a);
    let mdv = kernels::sma_internal_pass(&dv, n, origin, &mut b);
    let scale = vr_scale(n);
    let mut wide = None;
    if len > n && n > 0 && len >= 3 && pv[1..].chunks(16).all(|block| {
        block.iter().fold(true, |zero, value| zero & (value.to_bits() == 0))
    }) {
        // No flat-close flow: the third sum is exactly zero, including at the
        // published checkpoints. The other two means supply the warm-up NaNs.
        states.compose(len, &[&a, &b], kernels::SMA_STATE, |end, out| kernels::sma_append_zero_state(out, n, origin, end, 1));
        for (i, (u, d)) in muv.iter_mut().zip(mdv).enumerate() {
            *u = vr_read([*u, d, 0.0], scale, n, i, || vr_wide(close, volume, n, i, &mut wide));
        }
    } else {
        let mpv = kernels::sma_internal_pass(&pv, n, origin, &mut c);
        states.compose(len, &[&a, &b, &c], 0, |_, _| {});
        for (i, ((u, d), p)) in muv.iter_mut().zip(mdv).zip(mpv).enumerate() {
            *u = vr_read([*u, d, p], scale, n, i, || vr_wide(close, volume, n, i, &mut wide));
        }
    }
    muv
}

/// VR's numerator and denominator from the window means, the sums fitted into range
/// (the means times `n·`[`volas_numeric::algebra::fit`]`(2n)`: a sum and half another): no window
/// sum of finite volumes overflows there, and the ratio does not see the exact scaling.
#[inline(always)]
fn vr_scale(n: usize) -> f64 {
    n as f64 * volas_numeric::algebra::fit(n.saturating_mul(2))
}

#[inline(always)]
fn vr_parts([u, d, p]: [f64; 3], scale: f64) -> (f64, f64) {
    let (u, d, p) = (u * scale, d * scale, p * scale);
    (u + 0.5 * p, d + 0.5 * p)
}

/// VR `(UVS + ½·PVS) / (DVS + ½·PVS) × 100` from the window means of the up / down /
/// flat volumes (each sum is its mean times `n`), the one owner for the full
/// computation and the step.
#[inline]
pub(super) fn vr_of(means: [f64; 3], n: usize, row: usize, close: &[f64], volume: &[f64]) -> f64 {
    vr_read(means, vr_scale(n), n, row, || vr_wide(close, volume, n, row, &mut None))
}

#[inline(always)]
fn vr_read(means: [f64; 3], scale: f64, n: usize, row: usize, recover: impl FnOnce() -> f64) -> f64 {
    let (num, den) = vr_parts(means, scale);
    if ratio_operands_need_tail_recovery(num, den) && n > 0 && row >= n {
        recover()
    } else {
        volas_numeric::algebra::ratio_product(num, den, 100.0)
    }
}

#[cold]
fn vr_wide(close: &[f64], volume: &[f64], n: usize, row: usize, sums: &mut Option<[SlidingWideSum; 2]>) -> f64 {
    ratio_of_terms(sums, n, row, 100.0, |i| {
        let [up, down, flat] = vr_volumes::<false>(close, volume, i);
        let half = Wide::new(flat, -1);
        [Wide::of(up) + half, Wide::of(down) + half]
    })
}

/// Coppock Curve = `WMA_w(ROC_long + ROC_short)`, `ROC_p = (C / C₋ₚ − 1) × 100`.
/// Source: StockCharts ChartSchool / Wikipedia — Coppock Curve.
pub fn coppock(close: &[f64], w: usize, roc_long: usize, roc_short: usize, origin: usize) -> Vec<f64> {
    coppock_pass(close, w, roc_long, roc_short, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn coppock_pass<S: crate::pass::StateSink>(close: &[f64], w: usize, roc_long: usize, roc_short: usize, origin: usize, states: &mut S) -> Vec<f64> {
    coppock_pass_with(close, w, roc_long, roc_short, origin, false, states)
}

/// Batch pass using the caller's remembered all-finite input fact.
#[allow(clippy::too_many_arguments)]
pub fn coppock_pass_with<S: crate::pass::StateSink>(close: &[f64], w: usize, roc_long: usize, roc_short: usize, origin: usize, complete: bool, states: &mut S) -> Vec<f64> {
    let len = close.len();
    let sum = missing::map_terms(len, roc_long.max(roc_short), complete,
        |i| [close[i], close[i - roc_long], close[i - roc_short]],
        |_, [c, long, short]| super::momentum::unguarded_roc_value(c, long) + super::momentum::unguarded_roc_value(c, short));
    let mut out = super::wma_pass(&sum, w, origin, states);
    let first = roc_long.max(roc_short).saturating_add(w.saturating_sub(1));
    if w != 0 && missing::holds_missing(&out[first.min(len)..]) {
        coppock_repair(&mut out, close, w, [roc_long, roc_short], first);
    }
    out
}

#[cold]
#[inline(never)]
fn coppock_repair(out: &mut [f64], close: &[f64], w: usize, lags: [usize; 2], first: usize) {
    let mut recovery = SlidingQuotientSum::new(w);
    for (row, value) in out.iter_mut().enumerate().skip(first) {
        if !value.is_finite() {
            *value = coppock_recover(close, w, lags, row, &mut recovery);
        }
    }
}

#[cold]
#[inline(never)]
fn coppock_recover(
    close: &[f64], w: usize, lags: [usize; 2], row: usize, sum: &mut SlidingQuotientSum<true>,
) -> f64 {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::WideSum;

    sum.step(row, |bar| {
        let mut terms = QuotientSum::default();
        lags.into_iter().all(|lag| super::momentum::add_wide_roc(&mut terms, close, lag, bar, 1.0))
            .then_some(terms)
    });
    let w = w as f64;
    sum.divided_by(&WideSum::of(w * (w + 1.0) * 0.5)).unwrap_or(f64::NAN)
}

/// DKX 多空线 = `WMA(MID, 20)`, `MID = (3·C + L + O + H) / 6`. The fixed 20-period linear
/// weights 20…1 are exactly TA-Lib WMA's. Source: 百度百科 / 东方财富 — 多空线 (DKX).
pub fn dkx(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize) -> Vec<f64> {
    dkx_pass(open, high, low, close, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dkx_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize, states: &mut S) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[open, high, low, close]) { return Vec::new(); }
    let prices = |i: usize| resume::dkx_prices(open, high, low, close, i);
    let mid = volas_numeric::algebra::compose(close.len(), 0, false, |i| resume::dkx_mean(prices(i)), |i| resume::dkx_mid_wide(prices(i)));
    super::wma_pass(&mid, 20, origin, states)
}

/// MADKX = `SMA_m(DKX)`, the DKX signal line. Source: 百度百科 / 东方财富 — 多空线 (DKX).
pub fn dkx_ma(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize) -> Vec<f64> {
    dkx_ma_pass(open, high, low, close, m, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dkx_ma_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize, states: &mut S) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[open, high, low, close]) { return Vec::new(); }
    let (mut a, mut b) = (states.child(), states.child());
    let line = dkx_pass(open, high, low, close, origin, &mut a);
    let values = kernels::sma_pass(&line, m, origin, &mut b);
    states.compose(close.len(), &[&a, &b], m, |end, out| crate::guard::append_ring(out, &line, end, m));
    values
}

/// WVAD 威廉变异离散量 = `Σₙ( (C − O) / (H − L) · V )`, a bar without range adding 0 (AD's
/// convention, not 0/0). Source: 通达信 / MBA智库 — WVAD.
pub fn wvad(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    wvad_pass(open, high, low, close, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[allow(clippy::too_many_arguments)]
pub fn wvad_pass<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize, states: &mut S) -> Vec<f64> {
    wvad_pass_with(open, high, low, close, volume, n, origin, None, states)
}

/// Batch pass using the caller's remembered numeric input fact.
#[allow(clippy::too_many_arguments)]
pub fn wvad_pass_with<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    origin: usize, fact: Option<volas_core::missing::InputFact>, states: &mut S) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[open, high, low, close, volume]) { return Vec::new(); }
    use volas_core::missing::InputFact;
    let len = close.len();
    let w = if fact == Some(InputFact::WithinBand) {
        missing::map_terms(len, 0, true, |i| [open[i], high[i], low[i], close[i], volume[i]],
            |_, rows| resume::wvad_plain::<true>(rows))
    } else {
        wvad_flows(open, high, low, close, volume).0
    };
    super::math_ops::sum_internal_pass_with_finiteness(&w, n, origin, states).0
}

/// Write the ordinary flows, then check suspicious outputs against their volume.
#[inline(never)]
fn wvad_flows(open: &[f64], high: &[f64], low: &[f64], close: &[f64], volume: &[f64]) -> (Vec<f64>, bool) {
    let len = close.len();
    let mut flows = close.iter().zip(&open[..len]).zip(&high[..len]).zip(&low[..len]).zip(&volume[..len])
        .map(|((((&c, &o), &h), &l), &v)| resume::wvad_plain::<true>([o, h, l, c, v]))
        .collect::<Vec<_>>();
    let bounded = volas_numeric::algebra::repair_ratio_products::<true>(&mut flows, 0, f64::MAX, |i, value| {
        if volas_numeric::algebra::ratio_product_needs_repair(value, volume[i]) {
            resume::wvad_term(open, high, low, close, volume, i)
        } else {
            value
        }
    });
    (flows, bounded)
}

/// WAD Williams Accumulation/Distribution (威廉多空力度线), cumulative: on an up close
/// `+= C − min(prev C, L)`, on a down close `+= C − max(prev C, H)`, otherwise unchanged.
/// Distinct from TA-Lib's AD. Source: Larry Williams / Tulip Indicators — Williams A/D.
pub fn wad(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    wad_with(high, low, close, false)
}

/// WAD with all prices known bounded when `bounded` is true.
pub fn wad_with(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    wad_totals(high, low, close, bounded).0
}

/// WAD's batch pass and its total as of the last row ([`volas_numeric::scale::totals`]).
fn wad_totals(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> (Vec<f64>, Total) {
    let n = close.len();
    let (high, low) = (&high[..n], &low[..n]);
    let step = |i: usize| wad_step(high[i], low[i], close[i], close[i - 1]);
    volas_numeric::scale::totals(n, 0.0, bounded, step, |acc, i| {
        wad_add(acc, high[i], low[i], close[i], close[i - 1]);
    })
}

/// One WAD increment vs the prior close.
#[inline(always)]
fn wad_step(h: f64, l: f64, c: f64, prev_c: f64) -> f64 {
    let rising = c > prev_c;
    let reference = wad_reference(h, l, prev_c, rising);
    std::hint::select_unpredictable(rising | (c < prev_c), c - reference, 0.0)
}

#[inline(always)]
fn wad_reference(h: f64, l: f64, prev_c: f64, rising: bool) -> f64 {
    std::hint::select_unpredictable(rising, prev_c.min(l), prev_c.max(h))
}

#[inline(always)]
fn wad_add(acc: &mut Total, h: f64, l: f64, c: f64, prev_c: f64) {
    let increment = wad_step(h, l, c, prev_c);
    if increment.is_finite() {
        acc.add(increment);
    } else {
        wad_add_wide(acc, c, wad_reference(h, l, prev_c, c > prev_c));
    }
}

#[cold]
#[inline(never)]
fn wad_add_wide(acc: &mut Total, price: f64, reference: f64) {
    acc.advance(|[total], scale| [total + (price * scale - reference * scale)]);
}

/// `[wad, prev_close]` after a full [`wad`] — `None` for an empty series.
pub fn wad_final_state(high: &[f64], low: &[f64], close: &[f64]) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let n = close.len();
    if n == 0 {
        return None;
    }
    Some(wad_totals(high, low, close, false).1.state_with(&[close[n - 1]]))
}

fn wad_decode<const COMPLETE: bool>(state: &[f64]) -> Option<(Total, f64)> {
    if state.len() != Total::WORDS + 1 { return None; }
    let acc = Total::from_upper_state_in::<COMPLETE>(state)?;
    let prev = state[Total::WORDS];
    if COMPLETE && !prev.is_finite() { return None; }
    Some((acc, prev))
}

/// Resume [`wad`] from `[wad_{from-1}, close_{from-1}]` over `[from, n)`, bit-identical to a
/// full recompute.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn wad_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    from: usize,
    state: &[f64; Total::WORDS + 1],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from == 0 || from > close.len() || high.len() != close.len() || low.len() != close.len() { return None; }
    let (mut acc, mut prev) = wad_decode::<false>(state)?;
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        wad_add(&mut acc, high[i], low[i], close[i], prev);
        out.push(acc.value());
        prev = close[i];
    }
    Some(acc.state_with(&[prev]))
}

/// Which MIKE support / resistance line to emit.
#[derive(Clone, Copy)]
pub enum MikeLine {
    WeakR,
    MidR,
    StrongR,
    WeakS,
    MidS,
    StrongS,
}

/// MIKE 麦克支撑压力: `TYP = (H+L+C)/3`, `HH`/`LL` = n-day high-of-high / low-of-low.
/// Resistance WEKR = TYP+(TYP−LL), MIDR = TYP+(HH−LL), STOR = 2·HH−LL; support mirrors them:
/// WEKS = TYP−(HH−TYP), MIDS = TYP−(HH−LL), STOS = 2·LL−HH. Source: 百度百科 / MBA智库 — 麦克指标.
pub fn mike(high: &[f64], low: &[f64], close: &[f64], n: usize, line: MikeLine) -> Vec<f64> { mike_with(high, low, close, n, line, false) }

/// MIKE using the caller's all-finite fact (`true` requires finite inputs).
pub fn mike_with(high: &[f64], low: &[f64], close: &[f64], n: usize, line: MikeLine, complete: bool) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let start = n.saturating_sub(1).min(high.len());
    let (hh, ll) = match line {
        MikeLine::WeakR => (Vec::new(), super::llv(low, n)),
        MikeLine::WeakS => (super::hhv(high, n), Vec::new()),
        _ => kernels::rolling_max_min(high, low, n),
    };
    let both = |i| (hh[i], ll[i]);
    match line {
        MikeLine::WeakR => mike_level([high, low, close], start, complete, |i| (0.0, ll[i]), |t, h, l| mike_value(t, h, l, MikeLine::WeakR)),
        MikeLine::MidR => mike_level([high, low, close], start, complete, both, |t, h, l| mike_value(t, h, l, MikeLine::MidR)),
        MikeLine::StrongR => mike_strong(&hh, &ll, n),
        MikeLine::WeakS => mike_level([high, low, close], start, complete, |i| (hh[i], 0.0), |t, h, l| mike_value(t, h, l, MikeLine::WeakS)),
        MikeLine::MidS => mike_level([high, low, close], start, complete, both, |t, h, l| mike_value(t, h, l, MikeLine::MidS)),
        MikeLine::StrongS => mike_strong(&ll[..hh.len()], &hh, n),
    }
}

// Distinct formula closure types keep the selected line static even when LLVM
// outlines the iterator. Specialize admission once per column, outside its loop.
#[inline(always)]
fn mike_level(prices: [&[f64]; 3], start: usize, complete: bool, extremes: impl Fn(usize) -> (f64, f64), value: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
    if complete { mike_rows::<true>(prices, start, extremes, value) }
    else { mike_rows::<false>(prices, start, extremes, value) }
}

// The typical price and the level both fit after scaling by a quarter.
#[inline(never)]
fn mike_rows<const COMPLETE: bool>([high, low, close]: [&[f64]; 3], start: usize, extremes: impl Fn(usize) -> (f64, f64), value: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
    let prices = |i| [high[i], low[i], close[i]];
    let mut out = missing::map_terms(high.len(), start, COMPLETE, prices, |i, [h, l, c]| {
        let (hi, lo) = extremes(i);
        value((h + l + c) / 3.0, hi, lo)
    });
    if missing::any_missing(&out[start..]) {
        volas_numeric::algebra::settle(&mut out, start, |i| {
            let [h, l, c] = prices(i);
            let (hi, lo) = extremes(i);
            missing::term(&[h, l, c], volas_numeric::algebra::fitted_value::<4, 5>(
                [h, l, c, hi, lo], |[h, l, c, hi, lo]| value((h + l + c) / 3.0, hi, lo)))
        });
    }
    out
}

/// A strong MIKE line: double one extreme and subtract the other. Keep the
/// ordinary loop vectorizable and fit the operands only for non-finite outputs.
fn mike_strong(first: &[f64], second: &[f64], period: usize) -> Vec<f64> {
    let n = first.len();
    let start = period.saturating_sub(1).min(n);
    let mut finite = missing::Finiteness::default();
    let mut out = Vec::with_capacity(n);
    out.resize(start, f64::NAN);
    let rows = first[start..].iter().zip(&second[start..n]);
    out.extend(rows.map(|(&a, &b)| {
        let value = mike_strong_value(a, b);
        finite.record(value);
        value
    }));
    if !finite.all_finite() {
        volas_numeric::algebra::settle(&mut out, start, |i| volas_numeric::algebra::fitted_value::<3, 2>(
            [first[i], second[i]], |[a, b]| mike_strong_value(a, b)));
    }
    out
}

#[inline(always)]
fn mike_strong_value(a: f64, b: f64) -> f64 {
    2.0 * a - b
}

#[inline(always)]
fn mike_value(typ: f64, hi: f64, lo: f64, line: MikeLine) -> f64 {
    match line {
        MikeLine::WeakR => typ + (typ - lo),
        MikeLine::MidR => typ + (hi - lo),
        MikeLine::StrongR => mike_strong_value(hi, lo),
        MikeLine::WeakS => typ - (hi - typ),
        MikeLine::MidS => typ - (hi - lo),
        MikeLine::StrongS => mike_strong_value(lo, hi),
    }
}

/// Stochastic Momentum Index (Blau / LazyBear): `HH`/`LL` = k-day high/low; `D = C − (HH+LL)/2`,
/// `Ds = EMA_d(EMA_d(D))`, `Dhl = EMA_d(EMA_d(HH−LL))`; `SMI = Ds / (Dhl/2) × 100`. The short
/// double-EMA smoothing keeps it effectively finite-memory. Source: William Blau / LazyBear — SMI.
pub fn stoch_momentum(high: &[f64], low: &[f64], close: &[f64], k: usize, d: usize) -> Vec<f64> {
    stoch_momentum_pass(high, low, close, k, d, None, &mut ())
}

/// SMI signal line = `EMA_signal(SMI)`. Source: William Blau / LazyBear — SMI.
pub fn stoch_momentum_signal(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    k: usize,
    d: usize,
    signal: usize,
) -> Vec<f64> {
    stoch_momentum_pass(high, low, close, k, d, Some(signal), &mut ())
}

/// Shift a series forward by `k` bars: `out[i] = x[i-k]` (NaN for the first `k`). Used to
/// displace Ichimoku's leading spans to the bar where they are read (a causal, leading-NaN
/// line — the future projection beyond the data is a charting concern, not a value one).
fn shift_forward(x: &[f64], k: usize) -> Vec<f64> {
    (0..x.len()).map(|i| if i >= k { x[i - k] } else { f64::NAN }).collect()
}

/// Which Ichimoku line to emit.
#[derive(Clone, Copy)]
pub enum IchimokuLine {
    Tenkan,
    Kijun,
    SenkouA,
    SenkouB,
    Chikou,
}

/// Ichimoku Cloud. Tenkan = `(HH_t + LL_t)/2`, Kijun = `(HH_k + LL_k)/2`; Senkou A =
/// `(Tenkan+Kijun)/2` and Senkou B = `(HH_sb + LL_sb)/2`, each displaced forward `kijun`
/// bars to the bar where they apply; Chikou = the close (the lagging span — plotted `kijun`
/// bars back, returned causally so it never depends on a future bar). Source: StockCharts /
/// Fidelity — Ichimoku Cloud.
pub fn ichimoku(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    tenkan: usize,
    kijun: usize,
    senkou_b: usize,
    line: IchimokuLine,
) -> Vec<f64> {
    ichimoku_with(high, low, close, tenkan, kijun, senkou_b, line, false)
}

/// Ichimoku with an admitted Chikou copy (`true` requires finite inputs).
#[allow(clippy::too_many_arguments)]
pub fn ichimoku_with(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    tenkan: usize,
    kijun: usize,
    senkou_b: usize,
    line: IchimokuLine,
    complete: bool,
) -> Vec<f64> {
    if !super::same_len(&[high, low, close]) { return Vec::new(); }
    let midpoint = |period| super::midprice(high, low, period);
    match line {
        IchimokuLine::Tenkan => midpoint(tenkan),
        IchimokuLine::Kijun => midpoint(kijun),
        IchimokuLine::SenkouA => {
            let (t, k) = (midpoint(tenkan), midpoint(kijun));
            let raw: Vec<f64> = (0..high.len()).map(|i| volas_numeric::algebra::midpoint(t[i], k[i])).collect();
            shift_forward(&raw, kijun)
        }
        IchimokuLine::SenkouB => shift_forward(&midpoint(senkou_b), kijun),
        IchimokuLine::Chikou => missing::map_terms(close.len(), 0, complete, |i| [close[i]], |_, [c]| c),
    }
}

/// Supertrend's trailing bands, trend and most recent close.
#[derive(Clone, Copy)]
struct Supertrend {
    trend: f64,
    upper: f64,
    lower: f64,
    close: f64,
}

impl Supertrend {
    fn seed(mid: f64, atr: super::Atr, mult: f64, close: f64) -> Self {
        Self { trend: -1.0, upper: super::band_value(atr, mid, mult),
            lower: super::band_value(atr, mid, -mult), close }
    }

    /// Tighten the bands against the prior bar and flip on a close crossing.
    #[inline]
    fn step(self, mid: f64, atr: super::Atr, mult: f64, close: f64) -> Self {
        let upper = super::band_value(atr, mid, mult);
        let lower = super::band_value(atr, mid, -mult);
        let upper = if upper < self.upper || self.close > self.upper { upper } else { self.upper };
        let lower = if lower > self.lower || self.close < self.lower { lower } else { self.lower };
        let trend = if self.trend < 0.0 {
            if close > upper { 1.0 } else { -1.0 }
        } else if close < lower {
            -1.0
        } else {
            1.0
        };
        Self { trend, upper, lower, close }
    }

    fn value(self, want_direction: bool) -> f64 {
        if want_direction { self.trend } else if self.trend > 0.0 { self.lower } else { self.upper }
    }

    fn state(self) -> [f64; 4] {
        [self.trend, self.upper, self.lower, self.close]
    }

    fn from_state_in<const COMPLETE: bool>(state: &[f64]) -> Option<(Self, &[f64])> {
        let (&[trend, upper, lower, close], atr) = state.split_first_chunk::<4>()?;
        let valid = matches!(trend, -1.0 | 1.0)
            && (!COMPLETE || (!upper.is_nan() && !lower.is_nan() && close.is_finite()))
            && super::Atr::from_state_in::<COMPLETE>(atr).is_some();
        valid.then_some((Self { trend, upper, lower, close }, atr))
    }
}

/// Supertrend's batch/capture fold reads the ATR before it is rounded.
fn supertrend_fold(
    [h, l, c]: [&[f64]; 3], period: usize, mult: f64, mut emit: impl FnMut(usize, Supertrend),
) -> Option<(Supertrend, super::Atr)> {
    let mut prev: Option<Supertrend> = None;
    let atr = super::atr_fold(h, l, c, period, |i, atr| {
        let mid = volas_numeric::algebra::midpoint(h[i], l[i]);
        let close = c[i];
        let line = if let Some(state) = prev { state.step(mid, atr, mult, close) }
                   else { Supertrend::seed(mid, atr, mult, close) };
        emit(i, line);
        prev = Some(line);
    })?;
    Some((prev?, atr))
}

/// Supertrend (TradingView): `hl2 ± mult·ATR` bands tightened into a trailing line.
/// With `want_direction`, emit the `+1` or `−1` trend.
pub fn supertrend(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64, want_direction: bool,
) -> Vec<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return Vec::new(); }
    let mut out = vec![f64::NAN; close.len()];
    supertrend_fold([high, low, close], period, mult, |i, line| out[i] = line.value(want_direction));
    out
}

/// Capture the trailing bands, trend, last close and ATR continuation word.
pub fn supertrend_final_state(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
) -> Option<Vec<f64>> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    let (line, atr) = supertrend_fold([high, low, close], period, mult, |_, _| {})?;
    let mut state = line.state().to_vec();
    state.extend(atr.words());
    Some(state)
}

/// Resume Supertrend from its trailing bands and ATR continuation word.
#[allow(clippy::too_many_arguments)]
pub fn supertrend_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
    want_direction: bool, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let (mut line, atr) = Supertrend::from_state_in::<false>(state)?;
    let atr = super::atr_resume_project([high, low, close], period, from, atr, out, |row, atr| {
        let mid = volas_numeric::algebra::midpoint(high[row], low[row]);
        line = line.step(mid, atr, mult, close[row]);
        line.value(want_direction)
    })?;
    let mut state = line.state().to_vec();
    state.extend(atr);
    Some(state)
}


/// Scalar single-row twin of [`wad_resume`]: the cumulative Williams A/D at `row`
/// continued from `state = [wad_{row-1}, scale_lo, scale_hi, close_{row-1}]`, the state as of `row` written
/// into `next` without allocation. Batch and scalar continuation use the same
/// increment and total update. `None` at row zero, a mismatched state or an out-of-range row.
pub fn wad_resume_one(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if !crate::raw::indicators::same_len(&[high, low, close]) { return None; }
    if row == 0 || next.len() != Total::WORDS + 1 || row >= close.len() {
        return None;
    }
    let (mut acc, prev) = wad_decode::<false>(state)?;
    wad_add(&mut acc, high[row], low[row], close[row], prev);
    acc.write_state_with(&[close[row]], next);
    Some(acc.value())
}

/// Advance Supertrend and the underlying ATR by one row.
#[allow(clippy::too_many_arguments)]
pub fn supertrend_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
    want_direction: bool, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    let (line, _) = Supertrend::from_state_in::<false>(state)?;
    if next.len() != 4 + super::ATR_WORDS {
        return None;
    }
    let atr = super::atr_resume_at([high, low, close], period, row, &state[4..], &mut next[4..])?;
    let mid = volas_numeric::algebra::midpoint(high[row], low[row]);
    let line = line.step(mid, atr, mult, close[row]);
    next[..4].copy_from_slice(&line.state());
    Some(line.value(want_direction))
}

#[doc(hidden)]
pub fn wad_state_admits(state: &[f64]) -> bool {
    wad_decode::<true>(state).is_some()
}
#[doc(hidden)]
pub fn supertrend_state_admits(state: &[f64]) -> bool {
    Supertrend::from_state_in::<true>(state).is_some()
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::indicators::test_support::*;

    /// The cumulative `*_final_state` guards decline on an empty series (no first bar to seed).
    #[test]
    fn a_declined_keltner_resume_removes_the_ema_rows_it_appended() {
        let close = [10.0, 11.0, 12.0];
        let mut out = vec![-0.0, f64::from_bits(0x7ff8_0000_0000_1234)];
        let before: Vec<u64> = out.iter().map(|v| v.to_bits()).collect();
        assert!(super::super::keltner_band_resume(&close, &close, &close, 2, 2, 2.0, true, 0, &[9.0, 1.0], &mut out).is_none());
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before);
    }

    #[test]
    fn cumulative_final_state_declines_on_empty() {
        assert!(wad_final_state(&[], &[], &[]).is_none());
        assert!(asi_final_state(&[], &[], &[], &[], 3.0).is_none());
    }

    /// wad / asi resume, fed the carried state of a full compute over the head `[0, from)`,
    /// reproduces the tail of a full compute over the whole input — bit-for-bit.
    #[test]
    fn cumulative_resume_is_bit_identical_to_full() {
        let (high, low, close) = ohlc(160);
        let open: Vec<f64> = close.iter().map(|c| c - 0.3).collect();
        let wad_full = wad(&high, &low, &close);
        let asi_full = asi(&open, &high, &low, &close, 3.0);
        for &from in &[1usize, 2, 40, 80, 159] {
            let st = wad_final_state(&high[..from], &low[..from], &close[..from]).unwrap();
            let mut tail = Vec::new();
            wad_resume(&high, &low, &close, from, st.as_slice().try_into().unwrap(), &mut tail);
            assert_bits(&tail, &wad_full[from..], "wad");

            let st =
                asi_final_state(&open[..from], &high[..from], &low[..from], &close[..from], 3.0)
                    .unwrap();
            let mut tail = Vec::new();
            asi_resume(&open, &high, &low, &close, 3.0, from, st.as_slice().try_into().unwrap(), &mut tail).unwrap();
            assert_bits(
                &tail,
                &asi_full[from..],
                "asi",
            );
        }
    }

    /// Supertrend blanks before its ATR seeds, and its resume reproduces a full recompute
    /// bit-for-bit — including the recursive band-tightening and trend flips.
    #[test]
    fn supertrend_resume_and_guards() {
        let (high, low, close) = ohlc(160);
        // Too-short frame: the ATR never seeds → an all-NaN line and no carried state.
        assert!(supertrend(&high[..5], &low[..5], &close[..5], 10, 3.0, false)
            .iter()
            .all(|x| x.is_nan()));
        assert!(supertrend_final_state(&high[..5], &low[..5], &close[..5], 10, 3.0).is_none());

        let line_full = supertrend(&high, &low, &close, 10, 3.0, false);
        let dir_full = supertrend(&high, &low, &close, 10, 3.0, true);
        for &from in &[11usize, 20, 80, 159] {
            let st = supertrend_final_state(&high[..from], &low[..from], &close[..from], 10, 3.0)
                .unwrap();
            let mut line = Vec::new();
            let _ = supertrend_resume(&high, &low, &close, 10, 3.0, false, from, &st, &mut line).unwrap();
            assert_bits(&line, &line_full[from..], "supertrend");
            let mut dir = Vec::new();
            let _ = supertrend_resume(&high, &low, &close, 10, 3.0, true, from, &st, &mut dir).unwrap();
            assert_bits(&dir, &dir_full[from..], "supertrend.direction");
        }
    }

    #[test]
    fn mike_lines_agree_with_their_scalar_support_and_resistance_formulas() {
        let high = [8.0];
        let low = [3.0];
        let close = [4.0];
        let cases = [
            (MikeLine::WeakR, 7.0), (MikeLine::MidR, 10.0), (MikeLine::StrongR, 13.0),
            (MikeLine::WeakS, 2.0), (MikeLine::MidS, 0.0), (MikeLine::StrongS, -2.0),
        ];
        for (line, expected) in cases {
            assert_eq!(mike_value(5.0, high[0], low[0], line), expected);
            assert_eq!(mike(&high, &low, &close, 1, line), [expected]);
        }
    }
}

mod smi;
pub use smi::*;
