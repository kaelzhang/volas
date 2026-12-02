//! Group B indicators: convention-sensitive market
//! indicators. Each kernel pins ONE authoritative convention, cited inline and matched
//! bit-for-shape by the source-pinned oracle (`test/oracle_reference.py`). Sliding
//! accumulators publish their continuation states from the batch pass; recursive
//! members carry a `*_final_state` / `*_resume` pair like Group A.

use crate::missing;
use crate::range::{Total, Wide, wide_average};
use crate::raw::kernels;

mod resume;
mod levels;
mod swing;
mod squeeze;
pub use levels::*;
pub use swing::*;
pub use squeeze::*;
pub use resume::*;
use resume::{br_terms, vr_volumes};

/// Rolling `n`-window sum that skips a leading-NaN prefix — so a series with an undefined
/// first bar (`tr`, prev-close diffs) sums from its first finite value — via `sma * n`.
fn rolling_mean(x: &[f64], n: usize, origin: usize) -> Vec<f64> {
    kernels::sma_internal(x, n, origin)
}

/// The ratio `Σa / Σb` of two `n`-bar window sums read as their means `a`, `b` times
/// `n` (the SMA's sum), with the sums fitted into
/// range (the means times `n·`[`crate::range::fit`]`(n)`): no window sum of finite
/// terms overflows there, and the ratio does not see the exact scaling.
#[inline(always)]
fn sum_ratio(a: f64, b: f64, n: usize) -> f64 {
    let n = n as f64 * crate::range::fit(n);
    (a * n) / (b * n)
}

#[inline(always)]
fn tiny_ratio(a: f64, b: f64) -> bool {
    a.is_subnormal() || b.is_subnormal() || (a == 0.0 && b == 0.0)
}

/// A quotient of two normal window means needs neither overflowed terms nor a
/// rounded-away subnormal window reconstructed. Skip the predictable warm-up.
fn normal_ratio_operands(values: &[[f64; 2]], first: usize) -> bool {
    const NORMAL: u64 = f64::MIN_POSITIVE.to_bits();
    const INFINITE: u64 = f64::INFINITY.to_bits();
    values[first.min(values.len())..].as_flattened().chunks(16).all(|block| {
        block.iter().fold(true, |ok, x| {
            let magnitude = x.to_bits() & (i64::MAX as u64);
            ok & (magnitude.wrapping_sub(NORMAL) < INFINITE - NORMAL)
        })
    })
}

#[cold]
fn ratio_of_terms(rows: std::ops::RangeInclusive<usize>, scale: f64, terms: impl Fn(usize) -> [f64; 2]) -> f64 {
    let a = wide_average(rows.clone().map(|i| Wide::of(terms(i)[0])), 1);
    let b = wide_average(rows.map(|i| Wide::of(terms(i)[1])), 1);
    a.div(b).mul(Wide::of(scale)).value()
}

/// Vortex Indicator (+VI / −VI): `+VM = |high − prev low|`, `−VM = |low − prev high|`;
/// `+VI = Σₙ(+VM) / Σₙ(TR)`, `−VI = Σₙ(−VM) / Σₙ(TR)`. `plus` selects the +VI line.
/// Source: StockCharts ChartSchool / Wikipedia — Vortex Indicator.
pub fn vortex(high: &[f64], low: &[f64], close: &[f64], n: usize, plus: bool, origin: usize) -> Vec<f64> {
    vortex_with([high, low, close], n, plus, origin, false)
}

/// Vortex from prices with an optional proof that inputs are finite.
pub fn vortex_with([high, low, close]: [&[f64]; 3], n: usize, plus: bool, origin: usize, complete: bool) -> Vec<f64> {
    let len = high.len();
    let tr = super::tr_with(high, low, close, complete); // NaN at bar 0
    let (current, prior) = if plus { (high, low) } else { (low, high) };
    let vm = missing::map_terms(len, 1, complete,
        |i| [current[i], prior[i - 1]], |_, [a, b]| (a - b).abs());
    let means = kernels::sma_internal_pair([&vm, &tr], n, origin, 1);
    if !normal_ratio_operands(&means, n) && !vortex_terms_in_range(&vm, &tr) {
        return vortex_settle(means, [high, low, close], n, plus);
    }
    means.into_iter().map(|[vm, tr]| sum_ratio(vm, tr, n)).collect()
}

#[cold]
#[inline(never)]
fn vortex_terms_in_range(vm: &[f64], tr: &[f64]) -> bool {
    // Both terms are nonnegative. If all nonzero terms are in this band, a
    // usize-sized window cannot overflow its sum or round a positive mean
    // to a subnormal. Two zero means then describe a genuinely flat window.
    [vm, tr].into_iter().all(|x| crate::range::within(&x[1..], -900, 900))
}

#[cold]
#[inline(never)]
fn vortex_settle(means: Vec<[f64; 2]>, [high, low, close]: [&[f64]; 3], n: usize, plus: bool) -> Vec<f64> {
    means.into_iter().enumerate().map(|(i, [vm, tr])| {
        if vm.is_infinite() | tr.is_infinite() {
            vortex_wide([high, low, close], i + 1 - n..=i, n, plus)
        } else if tiny_ratio(vm, tr) {
            ratio_of_terms(i + 1 - n..=i, 1.0, |j| {
                [vortex_movement(high, low, j, plus, 1.0), super::tr_scaled([high[j], low[j], close[j - 1]], 1.0)]
            })
        } else {
            sum_ratio(vm, tr, n)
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
fn vortex_wide([high, low, close]: [&[f64]; 3], rows: std::ops::RangeInclusive<usize>, n: usize, plus: bool) -> f64 {
    let ([vm, tr], _) = crate::range::difference_sums(rows, |i, scale| {
        [vortex_movement(high, low, i, plus, scale),
         super::tr_scaled([high[i], low[i], close[i - 1]], scale)]
    });
    sum_ratio(vm.mean(n as f64), tr.mean(n as f64), n)
}

/// BRAR — AR (人气指标) = `Σₙ(H − O) / Σₙ(O − L) × 100`. `H − O` and `O − L` are always ≥ 0.
/// Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub fn brar_ar(open: &[f64], high: &[f64], low: &[f64], n: usize, origin: usize) -> Vec<f64> {
    let len = high.len();
    let reads = |i| [high[i], low[i], open[i]];
    brar(len, n, origin, 0, |i, scale| {
        let [h, l, o] = reads(i).map(|x: f64| x * scale);
        [missing::term(&[h, o], h - o), missing::term(&[o, l], o - l)]
    })
}

/// BRAR — BR (意愿指标) = `Σₙ max(0, H − Cᵧ) / Σₙ max(0, Cᵧ − L) × 100`, `Cᵧ` = prior close.
/// The `max(0, …)` clamp is the 通达信 convention (a high below — or low above — the prior
/// close contributes nothing). Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub fn brar_br(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    brar(high.len(), n, origin, 1, |i, scale| br_terms(high, low, close, i, scale))
}

fn brar(len: usize, n: usize, origin: usize, start: usize, terms: impl Fn(usize, f64) -> [f64; 2]) -> Vec<f64> {
    let (up, down): (Vec<_>, Vec<_>) = (0..len).map(|i| terms(i, 1.0).into()).unzip();
    let (up, down) = (rolling_mean(&up, n, origin), rolling_mean(&down, n, origin));
    up.iter().zip(&down).enumerate().map(|(i, (&a, &b))| {
        if tiny_ratio(a, b) && n > 0 && i + 1 >= n && i + 1 - n >= start {
            return ratio_of_terms(i + 1 - n..=i, 100.0, |j| terms(j, 1.0));
        }
        let [a, b] = if a.is_finite() && b.is_finite() {
            [a, b]
        } else {
            wide_window_means(n, i, start, &terms)
        };
        sum_ratio(a, b, n) * 100.0
    }).collect()
}

/// Recover a pair of means in the same fitted price scale. Six weighted
/// terms of two prices each fit, as does an unweighted price difference.
#[cold]
#[inline(never)]
fn wide_window_means(n: usize, row: usize, start: usize, terms: impl Fn(usize, f64) -> [f64; 2]) -> [f64; 2] {
    if n == 0 || row + 1 < n || row + 1 - n < start {
        return [f64::NAN; 2];
    }
    let scale = crate::range::fit(n.saturating_mul(16));
    let rows = (row + 1 - n..=row).map(|i| terms(i, scale));
    let [up, down] = crate::accum::Csum::of_rows(rows);
    [up.mean(n as f64), down.mean(n as f64)]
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
    if len > n && n > 0 && len >= 3 && pv[1..].chunks(16).all(|block| {
        block.iter().fold(true, |zero, value| zero & (value.to_bits() == 0))
    }) {
        // No flat-close flow: the third sum is exactly zero, including at the
        // published checkpoints. The other two means supply the warm-up NaNs.
        states.compose(len, &[&a, &b], |end, out| kernels::sma_append_zero_state(out, n, origin, end, 1));
        for (i, (u, d)) in muv.iter_mut().zip(mdv).enumerate() {
            *u = vr_read([*u, d, 0.0], scale, n, i, close, volume);
        }
    } else {
        let mpv = kernels::sma_internal_pass(&pv, n, origin, &mut c);
        states.compose(len, &[&a, &b, &c], |_, _| {});
        for (i, ((u, d), p)) in muv.iter_mut().zip(mdv).zip(mpv).enumerate() {
            *u = vr_read([*u, d, p], scale, n, i, close, volume);
        }
    }
    muv
}

/// VR's numerator and denominator from the window means, the sums fitted into range
/// (the means times `n·`[`crate::range::fit`]`(2n)`: a sum and half another): no window
/// sum of finite volumes overflows there, and the ratio does not see the exact scaling.
#[inline(always)]
fn vr_scale(n: usize) -> f64 {
    n as f64 * crate::range::fit(n.saturating_mul(2))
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
    vr_read(means, vr_scale(n), n, row, close, volume)
}

#[inline(always)]
fn vr_read(means: [f64; 3], scale: f64, n: usize, row: usize, close: &[f64], volume: &[f64]) -> f64 {
    let (num, den) = vr_parts(means, scale);
    if tiny_ratio(num, den) && n > 0 && row >= n {
        vr_wide(close, volume, n, row)
    } else {
        num / den * 100.0
    }
}

#[cold]
fn vr_wide(close: &[f64], volume: &[f64], n: usize, row: usize) -> f64 {
    let total = |side| wide_average((row + 1 - n..=row).map(|i| {
        let v = vr_volumes::<false>(close, volume, i);
        Wide::of(v[side]).add(Wide::new(v[2], -1))
    }), 1);
    total(0).div(total(1)).mul(Wide::of(100.0)).value()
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
    super::wma_pass(&sum, w, origin, states)
}

/// 4-bar symmetric weighted MA, weights `[1, 2, 2, 1] / 6` (newest first); NaN until 3 prior
/// bars exist. The RVI numerator / denominator / signal smoother.
fn swma4(x: &[f64], bounded: bool, first_ready: usize) -> Vec<f64> {
    let rows = |i: usize| resume::swma4_rows(|j| x[j], i);
    let mut out = crate::range::compose_rows(x.len(), 3, |i| resume::swma4_mean(rows(i)));
    // During warm-up a NaN operand already determines the IEEE result. Only
    // later rows can need recovery from overflow on four finite operands.
    let first = first_ready.min(out.len());
    if !bounded && volas_core::missing::any_missing(&out[first..]) {
        crate::range::settle(&mut out, first, |i| resume::swma4_wide(rows(i)));
    }
    out
}

/// Relative Vigor Index = `SMAₙ(swma4(C − O)) / SMAₙ(swma4(H − L))`.
/// Source: Fidelity / MetaTrader — Relative Vigor Index.
pub fn relative_vigor(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    relative_vigor_pass(open, high, low, close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn relative_vigor_pass<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, states: &mut S) -> Vec<f64> {
    relative_vigor_pass_with(open, high, low, close, n, origin, false, states)
}

/// Batch pass whose original prices are inside the magnitude band when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_pass_with<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    let len = close.len();
    let differences = |left: &[f64], right: &[f64]| {
        let rows = left[..len].iter().zip(&right[..len]);
        if bounded { rows.map(|(&l, &r)| l - r).collect::<Vec<_>>() }
        else { rows.map(|(&l, &r)| missing::term(&[l, r], l - r)).collect() }
    };
    let co = differences(close, open);
    let hl = differences(high, low);
    let (mut a, mut b) = (states.child(), states.child());
    let num = kernels::sma_internal_pass(&swma4(&co, bounded, 3), n, origin, &mut a);
    let den = kernels::sma_internal_pass(&swma4(&hl, bounded, 3), n, origin, &mut b);
    states.compose(len, &[&a, &b], |_, _| {});
    if bounded {
        (0..len).map(|i| num[i] / den[i]).collect()
    } else {
        (0..len).map(|i| rvi_ratio([num[i], den[i]], [open, high, low, close], n, i)).collect()
    }
}

#[inline]
fn rvi_ratio([num, den]: [f64; 2], [open, high, low, close]: [&[f64]; 4], n: usize, row: usize) -> f64 {
    if num.is_finite() && den.is_finite() {
        return if tiny_ratio(num, den) && n > 0 && row + 1 >= n.saturating_add(3) {
            rvi_small([open, high, low, close], n, row)
        } else { num / den };
    }
    let [num, den] = wide_window_means(n, row, 3, |i, scale| {
        let diff = |l: f64, r: f64| missing::term(&[l, r], l * scale - r * scale);
        [resume::swma4_at(|j| diff(close[j], open[j]), i),
         resume::swma4_at(|j| diff(high[j], low[j]), i)]
    });
    num / den
}

#[cold]
fn rvi_small([open, high, low, close]: [&[f64]; 4], n: usize, row: usize) -> f64 {
    let sum = |left: &[f64], right: &[f64]| {
        let weights = [1.0, 2.0, 2.0, 1.0];
        let window = row + 1 - n..=row;
        wide_average(window.flat_map(|i| weights.into_iter().enumerate().map(move |(lag, weight)| {
            Wide::difference(left[i - lag], right[i - lag]).mul(Wide::of(weight))
        })), 1)
    };
    sum(close, open).div(sum(high, low)).value()
}

/// RVI signal line = `swma4(RVI)`. Source: Fidelity / MetaTrader — Relative Vigor Index.
pub fn relative_vigor_signal(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
) -> Vec<f64> {
    relative_vigor_signal_pass(open, high, low, close, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn relative_vigor_signal_pass<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, states: &mut S) -> Vec<f64> {
    relative_vigor_signal_pass_with(open, high, low, close, n, origin, false, states)
}

/// Batch pass with its original prices known bounded when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_signal_pass_with<S: crate::pass::StateSink>(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    let mut stage = states.child();
    let rvi = relative_vigor_pass_with(open, high, low, close, n, origin, bounded, &mut stage);
    states.compose(close.len(), &[&stage], |end, out| out.extend_from_slice(&rvi[end.saturating_sub(3)..end]));
    // The inner SMA starts no earlier than n+2, then the signal needs three
    // more rows. The quotient itself can exceed any bound on the source prices.
    swma4(&rvi, false, n.saturating_add(5))
}

/// DKX 多空线 = `WMA(MID, 20)`, `MID = (3·C + L + O + H) / 6`. The fixed 20-period linear
/// weights 20…1 are exactly TA-Lib WMA's. Source: 百度百科 / 东方财富 — 多空线 (DKX).
pub fn dkx(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize) -> Vec<f64> {
    dkx_pass(open, high, low, close, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dkx_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize, states: &mut S) -> Vec<f64> {
    let prices = |i: usize| resume::dkx_prices(open, high, low, close, i);
    let mid = crate::range::compose(close.len(), 0, false, |i| resume::dkx_mean(prices(i)), |i| resume::dkx_mid_wide(prices(i)));
    super::wma_pass(&mid, 20, origin, states)
}

/// MADKX = `SMA_m(DKX)`, the DKX signal line. Source: 百度百科 / 东方财富 — 多空线 (DKX).
pub fn dkx_ma(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize) -> Vec<f64> {
    dkx_ma_pass(open, high, low, close, m, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dkx_ma_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize, states: &mut S) -> Vec<f64> {
    let (mut a, mut b) = (states.child(), states.child());
    let line = dkx_pass(open, high, low, close, origin, &mut a);
    let values = kernels::sma_pass(&line, m, origin, &mut b);
    states.compose(close.len(), &[&a, &b], |end, out| out.extend_from_slice(&line[end.saturating_sub(m)..end]));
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
    use volas_core::missing::InputFact;
    let reads = |i: usize| [open[i], high[i], low[i], close[i], volume[i]];
    let w = if fact == Some(InputFact::WithinBand) {
        missing::map_terms(close.len(), 0, true, reads, |_, rows| resume::wvad_plain::<true>(rows))
    } else {
        let complete = matches!(fact, Some(InputFact::Bounded | InputFact::Finite));
        missing::map_terms_recover(close.len(), complete, reads, |_, rows @ [o, h, l, c, v]| {
            (resume::wvad_plain::<false>(rows), o + h + l + c + v)
        }, |i| resume::wvad_wide(reads(i)))
    };
    let mut out = kernels::sma_internal_pass(&w, n, origin, states);
    for x in &mut out { *x *= n as f64; }
    out
}

/// WAD Williams Accumulation/Distribution (威廉多空力度线), cumulative: on an up close
/// `+= C − min(prev C, L)`, on a down close `+= C − max(prev C, H)`, otherwise unchanged.
/// Distinct from TA-Lib's AD. Source: Larry Williams / Tulip Indicators — Williams A/D.
pub fn wad(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    wad_with(high, low, close, false)
}

/// WAD with all prices known bounded when `bounded` is true.
pub fn wad_with(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> Vec<f64> {
    wad_totals(high, low, close, bounded).0
}

/// WAD's batch pass and its total as of the last row ([`crate::range::totals`]).
fn wad_totals(high: &[f64], low: &[f64], close: &[f64], bounded: bool) -> (Vec<f64>, Total) {
    let n = close.len();
    let (high, low) = (&high[..n], &low[..n]);
    let step = |i: usize| wad_step(high[i], low[i], close[i], close[i - 1]);
    crate::range::totals(n, 0.0, bounded, step, |acc, i| {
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
    let n = close.len();
    if n == 0 {
        return None;
    }
    Some(wad_totals(high, low, close, false).1.state_with(&[close[n - 1]]))
}

/// Resume [`wad`] from `[wad_{from-1}, close_{from-1}]` over `[from, n)`, bit-identical to a
/// full recompute.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn wad_resume(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    from: usize,
    state: &[f64; 3],
    out: &mut Vec<f64>,
) -> Vec<f64> {
    let mut acc = Total::from_state(state);
    let mut prev = state[2];
    out.reserve(close.len().saturating_sub(from));
    for i in from..close.len() {
        wad_add(&mut acc, high[i], low[i], close[i], prev);
        out.push(acc.value());
        prev = close[i];
    }
    acc.state_with(&[prev])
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
    let (hh, ll) = match line {
        MikeLine::WeakR => (Vec::new(), super::llv(low, n)),
        MikeLine::WeakS => (super::hhv(high, n), Vec::new()),
        _ => kernels::rolling_max_min(high, low, n),
    };
    let both = |i| (hh[i], ll[i]);
    match line {
        MikeLine::WeakR => mike_level(high, low, close, complete, |i| (0.0, ll[i]), |t, h, l| mike_value(t, h, l, MikeLine::WeakR)),
        MikeLine::MidR => mike_level(high, low, close, complete, both, |t, h, l| mike_value(t, h, l, MikeLine::MidR)),
        MikeLine::StrongR => mike_strong(&hh, &ll, n),
        MikeLine::WeakS => mike_level(high, low, close, complete, |i| (hh[i], 0.0), |t, h, l| mike_value(t, h, l, MikeLine::WeakS)),
        MikeLine::MidS => mike_level(high, low, close, complete, both, |t, h, l| mike_value(t, h, l, MikeLine::MidS)),
        MikeLine::StrongS => mike_strong(&ll[..hh.len()], &hh, n),
    }
}

// Distinct formula closure types keep the selected line static even when LLVM
// outlines the iterator. Specialize admission once per column, outside its loop.
#[inline(always)]
fn mike_level(high: &[f64], low: &[f64], close: &[f64], complete: bool, extremes: impl Fn(usize) -> (f64, f64), value: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
    if complete { mike_rows::<true>(high, low, close, extremes, value) }
    else { mike_rows::<false>(high, low, close, extremes, value) }
}

// Every weak and middle line's coefficients sum to at most 3 (its typical price's
// three): formed fitted into range, finite prices give a finite line
// ([`crate::range::fitted_value`]).
#[inline(never)]
fn mike_rows<const COMPLETE: bool>(high: &[f64], low: &[f64], close: &[f64], extremes: impl Fn(usize) -> (f64, f64), value: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
    missing::map_terms(high.len(), 0, COMPLETE, |i| [high[i], low[i], close[i]], |i, [h, l, c]| {
        let (hi, lo) = extremes(i);
        crate::range::fitted_value::<4, 5>([h, l, c, hi, lo], |[h, l, c, hi, lo]| value((h + l + c) / 3.0, hi, lo))
    })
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
        crate::range::settle(&mut out, start, |i| crate::range::fitted_value::<3, 2>(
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
    let midpoint = |period| super::midprice(high, low, period);
    match line {
        IchimokuLine::Tenkan => midpoint(tenkan),
        IchimokuLine::Kijun => midpoint(kijun),
        IchimokuLine::SenkouA => {
            let (t, k) = (midpoint(tenkan), midpoint(kijun));
            let raw: Vec<f64> = (0..high.len()).map(|i| crate::range::midpoint(t[i], k[i])).collect();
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
}

/// Supertrend's batch/capture fold reads the ATR before it is rounded.
fn supertrend_fold(
    [h, l, c]: [&[f64]; 3], period: usize, mult: f64, mut emit: impl FnMut(usize, Supertrend),
) -> Option<(Supertrend, super::Atr)> {
    let mut prev: Option<Supertrend> = None;
    let atr = super::atr_fold(h, l, c, period, |i, atr| {
        let mid = crate::range::midpoint(h[i], l[i]);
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
    let mut out = vec![f64::NAN; close.len()];
    supertrend_fold([high, low, close], period, mult, |i, line| out[i] = line.value(want_direction));
    out
}

/// Capture the trailing bands, trend, last close and ATR continuation word.
pub fn supertrend_final_state(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
) -> Option<Vec<f64>> {
    let (line, atr) = supertrend_fold([high, low, close], period, mult, |_, _| {})?;
    let mut state = line.state().to_vec();
    state.push(atr.0);
    Some(state)
}

/// Resume Supertrend from its trailing bands and ATR continuation word.
#[allow(clippy::too_many_arguments)]
pub fn supertrend_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
    want_direction: bool, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let &[trend, upper, lower, close_prev, atr] = state else { return None };
    let mut line = Supertrend { trend, upper, lower, close: close_prev };
    let atr = super::atr_resume_project([high, low, close], period, from, &[atr], out, |row, atr| {
        let mid = crate::range::midpoint(high[row], low[row]);
        line = line.step(mid, atr, mult, close[row]);
        line.value(want_direction)
    })?;
    let mut state = line.state().to_vec();
    state.push(atr[0]);
    Some(state)
}


/// Scalar single-row twin of [`wad_resume`]: the cumulative Williams A/D at `row`
/// continued from `state = [wad_{row-1}, close_{row-1}]`, the state as of `row` written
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
    if row == 0 || state.len() != Total::WORDS + 1 || next.len() != state.len() || row >= close.len() {
        return None;
    }
    let mut acc = Total::from_state(state);
    wad_add(&mut acc, high[row], low[row], close[row], state[2]);
    acc.write_state(&[close[row]], next);
    Some(acc.value())
}

/// Advance Supertrend and the underlying ATR by one row.
#[allow(clippy::too_many_arguments)]
pub fn supertrend_resume_one(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
    want_direction: bool, row: usize, state: &[f64], next: &mut [f64],
) -> Option<f64> {
    let &[trend, upper, lower, close_prev, _] = state else { return None };
    if next.len() != 5 {
        return None;
    }
    let atr = super::atr_resume_at([high, low, close], period, row, &state[4..], &mut next[4..])?;
    let mid = crate::range::midpoint(high[row], low[row]);
    let line = Supertrend { trend, upper, lower, close: close_prev }.step(mid, atr, mult, close[row]);
    next[..4].copy_from_slice(&line.state());
    Some(line.value(want_direction))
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
            asi_resume(&open, &high, &low, &close, 3.0, from, st.as_slice().try_into().unwrap(), &mut tail);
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
