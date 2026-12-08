//! Group B indicators: convention-sensitive market
//! indicators. Each kernel pins ONE authoritative convention, cited inline and matched
//! bit-for-shape by the source-pinned oracle (`test/oracle_reference.py`). Sliding
//! accumulators publish their continuation states from the batch pass; recursive
//! members carry a `*_final_state` / `*_resume` pair like Group A.

use crate::{guard::Slide, missing};
use volas_numeric::ieee::ratio_operands_need_tail_recovery;
use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;
use crate::window::scratch::{QuotientRecovery, recovery_capacity};
use volas_core::materialization::AdmittedWorkspace;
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
    let [a, b] = fit_ratio_inputs([a, b], n, f64::MIN_POSITIVE);
    if PERCENT { volas_numeric::algebra::ratio_product(a, b, 100.0) } else { a / b }
}

/// Avoid reducing the precision of a shared-unit ratio before reading it.
#[inline(always)]
fn fit_ratio_inputs<const N: usize>(inputs: [f64; N], scale: f64, extra: f64) -> [f64; N] {
    let fitted = inputs.map(|x| x * scale);
    if fitted.into_iter().zip(inputs).any(|(x, source)| source != 0.0 && x.abs() <= extra) {
        lift_ratio_inputs(inputs, scale)
    } else {
        fitted
    }
}

#[cold]
#[inline(never)]
fn lift_ratio_inputs<const N: usize>(inputs: [f64; N], scale: f64) -> [f64; N] {
    use volas_numeric::ieee::{shift, unbiased_exponent};
    let highest = inputs.into_iter().filter_map(unbiased_exponent).max().unwrap_or(0);
    let lift = (1021 - highest).clamp(0, 100);
    if lift == 0 {
        inputs
    } else {
        inputs.map(|x| shift(x, lift) * scale)
    }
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
    let rings = sums.get_or_insert_with(|| std::array::from_fn(|_| SlidingWideSum::new(period)));
    read_ratio(rings, row, scale, terms).expect("unbudgeted ratio recovery")
}

fn read_ratio(
    [a, b]: &mut [SlidingWideSum; 2], row: usize, scale: f64,
    terms: impl Fn(usize) -> [Wide; 2],
) -> Result<f64, volas_numeric::window::WideWindowError> {
    a.try_step(row, |i| terms(i)[0])?;
    b.try_step(row, |i| terms(i)[1])?;
    Ok(((a.total() / b.total()) * Wide::of(scale)).value())
}

/// Vortex Indicator (+VI / −VI): `+VM = |high − prev low|`, `−VM = |low − prev high|`;
/// `+VI = Σₙ(+VM) / Σₙ(TR)`, `−VI = Σₙ(−VM) / Σₙ(TR)`. `plus` selects the +VI line.
/// Source: StockCharts ChartSchool / Wikipedia — Vortex Indicator.
pub fn vortex(high: &[f64], low: &[f64], close: &[f64], n: usize, plus: bool, origin: usize) -> Vec<f64> {
    vortex_with([high, low, close], n, plus, origin, false)
}

/// Vortex from prices with an optional proof that inputs are finite.
pub fn vortex_with([high, low, close]: [&[f64]; 3], n: usize, plus: bool, origin: usize, complete: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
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
    if !crate::missing::same_len(&[open, high, low]) { return Vec::new(); }
    brar::<false>(high.len(), n, origin, |i| [high[i], low[i], open[i]])
}

/// BRAR — BR (意愿指标) = `Σₙ max(0, H − Cᵧ) / Σₙ max(0, Cᵧ − L) × 100`, `Cᵧ` = prior close.
/// The `max(0, …)` clamp is the 通达信 convention (a high below — or low above — the prior
/// close contributes nothing). Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub fn brar_br(high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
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
    let rows = close.len();
    let Some(slide) = Slide::<1>::for_unshifted::<S>(origin, rows).filter(|_| n > 0) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    let mut previous = [0.0; VR_STATE_WORDS];
    for stage in previous.chunks_exact_mut(kernels::SMA_STATE) { slide.write_state(stage); }
    let mut wide = None;
    let workspace = states.workspace();
    crate::raw::working_set::try_row_pass_with_recovery(
        rows, states, &mut previous, &mut [0.0; VR_STATE_WORDS], 0,
        |row, prev, next, live, recovery_bytes| {
            let result = if complete {
                resume::vr_row::<true>(close, volume, n, row, prev, next, &mut wide, workspace.as_ref(), live)
            } else {
                resume::vr_row::<false>(close, volume, n, row, prev, next, &mut wide, workspace.as_ref(), live)
            }?;
            if wide.is_some() {
                *recovery_bytes = 2 * SlidingWideSum::compact_storage(n).expect("admitted ring size") as u128;
            }
            Ok(result)
        },
    )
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
    let [u, d, p] = fit_ratio_inputs([u, d, p], scale, 2.0 * f64::MIN_POSITIVE);
    if p != 0.0 && (p * 0.5).abs() <= f64::MIN_POSITIVE {
        // Restore common headroom for the flat-volume half term.
        let u = Wide::of(u);
        let d = Wide::of(d);
        let half = Wide::new(p, -1);
        let (num, den) = (u + half, d + half);
        let power = num.exponent().unwrap_or(0).max(den.exponent().unwrap_or(0)).min(0);
        return (num.at(power), den.at(power));
    }
    (u + 0.5 * p, d + 0.5 * p)
}

/// VR `(UVS + ½·PVS) / (DVS + ½·PVS) × 100` from the window means of the up / down /
/// flat volumes (each sum is its mean times `n`), the one owner for the full
/// computation and the step.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn vr_of(
    means: [f64; 3], n: usize, row: usize, close: &[f64], volume: &[f64], wide: &mut Option<[SlidingWideSum; 2]>,
    workspace: Option<&AdmittedWorkspace>, live: u128,
) -> volas_core::Result<f64> {
    let (num, den) = vr_parts(means, vr_scale(n));
    if (ratio_operands_need_tail_recovery(num, den) || !num.is_finite() || !den.is_finite()) && n > 0 && row >= n {
        vr_wide(close, volume, n, row, wide, workspace, live)
    } else {
        Ok(volas_numeric::algebra::ratio_product(num, den, 100.0))
    }
}

#[cold]
fn vr_wide(
    close: &[f64], volume: &[f64], n: usize, row: usize, sums: &mut Option<[SlidingWideSum; 2]>,
    workspace: Option<&AdmittedWorkspace>, live: u128,
) -> volas_core::Result<f64> {
    let memory = || volas_core::VolasError::Memory("cannot reserve volume ratio recovery".into());
    if sums.is_none() {
        // A sum of two binary64 volumes, one halved, remains in the compact domain.
        let bytes = SlidingWideSum::compact_storage(n).ok_or_else(memory)?;
        recovery_capacity(workspace, live + 2 * bytes as u128, n, "volume ratio recovery")?;
        let ring = || SlidingWideSum::try_new(n, bytes).map_err(|_| memory());
        *sums = Some([ring()?, ring()?]);
    }
    read_ratio(sums.as_mut().expect("admitted ratio rings"), row, 100.0, |i| {
        let [up, down, flat] = vr_volumes::<false>(close, volume, i);
        let half = Wide::new(flat, -1);
        [Wide::of(up) + half, Wide::of(down) + half]
    }).map_err(|_| memory())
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
pub fn coppock_pass_with<S: crate::pass::StateSink>(close: &[f64], w: usize, roc_long: usize, roc_short: usize, _origin: usize, complete: bool, states: &mut S) -> Vec<f64> {
    let rows = close.len();
    if w == 0 { return states.output(rows, f64::NAN).unwrap_or_default(); }
    let mut recovery = None;
    let workspace = states.workspace();
    crate::raw::working_set::try_row_pass_with_recovery(
        rows, states, &mut [0.0; COPPOCK_STATE_WORDS], &mut [0.0; COPPOCK_STATE_WORDS], 0,
        |row, prev, next, resident, recovery_bytes| {
            let result = if complete {
                resume::coppock_row::<true>(close, w, [roc_long, roc_short], row, prev, next, &mut recovery, workspace.as_ref(), resident)
            } else {
                resume::coppock_row::<false>(close, w, [roc_long, roc_short], row, prev, next, &mut recovery, workspace.as_ref(), resident)
            }?;
            *recovery_bytes = recovery.as_ref().map_or(0, |value| value.sum.resident_bytes());
            Ok(result)
        },
    )
}

#[cold]
#[inline(never)]
fn coppock_recover(
    close: &[f64], w: usize, lags: [usize; 2], row: usize,
    recovery: &mut Option<QuotientRecovery<true>>, workspace: Option<&AdmittedWorkspace>, live: u128,
) -> volas_core::Result<f64> {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::WideSum;

    let limit = recovery_capacity(workspace, live, w, "weighted change recovery")?;
    let memory = |_| volas_core::VolasError::Memory("cannot reserve weighted change recovery".into());
    let recovery = recovery.get_or_insert_with(|| QuotientRecovery::new(w));
    recovery.budget.set_limit(limit).map_err(memory)?;
    recovery.sum.try_step_in(row, &recovery.budget, |bar| {
        let mut terms = QuotientSum::default();
        let one = Wide::of(1.0);
        for lag in lags {
            let (current, prior) = (close[bar], close[bar - lag]);
            let value = missing::term(&[current, prior], super::momentum::unguarded_roc_value(current, prior));
            if value.is_infinite() && prior != 0.0 {
                terms.try_add_weighted_ratio_in(Wide::of(current), Wide::of(prior), Wide::of(100.0), &recovery.budget)?;
                terms.try_add_weighted_ratio_in(Wide::of(-100.0), one, one, &recovery.budget)?;
            } else if value.is_finite() {
                terms.try_add_weighted_ratio_in(Wide::of(value), one, one, &recovery.budget)?;
            } else {
                return Ok(None);
            }
        }
        Ok(Some(terms))
    }).map_err(memory)?;
    let w = w as f64;
    Ok(recovery.sum.try_divided_by_in(&WideSum::of(w * (w + 1.0) * 0.5), &recovery.budget)
        .map_err(memory)?.unwrap_or(f64::NAN))
}

/// DKX 多空线 = `WMA(MID, 20)`, `MID = (3·C + L + O + H) / 6`. The fixed 20-period linear
/// weights 20…1 are exactly TA-Lib WMA's. Source: 百度百科 / 东方财富 — 多空线 (DKX).
pub fn dkx(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize) -> Vec<f64> {
    dkx_pass(open, high, low, close, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dkx_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize, states: &mut S) -> Vec<f64> {
    dkx_series([open, high, low, close], None, origin, states)
}

/// MADKX = `SMA_m(DKX)`, the DKX signal line. Source: 百度百科 / 东方财富 — 多空线 (DKX).
pub fn dkx_ma(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize) -> Vec<f64> {
    dkx_ma_pass(open, high, low, close, m, origin, &mut ())
}

/// Batch computation with terminal-state publication.
pub fn dkx_ma_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize, states: &mut S) -> Vec<f64> {
    dkx_series([open, high, low, close], Some(m), origin, states)
}

fn dkx_series<S: crate::pass::StateSink>(
    [open, high, low, close]: [&[f64]; 4], ma: Option<usize>, _origin: usize,
    states: &mut S,
) -> Vec<f64> {
    if !crate::missing::same_len(&[open, high, low, close]) { return Vec::new(); }
    let rows = close.len();
    if ma.is_some_and(|p| p == 0 || p > rows) {
        return states.output(rows, f64::NAN).unwrap_or_default();
    }
    let Some(operator) = super::FiniteComposition::dkx(ma) else {
        return states.output(rows, f64::NAN).unwrap_or_default();
    };
    operator.series(rows, |slot, row| [close, low, open, high][slot].get(row).copied(), states)
}

/// The output column; the finite projection holds its working state inline.
#[doc(hidden)]
pub fn dkx_workset(rows: usize, _ma: Option<usize>, _capture: bool) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::values(rows)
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
    if !crate::missing::same_len(&[open, high, low, close, volume]) { return Vec::new(); }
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
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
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
    if !crate::missing::same_len(&[high, low, close]) { return None; }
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
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let start = n.saturating_sub(1).min(high.len());
    let complete = complete && (1..=high.len()).contains(&n);
    let (hh, ll) = match line {
        MikeLine::WeakR => (Vec::new(), super::llv(low, n)),
        MikeLine::WeakS => (super::hhv(high, n), Vec::new()),
        _ => kernels::rolling_max_min(high, low, n),
    };
    let both = |i| [hh[i], ll[i]];
    match line {
        MikeLine::WeakR => mike_level([high, low, close], start, complete, |i| [0.0, ll[i]], [2., 2., 2., 0., -3.], line),
        MikeLine::MidR => mike_level([high, low, close], start, complete, both, [1., 1., 1., 3., -3.], line),
        MikeLine::StrongR => mike_strong(&hh, &ll, n),
        MikeLine::WeakS => mike_level([high, low, close], start, complete, |i| [hh[i], 0.0], [2., 2., 2., -3., 0.], line),
        MikeLine::MidS => mike_level([high, low, close], start, complete, both, [1., 1., 1., -3., 3.], line),
        MikeLine::StrongS => mike_strong(&ll[..hh.len()], &hh, n),
    }
}

fn mike_level(
    [high, low, close]: [&[f64]; 3], start: usize, complete: bool,
    extremes: impl Fn(usize) -> [f64; 2], weights: [f64; 5], line: MikeLine,
) -> Vec<f64> {
    volas_numeric::algebra::compose_rows(high.len(), start, |i| {
        let [a, b] = extremes(i);
        let values = [high[i], low[i], close[i], a, b];
        if values.iter().all(|&value| value == 0.0) {
            let typical = (values[0] + values[1] + values[2]) / 3.0;
            return match line {
                MikeLine::WeakR => typical + (typical - b),
                MikeLine::MidR => typical + (a - b),
                MikeLine::WeakS => typical - (a - typical),
                MikeLine::MidS => typical - (a - b),
                MikeLine::StrongR | MikeLine::StrongS => unreachable!(),
            };
        }
        super::trend::finite_linear::project_with(values.into_iter().zip(weights), 3.0, complete)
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
        volas_numeric::algebra::settle(&mut out, start, |i| volas_numeric::algebra::fitted_value::<3, 2>(
            [first[i], second[i]], |[a, b]| mike_strong_value(a, b)));
    }
    out
}

#[inline(always)]
fn mike_strong_value(a: f64, b: f64) -> f64 {
    2.0 * a - b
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
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let midpoint = |period| super::midprice(high, low, period);
    match line {
        IchimokuLine::Tenkan => midpoint(tenkan),
        IchimokuLine::Kijun => midpoint(kijun),
        IchimokuLine::SenkouA => {
            let (mut th, tl) = kernels::rolling_max_min(high, low, tenkan);
            let (kh, kl) = kernels::rolling_max_min(high, low, kijun);
            for (i, high) in th.iter_mut().enumerate() {
                *high = volas_numeric::algebra::mean_of_four_extrema([*high, tl[i], kh[i], kl[i]]);
            }
            shift_forward(&th, kijun)
        }
        IchimokuLine::SenkouB => shift_forward(&midpoint(senkou_b), kijun),
        IchimokuLine::Chikou => missing::map_terms(close.len(), 0, complete, |i| [close[i]], |_, [c]| c),
    }
}

/// Supertrend (TradingView): `hl2 ± mult·ATR` bands tightened into a trailing line.
/// With `want_direction`, emit the `+1` or `−1` trend.
pub fn supertrend(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64, want_direction: bool,
) -> Vec<f64> {
    super::VolatilityCodec::supertrend(period, mult, want_direction)
        .pass([high, low, close], false, &mut ())
}

/// Capture the trailing bands, trend, last close and ATR continuation word.
pub fn supertrend_final_state(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
) -> Option<Vec<f64>> {
    super::VolatilityCodec::supertrend(period, mult, false).raw_state([high, low, close])
}

/// Resume Supertrend from its trailing bands and ATR continuation word.
#[allow(clippy::too_many_arguments)]
pub fn supertrend_resume(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64,
    want_direction: bool, from: usize, state: &[f64], out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    super::VolatilityCodec::supertrend(period, mult, want_direction)
        .raw_resume([high, low, close], from, state, out)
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
    if !crate::missing::same_len(&[high, low, close]) { return None; }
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
    super::VolatilityCodec::supertrend(period, mult, want_direction)
        .raw_step([high, low, close], row, state, next)
}

#[doc(hidden)]
pub fn wad_state_admits(state: &[f64]) -> bool {
    wad_decode::<true>(state).is_some()
}
#[doc(hidden)]
pub fn supertrend_state_admits(state: &[f64]) -> bool {
    super::VolatilityCodec::supertrend(1, 0.0, false).decode::<true>(state, 0.0).is_some()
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
            let typical = 5.0;
            let (hi, lo) = (high[0], low[0]);
            let scalar = match line {
                MikeLine::WeakR => 2.0 * typical - lo,
                MikeLine::MidR => typical + hi - lo,
                MikeLine::StrongR => mike_strong_value(hi, lo),
                MikeLine::WeakS => 2.0 * typical - hi,
                MikeLine::MidS => typical - hi + lo,
                MikeLine::StrongS => mike_strong_value(lo, hi),
            };
            assert_eq!(scalar, expected);
            assert_eq!(mike(&high, &low, &close, 1, line), [expected]);
        }
    }
}

mod smi;
pub use smi::*;
