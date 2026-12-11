//! Group B indicators: convention-sensitive market
//! indicators. Each kernel pins ONE authoritative convention, cited inline and matched
//! bit-for-shape by the source-pinned oracle (`test/oracle_reference.py`). Sliding
//! accumulators publish their continuation states from the batch pass; recursive
//! members carry a `*_final_state` / `*_resume` pair like Group A.

use crate::{guard::Slide, missing};
use volas_numeric::ieee::ratio_operands_need_tail_recovery;
use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;
use crate::admission::{QuotientRecovery, admit_wide_rings, recovery_capacity};
use volas_core::materialization::AdmittedWorkspace;
use volas_numeric::scale::Total;
use crate::raw::kernels;

mod resume;
mod rvi;
mod levels;
mod swing;
mod squeeze;
mod channels;
pub use levels::*;
pub(crate) use swing::*;
pub(crate) use squeeze::*;
pub use resume::*;
pub use rvi::*;
pub use channels::*;
pub(crate) use channels::ichimoku_with_workspace;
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
#[allow(clippy::too_many_arguments)]
fn try_ratio_of_terms(
    sums: &mut Option<[SlidingWideSum; 2]>, period: usize, row: usize, scale: f64,
    workspace: Option<&AdmittedWorkspace>, live: u128, recovery_bytes: &mut u128, role: &'static str,
    terms: impl Fn(usize) -> [Wide; 2],
) -> volas_core::Result<f64> {
    if sums.is_none() {
        let (rings, bytes) = admit_wide_rings::<2>(period, workspace, live + *recovery_bytes, role)?;
        *recovery_bytes += bytes;
        *sums = Some(rings);
    }
    read_ratio(sums.as_mut().expect("admitted ratio rings"), row, scale, terms)
        .map_err(|_| volas_core::VolasError::Memory(format!("cannot reserve {role}")))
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
pub(crate) fn vortex_with_workspace(
    [high, low, close]: [&[f64]; 3], n: usize, plus: bool, origin: usize, complete: bool,
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let len = high.len();
    let (current, prior) = if plus { (high, low) } else { (low, high) };
    let mut terms = match workspace {
        Some(workspace) => workspace.alloc_vec(len, 0)?,
        None => volas_core::reserve_rows(len, "vortex terms")?,
    };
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
    let terms_live = terms.capacity() as u128 * size_of::<[f64; 2]>() as u128;
    let means = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(terms_live)), |sink| {
        Ok(kernels::sma_internal_pair(&terms, n, origin, 1, sink, |pair| pair))
    })?;
    if !normal_ratio_operands::<false>(&means, n) && !vortex_terms_in_range(&terms) {
        return vortex_settle(means, terms, [high, low, close], n, plus, workspace);
    }
    drop(terms);
    let means_live = means.capacity() as u128 * size_of::<[f64; 2]>() as u128;
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(means.len(), means_live)?,
        None => volas_core::reserve_rows(means.len(), "vortex output")?,
    };
    out.extend(means.into_iter().map(|[vm, tr]| sum_ratio::<false>(vm, tr, n)));
    Ok(out)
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
fn vortex_settle(
    means: Vec<[f64; 2]>, terms: Vec<[f64; 2]>, [high, low, close]: [&[f64]; 3], n: usize, plus: bool,
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    // A missing term makes its whole window missing. In a complete window
    // the same NaN can come from normalizing finite sum words past MAX.
    let base_live = (means.capacity() + terms.capacity()) as u128 * 16;
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(means.len(), base_live)?,
        None => volas_core::reserve_rows(means.len(), "vortex output")?,
    };
    let live = base_live + out.capacity() as u128 * 8;
    let mut last_missing = 0;
    let mut sums = None;
    let mut fitted = None;
    let mut recovery_bytes = 0u128;
    for (i, ([vm, tr], [movement, range])) in means.into_iter().zip(terms).enumerate() {
        if movement.is_nan() || range.is_nan() {
            last_missing = i;
        }
        let value = if n == 0 || i < n || i - n < last_missing {
            f64::NAN
        } else if !(vm.is_finite() && tr.is_finite()) {
            try_vortex_wide([high, low, close], i, n, plus, &mut fitted, workspace, live, &mut recovery_bytes)?
        } else if ratio_operands_need_tail_recovery(vm, tr) {
            try_ratio_of_terms(&mut sums, n, i, 1.0, workspace, live, &mut recovery_bytes, "vortex recovery", |j| {
                [vortex_movement(high, low, j, plus, 1.0), super::tr_scaled([high[j], low[j], close[j - 1]], 1.0)]
                    .map(Wide::of)
            })?
        } else {
            sum_ratio::<false>(vm, tr, n)
        };
        out.push(value);
    }
    Ok(out)
}

#[inline(always)]
fn vortex_movement(high: &[f64], low: &[f64], i: usize, plus: bool, scale: f64) -> f64 {
    let [a, b] = if plus { [high[i], low[i - 1]] } else { [low[i], high[i - 1]] };
    missing::term(&[a, b], (a * scale - b * scale).abs())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn try_vortex_wide(
    [high, low, close]: [&[f64]; 3], row: usize, n: usize, plus: bool,
    sums: &mut Option<[SlidingWideSum; 2]>, workspace: Option<&AdmittedWorkspace>,
    live: u128, recovery_bytes: &mut u128,
) -> volas_core::Result<f64> {
    let scale = volas_numeric::algebra::fit(n.saturating_mul(2));
    if sums.is_none() {
        let (rings, bytes) = admit_wide_rings::<2>(n, workspace, live + *recovery_bytes, "vortex recovery")?;
        *recovery_bytes += bytes;
        *sums = Some(rings);
    }
    let memory = |_| volas_core::VolasError::Memory("cannot reserve vortex recovery".into());
    let [vm, tr] = sums.as_mut().expect("admitted vortex rings");
    vm.try_step(row, |i| Wide::of(vortex_movement(high, low, i, plus, scale))).map_err(memory)?;
    tr.try_step(row, |i| Wide::of(super::tr_scaled([high[i], low[i], close[i - 1]], scale))).map_err(memory)?;
    let mean = |sum: &SlidingWideSum| {
        let (hi, lo, exact) = sum.finite_expansion().expect("compact input domain").csum_words();
        volas_numeric::exact::Csum::from_parts(hi, lo, exact).mean(n as f64)
    };
    Ok(sum_ratio::<false>(mean(vm), mean(tr), n))
}

/// BRAR — AR (人气指标) = `Σₙ(H − O) / Σₙ(O − L) × 100`. `H − O` and `O − L` are always ≥ 0.
/// Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub(crate) fn brar_ar_with_workspace(
    open: &[f64], high: &[f64], low: &[f64], n: usize, origin: usize, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[open, high, low]) { return Ok(Vec::new()); }
    brar_with_workspace::<false>(high.len(), n, origin, workspace, |i| [high[i], low[i], open[i]])
}

/// BRAR — BR (意愿指标) = `Σₙ max(0, H − Cᵧ) / Σₙ max(0, Cᵧ − L) × 100`, `Cᵧ` = prior close.
/// The `max(0, …)` clamp is the 通达信 convention (a high below — or low above — the prior
/// close contributes nothing). Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub(crate) fn brar_br_with_workspace(
    high: &[f64], low: &[f64], close: &[f64], n: usize, origin: usize, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    brar_with_workspace::<true>(high.len(), n, origin, workspace, |i| [high[i], low[i], close[i - 1]])
}

fn brar_with_workspace<const CLAMP: bool>(
    len: usize, n: usize, origin: usize, workspace: Option<&AdmittedWorkspace>, prices: impl Fn(usize) -> [f64; 3],
) -> volas_core::Result<Vec<f64>> {
    let start = usize::from(CLAMP);
    let mut inputs = match workspace {
        Some(workspace) => workspace.alloc_vec(len, 0)?,
        None => volas_core::reserve_rows(len, "brar inputs")?,
    };
    inputs.extend((0..len).map(|i| {
        if i < start { return [f64::NAN; 2]; }
        let [high, low, base] = prices(i);
        let clamp = |x: f64| if CLAMP { x.max(0.0) } else { x };
        [missing::term(&[high, base], clamp(high - base)), missing::term(&[base, low], clamp(base - low))]
    }));
    let inputs_live = inputs.capacity() as u128 * size_of::<[f64; 2]>() as u128;
    let means = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(inputs_live)), |sink| {
        Ok(kernels::sma_internal_pair(&inputs, n, origin, start, sink, |pair| pair))
    })?;
    drop(inputs);
    if normal_ratio_operands::<true>(&means, start.saturating_add(n.saturating_sub(1))) {
        let means_live = means.capacity() as u128 * size_of::<[f64; 2]>() as u128;
        let mut out = match workspace {
            Some(workspace) => workspace.alloc_vec(means.len(), means_live)?,
            None => volas_core::reserve_rows(means.len(), "brar output")?,
        };
        out.extend(means.into_iter().map(|[a, b]| sum_ratio::<false>(a, b, n) * 100.0));
        return Ok(out);
    }
    brar_settle::<CLAMP>(means, n, workspace, prices)
}

#[cold]
#[inline(never)]
fn brar_settle<const CLAMP: bool>(
    means: Vec<[f64; 2]>, n: usize, workspace: Option<&AdmittedWorkspace>, prices: impl Fn(usize) -> [f64; 3],
) -> volas_core::Result<Vec<f64>> {
    let start = usize::from(CLAMP);
    let means_live = means.capacity() as u128 * 16;
    let mut out = match workspace {
        Some(workspace) => workspace.alloc_vec(means.len(), means_live)?,
        None => volas_core::reserve_rows(means.len(), "brar output")?,
    };
    let live = means_live + out.capacity() as u128 * 8;
    let mut sums = None;
    let mut recovery_bytes = 0u128;
    for (i, [a, b]) in means.into_iter().enumerate() {
        let value = if a.is_finite() && b.is_finite() && !ratio_operands_need_tail_recovery(a, b) {
            sum_ratio::<true>(a, b, n)
        } else if n == 0 || i + 1 < n || i + 1 - n < start {
            f64::NAN
        } else {
            // Form the differences before any fitting can erase their tiny
            // remainder, and retain their exponents through the two sums.
            try_ratio_of_terms(&mut sums, n, i, 100.0, workspace, live, &mut recovery_bytes, "brar recovery", |j| {
                let [high, low, base] = prices(j);
                let delta = |a, b| {
                    if missing::is_nan(a) || missing::is_nan(b) {
                        Wide::of(f64::NAN)
                    } else if CLAMP && a < b {
                        Wide::of(0.0)
                    } else {
                        Wide::difference(a, b)
                    }
                };
                [delta(high, base), delta(base, low)]
            })?
        };
        out.push(value);
    }
    Ok(out)
}

/// VR 成交量比率 = `(UVS + ½·PVS) / (DVS + ½·PVS) × 100` over `n` bars, where UVS / DVS / PVS
/// are the summed volumes of up- / down- / flat-close days (vs the prior close).
/// Source: MBA智库 — 成交量比率 (VR).
#[cfg(test)]
pub fn vr(close: &[f64], volume: &[f64], n: usize, origin: usize) -> Vec<f64> {
    vr_pass(close, volume, n, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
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
            if let Some(rings) = &wide {
                *recovery_bytes = rings.iter().map(|ring| ring.storage_bytes() as u128).sum();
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
        *sums = Some(admit_wide_rings::<2>(n, workspace, live, "volume ratio recovery")?.0);
    }
    read_ratio(sums.as_mut().expect("admitted ratio rings"), row, 100.0, |i| {
        let [up, down, flat] = vr_volumes::<false>(close, volume, i);
        let half = Wide::new(flat, -1);
        [Wide::of(up) + half, Wide::of(down) + half]
    }).map_err(|_| memory())
}

/// Coppock Curve = `WMA_w(ROC_long + ROC_short)`, `ROC_p = (C / C₋ₚ − 1) × 100`.
/// Source: StockCharts ChartSchool / Wikipedia — Coppock Curve.
#[cfg(test)]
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
#[cfg(test)]
pub fn dkx(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize) -> Vec<f64> {
    dkx_pass(open, high, low, close, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
pub fn dkx_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], origin: usize, states: &mut S) -> Vec<f64> {
    dkx_series([open, high, low, close], None, origin, states)
}

/// MADKX = `SMA_m(DKX)`, the DKX signal line. Source: 百度百科 / 东方财富 — 多空线 (DKX).
#[cfg(test)]
pub fn dkx_ma(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize) -> Vec<f64> {
    dkx_ma_pass(open, high, low, close, m, origin, &mut ())
}

/// Batch computation with terminal-state publication.
#[cfg(test)]
pub fn dkx_ma_pass<S: crate::pass::StateSink>(open: &[f64], high: &[f64], low: &[f64], close: &[f64], m: usize, origin: usize, states: &mut S) -> Vec<f64> {
    dkx_series([open, high, low, close], Some(m), origin, states)
}

#[cfg(test)]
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
    operator.series(rows, |slot, row| [open, high, low, close][slot].get(row).copied(), states)
}

/// The output column; the finite projection holds its working state inline.
#[cfg(test)]
#[allow(dead_code)]
pub fn dkx_workset(rows: usize, _ma: Option<usize>, _capture: bool) -> crate::raw::KernelWorkset {
    crate::raw::KernelWorkset::values(rows)
}

/// WVAD 威廉变异离散量 = `Σₙ( (C − O) / (H − L) · V )`, a bar without range adding 0 (AD's
/// convention, not 0/0). Source: 通达信 / MBA智库 — WVAD.
#[cfg(test)]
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
    let workspace = states.workspace();
    let resident = states.resident_bytes();
    let w = if fact == Some(InputFact::WithinBand) {
        match missing::map_terms_in(
            len, 0, true, workspace.as_ref(), resident,
            |i| [open[i], high[i], low[i], close[i], volume[i]],
            |_, rows| resume::wvad_plain::<true>(rows),
        ) {
            Ok(flows) => flows,
            Err(err) => {
                states.allocation_failed(err);
                return Vec::new();
            }
        }
    } else {
        match wvad_flows(open, high, low, close, volume, workspace.as_ref(), resident) {
            Ok((flows, _)) => flows,
            Err(err) => {
                states.allocation_failed(err);
                return Vec::new();
            }
        }
    };
    states.with_resident(w.capacity() as u128 * 8, |states| {
        super::math_ops::sum_pass_with_finiteness(&w, n, origin, states).0
    })
}

/// Write the ordinary flows, then check suspicious outputs against their volume.
#[inline(never)]
fn wvad_flows(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    workspace: Option<&volas_core::materialization::AdmittedWorkspace>,
    resident: u128,
) -> volas_core::Result<(Vec<f64>, bool)> {
    let len = close.len();
    let mut flows = match workspace {
        Some(ws) => ws.alloc_vec(len, resident)?,
        None => volas_core::reserve_rows(len, "wvad flows")?,
    };
    flows.extend(
        close.iter().zip(&open[..len]).zip(&high[..len]).zip(&low[..len]).zip(&volume[..len])
            .map(|((((&c, &o), &h), &l), &v)| resume::wvad_plain::<true>([o, h, l, c, v])),
    );
    let live = resident.saturating_add(flows.capacity() as u128 * 8);
    let err = std::cell::RefCell::new(None);
    let bounded = volas_numeric::algebra::repair_ratio_products::<true>(&mut flows, 0, f64::MAX, |i, value| {
        if err.borrow().is_some() {
            return value;
        }
        if volas_numeric::algebra::ratio_product_needs_repair(value, volume[i]) {
            match resume::wvad_term([open, high, low, close, volume], i, workspace, live) {
                Ok(repaired) => repaired,
                Err(e) => {
                    *err.borrow_mut() = Some(e);
                    f64::NAN
                }
            }
        } else {
            value
        }
    });
    if let Some(err) = err.into_inner() {
        return Err(err);
    }
    Ok((flows, bounded))
}

/// WAD Williams Accumulation/Distribution (威廉多空力度线), cumulative: on an up close
/// `+= C − min(prev C, L)`, on a down close `+= C − max(prev C, H)`, otherwise unchanged.
/// Distinct from TA-Lib's AD. Source: Larry Williams / Tulip Indicators — Williams A/D.
#[cfg(test)]
pub fn wad(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    wad_with(high, low, close, false)
}

/// WAD with all prices known bounded when `bounded` is true.
#[cfg(test)]
pub fn wad_with(high: &[f64], low: &[f64], close: &[f64], _bounded: bool) -> Vec<f64> {
    if !crate::missing::same_len(&[high, low, close]) { return Vec::new(); }
    let n = close.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 { return out; }
    let mut acc = Total::of(0.0);
    out.push(0.0);
    for i in 1..n {
        wad_add(&mut acc, high[i], low[i], close[i], close[i - 1]);
        out.push(acc.value());
    }
    out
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
pub(crate) fn wad_add(acc: &mut Total, h: f64, l: f64, c: f64, prev_c: f64) {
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

/// Supertrend (TradingView): `hl2 ± mult·ATR` bands tightened into a trailing line.
/// With `want_direction`, emit the `+1` or `−1` trend.
#[cfg(test)]
pub fn supertrend(
    high: &[f64], low: &[f64], close: &[f64], period: usize, mult: f64, want_direction: bool,
) -> Vec<f64> {
    super::VolatilityCodec::supertrend(period, mult, want_direction)
        .pass([high, low, close], false, &mut ())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod wvad_admission_tests {
    use super::resume;
    use volas_core::{MaterializationPlan, MemoryBudget, VolasError};

    #[test]
    fn wvad_wide_respects_admitted_workspace() {
        let mut plan = MaterializationPlan::new("zero workspace", 1);
        let slot = plan.push_workspace(0, 0);
        let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
        let tight = admitted.workspace(slot).unwrap();
        admitted.finish();
        let err = resume::wvad_wide([-1e308, 1e308, 0.0, 1e308, 1e308], Some(&tight), 0);
        assert!(
            matches!(err, Err(VolasError::Memory(_))),
            "expected Memory error for wvad_wide under zero workspace, got {err:?}"
        );
        let ok = resume::wvad_wide([-1e308, 1e308, 0.0, 1e308, 1.0], None, 0).unwrap();
        assert_eq!(ok, 2.0);
    }
}

mod smi;

#[cfg(test)]
pub use smi::*;
