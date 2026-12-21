//! Market indicators with explicit price, volume and lookback conventions.
//! Raw functions own their per-row arithmetic. Typed indicator codecs retain
//! the operands and accumulator words needed by their next step.

use crate::{guard::Slide, missing};
use volas_numeric::ieee::ratio_operands_need_tail_recovery;
use volas_numeric::wide::Wide;
use volas_numeric::window::SlidingWideSum;
use crate::buf::admit_wide_rings;
use volas_numeric::SpillBudget;
use volas_numeric::window::SlidingQuotientSum;
use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_numeric::scale::Total;
use crate::raw::kernels;

mod resume;
mod rvi;
mod levels;
mod swing;
pub(crate) mod squeeze;
mod channels;
pub use levels::*;
pub(crate) use swing::*;
pub(crate) use squeeze::*;
pub use resume::*;
pub use rvi::*;
pub use channels::*;
pub(crate) use channels::ichimoku_in;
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
fn try_ratio_of_terms<'a>(
    sums: &mut Option<[SlidingWideSum<'a>; 2]>, period: usize, row: usize, scale: f64,
    spill: &'a SpillBudget, res: &MemoryReservation, role: &'static str,
    terms: impl Fn(usize) -> [Wide; 2],
) -> volas_core::Result<f64> {
    if sums.is_none() {
        *sums = Some(admit_wide_rings::<2>(period, spill, res, role)?);
    }
    read_ratio(sums.as_mut().expect("admitted ratio rings"), row, scale, terms)
        .map_err(|_| res.spill_refusal_error(role))
}

fn read_ratio(
    [a, b]: &mut [SlidingWideSum<'_>; 2], row: usize, scale: f64,
    terms: impl Fn(usize) -> [Wide; 2],
) -> Result<f64, volas_numeric::window::WideWindowError> {
    a.try_step(row, |i| terms(i)[0])?;
    b.try_step(row, |i| terms(i)[1])?;
    Ok(((a.total() / b.total()) * Wide::of(scale)).value())
}

/// Vortex Indicator (+VI / −VI): `+VM = |high − prev low|`, `−VM = |low − prev high|`;
/// `+VI = Σₙ(+VM) / Σₙ(TR)`, `−VI = Σₙ(−VM) / Σₙ(TR)`. `plus` selects the +VI line.
/// Source: StockCharts ChartSchool / Wikipedia — Vortex Indicator.
pub(crate) fn vortex_in(
    [high, low, close]: [&[f64]; 3], n: usize, plus: bool, complete: bool, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let len = high.len();
    let (current, prior) = if plus { (high, low) } else { (low, high) };
    let mut terms = try_alloc_exact_vec::<[f64; 2]>(len, res, "vortex terms")?;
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
    let means = kernels::sma_internal_pair(&terms, n, 1, res, |pair| pair)?;
    if !normal_ratio_operands::<false>(&means, n) && !vortex_terms_in_range(&terms) {
        return vortex_settle(means, terms, [high, low, close], n, plus, res);
    }
    crate::buf::drop_vec(terms, res);
    let mut out = try_alloc_exact_vec::<f64>(means.len(), res, "vortex")?;
    let means_bytes = crate::buf::exact_array_bytes::<[f64; 2]>(means.capacity());
    for [vm, tr] in means {
        out.push(sum_ratio::<false>(vm, tr, n));
    }
    res.shrink(means_bytes);
    Ok(out)
}

#[cold]
#[inline(never)]
fn vortex_terms_in_range(terms: &[[f64; 2]]) -> bool {
    volas_numeric::ieee::within(terms[1..].as_flattened(), -900, 900)
}

#[cold]
#[inline(never)]
fn vortex_settle(
    means: Vec<[f64; 2]>, terms: Vec<[f64; 2]>, [high, low, close]: [&[f64]; 3], n: usize, plus: bool, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    let mut out = try_alloc_exact_vec::<f64>(means.len(), res, "vortex")?;
    let spill = crate::buf::dynamic_spill(res, "vortex recovery")?;
    let mut last_missing = 0;
    let mut sums = None;
    let mut fitted = None;
    let scratch_bytes = crate::buf::exact_array_bytes::<[f64; 2]>(means.capacity())
        .saturating_add(crate::buf::exact_array_bytes::<[f64; 2]>(terms.capacity()));
    for (i, ([vm, tr], [movement, range])) in means.into_iter().zip(terms).enumerate() {
        if movement.is_nan() || range.is_nan() {
            last_missing = i;
        }
        let value = if n == 0 || i < n || i - n < last_missing {
            f64::NAN
        } else if !(vm.is_finite() && tr.is_finite()) {
            try_vortex_wide([high, low, close], i, n, plus, &mut fitted, &spill, res)?
        } else if ratio_operands_need_tail_recovery(vm, tr) {
            try_ratio_of_terms(&mut sums, n, i, 1.0, &spill, res, "vortex recovery", |j| {
                [vortex_movement(high, low, j, plus, 1.0), super::tr_scaled([high[j], low[j], close[j - 1]], 1.0)]
                    .map(Wide::of)
            })?
        } else {
            sum_ratio::<false>(vm, tr, n)
        };
        out.push(value);
    }
    res.shrink(scratch_bytes);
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
fn try_vortex_wide<'a>(
    [high, low, close]: [&[f64]; 3], row: usize, n: usize, plus: bool,
    sums: &mut Option<[SlidingWideSum<'a>; 2]>, spill: &'a SpillBudget, res: &MemoryReservation,
) -> volas_core::Result<f64> {
    let scale = volas_numeric::algebra::fit(n.saturating_mul(2));
    if sums.is_none() {
        *sums = Some(admit_wide_rings::<2>(n, spill, res, "vortex recovery")?);
    }
    let memory = |_| res.spill_refusal_error("vortex recovery");
    let [vm, tr] = sums.as_mut().expect("admitted vortex rings");
    vm.try_step(row, |i| Wide::of(vortex_movement(high, low, i, plus, scale))).map_err(memory)?;
    tr.try_step(row, |i| Wide::of(super::tr_scaled([high[i], low[i], close[i - 1]], scale))).map_err(memory)?;
    let mean = |sum: &SlidingWideSum<'_>| -> volas_core::Result<f64> {
        let total = sum.total();
        if !total.is_finite() {
            return Ok(total.value());
        }
        let (hi, lo, exact) = sum.try_finite_csum_words(spill)
            .map_err(|error| memory(error.into()))?
            .expect("compact input domain");
        Ok(volas_numeric::exact::Csum::from_parts(hi, lo, exact).mean(n as f64))
    };
    Ok(sum_ratio::<false>(mean(vm)?, mean(tr)?, n))
}

/// BRAR — AR (人气指标) = `Σₙ(H − O) / Σₙ(O − L) × 100`. `H − O` and `O − L` are always ≥ 0.
/// Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub(crate) fn brar_ar_in(
    open: &[f64], high: &[f64], low: &[f64], n: usize, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[open, high, low]) { return Ok(Vec::new()); }
    brar_in::<false>(high.len(), n, res, |i| [high[i], low[i], open[i]])
}

/// BRAR — BR (意愿指标) = `Σₙ max(0, H − Cᵧ) / Σₙ max(0, Cᵧ − L) × 100`, `Cᵧ` = prior close.
/// The `max(0, …)` clamp is the 通达信 convention (a high below — or low above — the prior
/// close contributes nothing). Source: 通达信 / MBA智库 — 人气意愿指标 (BRAR).
pub(crate) fn brar_br_in(
    high: &[f64], low: &[f64], close: &[f64], n: usize, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    brar_in::<true>(high.len(), n, res, |i| [high[i], low[i], close[i - 1]])
}

fn brar_in<const CLAMP: bool>(
    len: usize, n: usize, res: &mut MemoryReservation, prices: impl Fn(usize) -> [f64; 3],
) -> volas_core::Result<Vec<f64>> {
    let start = usize::from(CLAMP);
    let mut inputs = try_alloc_exact_vec::<[f64; 2]>(len, res, "brar inputs")?;
    inputs.extend((0..len).map(|i| {
        if i < start { return [f64::NAN; 2]; }
        let [high, low, base] = prices(i);
        let clamp = |x: f64| if CLAMP { x.max(0.0) } else { x };
        [missing::term(&[high, base], clamp(high - base)), missing::term(&[base, low], clamp(base - low))]
    }));
    let means = kernels::sma_internal_pair(&inputs, n, start, res, |pair| pair)?;
    crate::buf::drop_vec(inputs, res);
    if normal_ratio_operands::<true>(&means, start.saturating_add(n.saturating_sub(1))) {
        let mut out = try_alloc_exact_vec::<f64>(means.len(), res, "brar")?;
        let means_bytes = crate::buf::exact_array_bytes::<[f64; 2]>(means.capacity());
        for [a, b] in means {
            out.push(sum_ratio::<false>(a, b, n) * 100.0);
        }
        res.shrink(means_bytes);
        return Ok(out);
    }
    brar_settle::<CLAMP>(means, n, res, prices)
}

#[cold]
#[inline(never)]
fn brar_settle<const CLAMP: bool>(
    means: Vec<[f64; 2]>, n: usize, res: &mut MemoryReservation, prices: impl Fn(usize) -> [f64; 3],
) -> volas_core::Result<Vec<f64>> {
    let start = usize::from(CLAMP);
    let mut out = try_alloc_exact_vec::<f64>(means.len(), res, "brar")?;
    let spill = crate::buf::dynamic_spill(res, "brar recovery")?;
    let mut sums = None;
    let means_bytes = crate::buf::exact_array_bytes::<[f64; 2]>(means.capacity());
    for (i, [a, b]) in means.into_iter().enumerate() {
        let value = if a.is_finite() && b.is_finite() && !ratio_operands_need_tail_recovery(a, b) {
            sum_ratio::<true>(a, b, n)
        } else if n == 0 || i + 1 < n || i + 1 - n < start {
            f64::NAN
        } else {
            try_ratio_of_terms(&mut sums, n, i, 100.0, &spill, res, "brar recovery", |j| {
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
    res.shrink(means_bytes);
    Ok(out)
}

fn try_row_pass<'a>(
    rows: usize, res: &mut MemoryReservation,
    previous: &'a mut [f64],
    next: &'a mut [f64],
    mut step: impl FnMut(usize, &[f64], &mut [f64], &mut MemoryReservation) -> volas_core::Result<Option<f64>>,
) -> volas_core::Result<Vec<f64>> {
    let mut values = crate::buf::alloc_filled(res, rows, f64::NAN, "row pass")?;
    let (mut previous, mut next) = (previous, next);
    for (row, value) in values.as_mut_slice().iter_mut().enumerate() {
        *value = match step(row, previous, next, res)? {
            Some(computed) => computed,
            None => return Err(volas_core::VolasError::Value("kernel state rejected".into())),
        };
        std::mem::swap(&mut previous, &mut next);
    }
    Ok(values)
}

/// Batch VR with the finiteness guarantee of its original inputs when available.
pub fn vr_pass_with(close: &[f64], volume: &[f64], n: usize, origin: usize, complete: bool, res: &mut MemoryReservation) -> volas_core::Result<Vec<f64>> {
    if close.len() != volume.len() { return Ok(Vec::new()); }
    let rows = close.len();
    if n == 0 || origin.checked_add(rows).is_none() {
        return crate::buf::alloc_filled(res, rows, f64::NAN, "vr");
    }
    let slide = Slide::<1>::at(origin);
    let mut previous = [0.0; VR_STATE_WORDS];
    for stage in previous.chunks_exact_mut(kernels::SMA_STATE) { slide.write_state(stage); }
    let spill = crate::buf::dynamic_spill(res, "volume ratio recovery")?;
    let mut wide = None;
    try_row_pass(
        rows, res, &mut previous, &mut [0.0; VR_STATE_WORDS],
        |row, prev, next, res| {
            if complete {
                resume::vr_row::<true>(close, volume, n, row, prev, next, &mut wide, &spill, res)
            } else {
                resume::vr_row::<false>(close, volume, n, row, prev, next, &mut wide, &spill, res)
            }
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
pub(super) fn vr_of<'a>(
    means: [f64; 3], n: usize, row: usize, close: &[f64], volume: &[f64],
    wide: &mut Option<[SlidingWideSum<'a>; 2]>, spill: &'a SpillBudget, res: &MemoryReservation,
) -> volas_core::Result<f64> {
    let (num, den) = vr_parts(means, vr_scale(n));
    if (ratio_operands_need_tail_recovery(num, den) || !num.is_finite() || !den.is_finite()) && n > 0 && row >= n {
        vr_wide(close, volume, n, row, wide, spill, res)
    } else {
        Ok(volas_numeric::algebra::ratio_product(num, den, 100.0))
    }
}

#[cold]
fn vr_wide<'a>(
    close: &[f64], volume: &[f64], n: usize, row: usize,
    sums: &mut Option<[SlidingWideSum<'a>; 2]>, spill: &'a SpillBudget, res: &MemoryReservation,
) -> volas_core::Result<f64> {
    let memory = || res.spill_refusal_error("volume ratio recovery");
    if sums.is_none() {
        *sums = Some(admit_wide_rings::<2>(n, spill, res, "volume ratio recovery")?);
    }
    read_ratio(sums.as_mut().expect("admitted ratio rings"), row, 100.0, |i| {
        let [up, down, flat] = vr_volumes::<false>(close, volume, i);
        let half = Wide::new(flat, -1);
        [Wide::of(up) + half, Wide::of(down) + half]
    }).map_err(|_| memory())
}

/// Batch computation with admitted reservation.
pub fn coppock_pass(close: &[f64], w: usize, roc_long: usize, roc_short: usize, res: &mut MemoryReservation) -> volas_core::Result<Vec<f64>> {
    coppock_pass_with(close, w, roc_long, roc_short, false, res)
}

/// Batch pass using the caller's remembered all-finite input fact.
#[allow(clippy::too_many_arguments)]
pub fn coppock_pass_with(close: &[f64], w: usize, roc_long: usize, roc_short: usize, complete: bool, res: &mut MemoryReservation) -> volas_core::Result<Vec<f64>> {
    let rows = close.len();
    for period in [w, roc_long, roc_short] { crate::params::validate_period(period)?; }
    let mut recovery = None;
    try_row_pass(
        rows, res, &mut [0.0; COPPOCK_STATE_WORDS], &mut [0.0; COPPOCK_STATE_WORDS],
        |row, prev, next, res| {
            if complete {
                resume::coppock_row::<true>(close, w, [roc_long, roc_short], row, prev, next, &mut recovery, res, 0)
            } else {
                resume::coppock_row::<false>(close, w, [roc_long, roc_short], row, prev, next, &mut recovery, res, 0)
            }
        },
    )
}

#[cold]
#[inline(never)]
fn coppock_recover(
    close: &[f64], w: usize, lags: [usize; 2], row: usize,
    recovery: &mut Option<SlidingQuotientSum<true>>, res: &mut MemoryReservation, _live: u128,
) -> volas_core::Result<f64> {
    use volas_numeric::quotient::QuotientSum;
    use volas_numeric::wide::FixedWide;

    if recovery.is_none() {
        let spill = crate::buf::dynamic_spill(res, "weighted change recovery")?;
        *recovery = Some(SlidingQuotientSum::new(w, spill));
    }
    let memory = |_| res.spill_refusal_error("weighted change recovery");
    let recovery = recovery.as_mut().expect("admitted weighted change recovery");
    recovery.try_step_in(row, |bar, budget| {
        let mut terms = QuotientSum::default();
        let one = Wide::of(1.0);
        for lag in lags {
            let (current, prior) = (close[bar], close[bar - lag]);
            let value = missing::term(&[current, prior], super::momentum::unguarded_roc_value(current, prior));
            if value.is_infinite() && current.is_finite() && prior.is_finite() && prior != 0.0 {
                terms.try_add_weighted_ratio_in(Wide::of(current), Wide::of(prior), Wide::of(100.0), budget)?;
                terms.try_add_weighted_ratio_in(Wide::of(-100.0), one, one, budget)?;
            } else {
                terms.try_add_weighted_ratio_in(Wide::of(value), one, one, budget)?;
            }
        }
        Ok(Some(terms))
    }).map_err(memory)?;
    let w = w as f64;
    Ok(recovery.try_divided_by_in(FixedWide::<1>::of(w * (w + 1.0) * 0.5))
        .map_err(memory)?.unwrap_or(f64::NAN))
}

/// Batch computation with admitted reservation.
#[allow(clippy::too_many_arguments)]
pub fn wvad_pass(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize, res: &mut MemoryReservation) -> volas_core::Result<Vec<f64>> {
    wvad_pass_with(open, high, low, close, volume, n, None, res)
}

/// Batch pass using the caller's remembered numeric input fact.
#[allow(clippy::too_many_arguments)]
pub fn wvad_pass_with(open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    n: usize,
    _fact: Option<volas_core::missing::InputFact>, res: &mut MemoryReservation) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[open, high, low, close, volume]) { return Ok(Vec::new()); }
    let w = wvad_flows(open, high, low, close, volume, res)?.0;
    let out = super::math_ops::sum_pass_with_finiteness(&w, n, res)?.0;
    crate::buf::drop_vec(w, res);
    Ok(out)
}

/// Write the ordinary flows, then check suspicious outputs against their volume.
#[inline(never)]
fn wvad_flows(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64], res: &mut MemoryReservation,
) -> volas_core::Result<(Vec<f64>, bool)> {
    let len = close.len();
    let mut flows = try_alloc_exact_vec::<f64>(len, res, "wvad flows")?;
    flows.extend(
        close.iter().zip(&open[..len]).zip(&high[..len]).zip(&low[..len]).zip(&volume[..len])
            .map(|((((&c, &o), &h), &l), &v)| resume::wvad_plain::<true>([o, h, l, c, v])),
    );
    let res_cell = std::cell::RefCell::new(res);
    let err = std::cell::RefCell::new(None);
    let bounded = volas_numeric::algebra::repair_ratio_products::<true>(&mut flows, 0, f64::MAX, |i, value| {
        if err.borrow().is_some() {
            return value;
        }
        if volas_numeric::algebra::ratio_product_needs_repair(value, volume[i]) {
            match resume::wvad_term([open, high, low, close, volume], i, &mut res_cell.borrow_mut(), 0) {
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

#[cfg(test)]
mod tests;

#[cfg(test)]
mod wvad_admission_tests {
    use super::resume;
    use volas_core::test_support::{ar7_capped_budget, ar7_tracked_budget};
    use volas_core::VolasError;

    #[test]
    fn wvad_wide_respects_admitted_workspace() {
        let budget = ar7_capped_budget(0);
        let mut tight = budget.try_reserve(0, "zero workspace").unwrap();
        let err = resume::wvad_wide([-1e308, 1e308, 0.0, 1e308, 1e308], &mut tight, 0);
        assert!(
            matches!(err, Err(VolasError::Memory(_))),
            "expected Memory error for wvad_wide under zero workspace, got {err:?}"
        );
        drop(tight);
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(budget.report().refusal_count >= 1);
        let ample_budget = ar7_tracked_budget();
        let mut ample = ample_budget.try_reserve(0, "indicator codec test").unwrap();
        let ok = resume::wvad_wide([-1e308, 1e308, 0.0, 1e308, 1.0], &mut ample, 0).unwrap();
        assert_eq!(ok, 2.0);
        drop(ample);
        assert_eq!(ample_budget.report().reserved_bytes, 0);
    }
}
