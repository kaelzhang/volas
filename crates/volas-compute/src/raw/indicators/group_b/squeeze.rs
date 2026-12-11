//! TTM Squeeze momentum and channel containment.
use crate::admission::{admit_wide_rings, admit_wide_spill};
use crate::raw::{indicators as ind, kernels};
use volas_core::materialization::AdmittedWorkspace;
use volas_numeric::ieee::MOMENT_LOWEST;
use volas_numeric::wide::Wide;
use volas_numeric::window::{FlatRun, SlidingWideSum, UnanchoredVariance};

fn alloc_squeeze_vec<T>(
    len: usize,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
    role: &'static str,
) -> volas_core::Result<Vec<T>> {
    match workspace {
        Some(workspace) => workspace.alloc_vec(len, live),
        None => volas_core::reserve_rows(len, role),
    }
}

fn alloc_squeeze_nan(
    len: usize,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<Vec<f64>> {
    let mut out = alloc_squeeze_vec(len, workspace, live, "ttm squeeze output")?;
    out.resize(len, f64::NAN);
    Ok(out)
}

pub(crate) fn ttm_squeeze_momentum_with_workspace(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    origin: usize,
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    ttm_squeeze_fit([high, low, close], n, origin, None, workspace)
}

pub(crate) fn ttm_squeeze_momentum_selected_with_workspace(
    bars: [&[f64]; 3],
    n: usize,
    origin: usize,
    positions: &[usize],
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    ttm_squeeze_fit(bars, n, origin, Some(positions), workspace)
}

volas_numeric::fma_dispatch! {
fn ttm_squeeze_fit(
    bars: [&[f64]; 3], n: usize, origin: usize,
    positions: Option<&[usize]>, workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    let [high, low, close] = bars;
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let len = high.len();
    let reach = positions.and_then(|rows| rows.last()).map_or(len, |last| last.saturating_add(1));
    if n == 0 || n > len || origin.checked_add(reach).is_none() {
        return alloc_squeeze_nan(len, workspace, 0);
    }
    let hh = kernels::rolling_max_in(high, n, workspace)?;
    let ll = kernels::rolling_min_in(low, n, workspace.map(|w| w.with_resident(hh.capacity() as u128 * 8)).as_ref())?;
    let unusual = |j: usize| [high[j], low[j], close[j]].iter()
        .any(|&x| x.is_finite() && x != 0.0 && !volas_numeric::ieee::is_ordinary(x));
    let first_unusual = if n > 1 { (0..len).find(|&j| unusual(j)) } else { None };
    let warmup = n - 1;
    let mut delta = squeeze_delta_checked(close, &hh, &ll, n, workspace, (hh.capacity() + ll.capacity()) as u128 * 8)?;
    // The residual's support fixes its start and projection. An IEEE NaN
    // remains a residual slot and cannot select the fit used by other windows.
    if warmup < len {
        let live = (hh.capacity() + ll.capacity() + delta.capacity()) as u128 * 8;
        let sub = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(live)), |sink| {
            Ok(if let Some(positions) = positions {
                ind::statistic::linreg_residuals(&delta[warmup..], n, origin, &positions[warmup..], false, sink)
            } else {
                ind::linreg_pass_with(&delta[warmup..], n, ind::LinregLine::Value, origin + warmup, false, sink)
            })
        })?;
        delta[warmup..].copy_from_slice(&sub);
    }
    if let Some(first) = first_unusual {
        let live = (hh.capacity() + ll.capacity() + delta.capacity()) as u128 * 8;
        settle_unusual_windows(&mut delta, close, &hh, &ll, n, first, workspace, live, unusual)?;
    }
    Ok(delta)
}
}

/// A momentum whose rows (its residual windows and their regression, `2n - 1`
/// rows) hold a price outside the ordinary range is read exactly. Every other
/// row keeps the ordinary read, so a later extreme price leaves the published
/// prefix unchanged.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn settle_unusual_windows(
    delta: &mut [f64],
    close: &[f64],
    hh: &[f64],
    ll: &[f64],
    n: usize,
    first: usize,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
    unusual: impl Fn(usize) -> bool,
) -> volas_core::Result<()> {
    let wide = squeeze_momentum_wide(close, hh, ll, n, workspace, live)?;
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
    Ok(())
}

/// Fit the residual numerators before dividing by their common 4n unit.
#[cold]
#[inline(never)]
fn squeeze_momentum_wide(
    close: &[f64],
    hh: &[f64],
    ll: &[f64],
    n: usize,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<Vec<f64>> {
    use crate::admission::admit_wide_spill;
    use crate::raw::indicators::statistic::linreg_recovery::try_linreg_exact_with_unit;
    use std::collections::VecDeque;
    use volas_numeric::wide::WideExpansion;

    let memory =
        || volas_core::VolasError::Memory("cannot reserve ttm squeeze momentum recovery".into());
    let out_bytes = (close.len() as u128).saturating_mul(8);
    let deque_bytes =
        (n as u128).saturating_mul(std::mem::size_of::<Option<WideExpansion<'_>>>() as u128);
    let fixed_live = live.saturating_add(out_bytes).saturating_add(deque_bytes);
    let workspace = workspace.ok_or_else(memory)?;
    let ([mut close_sum], ring_bytes) =
        admit_wide_rings::<1>(n, workspace, fixed_live, "ttm squeeze momentum recovery")?;
    let spill = admit_wide_spill(
        close.len(),
        workspace,
        fixed_live.saturating_add(ring_bytes),
        "ttm squeeze momentum recovery",
    )?;
    let try_add_scaled_bounded =
        |acc: &mut WideExpansion<'_>, other: &WideExpansion<'_>, factor: f64| {
            acc.try_add_scaled(other, factor)?;
            if acc.word_count() > 96 {
                acc.compress();
            }
            Ok::<(), volas_numeric::SpillExhausted>(())
        };
    let mut out = volas_core::reserve_rows(close.len(), "ttm squeeze momentum recovery")?;
    out.resize(close.len(), f64::NAN);
    let mut residuals = VecDeque::<Option<WideExpansion<'_>>>::new();
    residuals.try_reserve_exact(n).map_err(|_| memory())?;
    let (mut total, mut ages) = (
        WideExpansion::with_budget(Some(&spill)),
        WideExpansion::with_budget(Some(&spill)),
    );
    let mut missing = 0;
    let n_float = n as f64;
    for i in n - 1..close.len() {
        close_sum
            .try_step(i, |j| Wide::of(close[j]))
            .map_err(|_| memory())?;
        let residual = if [close[i], hh[i], ll[i]].iter().all(|x| x.is_finite())
            && close_sum.total().is_finite()
        {
            let mut residual = WideExpansion::with_budget(Some(&spill));
            residual
                .try_add_float_product_bounded(Wide::of(close[i]), Wide::of(4.0 * n_float))
                .map_err(|_| memory())?;
            residual
                .try_add_float_product_bounded(Wide::of(hh[i]), Wide::of(-n_float))
                .map_err(|_| memory())?;
            residual
                .try_add_float_product_bounded(Wide::of(ll[i]), Wide::of(-n_float))
                .map_err(|_| memory())?;
            try_add_scaled_bounded(
                &mut residual,
                close_sum.finite_expansion().expect("compact input domain"),
                -2.0,
            )
            .map_err(|_| memory())?;
            Some(residual)
        } else {
            None
        };
        try_add_scaled_bounded(&mut ages, &total, 1.0).map_err(|_| memory())?;
        if residuals.len() == n {
            match residuals.pop_front().unwrap() {
                Some(old) => {
                    try_add_scaled_bounded(&mut ages, &old, -n_float).map_err(|_| memory())?;
                    try_add_scaled_bounded(&mut total, &old, -1.0).map_err(|_| memory())?;
                }
                None => missing -= 1,
            }
        }
        if let Some(value) = &residual {
            try_add_scaled_bounded(&mut total, value, 1.0).map_err(|_| memory())?;
        } else {
            missing += 1;
        }
        residuals.push_back(residual);
        if residuals.len() == n && missing == 0 {
            out[i] = try_linreg_exact_with_unit(
                &total,
                &ages,
                n,
                ind::LinregLine::Value,
                4.0 * n_float,
                &spill,
            )
            .map_err(|_| memory())?;
        }
    }
    Ok(out)
}

#[inline(always)]
fn value_minus_window_midpoint_mean(
    value: f64,
    high: f64,
    low: f64,
    sum: &volas_numeric::exact::Csum,
    period: usize,
    recover: impl FnOnce() -> f64,
) -> f64 {
    let (m_sum, m_err) = volas_numeric::ieee::two_sum(high, low);
    let (mid_hi, mid_lo) = (m_sum * 0.5, m_err * 0.5);
    let sma = volas_numeric::exact::Center::from_sum(sum.words(), period as f64);
    let (c_sum, c_err) = volas_numeric::ieee::two_sum(mid_hi, sma.high());
    let center_hi = c_sum * 0.5;
    let center_lo = (c_err + (mid_lo + sma.low())) * 0.5;
    let delta = (value - center_hi) - center_lo;
    let residual = c_err.abs() + mid_lo.abs() + sma.low().abs();
    if !delta.is_finite() || !sum.is_exact() || (residual != 0.0 && delta.abs() <= 16.0 * residual)
    {
        return recover();
    }
    delta
}

#[cold]
#[inline(never)]
fn value_minus_window_midpoint_mean_wide(
    value: f64,
    high: f64,
    low: f64,
    period: usize,
    sum: &volas_numeric::wide::WideExpansion<'_>,
    shift_pow2: i32,
    budget: Option<&volas_numeric::SpillBudget>,
) -> Result<f64, volas_numeric::SpillExhausted> {
    if !value.is_finite() || !high.is_finite() || !low.is_finite() {
        return Ok(f64::NAN);
    }
    let nf = period as f64;
    let divisor = Wide::new(nf, 2);
    let mut num = volas_numeric::wide::WideExpansion::with_budget(budget);
    num.try_add_float_product(divisor, Wide::of(value))?;
    num.try_add_float_product(Wide::of(-nf), Wide::of(high))?;
    num.try_add_float_product(Wide::of(-nf), Wide::of(low))?;
    num.try_add_scaled(sum, -2.0)?;
    if num.word_count() > 96 {
        num.compress();
    }
    num.try_divided_by(divisor.scale_pow2(-i64::from(shift_pow2)))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn try_squeeze_wide_delta(
    close: &[f64],
    [hh, ll]: [&[f64]; 2],
    n: usize,
    i: usize,
    sums: &mut Option<SlidingWideSum>,
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<f64> {
    use crate::admission::admit_wide_spill;

    let memory =
        || volas_core::VolasError::Memory("cannot reserve ttm squeeze delta recovery".into());
    let workspace = workspace.ok_or_else(memory)?;
    if sums.is_none() {
        let ([ring], _) = admit_wide_rings::<1>(n, workspace, live, "ttm squeeze delta recovery")?;
        *sums = Some(ring);
    }
    let ring_bytes = SlidingWideSum::compact_storage(n).ok_or_else(memory)? as u128;
    let spill = admit_wide_spill(
        n,
        workspace,
        live.saturating_add(ring_bytes),
        "ttm squeeze delta recovery",
    )?;
    let sums = sums.as_mut().expect("admitted squeeze delta ring");
    sums.try_step(i, |j| Wide::of(close[j]))
        .map_err(|_| memory())?;
    // The input witness admits only complete finite source windows.
    value_minus_window_midpoint_mean_wide(
        close[i],
        hh[i],
        ll[i],
        n,
        sums.finite_expansion().expect("compact input domain"),
        0,
        Some(&spill),
    )
    .map_err(|_| memory())
}

#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
#[cold]
#[inline(never)]
fn squeeze_delta_checked(
    close: &[f64],
    hh: &[f64],
    ll: &[f64],
    n: usize,
    workspace: Option<&AdmittedWorkspace>,
    base_live: u128,
) -> volas_core::Result<Vec<f64>> {
    use crate::guard::{NonFiniteRows, RowGuard};
    use volas_numeric::window::SlidingShiftedSums;

    let len = close.len();
    let mut delta = alloc_squeeze_vec(len, workspace, base_live, "ttm squeeze delta")?;
    let live = base_live.saturating_add(delta.capacity() as u128 * 8);
    let ws = workspace.ok_or_else(|| volas_core::VolasError::Memory("cannot reserve squeeze shifted sums".into()))?;
    let spill = admit_wide_spill(n, ws, live, "squeeze shifted sums")?;
    let memory = |_| volas_core::VolasError::Memory("cannot reserve squeeze shifted sums".into());
    let mut slide = SlidingShiftedSums::<1>::with_budget(Some(&spill));
    let mut guard = NonFiniteRows::default();
    let mut wide = None;
    let term = |i: usize| close[i].is_finite().then_some([close[i]]);
    let mut failed = None;
    for i in 0..len {
        let entering = guard.enter(close[i].is_finite()).then_some([close[i]]);
        let leaving = if i >= n && guard.leave(close[i - n].is_finite()) {
            Some([close[i - n]])
        } else {
            None
        };
        let full = i + 1 >= n;
        slide
            .try_step_add_drop(
                false,
                full,
                (i + 1).saturating_sub(n)..=i,
                leaving,
                entering,
                term,
            )
            .map_err(memory)?;
        if !full || !guard.clean() {
            delta.push(f64::NAN);
            continue;
        }
        // Only finite input values are accumulated, so these are the
        // completed window's sum words even after wide promotion.
        let [sum] = slide.state_sums();
        let value = value_minus_window_midpoint_mean(close[i], hh[i], ll[i], &sum, n, || {
            match try_squeeze_wide_delta(close, [hh, ll], n, i, &mut wide, workspace, live) {
                Ok(v) => v,
                Err(error) => {
                    failed = Some(error);
                    f64::NAN
                }
            }
        });
        if let Some(error) = failed.take() {
            return Err(error);
        }
        delta.push(value);
    }
    Ok(delta)
}

/// TTM Squeeze on/off: `1.0` when the Bollinger Bands (n, `bb_mult`·σ) sit inside the Keltner
/// Channels (n, `kc_mult`·SMAₙ(TR)), else `0.0`; NaN until both warm up. Source: John Carter /
/// StockCharts — TTM Squeeze (Carter's original SMA-of-range Keltner).
pub(crate) fn ttm_squeeze_on_with_workspace(
    bars: [&[f64]; 3],
    n: usize,
    mults: [f64; 2],
    origin: usize,
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    ttm_squeeze_on_fit(bars, n, mults, origin, None, workspace)
}

pub(crate) fn ttm_squeeze_on_selected_with_workspace(
    bars: [&[f64]; 3],
    n: usize,
    mults: [f64; 2],
    origin: usize,
    positions: &[usize],
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    ttm_squeeze_on_fit(bars, n, mults, origin, Some(positions), workspace)
}

fn ttm_squeeze_on_fit(
    [high, low, close]: [&[f64]; 3],
    n: usize,
    [bb_mult, kc_mult]: [f64; 2],
    origin: usize,
    positions: Option<&[usize]>,
    workspace: Option<&AdmittedWorkspace>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) {
        return Ok(Vec::new());
    }
    let len = high.len();
    if n == 0 || n >= len {
        return alloc_squeeze_nan(len, workspace, 0);
    }
    let tr = ind::tr_with_workspace(high, low, close, false, workspace, 0)?;
    let tr_bytes = tr.capacity() as u128 * 8;
    let atr = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(tr_bytes)), |sink| {
        Ok(kernels::sma_internal_pass(&tr, n, origin, sink))
    })?;
    let atr_live = tr_bytes + atr.capacity() as u128 * 8;
    let sma = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(atr_live)), |sink| {
        Ok(kernels::sma_value_kernel(close, n, origin, sink))
    })?;
    let sma_live = atr_live + sma.capacity() as u128 * 8;
    let sd = crate::pass::ValueSink::run(workspace.map(|w| w.with_resident(sma_live)), |sink| {
        Ok(match positions {
            Some(pos) => ind::statistic::stddev_selected_pass(close, n, 1.0, origin, pos, sink),
            None => ind::stddev_pass(close, n, 1.0, origin, sink),
        })
    })?;
    let sd_live = sma_live + sd.capacity() as u128 * 8;
    let mut out = alloc_squeeze_vec(len, workspace, sd_live, "ttm squeeze on output")?;
    let live = sd_live + out.capacity() as u128 * 8;
    let mut flat_tr = FlatRun::default();
    let mut flat_close = FlatRun::default();
    let spill = std::cell::OnceCell::<volas_numeric::SpillBudget>::new();
    let mut wide: Option<SqueezeWidths<'_>> = None;
    for i in 0..len {
        if sma[i].is_nan()
            || sd[i].is_nan()
            || atr[i].is_nan()
            || bb_mult.is_nan()
            || kc_mult.is_nan()
        {
            out.push(f64::NAN);
            continue;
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
            if wide.is_none() {
                let ws = workspace.ok_or_else(|| volas_core::VolasError::Memory("cannot reserve ttm squeeze channel recovery".into()))?;
                let ([range], ring_bytes) =
                    admit_wide_rings::<1>(n, ws, live, "ttm squeeze channel recovery")?;
                let budget = match spill.get() {
                    Some(b) => b,
                    None => {
                        let created = admit_wide_spill(
                            n,
                            ws,
                            live + ring_bytes,
                            "ttm squeeze channel recovery",
                        )?;
                        let _ = spill.set(created);
                        spill.get().expect("initialized spill budget")
                    }
                };
                wide = Some(SqueezeWidths {
                    len,
                    live: live + ring_bytes,
                    workspace,
                    deviation: UnanchoredVariance::with_budget(Some(budget)),
                    range,
                });
            }
            let value = wide.as_mut().expect("admitted squeeze widths").compare(
                [high, low, close],
                n,
                i,
                [sd[i], atr[i]],
                [bb_mult, kc_mult],
                recover_sd,
            )?;
            out.push(value);
        } else {
            out.push(f64::from(u8::from(bb < kc)));
        }
    }
    Ok(out)
}

struct SqueezeWidths<'a> {
    len: usize,
    live: u128,
    workspace: Option<&'a AdmittedWorkspace>,
    deviation: UnanchoredVariance<'a>,
    range: SlidingWideSum,
}

impl SqueezeWidths<'_> {
    #[cold]
    #[inline(never)]
    fn compare(
        &mut self,
        [high, low, close]: [&[f64]; 3],
        n: usize,
        i: usize,
        [sd, atr]: [f64; 2],
        [bb_mult, kc_mult]: [f64; 2],
        recover_sd: bool,
    ) -> volas_core::Result<f64> {
        let memory =
            || volas_core::VolasError::Memory("cannot reserve ttm squeeze channel recovery".into());
        let sd = if recover_sd {
            self.deviation
                .try_advance(i, n, self.len, &|j| close[j])
                .map_err(|_| memory())?;
            self.deviation
                .try_population_std_wide()
                .map_err(|_| memory())?
        } else {
            Wide::of(sd)
        };
        let atr = if atr.is_finite() && atr >= MOMENT_LOWEST {
            Wide::of(atr)
        } else {
            self.range
                .try_step(i, |j| ind::tr_wide([high[j], low[j], close[j - 1]]))
                .map_err(|_| memory())?;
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
                let boundary = scaled_deviation_at_boundary(
                    &close[i + 1 - n..=i],
                    self.workspace,
                    self.live,
                )?;
                bb = Wide::of(bb_mult) * boundary;
            }
        }
        Ok(if bb.is_nan() || kc.is_nan() {
            f64::NAN
        } else {
            f64::from(u8::from(bb < kc))
        })
    }
}

#[cold]
#[inline(never)]
fn scaled_deviation_at_boundary(
    window: &[f64],
    workspace: Option<&AdmittedWorkspace>,
    live: u128,
) -> volas_core::Result<Wide> {
    #[cfg(all(test, volas_test_work))]
    volas_numeric::exact::work::count_work(window.len());
    let power = volas_numeric::window::window_max_exp(window.iter().copied());
    let period = window.len();
    let mut scaled = alloc_squeeze_vec(period, workspace, live, "ttm squeeze boundary scale")?;
    scaled.extend(window.iter().map(|&x| volas_numeric::ieee::shift(x, -power)));
    let scaled_live = live + scaled.capacity() as u128 * 8;
    let stddev = crate::pass::ValueSink::run(
        workspace.map(|w| w.with_resident(scaled_live)),
        |sink| Ok(ind::stddev_pass(&scaled, period, 1.0, 0, sink)),
    )?;
    Ok(Wide::new(stddev[period - 1], i64::from(power)))
}

#[cfg(all(test, volas_test_work))]
mod tests {
    use volas_numeric::window::SlidingVariance;

    #[test]
    fn subnormal_window_max_exponent_reaches_true_unbiased_exponent() {
        let min_sub = f64::from_bits(1);
        assert_eq!(
            volas_numeric::window::window_max_exp([min_sub, 2.0 * min_sub].into_iter()),
            -1073
        );
        let data = [min_sub, 3.0 * min_sub];
        let mut variance = SlidingVariance::new(data.len());
        variance.try_step(1, 2, &|i| data[i]).unwrap();
        let sd = variance.try_population_std_wide().unwrap();
        assert_eq!(sd.value(), min_sub);
    }
}
