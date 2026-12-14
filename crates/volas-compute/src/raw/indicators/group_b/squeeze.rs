//! TTM Squeeze momentum and channel containment.
use crate::admission::{admit_wide_rings, admit_wide_spill};
use crate::raw::{indicators as ind, kernels};
use volas_core::materialization::AdmittedWorkspace;
use volas_numeric::ieee::MOMENT_LOWEST;
use volas_numeric::wide::Wide;
use volas_numeric::window::{FlatRun, SlidingWideSum, UnanchoredVariance};

fn alloc_squeeze_nan(
    len: usize,
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<Vec<f64>> {
    crate::pass::alloc_filled(workspace, len, f64::NAN, live)
}

volas_numeric::fma_dispatch! {
pub(crate) fn ttm_squeeze_momentum_with_workspace(
    bars: [&[f64]; 3], n: usize, workspace: &AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    let [high, low, close] = bars;
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let len = high.len();
    if n == 0 || n > len {
        return alloc_squeeze_nan(len, workspace, 0);
    }
    let hh = kernels::rolling_max_in(high, n, workspace)?;
    let ll = kernels::rolling_min_in(low, n, &workspace.with_resident(hh.capacity() as u128 * 8))?;
    let live = (hh.capacity() + ll.capacity()) as u128 * 8;
    if n == 1 {
        squeeze_delta_checked(close, &hh, &ll, n, workspace, live)
    } else {
        squeeze_momentum_fit(close, &hh, &ll, n, workspace, live)
    }
}
}

/// Fit the residual numerators before dividing by their common 4n unit.
fn squeeze_momentum_fit(
    close: &[f64],
    hh: &[f64],
    ll: &[f64],
    n: usize,
    workspace: &AdmittedWorkspace,
    live: u128,
) -> volas_core::Result<Vec<f64>> {
    use crate::admission::admit_wide_spill;
    use crate::raw::indicators::statistic::linreg_recovery::try_linreg_exact_with_unit;
    use std::collections::VecDeque;
    use volas_numeric::wide::WideExpansion;

    let memory = || {
        crate::admission::spill_error(
            workspace,
            "ttm squeeze momentum recovery",
        )
    };
    let out_bytes = (close.len() as u128).saturating_mul(8);
    let deque_bytes =
        (n as u128).saturating_mul(std::mem::size_of::<Option<WideExpansion<'_>>>() as u128);
    let fixed_live = live.saturating_add(out_bytes).saturating_add(deque_bytes);
    let ([mut close_sum], ring_bytes) =
        admit_wide_rings::<1>(n, workspace, fixed_live, "ttm squeeze momentum recovery")?;
    let try_add_scaled_bounded =
        |acc: &mut WideExpansion<'_>, other: &WideExpansion<'_>, factor: f64| {
            acc.try_add_scaled(other, factor)?;
            if acc.word_count() > 96 {
                acc.compress();
            }
            Ok::<(), volas_numeric::SpillExhausted>(())
        };
    let mut out = crate::pass::alloc_filled(workspace, close.len(), f64::NAN, live.saturating_add(ring_bytes))?;
    let mut queued_residuals = VecDeque::<Option<WideExpansion<'_>>>::new();
    std::alloc::Layout::array::<Option<WideExpansion<'_>>>(n)
        .map_err(|_| volas_core::materialization::capacity_overflow("squeeze residuals"))?;
    let resident = live + ring_bytes + out.capacity() as u128 * 8;
    workspace.check(n, resident + deque_bytes)?;
    queued_residuals.try_reserve_exact(n)
        .map_err(|_| volas_core::materialization::reservation_error(n, "squeeze residuals"))?;
    let resident = resident + queued_residuals.capacity() as u128 * size_of::<Option<WideExpansion<'_>>>() as u128;
    let spill = admit_wide_spill(close.len(), workspace, resident)?;
    let mut residuals = queued_residuals;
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
                4 * n as u64,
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
        if value.is_nan() || high.is_nan() || low.is_nan() {
            return Ok(f64::NAN);
        }
        let mean = sum.try_divided_by_wide(Wide::new(period as f64, -i64::from(shift_pow2)))?;
        return Ok(value - ((high + low) * 0.5 + mean) * 0.5);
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
    workspace: &AdmittedWorkspace,
    live: u128,
    spill: &volas_numeric::SpillBudget,
) -> volas_core::Result<f64> {
    let memory = || {
        crate::admission::spill_error(
            workspace,
            "ttm squeeze delta recovery",
        )
    };
    if sums.is_none() {
        let admitted = workspace.with_resident(spill.live_bytes());
        let ([ring], bytes) = admit_wide_rings::<1>(n, &admitted, live, "ttm squeeze delta recovery")?;
        spill.set_limit(workspace.remaining_for(n, live + bytes)?).map_err(|_| memory())?;
        *sums = Some(ring);
    }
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
        Some(spill),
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
    workspace: &AdmittedWorkspace,
    base_live: u128,
) -> volas_core::Result<Vec<f64>> {
    use crate::guard::{NonFiniteRows, RowGuard};
    use volas_numeric::window::SlidingShiftedSums;

    let len = close.len();
    let mut delta = workspace.alloc_vec(len, base_live)?;
    let live = base_live.saturating_add(delta.capacity() as u128 * 8);
    let spill = admit_wide_spill(n, workspace, live)?;
    let memory = |_| crate::admission::spill_error(workspace, "squeeze close sums");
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
            match try_squeeze_wide_delta(close, [hh, ll], n, i, &mut wide, workspace, live, &spill) {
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
    [high, low, close]: [&[f64]; 3],
    n: usize,
    [bb_mult, kc_mult]: [f64; 2],
    workspace: &AdmittedWorkspace,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) {
        return Ok(Vec::new());
    }
    let len = high.len();
    if n == 0 || n >= len {
        return alloc_squeeze_nan(len, workspace, 0);
    }
    let prices = |j: usize| [high[j], low[j], close[j - 1]];
    let mut tr = workspace.alloc_vec(len, 0)?;
    tr.push(f64::NAN);
    tr.extend((1..len).map(|j| ind::tr_wide(prices(j)).value()));
    let tr_bytes = tr.capacity() as u128 * 8;
    let atr = kernels::sma_internal_pass(&tr, n, &workspace.with_resident(tr_bytes))?;
    let live = tr_bytes + atr.capacity() as u128 * 8;
    let sd = kernels::rolling_population_deviation(close, n, &workspace.with_resident(live))?;
    let live = live + sd.capacity() as u128 * 8;
    let mut out = alloc_squeeze_nan(len, workspace, live)?;
    let mut live = live + out.capacity() as u128 * 8;
    let spill = admit_wide_spill(n, workspace, live)?;
    let memory = || crate::admission::spill_error(workspace, "ttm squeeze widths");
    let mut deviation = UnanchoredVariance::with_budget(Some(&spill));
    let mut wide_range = None;
    let mut endpoints = None;
    let mut flat_close = FlatRun::default();
    let mut flat_range = FlatRun::default();
    // Each projection can round, including the sum/mean of projected ranges.
    // Use the exact operands whenever this error bound cannot separate widths.
    let bound = Wide::of((64.0 * n as f64 + 128.0) * f64::EPSILON);
    for i in n..len {
        if sd[i].is_nan() || atr[i].is_nan() || bb_mult.is_nan() || kc_mult.is_nan() {
            continue;
        }
        let sd = if sd[i].is_infinite()
            || (sd[i] < MOMENT_LOWEST && !flat_close.equal(i, n, close[i] + 0.0, |j| close[j]))
        {
            deviation.try_advance(i, n, len, &|j| close[j]).map_err(|_| memory())?;
            deviation.try_population_std_wide().map_err(|_| memory())?
        } else {
            Wide::of(sd[i])
        };
        let atr = if atr[i].is_infinite()
            || (atr[i] < MOMENT_LOWEST && !flat_range.equal(i, n, 0.0, |j| tr[j]))
        {
            let [range] = squeeze_range_rings(&mut wide_range, n, workspace, &mut live, &spill)?;
            range.try_step(i, |j| ind::tr_wide(prices(j))).map_err(|_| memory())?;
            range.mean()
        } else {
            Wide::of(atr[i])
        };
        let bb = Wide::of(bb_mult) * sd;
        let kc = Wide::of(kc_mult) * atr;
        if bb.is_nan() || kc.is_nan() {
            continue;
        }
        let close_widths = bb.is_finite() && kc.is_finite()
            && !bb.is_zero() && !kc.is_zero() && bb.is_negative() == kc.is_negative()
            && (bb - kc).abs() <= bb.abs().max(kc.abs()) * bound;
        let inside = if close_widths {
            deviation.try_advance(i, n, len, &|j| close[j]).map_err(|_| memory())?;
            let [upper, lower] = squeeze_range_rings(&mut endpoints, n, workspace, &mut live, &spill)?;
            upper.try_step(i, |j| Wide::of(ind::tr_endpoints(prices(j))[0])).map_err(|_| memory())?;
            lower.try_step(i, |j| Wide::of(ind::tr_endpoints(prices(j))[1])).map_err(|_| memory())?;
            match (upper.finite_expansion(), lower.finite_expansion()) {
                (Some(upper), Some(lower)) => deviation
                    .try_compare_population_width(bb_mult, [upper, lower], kc_mult)
                    .map_err(|_| memory())?.is_lt(),
                _ => bb < kc,
            }
        } else {
            bb < kc
        };
        out[i] = f64::from(u8::from(inside));
    }
    Ok(out)
}

fn squeeze_range_rings<'a, const N: usize>(
    rings: &'a mut Option<[SlidingWideSum; N]>,
    period: usize,
    workspace: &AdmittedWorkspace,
    live: &mut u128,
    spill: &volas_numeric::SpillBudget,
) -> volas_core::Result<&'a mut [SlidingWideSum; N]> {
    if rings.is_none() {
        let admitted = workspace.with_resident(spill.live_bytes());
        let (allocated, bytes) =
            admit_wide_rings::<N>(period, &admitted, *live, "ttm squeeze range recovery")?;
        *live += bytes;
        spill.set_limit(workspace.remaining_for(period, *live)?)
            .map_err(|_| crate::admission::spill_error(workspace, "ttm squeeze range recovery"))?;
        *rings = Some(allocated);
    }
    Ok(rings.as_mut().expect("admitted squeeze range"))
}

#[cfg(all(test, volas_test_work))]
mod tests {
    use volas_numeric::window::UnanchoredVariance;

    #[test]
    fn subnormal_window_max_exponent_reaches_true_unbiased_exponent() {
        let min_sub = f64::from_bits(1);
        assert_eq!(
            volas_numeric::window::window_max_exp([min_sub, 2.0 * min_sub].into_iter()),
            -1073
        );
        let data = [min_sub, 3.0 * min_sub];
        let mut variance = UnanchoredVariance::with_budget(None);
        variance.try_advance(1, 2, data.len(), &|i| data[i]).unwrap();
        let sd = variance.try_population_std_wide().unwrap();
        assert_eq!(sd.value(), min_sub);
    }
}
