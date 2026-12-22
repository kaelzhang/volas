//! TTM Squeeze momentum and channel containment.
use crate::buf::admit_wide_rings;
use crate::raw::{indicators as ind, kernels};
use crate::missing::range_participates;
use volas_core::budget::{try_alloc_exact_deque, try_alloc_exact_vec, MemoryReservation};
use volas_numeric::ieee::MOMENT_LOWEST;
use volas_numeric::wide::Wide;
use volas_numeric::window::{FlatRun, SlidingWideSum, UnanchoredVariance};

fn alloc_squeeze_nan(
    len: usize, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    crate::buf::alloc_filled(res, len, f64::NAN, "ttm squeeze")
}

volas_numeric::fma_dispatch! {
pub(crate) fn ttm_squeeze_momentum_in(
    bars: [&[f64]; 3], n: usize, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    let [high, low, close] = bars;
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let len = high.len();
    validate_momentum_period(n)?;
    if n > len {
        return alloc_squeeze_nan(len, res);
    }
    let hh = kernels::rolling_max_in(high, n, res)?;
    let ll = match kernels::rolling_min_in(low, n, res) {
        Ok(ll) => ll,
        Err(err) => {
            crate::buf::drop_vec(hh, res);
            return Err(err);
        }
    };
    let out = squeeze_momentum_fit(close, &hh, &ll, n, res);
    crate::buf::drop_vec(ll, res);
    crate::buf::drop_vec(hh, res);
    out
}
}

pub(crate) fn validate_momentum_period(period: usize) -> volas_core::Result<()> {
    if period < crate::LINEAR_REGRESSION_MIN_PERIOD {
        return Err(volas_core::VolasError::Value(
            "ttm squeeze momentum period must be >= 2".into(),
        ));
    }
    Ok(())
}

/// Fit the residual numerators before dividing by their common 4n unit.
fn squeeze_momentum_fit(
    close: &[f64],
    hh: &[f64],
    ll: &[f64],
    n: usize, res: &mut MemoryReservation,
) -> volas_core::Result<Vec<f64>> {
    use crate::raw::indicators::statistic::linreg_recovery::try_linreg_exact_with_unit;
    use volas_numeric::wide::WideExpansion;

    let mut out = crate::buf::alloc_filled(res, close.len(), f64::NAN, "ttm squeeze")?;
    let fit = (|| -> volas_core::Result<()> {
        let spill = crate::buf::dynamic_spill(res, "ttm squeeze momentum recovery")?;
        let mut residuals =
            try_alloc_exact_deque::<Option<WideExpansion<'_>>>(n, res, "ttm squeeze residuals")?;
        let loop_res = (|| -> volas_core::Result<()> {
            let [mut close_sum] =
                admit_wide_rings::<1>(n, &spill, res, "ttm squeeze momentum recovery")?;
            let memory = || res.spill_refusal_error("ttm squeeze momentum recovery");
            let try_add_scaled_bounded =
                |acc: &mut WideExpansion<'_>, other: &[Wide], factor: f64| {
                    acc.try_add_scaled(other, factor)?;
                    if acc.word_count() > 96 {
                        acc.compress();
                    }
                    Ok::<(), volas_numeric::SpillExhausted>(())
                };
            let (mut total, mut ages) = (
                WideExpansion::with_budget(&spill),
                WideExpansion::with_budget(&spill),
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
                    let mut residual = WideExpansion::with_budget(&spill);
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
                try_add_scaled_bounded(&mut ages, total.as_ref(), 1.0).map_err(|_| memory())?;
                if residuals.len() == n {
                    match residuals.pop_front().unwrap() {
                        Some(old) => {
                            try_add_scaled_bounded(&mut ages, old.as_ref(), -n_float).map_err(|_| memory())?;
                            try_add_scaled_bounded(&mut total, old.as_ref(), -1.0).map_err(|_| memory())?;
                        }
                        None => missing -= 1,
                    }
                }
                if let Some(value) = &residual {
                    try_add_scaled_bounded(&mut total, value.as_ref(), 1.0).map_err(|_| memory())?;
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
            Ok(())
        })();
        crate::buf::drop_deque(residuals, res);
        loop_res
    })();
    if let Err(err) = fit {
        crate::buf::drop_vec(out, res);
        return Err(err);
    }
    Ok(out)
}

/// Calculate containment using the generated true range admitted for this row.
pub(crate) fn ttm_squeeze_on_projected(
    [high, low, close]: [&[f64]; 3],
    n: usize,
    [bb_mult, kc_mult]: [f64; 2], res: &mut MemoryReservation,
    omit_range_observations: bool,
    true_range: impl Fn(usize, f64) -> volas_core::Result<f64>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) {
        return Ok(Vec::new());
    }
    let len = high.len();
    if n == 0 || n >= len {
        return crate::buf::alloc_filled(res, len, f64::NAN, "ttm squeeze");
    }
    let raw_prices = |j: usize| [high[j], low[j], close[j - 1]];
    let mut tr = try_alloc_exact_vec::<f64>(len, res, "ttm squeeze tr")?;
    let mut selected_ranges = Vec::new();
    let mut atr = Vec::new();
    let result = (|| -> volas_core::Result<Vec<f64>> {
        tr.push(f64::NAN);
        for j in 1..len {
            tr.push(true_range(j, ind::projected_true_range(raw_prices(j)))?);
        }
        if omit_range_observations && tr[1..].iter().any(|&range| !range_participates(range)) {
            let present = tr[1..].iter().filter(|&&range| range_participates(range)).count();
            selected_ranges = try_alloc_exact_vec::<usize>(present + 1, res, "ttm squeeze selected")?;
            selected_ranges.push(0);
            for row in 1..len {
                if range_participates(tr[row]) {
                    tr[selected_ranges.len()] = tr[row];
                    selected_ranges.push(row);
                }
            }
            tr.truncate(selected_ranges.len());
        }
        let prices = |j: usize| raw_prices(selected_ranges.get(j).copied().unwrap_or(j));
        atr = kernels::sma_internal_pass(&tr, n, res)?;
        let mut out = kernels::rolling_population_deviation(close, n, res)?;
        let loop_res = (|| -> volas_core::Result<()> {
            out.as_mut_slice()[..n].fill(f64::NAN);
            let spill = crate::buf::dynamic_spill(res, "ttm squeeze widths")?;
            let mut deviation = UnanchoredVariance::with_budget(&spill);
            let mut wide_range = None;
            let mut endpoints = None;
            let mut flat_close = FlatRun::default();
            let mut flat_range = FlatRun::default();
            let mut next_range = selected_ranges.partition_point(|&row| row < n);
            // Each projection can round, including the sum/mean of projected ranges.
            // Use the exact operands whenever this error bound cannot separate widths.
            let bound = Wide::of((64.0 * n as f64 + 128.0) * f64::EPSILON);
            for i in n..len {
                let deviation_at_row = out.as_slice()[i];
                out.as_mut_slice()[i] = f64::NAN;
                let range_index = if selected_ranges.is_empty() {
                    i
                } else if selected_ranges.get(next_range) == Some(&i) {
                    next_range += 1;
                    next_range - 1
                } else {
                    continue;
                };
                let average_range = atr[range_index];
                if deviation_at_row.is_nan() || average_range.is_nan() || bb_mult.is_nan() || kc_mult.is_nan() {
                    continue;
                }
                let sd = if deviation_at_row.is_infinite()
                    || (deviation_at_row < MOMENT_LOWEST && !flat_close.equal(i, n, close[i] + 0.0, |j| close[j]))
                {
                    deviation.try_advance(i, n, len, &|j| close[j]).map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?;
                    deviation.try_certified().map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?
                        .and_then(|sample| sample.variance_wide(0))
                        .expect("complete finite close window").sqrt()
                } else {
                    Wide::of(deviation_at_row)
                };
                let atr = if average_range.is_infinite()
                    || (average_range < MOMENT_LOWEST && !flat_range.equal(range_index, n, 0.0, |j| tr[j]))
                {
                    let [range] = squeeze_range_rings(&mut wide_range, n, res, &spill)?;
                    range.try_step(range_index, |j| ind::tr_wide(prices(j))).map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?;
                    range.mean()
                } else {
                    Wide::of(average_range)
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
                    deviation.try_advance(i, n, len, &|j| close[j]).map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?;
                    let [upper, lower] = squeeze_range_rings(&mut endpoints, n, res, &spill)?;
                    upper.try_step(range_index, |j| Wide::of(ind::tr_endpoints(prices(j))[0])).map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?;
                    lower.try_step(range_index, |j| Wide::of(ind::tr_endpoints(prices(j))[1])).map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?;
                    let upper = upper.finite_expansion().expect("finite upper range endpoints");
                    let lower = lower.finite_expansion().expect("finite lower range endpoints");
                    deviation.try_compare_population_width(bb_mult, [upper, lower], kc_mult)
                        .map_err(|_| res.spill_refusal_error("ttm squeeze widths"))?.is_lt()
                } else {
                    bb < kc
                };
                out.as_mut_slice()[i] = f64::from(u8::from(inside));
            }
            drop(endpoints);
            drop(wide_range);
            drop(deviation);
            drop(spill);
            Ok(())
        })();
        if let Err(err) = loop_res {
            crate::buf::drop_vec(out, res);
            return Err(err);
        }
        Ok(out)
    })();
    crate::buf::drop_vec(atr, res);
    crate::buf::drop_vec(selected_ranges, res);
    crate::buf::drop_vec(tr, res);
    result
}

fn squeeze_range_rings<'a, 's, const N: usize>(
    rings: &'a mut Option<[SlidingWideSum<'s>; N]>,
    period: usize, res: &MemoryReservation,
    spill: &'s volas_numeric::SpillBudget,
) -> volas_core::Result<&'a mut [SlidingWideSum<'s>; N]> {
    if rings.is_none() {
        let allocated = admit_wide_rings::<N>(period, spill, res, "ttm squeeze range recovery")?;
        *rings = Some(allocated);
    }
    Ok(rings.as_mut().expect("admitted squeeze range"))
}

#[cfg(test)]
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
        let budget = volas_core::test_support::ar7_capped_budget(volas_core::budget::DEFAULT_QUANTUM_BYTES);
        let res = budget.try_reserve(0, "inline variance").unwrap();
        let spill = crate::buf::dynamic_spill(&res, "inline variance").unwrap();
        let mut variance = UnanchoredVariance::with_budget(&spill);
        variance.try_advance(1, 2, data.len(), &|i| data[i]).unwrap();
        let sd = variance.try_certified().unwrap().and_then(|sample| sample.variance_wide(0)).unwrap().sqrt();
        assert_eq!(sd.value(), min_sub);
        drop(variance);
        drop(spill);
        drop(res);
        assert_eq!(budget.report().reserved_bytes, 0);
    }
}
