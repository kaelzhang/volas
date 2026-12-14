use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result;
use volas_numeric::exact::{Center, Csum};
use volas_numeric::wide::{Wide, WideExpansion, WideSum};
use volas_numeric::{SpillBudget, SpillExhausted};

#[inline(always)]
fn cci_low_limit(period: usize) -> f64 {
    (f64::MIN_POSITIVE / 0.015) * period as f64
}

/// CCI batch pass admitted under `workspace`.
pub fn cci_pass(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
    workspace: &AdmittedWorkspace,
) -> Result<Vec<f64>> {
    cci_pass_with(high, low, close, period, false, workspace)
}

volas_numeric::fma_dispatch! {
/// CCI batch pass. `bounded` requires all three inputs to be finite and within
/// the input magnitude limit.
pub fn cci_pass_with(high: &[f64], low: &[f64], close: &[f64], period: usize, bounded: bool, workspace: &AdmittedWorkspace) -> Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) { return Ok(Vec::new()); }
    let n = close.len();
    if period == 0 || period > n {
        return crate::pass::alloc_filled(workspace, n, f64::NAN, 0);
    }
    let bars = [high, low, close];
    let prices = |i: usize| [high[i], low[i], close[i]];
    let mut tp = workspace.alloc_vec::<f64>(n, 0)?;
    tp.extend((0..n).map(|i| {
        let bar = prices(i);
        let value = typical_of(bar);
        if bounded || value.is_finite() { value } else { typical_price_exact(bar) }
    }));
    if high.iter().chain(low).chain(close).any(|&x| x < 0.0) {
        settle_mixed_typical(&mut tp, bars);
    }
    cci_slide(bars, &tp, period, &workspace.with_resident(tp.capacity() as u128 * 8))
}
}

/// The typical prices and CCI output.
pub fn cci_workset(rows: usize, period: usize) -> crate::raw::KernelWorkset {
    let terms = if (1..=rows).contains(&period) {
        rows
    } else {
        0
    };
    crate::raw::KernelWorkset::with_scratch::<f64>(rows, terms)
}


/// CCI's sliding pass over the typical prices `tp`, using the certified deviation where possible.
#[inline(always)]
fn cci_slide(
    bars: [&[f64]; 3],
    tp: &[f64],
    period: usize,
    workspace: &AdmittedWorkspace,
) -> Result<Vec<f64>> {
    let n = tp.len();
    let mut sum = Csum::default();
    for &x in &tp[..period - 1] {
        sum.add(x);
    }
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let spill = crate::admission::admit_wide_spill(period, workspace, out.capacity() as u128 * 8)?;
    let mut clean = true;
    for i in (period - 1)..n {
        sum.add(tp[i]);
        let center = Center::from_sum(sum.words(), period as f64);
        let prices = tp[i + 1 - period..=i].iter().copied();
        if !sum.is_exact() || !center.high().is_finite() {
            clean = false;
            break;
        }
        let Some(value) = cci_parts(prices, center, period, &spill, workspace)? else {
            clean = false;
            break;
        };
        out[i] = value;
        sum.sub(tp[i + 1 - period]);
    }
    if clean && sum.value().is_finite() {
        return Ok(out);
    }
    drop(out);
    cci_nonfinite(bars, tp, period, workspace)
}

volas_numeric::fma_dispatch! {
#[cold]
#[inline(never)]
fn cci_nonfinite(bars: [&[f64]; 3], tp: &[f64], period: usize, workspace: &AdmittedWorkspace) -> Result<Vec<f64>> {
    let n = tp.len();
    let mut out = crate::pass::alloc_filled(workspace, n, f64::NAN, 0)?;
    let mut sum = Csum::default();
    let mut bad = 0usize;
    let memory = |_| crate::admission::spill_error(workspace, "deviation recovery");
    let row = |j: usize| tp[j];
    let pf = period as f64;
    let spill = crate::admission::admit_wide_spill(period, workspace, out.capacity() as u128 * 8)?;
    let mut amort: Option<volas_numeric::window::SlidingSumState<'_>> = None;
    for i in 0..n {
        let x = tp[i];
        if x.is_finite() {
            if amort.is_none() {
                sum.add(x);
            }
        } else {
            bad += 1;
        }
        let full = i + 1 >= period;
        if let Some(a) = &mut amort {
            a.try_step(i, period, n, &row).map_err(memory)?;
        } else if full && !sum.is_exact() {
            sum = Csum::try_of(
                tp[i + 1 - period..=i].iter().copied().filter(|&v| v.is_finite()), Some(&spill),
            ).map_err(memory)?;
            if !sum.is_exact() {
                let mut a = volas_numeric::window::SlidingSumState::with_budget(Some(&spill));
                a.try_step(i, period, n, &row).map_err(memory)?;
                amort = Some(a);
            }
        }
        let leaving = if full { tp[i + 1 - period] } else { f64::NAN };
        if full {
            if bad == 0 {
                let prices = tp[i + 1 - period..=i].iter().copied();
                let cur_sum = amort.as_ref().map_or(Ok(sum), |a| a.try_csum_state()).map_err(memory)?;
                out[i] = cci_value_with(prices, period, &cur_sum, &spill, workspace, |unit| {
                    if amort.is_none() {
                        let mut fresh = volas_numeric::window::SlidingSumState::with_budget(Some(&spill));
                        fresh.try_step(i, period, n, &row).map_err(memory)?;
                        amort = Some(fresh);
                    }
                    amort.as_ref().expect("recovery was initialized").try_scaled_center_at(unit, pf).map_err(memory)
                }, || {
                    cci_exact_window(bars, i + 1 - period..=i, workspace, || Ok(Some(&spill)))
                })?;
            }
            if leaving.is_finite() {
                if amort.is_none() {
                    sum.sub(leaving);
                }
            } else {
                bad -= 1;
            }
        }
    }
    Ok(out)
}
}

/// [`typical`] in plain arithmetic.
#[inline(always)]
fn typical_of([h, l, c]: [f64; 3]) -> f64 {
    (h + l + c) / 3.0
}

/// [`typical`] in plain arithmetic, recovering overflow or mixed-sign cancellation.
#[inline(always)]
pub(super) fn typical_checked(prices @ [h, l, c]: [f64; 3]) -> f64 {
    let value = typical_of(prices);
    if !value.is_finite() || ((h.min(l).min(c) < 0.0) & (h.max(l).max(c) > 0.0)) {
        typical_price_exact(prices)
    } else {
        value
    }
}

/// Recompute only bars whose three prices have opposite signs, keeping the hot
/// batch typical-price pass branchless and vectorizable on positive prices.
#[cold]
#[inline(never)]
fn settle_mixed_typical(tp: &mut [f64], [high, low, close]: [&[f64]; 3]) {
    for (i, slot) in tp.iter_mut().enumerate() {
        let prices @ [h, l, c] = [high[i], low[i], close[i]];
        if (h.min(l).min(c) < 0.0) & (h.max(l).max(c) > 0.0) {
            *slot = typical_price_exact(prices);
        }
    }
}

/// CCI of the last price in a nonempty window and its exact sum.
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
fn cci_value_with(
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    period: usize,
    sum: &Csum,
    budget: &SpillBudget,
    workspace: &AdmittedWorkspace,
    scaled_center: impl FnOnce(i32) -> Result<Center>,
    exact: impl FnOnce() -> Result<f64>,
) -> Result<f64> {
    let center = Center::from_sum(sum.words(), period as f64);
    if center.high().is_finite() && sum.is_exact() {
        if let Some(value) = cci_parts(prices.clone(), center, period, budget, workspace)? {
            return Ok(value);
        }
    }
    let Some(peak) = prices.clone().try_fold(0.0_f64, |peak, price| {
        price.is_finite().then(|| peak.max(price.abs()))
    }) else {
        return Ok(f64::NAN);
    };
    if !center.high().is_finite() || !((period as f64) * (peak + center.high().abs())).is_finite() {
        let unit = volas_numeric::window::window_max_exp(prices.clone());
        let center = scaled_center(unit)?;
        if let Some(value) = cci_parts(
            prices.map(|p| volas_numeric::ieee::shift(p, -unit)),
            center,
            period,
            budget,
            workspace,
        )? {
            return Ok(value);
        }
    }
    exact()
}

/// Project CCI when both the centered numerator and deviation sum are trustworthy.
#[inline(always)]
fn cci_parts(
    prices: impl DoubleEndedIterator<Item = f64> + Clone,
    center: Center,
    period: usize,
    budget: &SpillBudget,
    workspace: &AdmittedWorkspace,
) -> Result<Option<f64>> {
    let num = center
        .exact_deviation(prices.clone().next_back().unwrap())
        .value();
    let Some(sum) = crate::raw::kernels::certified_absolute_deviations(
        prices, center, None, Some(budget),
    ).map_err(|_| crate::admission::spill_error(workspace, "deviation recovery"))? else {
        return Ok(None);
    };
    let total = sum.value();
    if cci_parts_trusted(num, total, center, period) && total >= cci_low_limit(period) {
        // Scale the numerator before division to avoid rounding the mean
        // deviation before applying the CCI coefficient.
        let numerator = Wide::of(num) * period as f64;
        let denominator = Wide::of(total) * 0.015;
        Ok(Some((numerator / denominator).value()))
    } else {
        Ok(None)
    }
}

/// Exact `(h + l + c) / 3` when plain summation overflows or mixed-sign terms cancel.
#[cold]
#[inline(never)]
fn typical_price_exact(prices: [f64; 3]) -> f64 {
    if prices.iter().any(|x| !x.is_finite()) {
        return (prices[0] + prices[1] + prices[2]) / 3.0;
    }
    let mut sum = WideSum::default();
    for x in prices {
        sum.add(Wide::of(x));
    }
    sum.divided_by(Wide::of(3.0))
}

/// Whether CCI's rounded numerator and summed deviation both clear the
/// `(H + L + C) / 3` rounding-error margin of the window's price level.
#[inline(always)]
fn cci_parts_trusted(num: f64, sum_dev: f64, center: Center, period: usize) -> bool {
    // Each typical price `(H + L + C) / 3` rounds by at most `3u·|tp|`, and
    // `Σ|tp| ≤ n·|mean| + Σ|tp - mean|`. Requiring both `sum_dev` and `n·|num|`
    // to exceed `2^-20` of that bound keeps the relative error of both parts
    // below `~1e-9` and prevents sign flips or false zeros on wide windows
    // whose last bar lies near the mean.
    const TRUST_RATIO: f64 = f64::from_bits((1023 - 20) << 52);
    // Scaled before the sum, so the bound of a window near the top of the
    // range is itself finite.
    let n = period as f64;
    let bound = TRUST_RATIO * n * center.high().abs() + TRUST_RATIO * sum_dev;
    sum_dev > bound && n * num.abs() > bound
}

volas_numeric::fma_dispatch! {
/// Read a complete CCI operand window in chronological order.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn cci_borrowed(
    period: usize,
    bar: impl Fn(usize) -> [f64; 3],
    budget: &SpillBudget,
    workspace: &volas_core::materialization::AdmittedWorkspace,
) -> Result<f64> {
    let rows = 0..=period - 1;
    let tp = |i| typical_checked(bar(i));
    let prices = rows.clone().map(tp);
    if prices.clone().any(|price| !price.is_finite()) {
        return Ok(f64::NAN);
    }
    let memory = |_| crate::admission::spill_error(workspace, "deviation recovery");
    let sum = Csum::try_of(prices.clone(), Some(budget)).map_err(memory)?;
    cci_value_with(prices, period, &sum, budget, workspace, |unit| {
        let mut slider = volas_numeric::window::SlidingSumState::with_budget(Some(budget));
        slider.try_step(period - 1, period, period, &tp).map_err(memory)?;
        slider.try_scaled_center_at(unit, period as f64).map_err(memory)
    }, || cci_exact_window_with(&bar, rows, workspace, || Ok(Some(budget))))
}
}

/// Exact CCI over one finite window without rounding `(h + l + c) / 3` or its window mean.
/// Uses `Δ_j = n·(H_j + L_j + C_j) - Σ_k (H_k + L_k + C_k)` and evaluates
/// `(n · Δ_last) / (0.015 · Σ_j |Δ_j|)` in exact expansions.
#[cold]
#[inline(never)]
fn cci_exact_window<'a>(
    [high, low, close]: [&[f64]; 3],
    rows: std::ops::RangeInclusive<usize>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    budget: impl FnOnce() -> Result<Option<&'a SpillBudget>>,
) -> Result<f64> {
    cci_exact_window_with(|j| [high[j], low[j], close[j]], rows, workspace, budget)
}

fn cci_exact_window_with<'a>(
    bar: impl Fn(usize) -> [f64; 3],
    rows: std::ops::RangeInclusive<usize>,
    workspace: &volas_core::materialization::AdmittedWorkspace,
    budget: impl FnOnce() -> Result<Option<&'a SpillBudget>>,
) -> Result<f64> {
    if rows
        .clone()
        .any(|j| bar(j).iter().any(|value| !value.is_finite()))
    {
        return Ok(f64::NAN);
    }
    let last = bar(*rows.end());
    if rows.clone().all(|j| bar(j) == last) {
        return Ok(0.0);
    }
    cci_exact_deviation(bar, rows, budget()?)
        .map_err(|_| crate::admission::spill_error(workspace, "deviation recovery"))
}

fn cci_exact_deviation(
    bar: impl Fn(usize) -> [f64; 3],
    rows: std::ops::RangeInclusive<usize>,
    budget: Option<&SpillBudget>,
) -> std::result::Result<f64, SpillExhausted> {
    let last = *rows.end();
    let pf = rows.clone().count() as f64;
    let mut total = WideExpansion::with_budget(budget);
    for j in rows.clone() {
        for value in bar(j) {
            total.try_add_f64(value)?;
        }
    }
    let mut neg_total = WideExpansion::with_budget(budget);
    neg_total.try_add_signed_sum(&total, -1.0)?;
    drop(total);
    let mut sum_dev = WideExpansion::with_budget(budget);
    let mut num = WideExpansion::with_budget(budget);
    let p_wide = Wide::of(pf);
    for j in rows {
        let mut dev = neg_total.try_clone()?;
        for value in bar(j) {
            dev.try_add_float_product(p_wide, Wide::of(value))?;
        }
        let sign = if dev.is_negative() { -1.0 } else { 1.0 };
        sum_dev.try_add_signed_sum(&dev, sign)?;
        if j == last {
            num = dev;
        }
    }
    if num.is_empty() || sum_dev.is_empty() {
        return Ok(0.0);
    }
    let mut numerator = WideExpansion::with_budget(budget);
    numerator.try_add_scaled(&num, pf)?;
    let mut denominator = WideExpansion::with_budget(budget);
    denominator.try_add_scaled(&sum_dev, 0.015)?;
    Ok(numerator
        .try_divided_by_exact_ref(&denominator)?
        .expect("positive deviation denominator"))
}
