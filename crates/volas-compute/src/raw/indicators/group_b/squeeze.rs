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
    validate_momentum_period(n)?;
    if n > len {
        return alloc_squeeze_nan(len, workspace, 0);
    }
    let hh = kernels::rolling_max_in(high, n, workspace)?;
    let ll = kernels::rolling_min_in(low, n, &workspace.with_resident(hh.capacity() as u128 * 8))?;
    let live = (hh.capacity() + ll.capacity()) as u128 * 8;
    squeeze_momentum_fit(close, &hh, &ll, n, workspace, live)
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
        |acc: &mut WideExpansion<'_>, other: &[Wide], factor: f64| {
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
    Ok(out)
}

/// Whether a generated range advances the observation-clock ATR under Omit.
fn range_participates(range: f64) -> bool {
    !range.is_nan()
}

/// The raw observation and generated-range clocks of Squeeze containment.
#[doc(hidden)]
pub struct SqueezeObservations<'a> {
    inputs: [&'a volas_core::Column; 3],
    period: usize,
}

impl<'a> SqueezeObservations<'a> {
    pub fn new(inputs: [&'a volas_core::Column; 3], period: usize) -> Self {
        Self { inputs, period }
    }

    fn rows(&self, rows: std::ops::Range<usize>) -> impl DoubleEndedIterator<Item = usize> + '_ {
        rows.filter(|&row| {
            crate::missing::classify_row(&self.inputs, row, volas_core::NanPolicy::Omit)
                != crate::missing::KernelRow::Gap
        })
    }

    fn range_at(&self, row: usize, previous: usize) -> bool {
        let [high, low, close] = self.inputs;
        range_participates(ind::projected_true_range([
            high.get_f64(row), low.get_f64(row), close.get_f64(previous),
        ]))
    }

    /// Upper bound for close observations, prior true ranges and their witnesses.
    pub fn frontier_limit(period: usize, closes: usize) -> usize {
        closes.saturating_add(period.saturating_sub(1).saturating_mul(2))
    }

    /// First position after a prefix that supplies both warm-up clocks.
    pub fn earliest(&self, rows: std::ops::Range<usize>, closes: usize) -> usize {
        let need_ranges = closes.saturating_sub(1).max(self.period.saturating_sub(1));
        let mut previous = None;
        let mut ranges = 0;
        for (index, row) in self.rows(rows).enumerate() {
            if previous.is_some_and(|previous| self.range_at(row, previous)) {
                ranges += 1;
            }
            if index + 1 >= closes && ranges >= need_ranges {
                return row + 1;
            }
            previous = Some(row);
        }
        usize::MAX
    }

    /// Emit a bounded raw-coordinate representation in reverse order.
    ///
    /// Keep each participating range together with its immediate close witness.
    /// A hole inside this range suffix can contain only omitted ranges. Such a
    /// range has equal infinite high and low and remains omitted for every
    /// preceding close. This makes the retained raw rows equivalent on replay.
    pub fn frontier(
        &self, rows: std::ops::Range<usize>, closes: usize, mut push: impl FnMut(usize),
    ) {
        let mut closes = closes;
        let mut ranges = self.period.saturating_sub(1);
        let mut newer = None;
        let mut last = None;
        let mut keep = |row| {
            if last != Some(row) {
                push(row);
                last = Some(row);
            }
        };
        for row in self.rows(rows).rev() {
            let mut witness = false;
            if ranges != 0 {
                if let Some(newer) = newer.filter(|&newer| self.range_at(newer, row)) {
                    keep(newer);
                    ranges -= 1;
                    witness = true;
                }
            }
            if witness || closes != 0 {
                keep(row);
            }
            closes = closes.saturating_sub(1);
            if closes == 0 && ranges == 0 {
                break;
            }
            newer = Some(row);
        }
    }
}

/// Calculate containment using the generated true range admitted for this row.
pub(crate) fn ttm_squeeze_on_projected(
    [high, low, close]: [&[f64]; 3],
    n: usize,
    [bb_mult, kc_mult]: [f64; 2],
    workspace: &AdmittedWorkspace,
    omit_range_observations: bool,
    true_range: impl Fn(usize, f64) -> volas_core::Result<f64>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&[high, low, close]) {
        return Ok(Vec::new());
    }
    let len = high.len();
    if n == 0 || n >= len {
        return alloc_squeeze_nan(len, workspace, 0);
    }
    let raw_prices = |j: usize| [high[j], low[j], close[j - 1]];
    let mut tr = workspace.alloc_vec(len, 0)?;
    tr.push(f64::NAN);
    for j in 1..len {
        tr.push(true_range(j, ind::projected_true_range(raw_prices(j)))?);
    }
    let mut tr_bytes = tr.capacity() as u128 * 8;
    let mut selected_ranges = Vec::new();
    if omit_range_observations && tr[1..].iter().any(|&range| !range_participates(range)) {
        let present = tr[1..].iter().filter(|&&range| range_participates(range)).count();
        selected_ranges = workspace.alloc_vec(present + 1, tr_bytes)?;
        selected_ranges.push(0);
        for row in 1..len {
            if range_participates(tr[row]) {
                tr[selected_ranges.len()] = tr[row];
                selected_ranges.push(row);
            }
        }
        tr.truncate(selected_ranges.len());
        tr_bytes += selected_ranges.capacity() as u128 * size_of::<usize>() as u128;
    }
    let prices = |j: usize| raw_prices(selected_ranges.get(j).copied().unwrap_or(j));
    let atr = kernels::sma_internal_pass(&tr, n, &workspace.with_resident(tr_bytes))?;
    let live = tr_bytes + atr.capacity() as u128 * 8;
    let mut out = kernels::rolling_population_deviation(close, n, &workspace.with_resident(live))?;
    out[..n].fill(f64::NAN);
    let mut live = live + out.capacity() as u128 * 8;
    let spill = admit_wide_spill(n, workspace, live)?;
    let memory = || crate::admission::spill_error(workspace, "ttm squeeze widths");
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
        let deviation_at_row = out[i];
        out[i] = f64::NAN;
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
            deviation.try_advance(i, n, len, &|j| close[j]).map_err(|_| memory())?;
            deviation.try_population_std_wide().map_err(|_| memory())?
        } else {
            Wide::of(deviation_at_row)
        };
        let atr = if average_range.is_infinite()
            || (average_range < MOMENT_LOWEST && !flat_range.equal(range_index, n, 0.0, |j| tr[j]))
        {
            let [range] = squeeze_range_rings(&mut wide_range, n, workspace, &mut live, &spill)?;
            range.try_step(range_index, |j| ind::tr_wide(prices(j))).map_err(|_| memory())?;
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
            deviation.try_advance(i, n, len, &|j| close[j]).map_err(|_| memory())?;
            let [upper, lower] = squeeze_range_rings(&mut endpoints, n, workspace, &mut live, &spill)?;
            upper.try_step(range_index, |j| Wide::of(ind::tr_endpoints(prices(j))[0])).map_err(|_| memory())?;
            lower.try_step(range_index, |j| Wide::of(ind::tr_endpoints(prices(j))[1])).map_err(|_| memory())?;
            let upper = upper.finite_expansion().expect("finite upper range endpoints");
            let lower = lower.finite_expansion().expect("finite lower range endpoints");
            deviation.try_compare_population_width(bb_mult, [upper, lower], kc_mult)
                .map_err(|_| memory())?.is_lt()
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
        let budget = volas_core::MemoryBudget::with_cap(Some(0));
        let workspace = budget.workspace("inline variance");
        let spill = crate::admission::admit_wide_spill(2, &workspace, 0).unwrap();
        let mut variance = UnanchoredVariance::with_budget(&spill);
        variance.try_advance(1, 2, data.len(), &|i| data[i]).unwrap();
        let sd = variance.try_population_std_wide().unwrap();
        assert_eq!(sd.value(), min_sub);
    }
}
