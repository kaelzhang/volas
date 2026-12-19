//! Relative Vigor Index and its signal, with batch continuation states.

use super::resume;
use crate::guard::Slide;
use crate::raw::kernels::SMA_STATE;
use volas_core::materialization::AllocSink;
use volas_numeric::algebra::{ratio_needs_recovery, WEIGHTED_FLOOR};
use volas_numeric::quotient::QuotientSum;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

/// Batch computation admitted under `workspace`.
pub fn relative_vigor_pass(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    relative_vigor_pass_with(open, high, low, close, n, false, workspace)
}

/// Batch pass whose original prices are inside the magnitude band when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_pass_with(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    bounded: bool,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    relative_vigor_batch(
        [open, high, low, close],
        n,
        Some(bounded),
        false,
        workspace,
    )
}

/// Materialize an RVI line with the caller's range proof.
pub fn relative_vigor_batch(
    prices @ [open, high, low, close]: [&[f64]; 4],
    n: usize,
    band: Option<bool>,
    signal: bool,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    if !crate::missing::same_len(&prices) {
        return Ok(Vec::new());
    }
    let rows = close.len();
    if n == 0 {
        return crate::buf::alloc_filled_vec(workspace, rows, f64::NAN).map(|(v, _)| v);
    }
    let slide = Slide::<1>::at(0);
    let mut previous = [0.0; 2 * SMA_STATE + 3];
    let mut next = [0.0; 2 * SMA_STATE + 3];
    for leg in previous[..2 * SMA_STATE].chunks_exact_mut(SMA_STATE) {
        slide.write_state(leg);
    }
    let words = resume::rvi_state_len(signal);
    let (mut out, _out_owner) = workspace.vec(rows)?.into_parts();
    for row in 0..rows {
        let value = if band == Some(true) {
            resume::relative_vigor_row::<true>(
                open, high, low, close, n, signal, row, &previous[..words], &mut next[..words], workspace, 0,
            )?
        } else {
            resume::relative_vigor_row::<false>(
                open, high, low, close, n, signal, row, &previous[..words], &mut next[..words], workspace, 0,
            )?
        }
        .unwrap_or(f64::NAN);
        out.push(value);
        previous[..words].copy_from_slice(&next[..words]);
    }
    Ok(out)
}

#[inline]
pub(super) fn rvi_ratio(
    [num, den]: [f64; 2],
    prices: [&[f64]; 4],
    n: usize,
    row: usize,
    workspace: &mut AllocSink<'_, '_>,
    _live: u128,
) -> volas_core::Result<f64> {
    if n == 0 || row < n.saturating_add(2) {
        return Ok(f64::NAN);
    }
    rvi_project_ratio([num, den], || {
        let spill = workspace.admit_wide_spill()?;
        let memory = |_| workspace.over_budget_for_spill("rvi quotient recovery");
        let Some((w_num, w_den)) = rvi_wide_parts_with(|i| prices.map(|values| values[i]), n, row, &spill).map_err(memory)? else {
            return Ok(None);
        };
        QuotientSum::try_ratio_of_expansions(&w_num, w_den).map(Some).map_err(memory)
    })
}

#[inline(always)]
fn rvi_project_ratio(
    [num, den]: [f64; 2],
    recover: impl FnOnce() -> volas_core::Result<Option<f64>>,
) -> volas_core::Result<f64> {
    let ratio = num / den;
    if !num.is_finite()
        || !den.is_finite()
        || num.abs() <= WEIGHTED_FLOOR
        || den.abs() <= WEIGHTED_FLOOR
        || ratio_needs_recovery(ratio, num, den)
    {
        Ok(recover()?.unwrap_or(ratio))
    } else {
        Ok(ratio)
    }
}

#[cold]
fn rvi_wide_parts_with<'a>(
    bar: impl Fn(usize) -> [f64; 4],
    n: usize,
    row: usize,
    budget: &'a SpillBudget,
) -> Result<Option<(WideExpansion<'a>, WideExpansion<'a>)>, SpillExhausted> {
    let mut num = WideExpansion::with_budget(budget);
    let mut den = WideExpansion::with_budget(budget);
    for i in row + 1 - n..=row {
        for (lag, weight) in [1.0, 2.0, 2.0, 1.0].into_iter().enumerate() {
            let prices @ [open, high, low, close] = bar(i - lag);
            if prices.iter().any(|price| !price.is_finite()) {
                return Ok(None);
            }
            num.try_add_bounded(Wide::difference(close, open) * Wide::of(weight))?;
            den.try_add_bounded(Wide::difference(high, low) * Wide::of(weight))?;
        }
    }
    Ok(Some((num, den)))
}

#[cold]
#[inline(never)]
pub(super) fn rvi_signal_wide(
    rows: [f64; 4],
    prices: [&[f64]; 4],
    n: usize,
    row: usize,
    workspace: &mut AllocSink<'_, '_>,
    _live: u128,
) -> volas_core::Result<f64> {
    if rows.iter().all(|v| v.is_finite()) {
        return Ok(resume::swma4_wide(rows));
    }
    let spill = workspace.admit_wide_spill()?;
    rvi_signal_wide_with(rows, n, row, |i| prices.map(|values| values[i]), &spill, workspace)
}

#[cold]
fn rvi_signal_wide_with(
    rows: [f64; 4],
    n: usize,
    row: usize,
    bar: impl Fn(usize) -> [f64; 4],
    spill: &SpillBudget,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<f64> {
    if rows.iter().all(|v| v.is_finite()) {
        return Ok(resume::swma4_wide(rows));
    }
    let memory = |_| workspace.over_budget_for_spill("rvi quotient recovery");
    let mut sum = QuotientSum::default();
    for (lag, (value, weight)) in rows.into_iter().zip([1.0, 2.0, 2.0, 1.0]).enumerate() {
        let weight = Wide::of(weight);
        if value.is_finite() {
            sum.try_add_product_in(Wide::of(value), weight, spill).map_err(memory)?;
        } else if let Some((num, den)) = rvi_wide_parts_with(&bar, n, row - lag, spill).map_err(memory)? {
            sum.try_add_weighted_expansion_ratio_in(&num, &den, weight, spill)
                .map_err(memory)?;
        } else {
            return Ok(resume::swma4_wide(rows));
        }
    }
    sum.divided_by(Wide::of(6.0), spill).map_err(memory)
}

volas_numeric::fma_dispatch! {
/// Read the line or its signal from a complete, oldest-first bar window.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn rvi_borrowed(
    n: usize,
    signal: bool,
    bar: impl Fn(usize) -> [f64; 4],
    budget: &SpillBudget,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<f64> {
    use volas_numeric::exact::Csum;

    let memory = |_| workspace.over_budget_for_spill("rvi quotient recovery");
    let line = |row| -> volas_core::Result<f64> {
        let differences = |index| {
            let [open, high, low, close] = bar(index);
            [close - open, high - low]
        };
        let terms = |i| [
            resume::swma4_at(|j| differences(j)[0], i),
            resume::swma4_at(|j| differences(j)[1], i),
        ];
        let span = row + 1 - n..=row;
        let sums = Csum::try_of_rows(span.clone().map(terms), budget).map_err(memory)?;
        // Match the rolling SMA legs, including windows whose exact sums
        // need more words than a Csum or whose sums overflow before division.
        let means = [
            volas_numeric::algebra::try_mean_in(&sums[0], n as f64, || span.clone().map(|i| (1.0, terms(i)[0])), budget).map_err(memory)?,
            volas_numeric::algebra::try_mean_in(&sums[1], n as f64, || span.clone().map(|i| (1.0, terms(i)[1])), budget).map_err(memory)?,
        ];
        rvi_project_ratio(means, || {
            let Some((w_num, w_den)) = rvi_wide_parts_with(&bar, n, row, budget).map_err(memory)? else {
                return Ok(None);
            };
            QuotientSum::try_ratio_of_expansions(&w_num, w_den).map(Some).map_err(memory)
        })
    };
    let row = n + 2 + 3 * usize::from(signal);
    if !signal { return line(row); }
    let mut rows = [0.0; 4];
    for (lag, slot) in rows.iter_mut().enumerate() {
        *slot = line(row - lag)?;
    }
    let value = resume::swma4_at(|i| rows[row - i], row);
    if value.is_finite() { Ok(value) } else { rvi_signal_wide_with(rows, n, row, bar, budget, workspace) }
}
}

/// Batch computation admitted under `workspace`.
pub fn relative_vigor_signal_pass(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    relative_vigor_signal_pass_with(open, high, low, close, n, false, workspace)
}

/// Batch pass with its original prices known bounded when `bounded` is true.
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_signal_pass_with(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    n: usize,
    bounded: bool,
    workspace: &mut AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    relative_vigor_batch(
        [open, high, low, close],
        n,
        Some(bounded),
        true,
        workspace,
    )
}
