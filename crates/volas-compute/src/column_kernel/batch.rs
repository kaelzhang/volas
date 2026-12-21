//! Admit jointly observed operands before dispatching a numerical kernel.

use std::ops::Range;

use volas_core::budget::{
    capacity_overflow, try_alloc_exact_vec, MemoryBudget, MemoryReservation,
};
use volas_core::{Column, Result};
use crate::{Clock, IndicatorOptions};

use crate::missing::{KernelClock, KernelRow, ObservationPlan, ObservationRows, validate_inputs_at};

use crate::buf::{
    drop_contiguous_array, drop_vec, f64_column_from_vec, missing_prefix_validity,
    stage_contiguous_inputs, ContiguousSlice,
};
use super::output;
use crate::missing::is_dense_float;

pub(crate) enum Layout<'a> {
    Positions(Range<usize>),
    Selected(&'a [usize]),
}

impl Layout<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Positions(rows) => rows.len(),
            Self::Selected(rows) => rows.len(),
        }
    }

    pub(crate) fn position(&self, row: usize) -> usize {
        match self {
            Self::Positions(rows) => rows.start + row,
            Self::Selected(rows) => rows[row],
        }
    }

    fn index(&self, position: usize, plan: &ObservationPlan) -> Option<usize> {
        match self {
            Self::Positions(rows) => rows.contains(&position).then(|| position - rows.start),
            Self::Selected(_) => (plan.row(position) != KernelRow::Gap).then(|| plan.observed_before(position)),
        }
    }
}

/// Generic kernels receive equal-length operands. Output readiness depends on
/// the span or seed, and each output is projected onto the original labels.
pub(crate) fn evaluate<const N: usize>(
    inputs: [&Column; N], lookback: usize, origin: usize, options: IndicatorOptions, budget: &MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate_with_layout(inputs, lookback, None, origin, options, budget, |inputs, res, _| kernel(inputs, res))
}

/// Zero-copy alias of [`evaluate`] (every AR7 kernel allocates its returned `Vec<f64>` on `res`).
pub(crate) fn evaluate_admitted<const N: usize>(
    inputs: [&Column; N], lookback: usize, origin: usize, options: IndicatorOptions, budget: &MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate(inputs, lookback, origin, options, budget, kernel)
}

/// A position window can read different lag ranges from its operands.
pub(crate) fn evaluate_with_support<const N: usize>(
    inputs: [&Column; N], lookback: usize, lags: [&[(usize, usize)]; N],
    origin: usize, options: IndicatorOptions, budget: &MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate_with_layout(inputs, lookback, Some(lags), origin, options, budget,
        |inputs, res, _| kernel(inputs, res))
}

/// Alias of [`evaluate_with_support`] for kernels returning a `Vec<f64>` allocated on `res`.
pub(crate) fn evaluate_with_support_admitted<const N: usize>(
    inputs: [&Column; N], lookback: usize, lags: [&[(usize, usize)]; N],
    origin: usize, options: IndicatorOptions, budget: &MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate_with_support(inputs, lookback, lags, origin, options, budget, kernel)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_projected_admitted_in<const N: usize>(
    inputs: [&Column; N], lookback: usize, support: Option<[&[(usize, usize)]; N]>,
    origin: usize, options: IndicatorOptions, res: &mut MemoryReservation,
    preserves_validity: bool,
    project: impl Fn(f64) -> Option<f64>,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation, &Layout<'_>) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate_projected_in(
        inputs, lookback, support, origin, options, res, preserves_validity, project, kernel,
    )
}

pub(crate) fn evaluate_with_layout<const N: usize>(
    inputs: [&Column; N], lookback: usize, support: Option<[&[(usize, usize)]; N]>,
    origin: usize, options: IndicatorOptions, budget: &MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation, &Layout<'_>) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate_projected(inputs, lookback, support, origin, options, budget, true, Some, kernel)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_projected<const N: usize>(
    inputs: [&Column; N], lookback: usize, support: Option<[&[(usize, usize)]; N]>,
    origin: usize, options: IndicatorOptions, budget: &MemoryBudget,
    preserves_validity: bool,
    project: impl Fn(f64) -> Option<f64>,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation, &Layout<'_>) -> Result<Vec<f64>>,
) -> Result<Column> {
    let mut res = budget.try_reserve(0, "indicator column bytes")?;
    evaluate_projected_in(
        inputs, lookback, support, origin, options, &mut res, preserves_validity, project, kernel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_projected_in<const N: usize>(
    inputs: [&Column; N], lookback: usize, support: Option<[&[(usize, usize)]; N]>,
    origin: usize, options: IndicatorOptions, res: &mut MemoryReservation,
    preserves_validity: bool,
    project: impl Fn(f64) -> Option<f64>,
    kernel: impl FnOnce([&[f64]; N], &mut MemoryReservation, &Layout<'_>) -> Result<Vec<f64>>,
) -> Result<Column> {
    let role = "indicator column bytes";
    let len = inputs[0].len();
    let clock = KernelClock::Window { span: lookback.saturating_add(1) };
    if preserves_validity && inputs.iter().all(|input| is_dense_float(input)) {
        validate_inputs_at(&inputs, &(0..len), origin, clock, volas_core::NanPolicy::Propagate)?;
        let operands = stage_contiguous_inputs(inputs, res)?;
        let missing = lookback.min(len);
        let mut values = if len == 0 {
            Vec::new()
        } else {
            let raw = kernel(
                std::array::from_fn(|i| operands[i].as_ref()),
                res,
                &Layout::Positions(0..len),
            )?;
            if raw.len() != len {
                return Err(volas_core::VolasError::Value("incomplete contiguous indicator output".into()));
            }
            drop_contiguous_array(operands, res);
            raw
        };
        values[..missing].fill(0.0);
        let validity = missing_prefix_validity(len, missing);
        return f64_column_from_vec(values, validity, res, role);
    }
    let positional_support = support.is_some() && options.window_clock == Clock::Positions;
    if positional_support {
        validate_inputs_at(&inputs, &(0..len), origin, clock, volas_core::NanPolicy::Propagate)?;
        validate_positional_support(
            &inputs,
            lookback,
            support.expect("positional support"),
            origin,
            options.nan_policy,
        )?;
    } else {
        validate_inputs_at(&inputs, &(0..len), origin, clock, options.nan_policy)?;
    }
    let plan = ObservationPlan::classify(0..len, res, |row| {
        crate::missing::classify_row(&inputs, row, options.nan_policy)
    })?;
    let col = {
        let layout = if options.window_clock == Clock::Positions {
            Layout::Positions(0..len)
        } else {
            match plan.observations() {
                ObservationRows::Dense(rows) => Layout::Positions(rows),
                ObservationRows::Selected(rows) => Layout::Selected(rows),
            }
        };
        let count = layout.len();
        let class = |input: &Column, row| crate::missing::classify_row(&[input], row, options.nan_policy);
        let mut values: [ContiguousSlice<'_>; N] = std::array::from_fn(|_| ContiguousSlice::Borrowed(&[]));
        for (destination, input) in values.iter_mut().zip(inputs) {
            if let Layout::Positions(rows) = &layout {
                if plan.observed_before(rows.end) - plan.observed_before(rows.start) == rows.len() {
                    if let Some(data) = input.as_f64() {
                        *destination = ContiguousSlice::Borrowed(&data[rows.start..rows.end]);
                        continue;
                    }
                }
            }
            let mut data = try_alloc_exact_vec::<f64>(count, res, role)?;
            for row in 0..count {
                let position = layout.position(row);
                let row = if positional_support { class(input, position) } else { plan.row(position) };
                let value = if row == KernelRow::Gap { 0.0 } else { input.get_f64(position) };
                data.push(value);
            }
            *destination = ContiguousSlice::Owned(data);
        }

        // Tally the actual operand supports when they differ by lag.
        let mut classes = Vec::new();
        let mut operand_classes = Vec::new();
        if (0..count).any(|i| plan.row(layout.position(i)) != KernelRow::Value) {
            let capacity = count.checked_add(1).ok_or_else(|| capacity_overflow("indicator span"))?;
            if support.is_some() {
                operand_classes = try_alloc_exact_vec(capacity, res, "indicator span")?;
                let mut counts = [(0, 0); N];
                operand_classes.push(counts);
                for i in 0..count {
                    let row = layout.position(i);
                    for (slot, input) in inputs.iter().enumerate() {
                        match class(input, row) {
                            KernelRow::Gap => counts[slot].0 += 1,
                            KernelRow::NaN => counts[slot].1 += 1,
                            KernelRow::Value => {}
                        }
                    }
                    operand_classes.push(counts);
                }
            } else {
                classes = try_alloc_exact_vec(capacity, res, "indicator span")?;
                let (mut gaps, mut nans) = (0, 0);
                classes.push((gaps, nans));
                for i in 0..count {
                    match plan.row(layout.position(i)) {
                        KernelRow::Gap => gaps += 1,
                        KernelRow::NaN => nans += 1,
                        KernelRow::Value => {}
                    }
                    classes.push((gaps, nans));
                }
            }
        }
        let result = kernel(std::array::from_fn(|i| values[i].as_ref()), res, &layout)?;
        drop_contiguous_array(values, res);
        let col = output(res, len, (0..len).map(|row| {
            if !positional_support && plan.row(row) == KernelRow::Gap {
                return None;
            }
            let i = layout.index(row, &plan)?;
            if i < lookback {
                return None;
            }
            if let Some(support) = support.filter(|_| !operand_classes.is_empty()) {
                let mut nan = false;
                for (slot, ranges) in support.iter().enumerate() {
                    for &(nearest, farthest) in *ranges {
                        let (before_gaps, before_nans) = operand_classes[i - farthest][slot];
                        let (after_gaps, after_nans) = operand_classes[i - nearest + 1][slot];
                        if after_gaps != before_gaps { return None; }
                        nan |= after_nans != before_nans;
                    }
                }
                if nan { return Some(f64::NAN); }
            } else if !classes.is_empty() {
                let (before_gaps, before_nans) = classes[i - lookback];
                let (after_gaps, after_nans) = classes[i + 1];
                if after_gaps != before_gaps {
                    return None;
                }
                if after_nans != before_nans {
                    return Some(f64::NAN);
                }
            }
            result.get(i).copied().and_then(&project)
        }))?;
        drop_vec(result, res);
        drop_vec(classes, res);
        drop_vec(operand_classes, res);
        col
    };
    plan.drop_in(res);
    Ok(col)
}

fn validate_positional_support<const N: usize>(
    inputs: &[&Column; N],
    lookback: usize,
    ranges_by_slot: [&[(usize, usize)]; N],
    origin: usize,
    nan_policy: volas_core::NanPolicy,
) -> Result<()> {
    let len = inputs[0].len();
    if nan_policy != volas_core::NanPolicy::Raise || lookback >= len {
        return Ok(());
    }
    let has_gap = |i: usize| {
        ranges_by_slot.iter().enumerate().any(|(slot, ranges)| {
            ranges.iter().any(|&(nearest, farthest)| {
                ((i - farthest)..=(i - nearest)).any(|r| {
                    crate::missing::classify_row(&[inputs[slot]], r, nan_policy) == KernelRow::Gap
                })
            })
        })
    };
    for j in 0..len {
        for (slot, input) in inputs.iter().enumerate() {
            let Err(err) = crate::missing::validate_nan_row_at(&[input], j, origin + j, nan_policy) else {
                continue;
            };
            let used = ranges_by_slot[slot].iter().any(|&(nearest, farthest)| {
                let lo = j.saturating_add(nearest).max(lookback);
                let hi = j.saturating_add(farthest).min(len - 1);
                lo <= hi && (lo..=hi).any(|i| !has_gap(i))
            });
            if used {
                return Err(err);
            }
        }
    }
    Ok(())
}
