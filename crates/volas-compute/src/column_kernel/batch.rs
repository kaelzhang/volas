//! Admit jointly observed operands before dispatching a numerical kernel.

use std::borrow::Cow;
use std::ops::Range;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{AdmittedPlan, Clock, Column, IndicatorOptions, MemoryBudget, PlanSlot, Result, VolasError};

use crate::missing::{KernelClock, KernelRow, ObservationPlan, ObservationRows, validate_inputs};

use super::{admit, contiguous_input, contiguous_input_bytes, is_dense_float, output, run};

#[derive(Clone, Copy)]
pub(crate) enum Footprint {
    Recursive(usize),
    Trailing(usize),
}

impl Footprint {
    pub(crate) fn lookback(self) -> usize {
        match self {
            Self::Recursive(before) | Self::Trailing(before) => before,
        }
    }
}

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

    fn position(&self, row: usize) -> usize {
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

pub(crate) trait Lines {
    type Columns;
    const COUNT: usize;

    fn publish(
        self, admitted: &mut AdmittedPlan, first: PlanSlot, len: usize,
        read: impl Fn(&[f64], usize) -> Option<f64>,
    ) -> Result<Self::Columns>;
}

impl Lines for Vec<f64> {
    type Columns = Column;
    const COUNT: usize = 1;

    fn publish(
        self, admitted: &mut AdmittedPlan, first: PlanSlot, len: usize,
        read: impl Fn(&[f64], usize) -> Option<f64>,
    ) -> Result<Column> {
        output(admitted, first, len, (0..len).map(|row| read(&self, row)))
    }
}

impl Lines for (Vec<f64>, Vec<f64>) {
    type Columns = (Column, Column);
    const COUNT: usize = 2;

    fn publish(
        self, admitted: &mut AdmittedPlan, first: PlanSlot, len: usize,
        read: impl Fn(&[f64], usize) -> Option<f64>,
    ) -> Result<Self::Columns> {
        Ok((
            self.0.publish(admitted, first, len, &read)?,
            self.1.publish(admitted, first.offset(1), len, read)?,
        ))
    }
}

impl Lines for Option<Vec<f64>> {
    type Columns = Option<Column>;
    const COUNT: usize = 1;

    fn publish(
        self, admitted: &mut AdmittedPlan, first: PlanSlot, len: usize,
        read: impl Fn(&[f64], usize) -> Option<f64>,
    ) -> Result<Self::Columns> {
        match self {
            Some(values) => values.publish(admitted, first, len, read).map(Some),
            None => {
                admitted.claim_external(first, 0);
                Ok(None)
            }
        }
    }
}

/// Generic kernels receive equal-length operands. Output readiness depends on
/// the span or seed, and each output is projected onto the original labels.
pub(crate) fn evaluate<const N: usize, T: Lines>(
    inputs: [&Column; N], footprint: Footprint, options: IndicatorOptions, budget: &mut MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], AdmittedWorkspace) -> Result<T>,
) -> Result<T::Columns> {
    evaluate_with_layout(inputs, footprint, None, options, budget, |inputs, workspace, _| kernel(inputs, workspace))
}

/// A position window can read different lag ranges from its operands.
pub(crate) fn evaluate_with_support<const N: usize>(
    inputs: [&Column; N], lookback: usize, lags: [&[(usize, usize)]; N],
    options: IndicatorOptions, budget: &mut MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], AdmittedWorkspace) -> Result<Vec<f64>>,
) -> Result<Column> {
    evaluate_with_layout(inputs, Footprint::Trailing(lookback), Some(lags), options, budget,
        |inputs, workspace, _| kernel(inputs, workspace))
}

pub(crate) fn evaluate_with_layout<const N: usize, T: Lines>(
    inputs: [&Column; N], footprint: Footprint, support: Option<[&[(usize, usize)]; N]>,
    options: IndicatorOptions, budget: &mut MemoryBudget,
    kernel: impl FnOnce([&[f64]; N], AdmittedWorkspace, &Layout<'_>) -> Result<T>,
) -> Result<T::Columns> {
    let len = inputs[0].len();
    let recursive = matches!(footprint, Footprint::Recursive(_));
    let lookback = footprint.lookback();
    let clock = if recursive { KernelClock::Recursive }
        else { KernelClock::Window { span: lookback.saturating_add(1) } };
    if inputs.iter().all(|input| is_dense_float(input)) {
        validate_inputs(&inputs, &(0..len), clock, volas_core::NanPolicy::Propagate)?;
        let staging: u128 = inputs.iter().map(|input| contiguous_input_bytes(input)).sum();
        let output_bytes = len as u128 * T::COUNT as u128 * size_of::<f64>() as u128;
        return admit(len, T::COUNT, staging + output_bytes, budget, |workspace, admitted, first| {
            let mut operands: [Cow<'_, [f64]>; N] = std::array::from_fn(|_| Cow::Borrowed(&[] as &[f64]));
            let mut live = 0;
            for (destination, input) in operands.iter_mut().zip(inputs) {
                *destination = contiguous_input(input, workspace, live)?;
                live += contiguous_input_bytes(input);
            }
            let values = kernel(std::array::from_fn(|i| operands[i].as_ref()), workspace.with_resident(live), &Layout::Positions(0..len))?;
            values.publish(admitted, first, len, |output, row| {
                if row < lookback { None } else { output.get(row).copied() }
            })
        });
    }
    run(&inputs, clock, options, T::COUNT, budget, |plan, workspace, admitted, first| {
        let layout = if !recursive && options.window_clock == Clock::Positions {
            Layout::Positions(0..len)
        } else {
            match plan.observations() {
                ObservationRows::Dense(rows) => Layout::Positions(rows),
                ObservationRows::Selected(rows) => Layout::Selected(rows),
            }
        };
        let count = layout.len();
        let positional_support = support.is_some() && options.window_clock == Clock::Positions;
        let class = |input: &Column, row| crate::missing::classify_row(&[input], row, options.nan_policy);
        let poison = recursive.then(|| (0..count).find(|&i| plan.row(layout.position(i)) == KernelRow::NaN)).flatten();
        let end = poison.unwrap_or(count);
        let mut live = 0;
        let mut values: [Cow<'_, [f64]>; N] = std::array::from_fn(|_| Cow::Borrowed(&[] as &[f64]));
        for (destination, input) in values.iter_mut().zip(inputs) {
            if let Layout::Positions(rows) = &layout {
                if recursive || plan.observed_before(rows.end) - plan.observed_before(rows.start) == rows.len() {
                    if let Some(data) = input.as_f64() {
                        *destination = Cow::Borrowed(&data[rows.start..rows.start + end]);
                        continue;
                    }
                }
            }
            let mut data = workspace.alloc_vec(end, live)?;
            data.extend((0..end).map(|row| {
                let position = layout.position(row);
                let row = if positional_support { class(input, position) } else { plan.row(position) };
                if row == KernelRow::Gap { 0.0 } else { input.get_f64(position) }
            }));
            live += data.capacity() as u128 * size_of::<f64>() as u128;
            *destination = Cow::Owned(data);
        }

        // Tally the actual operand supports when they differ by lag.
        let mut classes = Vec::new();
        let mut operand_classes = Vec::new();
        if !recursive && (0..count).any(|i| plan.row(layout.position(i)) != KernelRow::Value) {
            let capacity = count.checked_add(1).ok_or_else(|| VolasError::Memory("indicator span is too large".into()))?;
            if support.is_some() {
                operand_classes = workspace.alloc_vec(capacity, live)?;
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
                live += operand_classes.capacity() as u128 * size_of::<[(usize, usize); N]>() as u128;
            } else {
                classes = workspace.alloc_vec(capacity, live)?;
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
                live += classes.capacity() as u128 * size_of::<(usize, usize)>() as u128;
            }
        }
        workspace.check(end, live + end as u128 * T::COUNT as u128 * size_of::<f64>() as u128)?;
        let result = kernel(std::array::from_fn(|i| values[i].as_ref()), workspace.with_resident(live), &layout)?;
        result.publish(admitted, first, len, |output, row| {
            if !positional_support && plan.row(row) == KernelRow::Gap {
                return None;
            }
            let i = layout.index(row, plan)?;
            if i < lookback {
                return None;
            }
            if poison.is_some_and(|poison| i >= poison) {
                return Some(f64::NAN);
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
            output.get(i).copied()
        })
    })
}
