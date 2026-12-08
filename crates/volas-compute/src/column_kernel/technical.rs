//! Position and observation layouts share the same numeric window requests.

use volas_core::{Clock, Column, IndicatorOptions, MemoryBudget, ReductionOptions, Result, Validity, ValiditySpec, VolasError};

use crate::missing::{KernelClock, KernelRow, ObservationRows};
use crate::window::{WindowMetric, WindowRequest};

use super::{output, period, run};

fn trailing<const INPUTS: usize, const STATISTICS: usize, const OUTPUTS: usize>(
    inputs: [&Column; INPUTS],
    span: usize,
    minimum: usize,
    statistics: [(usize, WindowMetric<'static>); STATISTICS],
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    project: impl Fn([Option<f64>; STATISTICS]) -> [Option<f64>; OUTPUTS],
) -> Result<[Column; OUTPUTS]> {
    period(span)?;
    let len = inputs[0].len();
    let reductions = ReductionOptions { skipna: false, min_count: 0, nan_policy: options.nan_policy };
    run(&inputs, KernelClock::Window { span }, options, OUTPUTS, budget, |rows, workspace, admitted, first| {
        let count = rows.observed_before(len);
        let gather = options.window_clock == Clock::Observations && count != len;
        let joint_mask = INPUTS > 1 && !gather && count != len;
        let mut live = 0;
        let mask = if joint_mask {
            let mask_bytes = ValiditySpec::Bitmap { rows: len }.bytes() + 8 * size_of::<usize>() as u128;
            workspace.check(len, mask_bytes)?;
            live += mask_bytes;
            Validity::from_valid_iter(len, (0..len).map(|row| rows.row(row) != KernelRow::Gap))?
        } else {
            Validity::dense()
        };
        let mut compact = inputs.map(Clone::clone);
        if gather || joint_mask {
            for (column, input) in compact.iter_mut().zip(inputs) {
                let capacity = if gather { count } else { len };
                let owner = 6 * size_of::<usize>() as u128;
                let mut values = workspace.alloc_vec(capacity, live + owner)?;
                if gather {
                    match rows.observations() {
                        ObservationRows::Dense(positions) => {
                            values.extend(positions.map(|row| input.get_f64(row)));
                        }
                        ObservationRows::Selected(positions) => {
                            values.extend(positions.iter().map(|&row| input.get_f64(row)));
                        }
                    }
                } else {
                    values.extend((0..len).map(|row| {
                        if mask.is_valid(row) { input.get_f64(row) } else { 0.0 }
                    }));
                }
                live += values.capacity() as u128 * size_of::<f64>() as u128 + owner;
                *column = Column::f64_with(values, mask.clone())?;
            }
        }
        let limit = workspace.with_resident(live).remaining_bytes()
            .ok_or_else(|| VolasError::Memory("indicator inputs exceed the workspace".into()))?;
        let mut scratch = MemoryBudget::with_cap(Some(limit));
        let mut results: [Option<Column>; STATISTICS] = std::array::from_fn(|_| None);
        for (slot, (input, metric)) in results.iter_mut().zip(statistics) {
            let request = WindowRequest::Trailing {
                window: span, min_periods: minimum, center: false, metric, options: reductions,
            };
            *slot = Some(request.run(&compact[input], None, &mut scratch)?);
        }
        let results = results.map(|result| result.expect("each statistic ran"));
        let mut outputs: [Option<Column>; OUTPUTS] = std::array::from_fn(|_| None);
        for (index, result) in outputs.iter_mut().enumerate() {
            let slot = first.offset(index);
            let mut observed = 0;
            *result = Some(output(admitted, slot, len, (0..len).map(|row| {
                if rows.row(row) == KernelRow::Gap {
                    return None;
                }
                let at = if gather {
                    let at = observed;
                    observed += 1;
                    at
                } else {
                    row
                };
                let reads = std::array::from_fn(|i| results[i].is_valid(at).then(|| {
                    let value = results[i].get_f64(at);
                    if matches!(statistics[i].1, WindowMetric::Min | WindowMetric::Max) {
                        crate::raw::kernels::canonical_zero(value)
                    } else {
                        value
                    }
                }));
                project(reads)[index]
            }))?);
        }
        Ok(outputs.map(|result| result.expect("each indicator output was written")))
    })
}

pub(crate) fn validate_origin(origin: usize, rows: usize) -> Result<()> {
    origin.checked_add(rows).map(|_| ())
        .ok_or_else(|| volas_core::VolasError::Value("indicator range overflows".into()))
}

pub(crate) fn statistic(
    data: &Column, span: usize, kind: WindowMetric<'static>, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let [result] = trailing([data], span, span, [(0, kind)], options, budget, |values| values)?;
    Ok(result)
}

pub(crate) fn two_statistics<const N: usize>(
    inputs: [&Column; N], span: usize, second: usize,
    kinds: [WindowMetric<'static>; 2], options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<(Column, Column)> {
    let [a, b] = trailing(inputs, span, span, [(0, kinds[0]), (second, kinds[1])], options, budget, |values| values)?;
    Ok((a, b))
}

pub(crate) fn project_pair<const N: usize>(
    inputs: [&Column; N], span: usize, second: usize,
    kinds: [WindowMetric<'static>; 2], options: IndicatorOptions, budget: &mut MemoryBudget,
    combine: impl Fn(f64, f64) -> f64,
) -> Result<Column> {
    let [result] = trailing(inputs, span, span, [(0, kinds[0]), (second, kinds[1])], options, budget, |[a, b]| {
        [a.zip(b).map(|(a, b)| combine(a, b))]
    })?;
    Ok(result)
}

