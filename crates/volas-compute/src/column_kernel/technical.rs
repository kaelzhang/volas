//! Position and observation layouts share the same numeric window requests.

use volas_core::{
    Clock, Column, IndicatorOptions, MemoryBudget, ReductionOptions, Result, Validity,
    ValiditySpec, VolasError, BUFFER_OWNER_BYTES, VALIDITY_OWNER_BYTES,
};

use crate::missing::{KernelClock, KernelRow, ObservationRows};
use crate::window::{WindowMetric, WindowRequest};

use super::{output, period, run};

#[allow(clippy::too_many_arguments)]
fn trailing<const INPUTS: usize, const STATISTICS: usize, const OUTPUTS: usize>(
    inputs: [&Column; INPUTS],
    span: usize,
    minimum: usize,
    statistics: [(usize, WindowMetric); STATISTICS],
    origin: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    project: impl Fn([Option<f64>; STATISTICS]) -> [Option<f64>; OUTPUTS],
) -> Result<[Column; OUTPUTS]> {
    period(span)?;
    let len = inputs[0].len();
    let reductions = ReductionOptions {
        skipna: false,
        min_count: 0,
        nan_policy: options.nan_policy,
    };
    run(
        &inputs,
        origin,
        KernelClock::Window { span },
        options,
        OUTPUTS,
        budget,
        |rows, workspace, admitted, first| {
            let count = rows.observed_before(len);
            let gather = options.window_clock == Clock::Observations && count != len;
            let joint_mask = INPUTS > 1 && !gather && count != len;
            let mut live = 0;
            let mask = if joint_mask {
                let mask_bytes =
                    ValiditySpec::Bitmap { rows: len }.bytes() + BUFFER_OWNER_BYTES + VALIDITY_OWNER_BYTES;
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
                    let owner = BUFFER_OWNER_BYTES;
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
                            if mask.is_valid(row) {
                                input.get_f64(row)
                            } else {
                                0.0
                            }
                        }));
                    }
                    live += values.capacity() as u128 * size_of::<f64>() as u128 + owner;
                    *column = Column::f64_with(values, mask.clone())?;
                }
            }
            let limit = workspace
                .with_resident(live)
                .remaining_bytes()
                .ok_or_else(|| {
                    VolasError::Memory("indicator inputs exceed the workspace".into())
                })?;
            let mut scratch = MemoryBudget::with_cap(Some(limit));
            let mut results: [Option<Column>; STATISTICS] = std::array::from_fn(|_| None);
            for (slot, (input, metric)) in results.iter_mut().zip(statistics) {
                let request = WindowRequest::Trailing {
                    window: span,
                    min_periods: minimum,
                    center: false,
                    metric,
                    options: reductions,
                };
                *slot = Some(request.run(&compact[input], None, &mut scratch)?);
            }
            let results = results.map(|result| result.expect("each statistic ran"));
            let mut outputs: [Option<Column>; OUTPUTS] = std::array::from_fn(|_| None);
            for (index, result) in outputs.iter_mut().enumerate() {
                let slot = first.offset(index);
                let mut observed = 0;
                *result = Some(output(
                    admitted,
                    slot,
                    len,
                    (0..len).map(|row| {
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
                        let reads = std::array::from_fn(|i| {
                            results[i].is_valid(at).then(|| {
                                let value = results[i].get_f64(at);
                                if matches!(statistics[i].1, WindowMetric::Min | WindowMetric::Max)
                                {
                                    crate::raw::kernels::canonical_zero(value)
                                } else {
                                    value
                                }
                            })
                        });
                        project(reads)[index]
                    }),
                )?);
            }
            Ok(outputs.map(|result| result.expect("each indicator output was written")))
        },
    )
}

pub(crate) fn validate_origin(origin: usize, rows: usize) -> Result<()> {
    origin
        .checked_add(rows)
        .map(|_| ())
        .ok_or_else(|| volas_core::VolasError::Value("indicator range overflows".into()))
}

pub(crate) fn statistic(
    data: &Column,
    span: usize,
    kind: WindowMetric,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<Column> {
    let [result] = trailing([data], span, span, [(0, kind)], origin, options, budget, |values| {
        values
    })?;
    Ok(result)
}

pub(crate) fn two_statistics<const N: usize>(
    inputs: [&Column; N],
    span: usize,
    second: usize,
    kinds: [WindowMetric; 2],
    origin: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
) -> Result<(Column, Column)> {
    let [a, b] = trailing(
        inputs,
        span,
        span,
        [(0, kinds[0]), (second, kinds[1])],
        origin,
        options,
        budget,
        |values| values,
    )?;
    Ok((a, b))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_pair<const N: usize>(
    inputs: [&Column; N],
    span: usize,
    second: usize,
    kinds: [WindowMetric; 2],
    origin: usize,
    options: IndicatorOptions,
    budget: &mut MemoryBudget,
    combine: impl Fn(f64, f64) -> f64,
) -> Result<Column> {
    let [result] = trailing(
        inputs,
        span,
        span,
        [(0, kinds[0]), (second, kinds[1])],
        origin,
        options,
        budget,
        |[a, b]| [a.zip(b).map(|(a, b)| combine(a, b))],
    )?;
    Ok(result)
}

/// Evaluate the unbroken finite PPO path in each leg's own price units.
pub(crate) fn ppo_dense_column(
    ppo: crate::raw::indicators::RecursivePpo,
    data: &Column,
    origin: usize,
    budget: &mut MemoryBudget,
) -> Result<Option<Column>> {
    use super::{contiguous_input, contiguous_input_bytes, dense_output};
    use crate::missing::is_dense_within_band;

    if !is_dense_within_band(data) {
        return Ok(None);
    }
    let fact = data.input_fact();
    let len = data.len();
    origin
        .checked_add(len)
        .ok_or_else(|| VolasError::Value("PPO range overflows".into()))?;
    let lookback = ppo.lookback();
    let line_bytes = len as u128 * size_of::<f64>() as u128;
    let state_bytes = ppo.state_len() as u128 * 4 * size_of::<f64>() as u128;
    let input_bytes = contiguous_input_bytes(data);
    let kernel_peak = (2 * line_bytes).max(line_bytes + state_bytes);
    dense_output(
        len,
        lookback,
        input_bytes + kernel_peak,
        budget,
        |workspace| {
            let prices = contiguous_input(data, workspace, 0)?;
            crate::pass::ValueSink::run(Some(workspace.with_resident(input_bytes)), |sink| {
                Ok(ppo.pass(&prices, origin, fact.is_bounded(), sink))
            })
        },
    )
    .map(Some)
}
