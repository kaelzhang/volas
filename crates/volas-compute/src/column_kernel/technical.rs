//! Position and observation layouts share the same numeric window requests.

use volas_core::{Column, MemoryBudget, ReductionOptions, Result, Validity, VolasError};
use crate::{Clock, IndicatorOptions};

use crate::coords::{ObsCount, RowSpan, WindowSpan};
use crate::missing::{KernelClock, KernelRow};
use crate::window::{WindowMetric, WindowRequest};

use super::{output, run_scoped};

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
    crate::params::validate_period(span)?;
    let len = inputs[0].len();
    let reductions = ReductionOptions {
        skipna: false,
        min_count: 0,
        nan_policy: options.nan_policy,
    };
    run_scoped(
        &inputs,
        origin,
        KernelClock::Window { span },
        options,
        budget,
        |rows, scope| {
            let count = rows.observed_before(len);
            let gather = options.window_clock == Clock::Observations && count != len;
            let joint_mask = INPUTS > 1 && !gather && count != len;
            let mut compact = inputs.map(Clone::clone);
            {
                let mut sink = scope.sink("indicator column bytes");
                let mask = if joint_mask {
                    let mut valid = sink.validity(len)?;
                    for row in 0..len {
                        valid.push(rows.row(row) != KernelRow::Gap)?;
                    }
                    valid.finish()?
                } else {
                    Validity::dense()
                };
                if gather || joint_mask {
                    for (column, input) in compact.iter_mut().zip(inputs) {
                        let capacity = if gather { count } else { len };
                        let values = if gather {
                            let mut values = sink.vec(capacity)?;
                            match rows.observations() {
                                crate::missing::ObservationRows::Dense(range) => {
                                    for row in range {
                                        values.try_push(input.get_f64(row), &mut sink)?;
                                    }
                                }
                                crate::missing::ObservationRows::Selected(indices) => {
                                    for &row in indices {
                                        values.try_push(input.get_f64(row), &mut sink)?;
                                    }
                                }
                            }
                            values
                        } else {
                            let mut values = sink.vec(capacity)?;
                            for row in 0..len {
                                let val = if mask.is_valid(row) { input.get_f64(row) } else { 0.0 };
                                values.try_push(val, &mut sink)?;
                            }
                            values
                        };
                        *column = crate::buf::f64_column_from_admitted(values, mask.clone(), &mut sink)?;
                    }
                }
            }
            let mut results: [Option<Column>; STATISTICS] = std::array::from_fn(|_| None);
            for (slot, (input, metric)) in results.iter_mut().zip(statistics) {
                let request = WindowRequest::Trailing {
                    span: WindowSpan::Fixed(RowSpan(span)),
                    min_periods: ObsCount(minimum),
                    center: false,
                    metric,
                    options: reductions,
                };
                request.validate_operands(&compact[input], None, 0)?;
                let plan = crate::window::WindowPlan::build(&request, &compact[input], None)?;
                *slot = Some(plan.execute_in(scope)?);
            }
            let results = results.map(|result| result.expect("each statistic ran"));
            let mut sink = scope.sink("indicator column bytes");
            let mut outputs: [Option<Column>; OUTPUTS] = std::array::from_fn(|_| None);
            for (index, result) in outputs.iter_mut().enumerate() {
                let mut observed = 0;
                *result = Some(output(
                    &mut sink,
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
    validate_origin(origin, data.len())?;
    let request = WindowRequest::Trailing {
        span: WindowSpan::Fixed(RowSpan(span)),
        min_periods: ObsCount(span),
        center: false,
        metric: kind,
        options: ReductionOptions {
            skipna: false,
            min_count: 0,
            nan_policy: options.nan_policy,
        },
    };
    let result = request.run_with_options(data, None, origin, options, budget)?;
    if matches!(kind, WindowMetric::Min | WindowMetric::Max)
        && result.as_f64().is_some_and(|values| {
            values
                .iter()
                .enumerate()
                .any(|(row, &v)| result.is_valid(row) && v.to_bits() == (-0.0f64).to_bits())
        })
    {
        return result.math_transform(crate::raw::kernels::canonical_zero, budget);
    }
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
    use crate::buf::{admit_f64_vec, contiguous_input, dense_batch_output};
    use crate::missing::is_dense_within_band;

    // Scaled KAMA extends the dense PPO pass to finite prices outside the plain band.
    let ([_, slow], _) = ppo.stages();
    if !slow.kind().is_kama() && !is_dense_within_band(data) {
        return Ok(None);
    }
    let fact = data.input_fact();
    let len = data.len();
    origin
        .checked_add(len)
        .ok_or_else(|| VolasError::Value("PPO range overflows".into()))?;
    let lookback = ppo.lookback();
    dense_batch_output(
        len,
        lookback,
        budget,
        |sink| {
            let prices = contiguous_input(data, sink)?;
            let raw = ppo.pass(&prices, origin, fact.is_bounded(), sink)?;
            drop(prices);
            admit_f64_vec(raw, sink)
        },
    )
    .map(Some)
}
