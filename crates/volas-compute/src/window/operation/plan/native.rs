//! Native and direct-buffer window routes (`Empty`, `EwmDense`, `FirstLast`,
//! `Count`, `Nunique`, `BorrowedStatistic`).

use volas_core::materialization::{AllocPlan, AllocSink, BufferLayout, FundedPlan, VecLayout};
use volas_core::{Column, DType, ReductionOptions, Result};

use super::super::super::EwmMetric;
use super::super::execute::{execute_borrowed_statistic, execute_ewm_dense};
use super::super::presence::{
    column_presence, distinct_buckets, distinct_values_funded, integer_output_funded,
    optional_gather_funded, plan_possible_validity, positions, GatherOutputToken,
};
use super::WindowRoute;
use super::super::{WindowMetric, WindowRequest};

pub(super) fn plan_ewm_dense<'a>(
    source: &'a Column,
    other: Option<&'a Column>,
    metric: EwmMetric,
) -> Result<Option<(WindowRoute<'a>, AllocPlan)>> {
    let n = source.len();
    let y = other
        .filter(|_| metric.paired())
        .and_then(crate::missing::dense_f64);
    let Some(x) = crate::missing::dense_f64(source) else {
        return Ok(None);
    };
    if metric.paired() && y.is_none() {
        return Ok(None);
    }
    let mut plan = AllocPlan::empty();
    let out_token = plan.output(BufferLayout::<f64>::new(n))?;
    Ok(Some((WindowRoute::EwmDense { x, y, out_token }, plan)))
}

pub(super) fn plan_first_last<'a>(
    source: &'a Column,
    window: usize,
    min_periods: usize,
    forward: usize,
    last: bool,
    options: ReductionOptions,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let n = source.len();
    let utf8_payload_bytes = if source.dtype() == DType::Utf8 {
        let mut bytes = 0usize;
        for p in positions(source, window, min_periods, forward, last, options) {
            if let Some(s) = p
                .filter(|&i| source.is_valid(i))
                .and_then(|i| source.str_at(i))
            {
                bytes = bytes.saturating_add(s.len());
            }
        }
        bytes
    } else {
        0
    };
    let required_min = min_periods.max(options.min_count).max(1);
    let mut plan = AllocPlan::empty();
    let values_token = GatherOutputToken::plan_output(source, utf8_payload_bytes, &mut plan)?;
    let validity_token =
        plan_possible_validity(&mut plan, n, window, forward, required_min, source, None)?;
    Ok((
        WindowRoute::FirstLast {
            window,
            forward,
            last,
            values_token,
            validity_token,
        },
        plan,
    ))
}

pub(super) fn plan_count<'a>(
    source: &'a Column,
    window: usize,
    min_periods: usize,
    forward: usize,
    options: ReductionOptions,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let n = source.len();
    let required_min = min_periods.max(options.min_count);
    let mut plan = AllocPlan::empty();
    let values_token = plan.output(BufferLayout::<i64>::new(n))?;
    let validity_token =
        plan_possible_validity(&mut plan, n, window, forward, required_min, source, None)?;
    Ok((
        WindowRoute::Count {
            window,
            forward,
            values_token,
            validity_token,
        },
        plan,
    ))
}

pub(super) fn plan_nunique<'a>(
    source: &'a Column,
    window: usize,
    min_periods: usize,
    forward: usize,
    options: ReductionOptions,
) -> Result<(WindowRoute<'a>, AllocPlan)> {
    let n = source.len();
    let required_min = min_periods.max(options.min_count);
    let buckets = distinct_buckets(n, window);
    let mut plan = AllocPlan::empty();
    let out_token = plan.output(BufferLayout::<i64>::new(n))?;
    let counts_token = plan.scratch(VecLayout::<(u64, usize)>::new(buckets))?;
    plan.release_scratch(&counts_token);
    let validity_token =
        plan_possible_validity(&mut plan, n, window, forward, required_min, source, None)?;
    Ok((
        WindowRoute::Nunique {
            window,
            forward,
            out_token,
            counts_token,
            validity_token,
        },
        plan,
    ))
}

pub(super) fn plan_borrowed_statistic<'a>(
    request: WindowRequest,
    source: &'a Column,
    window: usize,
    min_periods: usize,
    metric: WindowMetric,
    options: ReductionOptions,
) -> Result<Option<(WindowRoute<'a>, AllocPlan)>> {
    let Some(data) = request.borrowed_statistic_input(source) else {
        return Ok(None);
    };
    let minimum = metric
        .mathematical_minimum()
        .max(min_periods)
        .max(options.min_count);
    let mut plan = AllocPlan::empty();
    let out_token = plan.output(BufferLayout::<f64>::new(source.len()))?;
    Ok(Some((
        WindowRoute::BorrowedStatistic {
            data,
            window,
            minimum,
            out_token,
        },
        plan,
    )))
}

pub(super) fn execute_native(
    request: WindowRequest,
    source: &Column,
    route: &WindowRoute<'_>,
    funded: &FundedPlan<'_, '_>,
    aux_sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    match *route {
        WindowRoute::Empty => match request {
            WindowRequest::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => source.slice_in(0, 0, aux_sink),
            WindowRequest::Trailing {
                metric: WindowMetric::Count | WindowMetric::Nunique,
                ..
            } => Ok(Column::i64(Vec::new())),
            _ => Ok(Column::f64(Vec::new())),
        },
        WindowRoute::EwmDense { x, y, out_token } => {
            let WindowRequest::Ewm {
                alpha,
                adjust,
                clock,
                min_periods,
                metric,
                ..
            } = request
            else {
                unreachable!("EwmDense route requires Ewm request");
            };
            execute_ewm_dense(x, y, alpha, adjust, clock, min_periods, metric, out_token, funded)
        }
        WindowRoute::FirstLast {
            window,
            forward,
            last,
            values_token,
            validity_token,
        } => {
            let WindowRequest::Trailing { min_periods, options, .. } = request else {
                unreachable!("FirstLast route requires Trailing request");
            };
            let pos = positions(source, window, min_periods.0, forward, last, options);
            optional_gather_funded(source, pos, values_token, validity_token, funded)
        }
        WindowRoute::Count {
            window,
            forward,
            values_token,
            validity_token,
        } => {
            let WindowRequest::Trailing { min_periods, options, .. } = request else {
                unreachable!("Count route requires Trailing request");
            };
            let rows = column_presence(source, window, forward);
            let cells = rows.map(|row| {
                (row.covered >= min_periods.0 && row.count >= options.min_count)
                    .then_some(row.count as i64)
            });
            integer_output_funded(cells, values_token, validity_token, funded)
        }
        WindowRoute::Nunique {
            window,
            forward,
            out_token,
            counts_token,
            validity_token,
        } => {
            let WindowRequest::Trailing { min_periods, options, .. } = request else {
                unreachable!("Nunique route requires Trailing request");
            };
            distinct_values_funded(
                source,
                window,
                forward,
                min_periods.0,
                options,
                out_token,
                counts_token,
                validity_token,
                funded,
                aux_sink,
            )
        }
        WindowRoute::BorrowedStatistic {
            data,
            window,
            minimum,
            out_token,
        } => {
            let WindowRequest::Trailing { metric, .. } = request else {
                unreachable!("BorrowedStatistic route requires Trailing request");
            };
            execute_borrowed_statistic(metric, data, window, minimum, out_token, funded, aux_sink)
        }
        _ => unreachable!("non-native route passed to execute_native"),
    }
}
