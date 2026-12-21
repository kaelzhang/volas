//! Native and direct-buffer window routes (`Empty`, `EwmDense`, `FirstLast`,
//! `Count`, `Nunique`, `BorrowedStatistic`).

use volas_core::budget::MemoryReservation;
use volas_core::{Column, DType, ReductionOptions, Result};

use super::super::super::EwmMetric;
use super::super::execute::{execute_borrowed_statistic, execute_ewm_dense};
use super::super::presence::{
    column_presence, distinct_buckets, distinct_values_funded, gather_output_bytes,
    integer_output_funded, optional_gather_funded, positions, possible_validity_bytes,
};
use super::super::{WindowMetric, WindowRequest};
use super::WindowRoute;

pub(super) fn plan_ewm_dense<'a>(
    source: &'a Column,
    other: Option<&'a Column>,
    metric: EwmMetric,
) -> Option<(WindowRoute<'a>, u128, u128)> {
    let n = source.len();
    let y = other
        .filter(|_| metric.paired())
        .and_then(crate::missing::dense_f64);
    let x = crate::missing::dense_f64(source)?;
    if metric.paired() && y.is_none() {
        return None;
    }
    let out = (n as u128).saturating_mul(8);
    Some((WindowRoute::EwmDense { x, y }, out, out))
}

pub(super) fn plan_first_last<'a>(
    source: &'a Column,
    window: usize,
    min_periods: usize,
    forward: usize,
    last: bool,
    options: ReductionOptions,
) -> (WindowRoute<'a>, u128, u128) {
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
    let out = gather_output_bytes(source, utf8_payload_bytes);
    let val = possible_validity_bytes(n, window, forward, required_min, source, None);
    let total = out.saturating_add(val);
    (WindowRoute::FirstLast { window, forward, last }, total, total)
}

pub(super) fn plan_count<'a>(
    source: &'a Column,
    window: usize,
    min_periods: usize,
    forward: usize,
    options: ReductionOptions,
) -> (WindowRoute<'a>, u128, u128) {
    let n = source.len();
    let required_min = min_periods.max(options.min_count);
    let out = (n as u128).saturating_mul(8);
    let val = possible_validity_bytes(n, window, forward, required_min, source, None);
    let total = out.saturating_add(val);
    (WindowRoute::Count { window, forward }, total, total)
}

pub(super) fn plan_nunique<'a>(
    source: &'a Column,
    window: usize,
    min_periods: usize,
    forward: usize,
    options: ReductionOptions,
) -> (WindowRoute<'a>, u128, u128) {
    let n = source.len();
    let required_min = min_periods.max(options.min_count);
    let buckets = distinct_buckets(n, window);
    let out = (n as u128).saturating_mul(8);
    let counts = (buckets as u128).saturating_mul(std::mem::size_of::<(u64, usize)>() as u128);
    let val = possible_validity_bytes(n, window, forward, required_min, source, None);
    let peak = out.saturating_add(counts).max(out.saturating_add(val));
    let retained = out.saturating_add(val);
    (WindowRoute::Nunique { window, forward }, peak, retained)
}

pub(super) fn plan_borrowed_statistic<'a>(
    request: WindowRequest,
    source: &'a Column,
    window: usize,
    min_periods: usize,
    metric: WindowMetric,
    options: ReductionOptions,
) -> Option<(WindowRoute<'a>, u128, u128)> {
    let data = request.borrowed_statistic_input(source)?;
    let minimum = metric
        .mathematical_minimum()
        .max(min_periods)
        .max(options.min_count);
    let out = (source.len() as u128).saturating_mul(8);
    Some((WindowRoute::BorrowedStatistic { data, window, minimum }, out, out))
}

pub(super) fn execute_native(
    request: WindowRequest,
    source: &Column,
    route: &WindowRoute<'_>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Column> {
    match *route {
        WindowRoute::Empty => match request {
            WindowRequest::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => source.slice_funded(0, 0, 0, res),
            WindowRequest::Trailing {
                metric: WindowMetric::Count | WindowMetric::Nunique,
                ..
            } => Ok(Column::i64(Vec::new())),
            _ => Ok(Column::f64(Vec::new())),
        },
        WindowRoute::EwmDense { x, y } => {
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
            execute_ewm_dense(x, y, alpha, adjust, clock, min_periods, metric, res, role)
        }
        WindowRoute::FirstLast {
            window,
            forward,
            last,
        } => {
            let WindowRequest::Trailing { min_periods, options, .. } = request else {
                unreachable!("FirstLast route requires Trailing request");
            };
            let pos = positions(source, window, min_periods.0, forward, last, options);
            optional_gather_funded(source, pos, res, role)
        }
        WindowRoute::Count { window, forward } => {
            let WindowRequest::Trailing { min_periods, options, .. } = request else {
                unreachable!("Count route requires Trailing request");
            };
            let rows = column_presence(source, window, forward);
            let cells = rows.map(|row| {
                (row.covered >= min_periods.0 && row.count >= options.min_count)
                    .then_some(row.count as i64)
            });
            integer_output_funded(cells, res, role)
        }
        WindowRoute::Nunique { window, forward } => {
            let WindowRequest::Trailing { min_periods, options, .. } = request else {
                unreachable!("Nunique route requires Trailing request");
            };
            distinct_values_funded(source, window, forward, min_periods.0, options, res, role)
        }
        WindowRoute::BorrowedStatistic {
            data,
            window,
            minimum,
        } => {
            let WindowRequest::Trailing { metric, .. } = request else {
                unreachable!("BorrowedStatistic route requires Trailing request");
            };
            execute_borrowed_statistic(metric, data, window, minimum, res, role)
        }
        _ => unreachable!("non-native route passed to execute_native"),
    }
}
