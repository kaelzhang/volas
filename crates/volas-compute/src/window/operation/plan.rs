//! Single-owner window execution plan driving both `planned_bytes` and AR7 funded execution.

mod native;
mod numeric;

use volas_core::budget::{MemoryBudget, MemoryReservation};
use volas_core::{Column, Reduction, Result};
use volas_numeric::SpillBudget;

use super::execute::{converted_pair, dense_reduction_operands};
use super::presence::{gather_output_bytes, possible_validity_bytes};
use super::{forward_padding, span_rows, WindowMetric, WindowRequest};

#[derive(Debug)]
pub(super) enum WindowRoute<'a> {
    Empty,
    EwmDense {
        x: &'a [f64],
        y: Option<&'a [f64]>,
    },
    EwmGeneral,
    FirstLast {
        window: usize,
        forward: usize,
        last: bool,
    },
    Count {
        window: usize,
        forward: usize,
    },
    Nunique {
        window: usize,
        forward: usize,
    },
    BorrowedStatistic {
        data: &'a [f64],
        window: usize,
        minimum: usize,
    },
    DenseReduction {
        right: &'a Column,
        window: usize,
        forward: usize,
        minimum: usize,
    },
    SlidingReduction {
        window: usize,
        forward: usize,
        reduction: Reduction,
        effective_min: usize,
    },
    GeneralTrailing {
        forward: usize,
    },
}

/// Validated, single-owner execution plan for a [`WindowRequest`] bound to its operands.
#[derive(Debug)]
pub struct WindowPlan<'a> {
    request: WindowRequest,
    source: &'a Column,
    other: Option<&'a Column>,
    route: WindowRoute<'a>,
    peak_bytes: u128,
    retained_bytes: u128,
}

impl<'a> WindowPlan<'a> {
    /// Validate `req` against `source` (and optional `other`) and build a bound execution plan.
    pub fn build(
        req: &WindowRequest,
        source: &'a Column,
        other: Option<&'a Column>,
    ) -> Result<Self> {
        req.validate_parameters()?;
        req.validate_operand_shapes(source, other)?;
        Self::plan_unchecked(*req, source, other)
    }

    pub(super) fn plan_unchecked(
        request: WindowRequest,
        source: &'a Column,
        other: Option<&'a Column>,
    ) -> Result<Self> {
        let n = source.len();
        if n == 0 {
            return Ok(Self {
                request,
                source,
                other,
                route: WindowRoute::Empty,
                peak_bytes: 0,
                retained_bytes: 0,
            });
        }
        let (route, peak_bytes, retained_bytes) = match request {
            WindowRequest::Ewm { metric, nan_policy, .. } => {
                if let Some(dense) = native::plan_ewm_dense(source, other, metric) {
                    dense
                } else {
                    numeric::plan_ewm_general(source, other, metric.paired(), nan_policy)
                }
            }
            WindowRequest::Trailing { span, min_periods, center, metric, options } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => native::plan_first_last(
                        source,
                        window,
                        min_periods.0,
                        forward,
                        matches!(metric, WindowMetric::Last),
                        options,
                    ),
                    WindowMetric::Count => {
                        native::plan_count(source, window, min_periods.0, forward, options)
                    }
                    WindowMetric::Nunique => {
                        native::plan_nunique(source, window, min_periods.0, forward, options)
                    }
                    _ => {
                        if let Some(borrowed) = native::plan_borrowed_statistic(
                            request,
                            source,
                            window,
                            min_periods.0,
                            metric,
                            options,
                        ) {
                            borrowed
                        } else if let Some(reduction) =
                            metric.reduction().filter(|_| !converted_pair(metric, source, other))
                        {
                            let effective_min = min_periods.0.max(options.min_count);
                            if forward == 0 {
                                if let Some((src, rhs)) =
                                    dense_reduction_operands(metric, source, other)
                                {
                                    let minimum = metric.mathematical_minimum().max(effective_min);
                                    numeric::plan_dense_reduction(
                                        metric, src, rhs, window, forward, minimum,
                                    )?
                                } else {
                                    numeric::plan_sliding_reduction(
                                        reduction,
                                        source,
                                        other,
                                        window,
                                        forward,
                                        effective_min,
                                    )
                                }
                            } else {
                                numeric::plan_sliding_reduction(
                                    reduction,
                                    source,
                                    other,
                                    window,
                                    forward,
                                    effective_min,
                                )
                            }
                        } else {
                            numeric::plan_general_trailing(
                                request,
                                source,
                                other,
                                window,
                                forward,
                                metric,
                            )?
                        }
                    }
                }
            }
        };
        Ok(Self {
            request,
            source,
            other,
            route,
            peak_bytes,
            retained_bytes,
        })
    }

    /// Scan-free lower bound `(peak_bytes, retained_bytes)` derived strictly from
    /// column metadata so admission precedes value reads (`M16`).
    pub(super) fn admission_floor_bytes(
        request: WindowRequest,
        source: &Column,
        other: Option<&Column>,
    ) -> Result<(u128, u128)> {
        let n = source.len();
        if n == 0 {
            return Ok((0, 0));
        }
        let n_u128 = n as u128;
        let (out_bytes, validity_bytes) = match request {
            WindowRequest::Trailing {
                span,
                min_periods,
                center,
                metric,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let (out_bytes, required_min, right) = match metric {
                    WindowMetric::First | WindowMetric::Last => (
                        gather_output_bytes(source, 0),
                        min_periods.0.max(options.min_count).max(1),
                        None,
                    ),
                    WindowMetric::Count | WindowMetric::Nunique => (
                        n_u128.saturating_mul(8),
                        min_periods.0.max(options.min_count),
                        None,
                    ),
                    _ => (
                        n_u128.saturating_mul(8),
                        metric
                            .mathematical_minimum()
                            .max(min_periods.0.max(options.min_count)),
                        other.filter(|_| metric.paired()),
                    ),
                };
                let val_bytes =
                    possible_validity_bytes(n, window, forward, required_min, source, right);
                (out_bytes, val_bytes)
            }
            WindowRequest::Ewm { .. } => (n_u128.saturating_mul(8), 0),
        };
        let total = out_bytes.saturating_add(validity_bytes);
        Ok((total, total))
    }

    /// Structural working-set peak estimate in bytes for this plan.
    #[inline]
    pub fn planned_bytes(&self) -> u128 {
        self.peak_bytes
    }

    /// Retained output column bytes estimate for this plan.
    #[inline]
    pub fn retained_bytes(&self) -> u128 {
        self.retained_bytes
    }

    /// Execute this plan on an AR7 [`MemoryBudget`].
    pub fn execute_on(&self, budget: &MemoryBudget) -> Result<Column> {
        let role = "windowed column bytes";
        let mut res = budget.try_reserve(self.peak_bytes, role)?;
        self.request.validate_operands(self.source, self.other, 0)?;
        res.free();
        let mut shared_spill = None;
        Self::execute_route(
            self.request,
            self.source,
            self.other,
            &self.route,
            &mut res,
            role,
            &mut shared_spill,
        )
    }

    /// Execute this plan on a [`MemoryBudget`].
    pub fn execute_in(&self, budget: &mut MemoryBudget) -> Result<Column> {
        self.execute_on(budget)
    }

    #[inline]
    pub(super) fn into_route(self) -> WindowRoute<'a> {
        self.route
    }

    pub(super) fn execute_route(
        request: WindowRequest,
        source: &Column,
        other: Option<&Column>,
        route: &WindowRoute<'_>,
        res: &mut MemoryReservation,
        role: &'static str,
        shared_spill: &mut Option<SpillBudget>,
    ) -> Result<Column> {
        match route {
            WindowRoute::Empty
            | WindowRoute::EwmDense { .. }
            | WindowRoute::FirstLast { .. }
            | WindowRoute::Count { .. }
            | WindowRoute::Nunique { .. }
            | WindowRoute::BorrowedStatistic { .. } => {
                native::execute_native(request, source, route, res, role)
            }
            WindowRoute::EwmGeneral
            | WindowRoute::DenseReduction { .. }
            | WindowRoute::SlidingReduction { .. }
            | WindowRoute::GeneralTrailing { .. } => numeric::execute_numeric(
                request,
                source,
                other,
                route,
                res,
                role,
                shared_spill,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ObsCount, RowSpan, WindowSpan};
    use volas_core::ReductionOptions;

    fn trailing_req(window: usize, min_periods: usize, center: bool, metric: WindowMetric) -> WindowRequest {
        WindowRequest::Trailing {
            span: WindowSpan::Fixed(RowSpan(window)),
            min_periods: ObsCount(min_periods),
            center,
            metric,
            options: ReductionOptions::default(),
        }
    }

    #[test]
    fn admission_floor_includes_metadata_guaranteed_validity_for_centered_windows() {
        let n: usize = 1024;
        let col = Column::f64((0..n).map(|i| i as f64).collect());
        let expected_with_validity = (n as u128) * 8 + (n.div_ceil(64) as u128) * 8;

        let cases = [
            (trailing_req(3, 3, true, WindowMetric::Mean), None, expected_with_validity),
            (trailing_req(4, 4, true, WindowMetric::Count), None, expected_with_validity),
            (trailing_req(3, 3, true, WindowMetric::Nunique), None, expected_with_validity),
            (trailing_req(3, 3, true, WindowMetric::Corr), Some(&col), expected_with_validity),
            (trailing_req(3, 3, true, WindowMetric::First), None, expected_with_validity),
        ];

        for (req, other, expected_floor) in cases {
            let (floor_peak, floor_retained) = WindowPlan::admission_floor_bytes(req, &col, other).unwrap();
            let full = WindowPlan::build(&req, &col, other).unwrap();
            assert_eq!(floor_peak, expected_floor, "{req:?}");
            assert!(
                floor_peak <= full.planned_bytes(),
                "floor {floor_peak} exceeded full plan {} for {req:?}",
                full.planned_bytes(),
            );
            assert!(
                floor_retained <= full.retained_bytes(),
                "floor retained {floor_retained} exceeded full retained {} for {req:?}",
                full.retained_bytes(),
            );
        }

        // Uncentered dense windows do not over-charge a validity bitmap.
        let dense_req = trailing_req(3, 3, false, WindowMetric::Mean);
        let (dense_floor, _) = WindowPlan::admission_floor_bytes(dense_req, &col, None).unwrap();
        assert_eq!(dense_floor, (n as u128) * 8);
    }
}
