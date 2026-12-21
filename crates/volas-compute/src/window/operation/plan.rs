//! Single-owner window execution plan driving both `planned_bytes` and funded execution.

mod native;
mod numeric;

use volas_core::materialization::{
    AllocPlan, AllocSink, BudgetScope, BufferLayout, FundedPlan, LayoutToken, ScratchGuard,
    ValidityLayout, VecLayout, WideSpillLayout,
};
use volas_core::{Column, Reduction, Result};
use volas_numeric::SpillBudget;

use crate::missing::ObservationPlanTokens;
use super::super::sliding_reduction::SlidingTokens;
use super::execute::{converted_pair, dense_reduction_operands, MetricWorkspaceTokens};
use super::presence::GatherOutputToken;
use super::{forward_padding, span_rows, WindowMetric, WindowRequest};

#[derive(Debug)]
pub(super) enum WindowRoute<'a> {
    Empty,
    EwmDense {
        x: &'a [f64],
        y: Option<&'a [f64]>,
        out_token: LayoutToken<BufferLayout<f64>>,
    },
    EwmGeneral {
        obs_tokens: ObservationPlanTokens,
        x_token: Option<LayoutToken<VecLayout<f64>>>,
        y_token: Option<LayoutToken<VecLayout<f64>>>,
        out_token: LayoutToken<BufferLayout<f64>>,
    },
    FirstLast {
        window: usize,
        forward: usize,
        last: bool,
        values_token: GatherOutputToken,
        validity_token: Option<LayoutToken<ValidityLayout>>,
    },
    Count {
        window: usize,
        forward: usize,
        values_token: LayoutToken<BufferLayout<i64>>,
        validity_token: Option<LayoutToken<ValidityLayout>>,
    },
    Nunique {
        window: usize,
        forward: usize,
        out_token: LayoutToken<BufferLayout<i64>>,
        counts_token: LayoutToken<VecLayout<(u64, usize)>>,
        validity_token: Option<LayoutToken<ValidityLayout>>,
    },
    BorrowedStatistic {
        data: &'a [f64],
        window: usize,
        minimum: usize,
        out_token: LayoutToken<BufferLayout<f64>>,
    },
    DenseReduction {
        right: &'a Column,
        window: usize,
        forward: usize,
        minimum: usize,
        x_token: Option<LayoutToken<VecLayout<f64>>>,
        y_token: Option<LayoutToken<VecLayout<f64>>>,
        padded_out_token: Option<LayoutToken<VecLayout<f64>>>,
        workspace_tokens: MetricWorkspaceTokens,
        validity_token: Option<LayoutToken<ValidityLayout>>,
        out_token: LayoutToken<BufferLayout<f64>>,
    },
    SlidingReduction {
        window: usize,
        forward: usize,
        reduction: Reduction,
        effective_min: usize,
        spill_token: Option<LayoutToken<WideSpillLayout>>,
        sliding_tokens: SlidingTokens,
        out_token: LayoutToken<BufferLayout<f64>>,
        validity_token: Option<LayoutToken<ValidityLayout>>,
    },
    GeneralTrailing {
        forward: usize,
        obs_tokens: ObservationPlanTokens,
        x_token: Option<LayoutToken<VecLayout<f64>>>,
        y_token: Option<LayoutToken<VecLayout<f64>>>,
        padded_out_token: Option<LayoutToken<VecLayout<f64>>>,
        workspace_tokens: MetricWorkspaceTokens,
        validity_token: Option<LayoutToken<ValidityLayout>>,
        out_token: LayoutToken<BufferLayout<f64>>,
    },
}

/// Validated, single-owner execution plan for a [`WindowRequest`] bound to its operands.
///
/// Both [`WindowPlan::planned_bytes`] and funded execution dispatch from the same
/// resolved route and typed [`AllocPlan`] tokens so pricing and execution cannot drift.
#[derive(Debug)]
pub struct WindowPlan<'a> {
    request: WindowRequest,
    source: &'a Column,
    other: Option<&'a Column>,
    route: WindowRoute<'a>,
    alloc_plan: AllocPlan,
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
                alloc_plan: AllocPlan::empty(),
            });
        }
        let (route, alloc_plan) = match request {
            WindowRequest::Ewm { metric, nan_policy, .. } => {
                if let Some(dense) = native::plan_ewm_dense(source, other, metric)? {
                    dense
                } else {
                    numeric::plan_ewm_general(source, other, metric.paired(), nan_policy)?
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
                    )?,
                    WindowMetric::Count => {
                        native::plan_count(source, window, min_periods.0, forward, options)?
                    }
                    WindowMetric::Nunique => {
                        native::plan_nunique(source, window, min_periods.0, forward, options)?
                    }
                    _ => {
                        if let Some(borrowed) = native::plan_borrowed_statistic(
                            request,
                            source,
                            window,
                            min_periods.0,
                            metric,
                            options,
                        )? {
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
                                        options,
                                    )?
                                }
                            } else {
                                numeric::plan_sliding_reduction(
                                    reduction,
                                    source,
                                    other,
                                    window,
                                    forward,
                                    effective_min,
                                    options,
                                )?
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
            alloc_plan,
        })
    }

    /// Scan-free lower bound on both `planned_bytes` and `retained_bytes`,
    /// derived strictly from column metadata so admission precedes value reads (`M16`).
    pub(super) fn admission_floor_plan(
        request: WindowRequest,
        source: &Column,
        other: Option<&Column>,
    ) -> Result<AllocPlan> {
        let n = source.len();
        if n == 0 {
            return Ok(AllocPlan::empty());
        }
        let mut plan = AllocPlan::empty();
        match request {
            WindowRequest::Trailing {
                span,
                min_periods,
                center,
                metric,
                options,
            } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                let (required_min, right) = match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        GatherOutputToken::plan_output(source, 0, &mut plan)?;
                        (min_periods.0.max(options.min_count).max(1), None)
                    }
                    WindowMetric::Count | WindowMetric::Nunique => {
                        plan.output(BufferLayout::<i64>::new(n))?;
                        (min_periods.0.max(options.min_count), None)
                    }
                    _ => {
                        plan.output(BufferLayout::<f64>::new(n))?;
                        (
                            metric
                                .mathematical_minimum()
                                .max(min_periods.0.max(options.min_count)),
                            other.filter(|_| metric.paired()),
                        )
                    }
                };
                super::presence::plan_possible_validity(
                    &mut plan,
                    n,
                    window,
                    forward,
                    required_min,
                    source,
                    right,
                )?;
            }
            WindowRequest::Ewm { .. } => {
                plan.output(BufferLayout::<f64>::new(n))?;
            }
        }
        Ok(plan)
    }

    /// Underlying composable [`AllocPlan`] for this window execution.
    #[inline]
    pub fn alloc_plan(&self) -> &AllocPlan {
        &self.alloc_plan
    }

    /// Exact structural working-set peak in bytes for this plan.
    #[inline]
    pub fn planned_bytes(&self) -> u128 {
        self.alloc_plan.peak_bytes()
    }

    /// Retained output column bytes for this plan.
    #[inline]
    pub fn retained_bytes(&self) -> u128 {
        self.alloc_plan.retained_bytes()
    }

    /// Fund this plan on `scope` and execute every scratch and output allocation through it.
    pub fn execute_in(&self, scope: &mut BudgetScope<'_>) -> Result<Column> {
        let ledger = scope.ledger();
        let funded = self
            .alloc_plan
            .fund(scope, "windowed column bytes", self.source.len())?;
        let mut aux_budget = ledger.open_budget();
        let mut aux_scope = aux_budget.scope();
        let mut aux_sink = aux_scope.sink("windowed column bytes");
        self.execute_funded(&funded, &mut aux_sink)
    }

    /// Extract the resolved execution route, releasing the builder's `AllocPlan` storage.
    #[inline]
    pub(super) fn into_route(self) -> WindowRoute<'a> {
        self.route
    }

    pub(super) fn execute_funded(
        &self,
        funded: &FundedPlan<'_, '_>,
        aux_sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        let mut shared_spill = None;
        Self::execute_route(
            self.request,
            self.source,
            self.other,
            &self.route,
            funded,
            aux_sink,
            &mut shared_spill,
        )
    }

    pub(super) fn execute_route<'f>(
        request: WindowRequest,
        source: &Column,
        other: Option<&Column>,
        route: &WindowRoute<'_>,
        funded: &'f FundedPlan<'_, '_>,
        aux_sink: &mut AllocSink<'_, '_>,
        shared_spill: &mut Option<ScratchGuard<'f, SpillBudget>>,
    ) -> Result<Column> {
        match route {
            WindowRoute::Empty
            | WindowRoute::EwmDense { .. }
            | WindowRoute::FirstLast { .. }
            | WindowRoute::Count { .. }
            | WindowRoute::Nunique { .. }
            | WindowRoute::BorrowedStatistic { .. } => {
                native::execute_native(request, source, route, funded, aux_sink)
            }
            WindowRoute::EwmGeneral { .. }
            | WindowRoute::DenseReduction { .. }
            | WindowRoute::SlidingReduction { .. }
            | WindowRoute::GeneralTrailing { .. } => numeric::execute_numeric(
                request,
                source,
                other,
                route,
                funded,
                aux_sink,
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
        let n = 1024;
        let col = Column::f64((0..n).map(|i| i as f64).collect());
        let mut expected_f64 = AllocPlan::empty();
        expected_f64.output(BufferLayout::<f64>::new(n)).unwrap();
        expected_f64.output(ValidityLayout::new(n)).unwrap();
        let mut expected_i64 = AllocPlan::empty();
        expected_i64.output(BufferLayout::<i64>::new(n)).unwrap();
        expected_i64.output(ValidityLayout::new(n)).unwrap();

        let cases = [
            (trailing_req(3, 3, true, WindowMetric::Mean), None, expected_f64.peak_bytes()),
            (trailing_req(4, 4, true, WindowMetric::Count), None, expected_i64.peak_bytes()),
            (trailing_req(3, 3, true, WindowMetric::Nunique), None, expected_i64.peak_bytes()),
            (trailing_req(3, 3, true, WindowMetric::Corr), Some(&col), expected_f64.peak_bytes()),
            (trailing_req(3, 3, true, WindowMetric::First), None, expected_f64.peak_bytes()),
        ];

        for (req, other, expected_floor) in cases {
            let floor = WindowPlan::admission_floor_plan(req, &col, other).unwrap();
            let full = WindowPlan::build(&req, &col, other).unwrap();
            assert_eq!(floor.peak_bytes(), expected_floor, "{req:?}");
            assert!(
                floor.peak_bytes() <= full.planned_bytes(),
                "floor {} exceeded full plan {} for {req:?}",
                floor.peak_bytes(),
                full.planned_bytes(),
            );
            assert!(
                floor.retained_bytes() <= full.retained_bytes(),
                "floor retained {} exceeded full retained {} for {req:?}",
                floor.retained_bytes(),
                full.retained_bytes(),
            );
        }

        // Uncentered dense windows do not over-charge a validity bitmap.
        let mut expected_dense = AllocPlan::empty();
        expected_dense.output(BufferLayout::<f64>::new(n)).unwrap();
        let dense_req = trailing_req(3, 3, false, WindowMetric::Mean);
        let dense_floor = WindowPlan::admission_floor_plan(dense_req, &col, None).unwrap();
        assert_eq!(dense_floor.peak_bytes(), expected_dense.peak_bytes());
    }
}
