//! Observation-clock execution for statistic windows.

use super::execute::missing_prefix_validity_inline;
use super::{
    Column, DType, MemoryBudget, NanPolicy, Result, VolasError, WindowMetric, WindowRequest,
};
use crate::missing::{classify_row, scatter_f64_column, KernelRow};
use crate::{Clock, IndicatorOptions};
use volas_core::materialization::{AllocPlan, BufferLayout, LayoutToken, VecLayout};
use volas_core::Validity;

struct ObservationPlanSummary {
    count: usize,
    compact_dtype: DType,
}

#[derive(Clone, Copy)]
enum CompactBufferToken {
    I64(LayoutToken<BufferLayout<i64>>),
    I32(LayoutToken<BufferLayout<i32>>),
    F32(LayoutToken<BufferLayout<f32>>),
    F64(LayoutToken<BufferLayout<f64>>),
}

impl WindowRequest {
    /// Effective NaN policy for this window request.
    pub fn effective_nan_policy(self) -> NanPolicy {
        match self {
            Self::Trailing { options, .. } => options.nan_policy,
            Self::Ewm { nan_policy, .. } => nan_policy,
        }
    }

    fn with_indicator_options(self, indicator: IndicatorOptions) -> Self {
        match self {
            Self::Trailing { span, min_periods, center, metric, mut options } => {
                options.nan_policy = indicator.nan_policy;
                Self::Trailing { span, min_periods, center, metric, options }
            }
            Self::Ewm { alpha, adjust, clock: _, min_periods, metric, nan_policy: _ } => {
                Self::Ewm {
                    alpha,
                    adjust,
                    clock: indicator.window_clock,
                    min_periods,
                    metric,
                    nan_policy: indicator.nan_policy,
                }
            }
        }
    }

    fn supports_observation_trailing(self, has_other: bool) -> bool {
        matches!(
            self,
            Self::Trailing { center: false, metric, .. }
                if !has_other
                    && !metric.paired()
                    && !matches!(
                        metric,
                        WindowMetric::First | WindowMetric::Last | WindowMetric::Count | WindowMetric::Nunique
                    )
        )
    }

    fn require_observation_trailing(self, has_other: bool) -> Result<()> {
        if !self.supports_observation_trailing(has_other) {
            return Err(VolasError::Value(
                "observation clock is only supported for single-column non-centered numeric statistic windows".into(),
            ));
        }
        Ok(())
    }

    fn has_observation_gaps(self, source: &Column) -> bool {
        if source.has_missing() {
            return true;
        }
        let omit_nan = self.effective_nan_policy() == NanPolicy::Omit && source.dtype().is_float();
        omit_nan
            && !crate::missing::is_dense_float(source)
            && (0..source.len()).any(|row| source.is_valid(row) && source.get_f64(row).is_nan())
    }

    fn prepare_observation_trailing(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
    ) -> Result<Option<ObservationPlanSummary>> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        self.require_observation_trailing(other.is_some())?;
        if !self.has_observation_gaps(source) {
            return Ok(None);
        }
        self.validate_operands(source, other, origin)?;
        let policy = self.effective_nan_policy();
        let count = (0..source.len())
            .filter(|&row| classify_row(&[source], row, policy) != KernelRow::Gap)
            .count();
        let compact_dtype = self.compact_dtype(source.dtype());
        Ok(Some(ObservationPlanSummary { count, compact_dtype }))
    }

    /// Execute this window request under `options` (`window_clock` and `nan_policy`),
    /// reporting input errors at `origin + row` and admitting all temporary and
    /// output buffers against `budget` before allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, options, operand shapes/dtypes, or NaN policies fail,
    /// or if `budget` refuses an allocation.
    pub fn run_with_options(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let request = self.with_indicator_options(options);
        if options.window_clock == Clock::Positions || matches!(request, Self::Ewm { .. }) {
            return request.run_from(source, other, origin, budget);
        }
        request.run_observation_trailing(source, other, origin, budget)
    }

    fn run_observation_trailing(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        self.require_observation_trailing(other.is_some())?;
        let role = "windowed column bytes";
        let n = source.len();
        let ledger = budget.ledger();
        let floor_plan = super::WindowPlan::admission_floor_plan(self, source, None)?;
        let mut scope = budget.scope();
        let floor_funded = floor_plan.fund(&mut scope, role, n)?;
        let Some(summary) = self.prepare_observation_trailing(source, other, origin)? else {
            drop(floor_funded);
            let output = self.run_in_scope(source, other, origin, &mut scope)?;
            scope.commit();
            return Ok(output);
        };
        let count = summary.count;
        if count == 0 {
            let mut zero_plan = AllocPlan::empty();
            let out_token = zero_plan.output(BufferLayout::<f64>::new(n))?;
            let out = if zero_plan.peak_bytes() <= floor_plan.peak_bytes() {
                let mut values = floor_funded.alloc(out_token)?;
                values.resize(n, 0.0);
                let validity = missing_prefix_validity_inline(n, n);
                drop(floor_funded);
                Column::from_f64_buffer(values.finish()?, validity)?
            } else {
                drop(floor_funded);
                let funded = zero_plan.fund(&mut scope, role, n)?;
                let mut values = funded.alloc(out_token)?;
                values.resize(n, 0.0);
                let validity = missing_prefix_validity_inline(n, n);
                drop(funded);
                Column::from_f64_buffer(values.finish()?, validity)?
            };
            scope.commit();
            return Ok(out);
        }
        let policy = self.effective_nan_policy();
        let is_gap = |row: usize| classify_row(&[source], row, policy) == KernelRow::Gap;
        let mut stage_plan = AllocPlan::empty();
        let positions_token = stage_plan.output(VecLayout::<usize>::new(count))?;
        let compact_token = match summary.compact_dtype {
            DType::I64 => CompactBufferToken::I64(stage_plan.output(BufferLayout::<i64>::new(count))?),
            DType::I32 => CompactBufferToken::I32(stage_plan.output(BufferLayout::<i32>::new(count))?),
            DType::F32 => CompactBufferToken::F32(stage_plan.output(BufferLayout::<f32>::new(count))?),
            _ => CompactBufferToken::F64(stage_plan.output(BufferLayout::<f64>::new(count))?),
        };
        let mut aux_budget = ledger.open_budget();
        let mut aux_scope = aux_budget.scope();
        let mut aux_sink = aux_scope.sink(role);
        let (positions, compact_col) = {
            let build_stage = |funded: &volas_core::materialization::FundedPlan<'_, '_>,
                               aux_sink: &mut volas_core::materialization::AllocSink<'_, '_>|
             -> Result<_> {
                let mut positions = funded.alloc(positions_token)?;
                for row in 0..n {
                    if !is_gap(row) {
                        positions.try_push(row, aux_sink)?;
                    }
                }
                let compact_col = match compact_token {
                    CompactBufferToken::I64(tok) => {
                        let values = source.as_i64().expect("I64 column");
                        let mut compact_vals = funded.alloc(tok)?;
                        for &row in positions.as_slice() {
                            compact_vals.push(values[row]);
                        }
                        Column::from_i64_buffer(compact_vals.finish()?, Validity::dense())?
                    }
                    CompactBufferToken::I32(tok) => {
                        let mut compact_vals = funded.alloc(tok)?;
                        for &row in positions.as_slice() {
                            compact_vals.push(source.get_f64(row) as i32);
                        }
                        Column::from_i32_buffer(compact_vals.finish()?, Validity::dense())?
                    }
                    CompactBufferToken::F32(tok) => {
                        let mut compact_vals = funded.alloc(tok)?;
                        for &row in positions.as_slice() {
                            compact_vals.push(source.get_f64(row) as f32);
                        }
                        Column::from_f32_buffer(compact_vals.finish()?, Validity::dense())?
                    }
                    CompactBufferToken::F64(tok) => {
                        let mut compact_vals = funded.alloc(tok)?;
                        for &row in positions.as_slice() {
                            compact_vals.push(source.get_f64(row));
                        }
                        Column::from_f64_buffer(compact_vals.finish()?, Validity::dense())?
                    }
                };
                Ok((positions, compact_col))
            };
            if stage_plan.peak_bytes() <= floor_plan.peak_bytes() {
                let staged = build_stage(&floor_funded, &mut aux_sink)?;
                drop(floor_funded);
                staged
            } else {
                drop(floor_funded);
                let funded = stage_plan.fund(&mut scope, role, n)?;
                build_stage(&funded, &mut aux_sink)?
            }
        };
        let compact_out = {
            let mut run_scope = scope.nested_scope();
            let out = self.run_in_scope(&compact_col, None, 0, &mut run_scope)?;
            drop(compact_col);
            run_scope.commit();
            out
        };
        let out = {
            let mut scatter_sink = scope.sink(role);
            scatter_f64_column(n, positions.as_slice(), &compact_out, &mut scatter_sink)?
        };
        drop((compact_out, positions));
        scope.commit();
        Ok(out)
    }
}
