//! Observation-clock execution for statistic windows.

use super::execute::missing_prefix_validity_inline;
use super::{
    Column, DType, NanPolicy, Result, VolasError, WindowMetric, WindowRequest,
};
use crate::buf::{drop_vec, f64_column_from_vec, finish_vec_buffer};
use crate::missing::{classify_row, scatter_f64_column, KernelRow};
use crate::{Clock, IndicatorOptions};
use volas_core::budget::{try_alloc_exact_vec, BudgetArg, MemoryBudget};
use volas_core::Validity;

struct ObservationPlanSummary {
    count: usize,
    compact_dtype: DType,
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
        budget: &mut impl BudgetArg,
    ) -> Result<Column> {
        let budget = budget.ar7_budget();
        let request = self.with_indicator_options(options);
        if options.window_clock == Clock::Positions || matches!(request, Self::Ewm { .. }) {
            return request.run_in_budget(source, other, origin, &budget);
        }
        request.run_observation_trailing(source, other, origin, &budget)
    }

    fn run_observation_trailing(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        self.require_observation_trailing(other.is_some())?;
        let role = "windowed column bytes";
        let n = source.len();
        let (floor_peak, _) = super::WindowPlan::admission_floor_bytes(self, source, None)?;
        let mut res = budget.try_reserve(floor_peak, role)?;
        let Some(summary) = self.prepare_observation_trailing(source, other, origin)? else {
            drop(res);
            return self.run_in_budget(source, other, origin, budget);
        };
        res.free();
        let count = summary.count;
        if count == 0 {
            let mut values = try_alloc_exact_vec::<f64>(n, &mut res, role)?;
            values.resize(n, 0.0);
            let validity = missing_prefix_validity_inline(n, n);
            return f64_column_from_vec(values, validity, &mut res, role);
        }
        let policy = self.effective_nan_policy();
        let is_gap = |row: usize| classify_row(&[source], row, policy) == KernelRow::Gap;
        let mut positions = try_alloc_exact_vec::<usize>(count, &mut res, role)?;
        for row in 0..n {
            if !is_gap(row) {
                positions.push(row);
            }
        }
        let compact_col = match summary.compact_dtype {
            DType::I64 => {
                let values = source.as_i64().expect("I64 column");
                let mut compact_vals = try_alloc_exact_vec::<i64>(count, &mut res, role)?;
                for &row in &positions {
                    compact_vals.push(values[row]);
                }
                Column::from_i64_buffer(finish_vec_buffer(compact_vals, &mut res, role)?, Validity::dense())?
            }
            DType::I32 => {
                let mut compact_vals = try_alloc_exact_vec::<i32>(count, &mut res, role)?;
                for &row in &positions {
                    compact_vals.push(source.get_f64(row) as i32);
                }
                Column::from_i32_buffer(finish_vec_buffer(compact_vals, &mut res, role)?, Validity::dense())?
            }
            DType::F32 => {
                let mut compact_vals = try_alloc_exact_vec::<f32>(count, &mut res, role)?;
                for &row in &positions {
                    compact_vals.push(source.get_f64(row) as f32);
                }
                Column::from_f32_buffer(finish_vec_buffer(compact_vals, &mut res, role)?, Validity::dense())?
            }
            _ => {
                let mut compact_vals = try_alloc_exact_vec::<f64>(count, &mut res, role)?;
                for &row in &positions {
                    compact_vals.push(source.get_f64(row));
                }
                Column::from_f64_buffer(finish_vec_buffer(compact_vals, &mut res, role)?, Validity::dense())?
            }
        };
        let compact_out = self.run_in_budget(&compact_col, None, 0, budget)?;
        drop(compact_col);
        let out = scatter_f64_column(n, &positions, &compact_out, &mut res)?;
        drop(compact_out);
        drop_vec(positions, &mut res);
        Ok(out)
    }
}
