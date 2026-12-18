//! Observation-clock execution for statistic windows.

use super::{
    Column, DType, MemoryBudget, NanPolicy, Result, VolasError, WindowMetric, WindowRequest,
};
use crate::buf::{f64_column_from_admitted, missing_prefix_validity};
use crate::missing::{classify_row, scatter_f64_column, KernelRow};
use crate::{Clock, IndicatorOptions};
use volas_core::{Buffer, Validity};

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
        budget: &mut MemoryBudget,
    ) -> Result<Option<ObservationPlanSummary>> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        self.require_observation_trailing(other.is_some())?;
        let floor = self.retained_output_bytes(source);
        if floor > budget.remaining() {
            let scope = budget.scope();
            let workspace = scope.workspace("windowed column bytes");
            drop(workspace.reserve(source.len(), floor)?);
        }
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
        let Some(summary) = self.prepare_observation_trailing(source, other, origin, budget)? else {
            return self.run_from(source, other, origin, budget);
        };
        let n = source.len();
        let count = summary.count;
        let role = "windowed column bytes";
        if count == 0 {
            let scope = budget.scope();
            let workspace = scope.workspace(role);
            let mut values = workspace.vec(n)?;
            for _ in 0..n {
                values.try_push(0.0, &workspace)?;
            }
            let validity = missing_prefix_validity(n, n, &workspace)?;
            let out = f64_column_from_admitted(values, validity, &workspace)?;
            scope.commit();
            return Ok(out);
        }
        let policy = self.effective_nan_policy();
        let is_gap = |row: usize| classify_row(&[source], row, policy) == KernelRow::Gap;
        let mut scope = budget.scope();
        let workspace = scope.workspace(role);
        let mut positions = workspace.vec::<usize>(count)?;
        for row in 0..n {
            if !is_gap(row) {
                positions.try_push(row, &workspace)?;
            }
        }
        let compact_col = match summary.compact_dtype {
            DType::I64 => {
                let values = source.as_i64().expect("I64 column");
                let mut compact_vals = workspace.vec::<i64>(count)?;
                for &row in positions.as_slice() {
                    compact_vals.try_push(values[row], &workspace)?;
                }
                Column::from_i64_buffer(Buffer::from_admitted(compact_vals, &workspace)?, Validity::dense())?
            }
            DType::I32 => {
                let mut compact_vals = workspace.vec::<i32>(count)?;
                for &row in positions.as_slice() {
                    compact_vals.try_push(source.get_f64(row) as i32, &workspace)?;
                }
                Column::from_i32_buffer(Buffer::from_admitted(compact_vals, &workspace)?, Validity::dense())?
            }
            DType::F32 => {
                let mut compact_vals = workspace.vec::<f32>(count)?;
                for &row in positions.as_slice() {
                    compact_vals.try_push(source.get_f64(row) as f32, &workspace)?;
                }
                Column::from_f32_buffer(Buffer::from_admitted(compact_vals, &workspace)?, Validity::dense())?
            }
            _ => {
                let mut compact_vals = workspace.vec::<f64>(count)?;
                for &row in positions.as_slice() {
                    compact_vals.try_push(source.get_f64(row), &workspace)?;
                }
                f64_column_from_admitted(compact_vals, Validity::dense(), &workspace)?
            }
        };
        let compact_out = {
            let mut run_scope = scope.scope();
            let out = self.run_from(&compact_col, None, 0, &mut run_scope)?;
            drop(compact_col);
            run_scope.commit();
            out
        };
        let scatter_ws = scope.workspace(role);
        let out = scatter_f64_column(n, positions.as_slice(), &compact_out, &scatter_ws)?;
        drop((compact_out, positions));
        scope.commit();
        Ok(out)
    }
}
