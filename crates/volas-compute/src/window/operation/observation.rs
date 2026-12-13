//! Observation-clock execution and peak-memory pricing for statistic windows.

use super::{
    bytes, column_owners, numeric_output, workspace_owner_bytes, Column, DType, MaterializationPlan,
    MemoryBudget, NanPolicy, Result, VolasError, WindowMetric, WindowRequest,
};
use crate::missing::{
    classify_row, gather_f64_into, scatter_f64_column, KernelRow, ObservationRows,
};
use volas_core::BUFFER_OWNER_BYTES;
use crate::{Clock, IndicatorOptions};

struct ObservationLayout {
    count: usize,
    compact_dtype: DType,
    pos_bytes: u128,
    vals_bytes: u128,
}

fn compact_value_bytes(compact_dtype: DType, count: usize) -> u128 {
    (match compact_dtype {
        DType::I64 => bytes::<i64>(count),
        DType::I32 => bytes::<i32>(count),
        DType::F32 => bytes::<f32>(count),
        _ => bytes::<f64>(count),
    }) + BUFFER_OWNER_BYTES
}

fn observation_peak(
    rows: usize,
    count: usize,
    pos_bytes: u128,
    vals_bytes: u128,
    compact_peak: u128,
) -> u128 {
    let compact_out_bytes = numeric_output(count, DType::F64).bytes();
    let out = numeric_output(rows, DType::F64);
    let out_peak = out.bytes() + column_owners(out);
    let stage_run = pos_bytes.saturating_add(vals_bytes).saturating_add(compact_peak);
    let stage_scatter = pos_bytes.saturating_add(compact_out_bytes).saturating_add(out_peak);
    stage_run.max(stage_scatter)
}

impl WindowRequest {
    /// Effective NaN policy for this window request.
    #[doc(hidden)]
    pub fn effective_nan_policy(self) -> NanPolicy {
        match self {
            Self::Trailing { options, .. } => options.nan_policy,
            Self::Ewm { nan_policy, .. } => nan_policy,
        }
    }

    fn with_indicator_options(self, indicator: IndicatorOptions) -> Self {
        match self {
            Self::Trailing { window, min_periods, center, metric, mut options } => {
                options.nan_policy = indicator.nan_policy;
                Self::Trailing { window, min_periods, center, metric, options }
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
    ) -> Result<Option<ObservationLayout>> {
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
        let pos_bytes = bytes::<usize>(count);
        let vals_bytes = compact_value_bytes(compact_dtype, count);
        Ok(Some(ObservationLayout {
            count,
            compact_dtype,
            pos_bytes,
            vals_bytes,
        }))
    }

    /// Execute this window request under `options` (`window_clock` and `nan_policy`),
    /// reporting input errors at `origin + row` and admitting all temporary and
    /// output buffers against `budget` before allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, options, operand shapes/dtypes, or NaN policies fail,
    /// or if `budget` refuses an allocation.
    #[doc(hidden)]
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

    /// Quote the structural peak under `options`, including observation-clock
    /// compaction and scatter buffers when gaps are present.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, options, operand shapes/dtypes, or values are invalid.
    #[doc(hidden)]
    pub fn peak_bytes_with_options(
        self,
        source: &Column,
        other: Option<&Column>,
        options: IndicatorOptions,
    ) -> Result<u128> {
        let request = self.with_indicator_options(options);
        if options.window_clock == Clock::Positions || matches!(request, Self::Ewm { .. }) {
            return request.peak_bytes(source, other);
        }
        let Some(layout) = request.prepare_observation_trailing(source, other, 0)? else {
            return request.peak_bytes(source, other);
        };
        let n = source.len();
        if layout.count == 0 {
            let out = Column::na_buffer_kind(DType::F64, n);
            return Ok(out.bytes() + column_owners(out) + workspace_owner_bytes(out));
        }
        let compact_peak = request.peak_bytes_for_extent(layout.count, layout.compact_dtype, None)?;
        Ok(observation_peak(n, layout.count, layout.pos_bytes, layout.vals_bytes, compact_peak))
    }

    /// Bound the structural peak for fixed-width inputs under `options` before
    /// their values exist.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, options, or dtypes are unsupported or padding overflows.
    #[doc(hidden)]
    pub fn peak_bytes_for_extent_with_options(
        self,
        rows: usize,
        dtype: DType,
        other: Option<DType>,
        options: IndicatorOptions,
    ) -> Result<u128> {
        let request = self.with_indicator_options(options);
        if options.window_clock == Clock::Positions || matches!(request, Self::Ewm { .. }) {
            return request.peak_bytes_for_extent(rows, dtype, other);
        }
        request.validate_parameters()?;
        request.require_observation_trailing(other.is_some())?;
        let base = request.peak_bytes_for_extent(rows, dtype, other)?;
        let compact_dtype = request.compact_dtype(dtype);
        let compact_peak = if compact_dtype == dtype {
            base
        } else {
            request.peak_bytes_for_extent(rows, compact_dtype, None)?
        };
        let pos_bytes = bytes::<usize>(rows);
        let vals_bytes = compact_value_bytes(compact_dtype, rows);
        Ok(observation_peak(rows, rows, pos_bytes, vals_bytes, compact_peak))
    }

    fn run_observation_trailing(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let Some(layout) = self.prepare_observation_trailing(source, other, origin)? else {
            return self.run_from(source, other, origin, budget);
        };
        let n = source.len();
        let count = layout.count;
        let role = "windowed column bytes";
        if count == 0 {
            let (plan, slot) = MaterializationPlan::single(role, n, Column::na_buffer_kind(DType::F64, n));
            let mut scope = budget.scope();
            let mut admitted = plan.admit(&mut scope)?;
            let out = Column::na_of_admitted(DType::F64, n, &mut admitted, slot)?;
            admitted.finish();
            scope.commit();
            return Ok(out);
        }
        let policy = self.effective_nan_policy();
        let is_gap = |row: usize| classify_row(&[source], row, policy) == KernelRow::Gap;
        let mut scope = budget.scope();
        scope.check_transient(count, layout.pos_bytes + layout.vals_bytes + bytes::<f64>(count), role)?;
        scope.charge_persistent(count, layout.pos_bytes, role)?;
        let mut positions = Vec::new();
        volas_core::reserve_row_storage(count, role, |c| positions.try_reserve_exact(c))?;
        positions.extend((0..n).filter(|&row| !is_gap(row)));
        let compact_out = {
            let mut run_scope = scope.scope();
            run_scope.charge_persistent(count, layout.vals_bytes, role)?;
            let compact_col = match layout.compact_dtype {
                DType::I64 => {
                    let values = source.as_i64().expect("I64 column");
                    let mut compact_vals = Vec::new();
                    volas_core::reserve_row_storage(count, role, |c| compact_vals.try_reserve_exact(c))?;
                    compact_vals.extend(positions.iter().map(|&row| values[row]));
                    Column::i64(compact_vals)
                }
                DType::I32 => {
                    let mut compact_vals = Vec::new();
                    volas_core::reserve_row_storage(count, role, |c| compact_vals.try_reserve_exact(c))?;
                    compact_vals.extend(positions.iter().map(|&row| source.get_f64(row) as i32));
                    Column::i32(compact_vals)
                }
                DType::F32 => {
                    let mut compact_vals = Vec::new();
                    volas_core::reserve_row_storage(count, role, |c| compact_vals.try_reserve_exact(c))?;
                    compact_vals.extend(positions.iter().map(|&row| source.get_f64(row) as f32));
                    Column::f32(compact_vals)
                }
                _ => {
                    let mut compact_vals = Vec::new();
                    volas_core::reserve_row_storage(count, role, |c| compact_vals.try_reserve_exact(c))?;
                    gather_f64_into(source, ObservationRows::Selected(&positions), &mut compact_vals);
                    Column::f64(compact_vals)
                }
            };
            run_scope.mark_transient();
            let compact_out = self.run_from(&compact_col, None, 0, &mut run_scope)?;
            drop(compact_col);
            run_scope.commit();
            compact_out
        };
        scope.mark_transient();
        let (plan, slot) = MaterializationPlan::single(role, n, numeric_output(n, DType::F64));
        let mut admitted = plan.admit(&mut scope)?;
        let out = scatter_f64_column(n, &positions, &compact_out, &mut admitted, slot)?;
        drop((compact_out, positions));
        admitted.finish();
        scope.commit();
        Ok(out)
    }
}
