//! Column window requests and the storage used by their kernels.

use crate::buf::{ContiguousSlice, f64_column_from_admitted, missing_prefix_validity};
use crate::missing::{
    classify_row, validate_inputs_at, KernelClock, KernelRow, ObservationPlan,
};
use crate::{Clock, ObsCount, WindowSpan};
use volas_core::materialization::{
    buffer_bytes, vec_bytes, AdmittedBatch, AdmittedVec, AdmittedWorkspace, MemoryBudget,
};
use volas_core::{
    AdmittedValidityBuilder, Column, DType, DataFrame, NanPolicy, RankMethod, Reduction,
    ReductionOptions, Result, Scalar, VolasError,
};
use volas_numeric::window::PairStatistic;
use volas_numeric::{QuantileMethod, SpillBudget};

use super::sliding_reduction::{project, SlidingObservation, SlidingReduction};
use super::{ewm, moments, order, pair, EwmMetric, WindowError};

mod observation;
mod presence;
use presence::{
    column_presence, dense_batch_and_ws_bytes, distinct_values, has_trailing_null,
    integer_output, positions, request_admission_bounds, request_admission_floor,
    request_planned_bytes, request_retained_floor, request_retained_output_bytes,
    sliding_structural_bytes, Samples,
};

/// Statistic computed over each trailing or centered rolling window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowMetric {
    /// Count of valid (present) values in the window.
    Count,
    /// Number of distinct valid values in the window.
    Nunique,
    /// Sum of valid values in the window.
    Sum,
    /// Arithmetic mean of valid values in the window.
    Mean,
    /// Median of valid values in the window.
    Median,
    /// Mode (most frequent value) in the window.
    Mode,
    /// Minimum value in the window.
    Min,
    /// Maximum value in the window.
    Max,
    /// Sample skewness of valid values in the window.
    Skew,
    /// Sample excess kurtosis of valid values in the window.
    Kurt,
    /// Mean absolute deviation from the window mean.
    Dev,
    /// Variance with the given delta degrees of freedom (`ddof`).
    Var(usize),
    /// Standard deviation with the given delta degrees of freedom (`ddof`).
    Std(usize),
    /// Standard error of the mean with the given delta degrees of freedom (`ddof`).
    Sem(usize),
    /// Pairwise covariance with the given delta degrees of freedom (`ddof`).
    Cov(usize),
    /// Pairwise Pearson correlation.
    Corr,
    /// First valid value in the window.
    First,
    /// Last valid value in the window.
    Last,
    /// Empirical quantile at `q` in `[0, 1]` using `interpolation`.
    Quantile { q: f64, interpolation: QuantileMethod },
    /// Rank of the last row in the clipped window, published at the output label.
    Rank { method: RankMethod, ascending: bool, pct: bool },
}

/// Specification of a rolling, expanding, or exponentially weighted window computation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowRequest {
    /// Fixed-width or expanding trailing/centered window.
    Trailing {
        span: WindowSpan,
        min_periods: ObsCount,
        center: bool,
        metric: WindowMetric,
        options: ReductionOptions,
    },
    /// Exponentially weighted moving window parameterized by decay `alpha`.
    Ewm {
        alpha: f64,
        adjust: bool,
        clock: Clock,
        min_periods: ObsCount,
        metric: EwmMetric,
        nan_policy: NanPolicy,
    },
}

fn span_rows(span: WindowSpan) -> usize {
    match span {
        WindowSpan::Fixed(rows) => rows.0,
        WindowSpan::Expanding => usize::MAX,
    }
}

impl WindowRequest {
    /// Exact structural working-set peak in bytes planned for this window request.
    pub fn planned_bytes(&self, source: &Column, other: Option<&Column>) -> u128 {
        request_planned_bytes(*self, source, other)
    }

    fn retained_floor_bytes(self, source: &Column) -> u128 {
        request_retained_floor(self, source)
    }

    fn retained_output_bytes(self, source: &Column) -> u128 {
        request_retained_output_bytes(self, source)
    }

    /// Execute this window request against `source` (and optional paired column `other`) within `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, operand shapes/dtypes, exact numeric conversions, or NaN
    /// policies fail, or if `budget` refuses an allocation.
    pub fn run(self, source: &Column, other: Option<&Column>, budget: &mut MemoryBudget) -> Result<Column> {
        self.run_from(source, other, 0, budget)
    }

    /// Execute this window request starting at logical row `origin` within `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, operand shapes/dtypes, exact numeric conversions, or NaN
    /// policies fail, or if `budget` refuses an allocation.
    pub fn run_from(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        let role = "windowed column bytes";
        let needs_preflight = budget.limit() < u128::from(volas_core::host_memory())
            || (source.len() as u128).saturating_mul(64) >= budget.remaining();
        if needs_preflight {
            let (floor, quote) = request_admission_bounds(self, source, other);
            if floor > budget.remaining() {
                drop(budget.scope().workspace(role).reserve(source.len(), quote)?);
            }
        }
        self.validate_operands(source, other, origin)?;
        if needs_preflight {
            let planned = self.planned_bytes(source, other);
            if planned > budget.remaining() {
                drop(budget.scope().workspace(role).reserve(source.len(), planned)?);
            }
        }
        if let Some(data) = self.borrowed_statistic_input(source) {
            return self.run_borrowed_statistic(data, role, budget);
        }
        let scope = budget.scope();
        let workspace = scope.workspace(role);
        let output = self.execute(source, other, &workspace)?;
        scope.commit();
        Ok(output)
    }

    /// Execute this single-column window request across every column of `frame` within `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if this request is pairwise, any column fails validation/execution, or
    /// `budget` refuses an allocation.
    pub fn run_frame(self, frame: &DataFrame, budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.validate_parameters()?;
        let paired = match self {
            Self::Trailing { metric, .. } => metric.paired(),
            Self::Ewm { metric, .. } => metric.paired(),
        };
        if paired {
            return Err(VolasError::Value("a pairwise window requires two inputs".into()));
        }
        let width = frame.width();
        if width == 0 {
            return frame.derive_new_series_columns(Vec::new());
        }
        for source in frame.columns() {
            self.validate_operand_shapes(source, None)?;
        }
        let scope = budget.scope();
        let workspace = scope.workspace("windowed frame bytes");
        let sum_frame = |retained: fn(Self, &Column) -> u128, work: fn(Self, &Column, Option<&Column>) -> u128| {
            let ret = frame.columns().iter().take(width.saturating_sub(1))
                .map(|col| retained(self, col)).fold(0u128, u128::saturating_add);
            let peak = frame.columns().iter().map(|col| work(self, col, None)).max().unwrap_or(0);
            vec_bytes::<Column>(width).saturating_add(ret).saturating_add(peak)
        };
        drop(workspace.reserve(frame.height(), sum_frame(Self::retained_floor_bytes, request_admission_floor))?);
        for source in frame.columns() {
            self.validate_operands(source, None, 0)?;
        }
        drop(workspace.reserve(frame.height(), sum_frame(Self::retained_output_bytes, request_planned_bytes))?);
        let mut columns = workspace.vec(width)?;
        for source in frame.columns() {
            columns.try_push(self.execute(source, None, &workspace)?, &workspace)?;
        }
        let output = frame.derive_new_series_columns(columns.into_parts().0)?;
        scope.commit();
        Ok(output)
    }

    /// Single owner of the compacted column dtype for observation-clock trailing windows.
    /// `Sum` preserves `I64`, `I32`, and `F32`; `Min` and `Max` preserve `I64`.
    pub(crate) fn compact_dtype(self, dtype: DType) -> DType {
        match (self, dtype) {
            (Self::Trailing { metric: WindowMetric::Sum, .. }, DType::I64 | DType::I32 | DType::F32) => dtype,
            (Self::Trailing { metric: WindowMetric::Min | WindowMetric::Max, .. }, DType::I64) => DType::I64,
            _ => DType::F64,
        }
    }

    pub(crate) fn validate_operand_shapes(self, source: &Column, other: Option<&Column>) -> Result<()> {
        let (paired, requires_numeric) = match self {
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, .. } => (false, false),
            Self::Trailing { metric, .. } => (metric.paired(), true),
            Self::Ewm { metric, .. } => (metric.paired(), true),
        };
        if requires_numeric {
            require_numeric_dtype(source.dtype())?;
        }
        if paired {
            let Some(right) = other else {
                return Err(VolasError::Value("a pairwise window requires two inputs".into()));
            };
            if requires_numeric {
                require_numeric_dtype(right.dtype())?;
            }
            if source.len() != right.len() {
                return Err(WindowError::Shape.into());
            }
        }
        if let Self::Trailing { span, center, .. } = self {
            let window = span_rows(span);
            let forward = forward_padding(source.len(), window, center);
            super::params::padded_len(source.len(), forward)?;
        }
        Ok(())
    }

    pub(crate) fn validate_operands(self, source: &Column, other: Option<&Column>, origin: usize) -> Result<()> {
        let (paired, clock, policy) = match self {
            Self::Trailing { metric: WindowMetric::Count, .. } => return source.require_numeric(),
            Self::Trailing { metric: WindowMetric::Rank { .. }, span, .. } => {
                (false, KernelClock::Window { span: span_rows(span) }, self.effective_nan_policy())
            }
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, options, .. } => {
                if options.nan_policy == NanPolicy::Raise {
                    if let Some(row) = (0..source.len()).find(|&row| {
                        classify_row(&[source], row, options.nan_policy) == KernelRow::NaN
                    }) {
                        return Err(crate::missing::nan_input_error_at_row(origin.saturating_add(row)));
                    }
                }
                return Ok(());
            }
            Self::Trailing { .. } if self.compact_dtype(source.dtype()) == DType::I64 => {
                return Ok(());
            }
            Self::Trailing { span, metric, options, .. } => {
                (metric.paired(), KernelClock::Window { span: span_rows(span) }, options.nan_policy)
            }
            Self::Ewm { metric, nan_policy, .. } => (metric.paired(), KernelClock::Recursive, nan_policy),
        };
        if paired {
            let Some(right) = other else {
                return Err(VolasError::Value("a pairwise window requires two inputs".into()));
            };
            validate_inputs_at(&[source, right], &(0..source.len()), origin, clock, policy)?;
        } else {
            validate_inputs_at(&[source], &(0..source.len()), origin, clock, policy)?;
        }
        Ok(())
    }

    fn validate_parameters(self) -> Result<()> {
        match self {
            Self::Trailing { span, min_periods, metric, .. } => metric.validate(span, min_periods),
            Self::Ewm { alpha, adjust, metric, .. } => {
                if !adjust && matches!(metric, EwmMetric::Sum) {
                    return Err(VolasError::Value("ewm sum does not support adjust=False".into()));
                }
                super::validate_alpha(alpha)
            }
        }
    }

    fn execute(
        self,
        source: &Column,
        other: Option<&Column>,
        workspace: &AdmittedWorkspace,
    ) -> Result<Column> {
        let n = source.len();
        if let Self::Ewm { alpha, adjust, clock, min_periods, metric, .. } = self {
            let y = other.filter(|_| metric.paired()).and_then(crate::missing::dense_f64);
            if let Some(x) = crate::missing::dense_f64(source).filter(|_| !metric.paired() || y.is_some()) {
                let mut values = workspace.vec(n)?;
                for _ in 0..n {
                    values.try_push(0.0, workspace)?;
                }
                ewm::ewm_into(
                    x,
                    y,
                    alpha,
                    adjust,
                    clock == Clock::Observations,
                    min_periods.0,
                    metric,
                    values.as_mut_slice(),
                )?;
                let missing = metric.first_present(min_periods.0, alpha).unwrap_or(n).min(n);
                let validity = missing_prefix_validity(n, missing, workspace)?;
                return f64_column_from_admitted(values, validity, workspace);
            }
        }
        let (forward, pair, policy) = match self {
            Self::Trailing { span, min_periods, center, metric, options } => {
                let window = span_rows(span);
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(
                            source,
                            window,
                            min_periods.0,
                            forward,
                            matches!(metric, WindowMetric::Last),
                            options,
                        );
                        return presence::optional_gather_in_workspace(source, positions, workspace);
                    }
                    WindowMetric::Count => {
                        let rows = column_presence(source, window, forward);
                        let cells = rows.map(|row| {
                            (row.covered >= min_periods.0 && row.count >= options.min_count)
                                .then_some(row.count as i64)
                        });
                        let has_interior_null = if options.min_count == 0 || source.null_count() == 0 {
                            has_trailing_null(n, window, forward, min_periods.0.max(options.min_count))
                        } else {
                            let mut saw_valid = false;
                            cells.clone().any(|cell| {
                                if cell.is_some() {
                                    saw_valid = true;
                                    false
                                } else {
                                    saw_valid
                                }
                            })
                        };
                        return integer_output(cells, has_interior_null, workspace);
                    }
                    WindowMetric::Nunique => {
                        return distinct_values(source, window, forward, min_periods.0, options, workspace);
                    }
                    _ => {}
                }
                if let Some(reduction) = metric.reduction().filter(|_| !converted_pair(metric, source, other)) {
                    let options = ReductionOptions {
                        min_count: options.min_count.max(min_periods.0),
                        ..options
                    };
                    if let Some((x, y)) = dense_reduction_operands(metric, source, other) {
                        return dense_reduction(metric, x, y, forward, window, options.min_count, workspace);
                    }
                    return sliding_values(
                        source,
                        other.filter(|_| metric.paired()),
                        forward,
                        window,
                        reduction,
                        options,
                        workspace,
                    );
                }
                (forward, metric.paired(), self.effective_nan_policy())
            }
            Self::Ewm { metric, nan_policy, .. } => (0, metric.paired(), nan_policy),
        };
        let right = other.filter(|right| pair && !std::ptr::eq(source, *right));
        let inputs = [source, right.unwrap_or(source)];
        let inputs = &inputs[..if right.is_some() { 2 } else { 1 }];
        let rows = ObservationPlan::classify(
            0..n,
            workspace,
            |row| classify_row(inputs, row, policy),
        )?;
        let x = numeric_input(source, forward, &rows, workspace)?;
        let y = right.map(|col| numeric_input(col, forward, &rows, workspace)).transpose()?;
        let right_values: &[f64] = y.as_deref().unwrap_or(&x);
        match self {
            Self::Ewm { alpha, adjust, clock, min_periods, metric, .. } => {
                let mut values = workspace.vec(n)?;
                for _ in 0..n {
                    values.try_push(0.0, workspace)?;
                }
                let mut validity = AdmittedValidityBuilder::new(n, workspace)?;
                ewm::evaluate(
                    &x,
                    right_values,
                    &rows,
                    alpha,
                    adjust,
                    clock,
                    min_periods.0,
                    metric,
                    values.as_mut_slice(),
                    &mut validity,
                )?;
                drop((x, y, rows));
                let validity = validity.finish()?;
                f64_column_from_admitted(values, validity, workspace)
            }
            Self::Trailing { span, min_periods, metric, options, .. } => {
                let window = span_rows(span);
                let options = ReductionOptions {
                    min_count: min_periods.0.max(options.min_count),
                    ..options
                };
                let mathematical = metric.mathematical_minimum();
                let minimum = mathematical.max(options.min_count);
                let mut valid = AdmittedValidityBuilder::new(n, workspace)?;
                let mut output = alloc_zeroed_f64(x.len(), workspace)?;
                metric.execute(
                    &x,
                    right_values,
                    n,
                    window,
                    minimum,
                    output.as_mut_slice(),
                    workspace,
                    false,
                )?;
                drop((x, y));
                let mut samples = Samples::default();
                let mut start = 0;
                let mut end = 0;
                for (row, value) in output.as_mut_slice().iter_mut().skip(forward).enumerate() {
                    let right = row + forward + 1;
                    let left = right.saturating_sub(window);
                    while end < right.min(n) {
                        samples.update(inputs, &rows, end, true);
                        end += 1;
                    }
                    while start < left {
                        samples.update(inputs, &rows, start, false);
                        start += 1;
                    }
                    let rank_gap = matches!(metric, WindowMetric::Rank { .. }) && rows.row(end - 1) == KernelRow::Gap;
                    let result = if rank_gap {
                        None
                    } else if let Some(special) = super::classify::float_special(
                        samples.present,
                        samples.gaps != 0,
                        samples.nans != 0 && !matches!(metric, WindowMetric::Rank { .. }),
                        options,
                        mathematical,
                    )? {
                        special
                    } else {
                        Some(samples.read(metric, *value))
                    };
                    if let Some(result) = result {
                        *value = result;
                    }
                    valid.push(result.is_some())?;
                }
                let validity = valid.finish()?;
                drop(rows);
                let values = if forward == 0 {
                    output
                } else {
                    let mut values = workspace.vec(n)?;
                    values.try_extend_from_slice(&output.as_slice()[forward..forward + n], workspace)?;
                    drop(output);
                    values
                };
                f64_column_from_admitted(values, validity, workspace)
            }
        }
    }

    fn can_borrow_statistic(self, source: &Column) -> bool {
        source.dtype() == DType::F64
            && matches!(
                self,
                Self::Trailing {
                    center: false,
                    metric: WindowMetric::Var(_)
                        | WindowMetric::Std(_)
                        | WindowMetric::Sem(_)
                        | WindowMetric::Skew
                        | WindowMetric::Kurt,
                    ..
                }
            )
    }

    fn borrowed_statistic_input(self, source: &Column) -> Option<&[f64]> {
        self.can_borrow_statistic(source)
            .then(|| crate::missing::dense_f64(source))
            .flatten()
    }

    fn run_borrowed_statistic(self, data: &[f64], role: &'static str, budget: &mut MemoryBudget) -> Result<Column> {
        let Self::Trailing { span, min_periods, metric, options, .. } = self else {
            unreachable!("borrowed trailing statistic");
        };
        let window = span_rows(span);
        let n = data.len();
        let minimum = metric.mathematical_minimum().max(min_periods.0).max(options.min_count);
        let explicit_cap = budget.limit() < u128::from(volas_core::host_memory());
        let scope = budget.scope();
        let workspace = scope.workspace(role);
        if explicit_cap {
            let preflight = buffer_bytes::<f64>(n);
            if preflight > 0 {
                drop(workspace.reserve(n, preflight)?);
            }
        }
        let mut out = alloc_zeroed_f64(n, &workspace)?;
        if matches!(metric, WindowMetric::Skew | WindowMetric::Kurt) {
            match metric.moment_values::<true>(
                data,
                window,
                minimum,
                out.as_mut_slice(),
                &mut [],
                &mut [],
                &crate::buf::INLINE_SPILL,
                &workspace,
            ) {
                Ok(()) => {}
                Err(VolasError::Memory(_)) => {
                    let spill = workspace.admit_wide_spill()?;
                    metric.moment_values::<true>(
                        data,
                        window,
                        minimum,
                        out.as_mut_slice(),
                        &mut [],
                        &mut [],
                        &spill,
                        &workspace,
                    )?;
                }
                Err(err) => return Err(err),
            }
        } else {
            metric.variance_values((n, |row| data[row]), window, minimum, out.as_mut_slice());
        }
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        let validity = missing_prefix_validity(n, missing, &workspace)?;
        let output = f64_column_from_admitted(out, validity, &workspace)?;
        scope.commit();
        Ok(output)
    }
}

fn alloc_zeroed_f64(len: usize, workspace: &AdmittedWorkspace) -> Result<AdmittedVec<f64>> {
    let mut values = workspace.vec::<f64>(len)?;
    for _ in 0..len {
        values.try_push(0.0, workspace)?;
    }
    Ok(values)
}

fn converted_pair(metric: WindowMetric, source: &Column, other: Option<&Column>) -> bool {
    let widen = |column: &Column| matches!(column.dtype(), DType::I32 | DType::F32 | DType::F64);
    metric.paired()
        && widen(source)
        && other.is_some_and(widen)
        && dense_reduction_operands(metric, source, other).is_none()
}

fn dense_reduction_operands<'a>(
    metric: WindowMetric,
    source: &'a Column,
    other: Option<&'a Column>,
) -> Option<(&'a Column, &'a Column)> {
    use crate::missing::is_dense_float;
    if source.dtype() == DType::F32 && matches!(metric, WindowMetric::Sum) {
        return None;
    }
    let right = if metric.paired() { other? } else { source };
    (is_dense_float(source) && (std::ptr::eq(source, right) || is_dense_float(right)))
        .then_some((source, right))
}

#[allow(clippy::too_many_arguments)]
fn dense_reduction(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    forward: usize,
    window: usize,
    minimum: usize,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let padded = n + forward;
    let minimum = metric.mathematical_minimum().max(minimum);
    let (batch_peak, metric_ws) =
        dense_batch_and_ws_bytes(metric, source, right, forward, window, minimum);
    if metric_ws > 0 {
        drop(workspace.reserve(padded, batch_peak.saturating_add(metric_ws))?);
    }
    let mut batch = workspace.admit_batch(padded, batch_peak)?;
    let role = "windowed column bytes";
    let x = dense_input_from_batch(source, forward, &mut batch, workspace)?;
    let y = (!std::ptr::eq(source, right))
        .then(|| dense_input_from_batch(right, forward, &mut batch, workspace))
        .transpose()?;
    let right_values: &[f64] = y.as_deref().unwrap_or(&x);
    let mut out = batch.take_vec::<f64>(padded, role)?;
    for _ in 0..padded {
        out.try_push(0.0, workspace)?;
    }
    metric.execute(
        &x,
        right_values,
        n,
        window,
        minimum,
        out.as_mut_slice(),
        workspace,
        forward == 0,
    )?;
    if let ContiguousSlice::Owned(x) = x {
        batch.reclaim_scratch(x);
    }
    if let Some(ContiguousSlice::Owned(y)) = y {
        batch.reclaim_scratch(y);
    }
    let validity = if forward == 0 {
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        missing_prefix_validity(n, missing, workspace)?
    } else if has_trailing_null(n, window, forward, minimum) {
        let mut valid = batch.take_validity(n)?;
        for row in 0..n {
            let end = row + forward + 1;
            valid.push(end.min(n) - end.saturating_sub(window) >= minimum)?;
        }
        valid.finish()?
    } else {
        let missing = (0..n)
            .take_while(|&row| {
                let end = row + forward + 1;
                end.min(n) - end.saturating_sub(window) < minimum
            })
            .count();
        missing_prefix_validity(n, missing, workspace)?
    };
    let values = if forward == 0 {
        out
    } else {
        let mut values = batch.take_vec::<f64>(n, role)?;
        values.try_extend_from_slice(&out.as_slice()[forward..forward + n], workspace)?;
        batch.reclaim_scratch(out);
        values
    };
    let buffer = batch.take_buffer(values)?;
    Column::from_f64_buffer(buffer, validity)
}

#[allow(clippy::too_many_arguments)]
fn sliding_values(
    source: &Column,
    other: Option<&Column>,
    forward: usize,
    window: usize,
    reduction: Reduction,
    options: ReductionOptions,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let n = source.len();
    if n == 0 {
        return Ok(Column::f64(Vec::new()));
    }
    let active = window.min(n);
    let preflight = sliding_structural_bytes(reduction, source, other, window, forward, options.min_count, n);
    if preflight > 0 {
        drop(workspace.reserve(n, preflight)?);
    }
    let needs_spill = matches!(
        reduction,
        Reduction::Sum
            | Reduction::Mean
            | Reduction::Cov { .. }
            | Reduction::Corr
            | Reduction::Skew
            | Reduction::Kurt
    );
    let owned_spill = needs_spill.then(|| workspace.admit_wide_spill()).transpose()?;
    let spill = owned_spill.as_ref().unwrap_or(&crate::buf::INLINE_SPILL);
    let mut state = SlidingReduction::new(
        reduction,
        options,
        source.dtype(),
        other.map(Column::dtype),
        active,
        workspace,
        spill,
        Some(source),
    )?;
    let mut values = workspace.vec(n)?;
    let mut validity = AdmittedValidityBuilder::new(n, workspace)?;
    let observation = |row| -> Result<SlidingObservation> {
        let left = source.numeric_scalar_at(row)?;
        Ok(if let Some(other) = other {
            SlidingObservation::Pair(left, other.numeric_scalar_at(row)?)
        } else {
            SlidingObservation::Single(left)
        })
    };
    let (mut start, mut end) = (0, 0);
    for row in 0..n {
        let right = row + forward + 1;
        let left = right.saturating_sub(window);
        while start < left && start < end {
            state.remove(start, observation(start)?)?;
            start += 1;
        }
        while end < right.min(n) {
            state.insert(end, observation(end)?)?;
            end += 1;
        }
        let value = state.current()?;
        let valid = !matches!(value, Scalar::NA(_));
        values.try_push(if valid { project(value)? } else { 0.0 }, workspace)?;
        validity.push(valid)?;
    }
    drop(state);
    drop(owned_spill);
    let validity = validity.finish()?;
    f64_column_from_admitted(values, validity, workspace)
}

fn require_numeric_dtype(dtype: DType) -> Result<()> {
    if dtype.is_numeric() || dtype == DType::Bool {
        Ok(())
    } else {
        Err(VolasError::DType(format!("window input must be numeric, got {dtype}")))
    }
}

fn forward_padding(rows: usize, window: usize, center: bool) -> usize {
    if center { (window - window / 2 - 1).min(rows) } else { 0 }
}

fn dense_input_from_batch<'a>(
    source: &'a Column,
    forward: usize,
    batch: &mut AdmittedBatch,
    workspace: &AdmittedWorkspace,
) -> Result<ContiguousSlice<'a>> {
    if forward == 0 {
        if let Some(data) = source.as_f64() {
            return Ok(ContiguousSlice::Borrowed(data));
        }
    }
    let rows = source.len() + forward;
    let mut values = batch.take_vec::<f64>(rows, "windowed column bytes")?;
    if let Some(data) = source.as_f64() {
        values.try_extend_from_slice(data, workspace)?;
    } else {
        for row in 0..source.len() {
            values.try_push(source.get_f64(row), workspace)?;
        }
    }
    for _ in source.len()..rows {
        values.try_push(f64::NAN, workspace)?;
    }
    Ok(ContiguousSlice::Owned(values))
}

fn numeric_input<'a>(
    col: &'a Column,
    forward: usize,
    rows: &ObservationPlan,
    workspace: &AdmittedWorkspace,
) -> Result<ContiguousSlice<'a>> {
    if col.null_count() == 0 && forward == 0 {
        if let Some(values) = col.as_f64() {
            return Ok(ContiguousSlice::Borrowed(values));
        }
    }
    let len = col.len() + forward;
    let mut values = workspace.vec(len)?;
    for i in 0..col.len() {
        let value = if rows.row(i) != KernelRow::Gap { col.get_f64(i) } else { f64::NAN };
        values.try_push(value, workspace)?;
    }
    for _ in col.len()..len {
        values.try_push(f64::NAN, workspace)?;
    }
    Ok(ContiguousSlice::Owned(values))
}

impl WindowMetric {
    pub(crate) fn validate(self, span: WindowSpan, min_periods: ObsCount) -> Result<()> {
        super::params::validate_span(span, min_periods)?;
        match self {
            Self::Quantile { q, .. } => super::validate_quantile(q),
            Self::Rank { method, .. } => super::validate_rank(method),
            _ => Ok(()),
        }
    }

    pub(crate) fn paired(self) -> bool {
        matches!(self, Self::Cov(_) | Self::Corr)
    }

    fn reduction(self) -> Option<Reduction> {
        Some(match self {
            Self::Sum => Reduction::Sum,
            Self::Mean => Reduction::Mean,
            Self::Min => Reduction::Min,
            Self::Max => Reduction::Max,
            Self::Var(ddof) => Reduction::Var { ddof },
            Self::Std(ddof) => Reduction::Std { ddof },
            Self::Sem(ddof) => Reduction::Sem { ddof },
            Self::Skew => Reduction::Skew,
            Self::Kurt => Reduction::Kurt,
            Self::Cov(ddof) => Reduction::Cov { ddof },
            Self::Corr => Reduction::Corr,
            _ => return None,
        })
    }

    fn mathematical_minimum(self) -> usize {
        self.reduction()
            .map_or(usize::from(!matches!(self, Self::Nunique)), Reduction::minimum_observations)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        self,
        x: &[f64],
        y: &[f64],
        labels: usize,
        window: usize,
        minimum: usize,
        out: &mut [f64],
        workspace: &AdmittedWorkspace,
        finite: bool,
    ) -> Result<()> {
        let rows = x.len();
        if matches!(self, Self::Var(_) | Self::Std(_) | Self::Sem(_)) {
            self.variance_values((rows, |row| x[row]), window, minimum, out);
            return Ok(());
        }
        let budget = workspace.admit_wide_spill()?;
        let spill = &budget;
        match self {
            Self::Sum => super::sum_into(x, window, minimum, out, spill)
                .map_err(|_| workspace.over_budget_for_spill("window expansion scratch"))?,
            Self::Mean => super::mean_into(x, window, minimum, out, spill)
                .map_err(|_| workspace.over_budget_for_spill("window expansion scratch"))?,
            Self::Var(_) | Self::Std(_) | Self::Sem(_) => {
                unreachable!("dispersion handled before spill admission")
            }
            Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode => {
                let storage = order::Order::admitted(rows, window, matches!(self, Self::Mode), workspace, spill)?;
                match self {
                    Self::Median => order::slide_into(order::OrderMode::Plain, x, window, minimum, |tree, _| tree.median(), out, storage),
                    Self::Mode => order::slide_into(order::OrderMode::Mode, x, window, minimum, |tree, _| tree.mode(), out, storage),
                    Self::Quantile { q, interpolation } => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        minimum,
                        |tree, _| interpolation.project_sorted(tree.len(), q, |rank| tree.select(rank)),
                        out,
                        storage,
                    ),
                    Self::Rank { method, ascending, pct } => order::slide_into(
                        order::OrderMode::Plain,
                        x,
                        window,
                        1,
                        |tree, i| super::rank_value(tree, x[i.min(labels.saturating_sub(1))], method, ascending, pct),
                        out,
                        storage,
                    ),
                    _ => unreachable!(),
                }
            }
            Self::Min | Self::Max => {
                let mut indices = workspace.deque::<usize>(window.min(rows))?;
                super::extremum(x, window, minimum, matches!(self, Self::Min), out, &mut indices, workspace)?;
            }
            Self::Skew | Self::Kurt => {
                let active = window.min(rows);
                if finite {
                    let mut normalized = alloc_zeroed_f64(active, workspace)?;
                    self.moment_values::<true>(x, window, minimum, out, &mut [], normalized.as_mut_slice(), spill, workspace)?;
                } else {
                    let mut present = alloc_zeroed_f64(active, workspace)?;
                    let mut normalized = alloc_zeroed_f64(active, workspace)?;
                    self.moment_values::<false>(
                        x,
                        window,
                        minimum,
                        out,
                        present.as_mut_slice(),
                        normalized.as_mut_slice(),
                        spill,
                        workspace,
                    )?;
                }
            }
            Self::Cov(_) | Self::Corr => {
                let capacity = window.min(rows);
                let statistic = match self {
                    Self::Cov(ddof) => PairStatistic::Covariance(ddof),
                    _ => PairStatistic::Correlation,
                };
                if finite {
                    pair::slide_into::<true>(x, y, window, minimum, statistic, out, &mut [], spill)
                } else {
                    let mut present = workspace.vec::<(f64, f64)>(capacity)?;
                    for _ in 0..capacity {
                        present.try_push((0.0, 0.0), workspace)?;
                    }
                    pair::slide_into::<false>(x, y, window, minimum, statistic, out, present.as_mut_slice(), spill)
                }
                .map_err(|_| workspace.over_budget_for_spill("window expansion scratch"))?;
            }
            Self::Dev => {
                let storage = order::DevStorage::admitted(rows, window, workspace, &budget)?;
                order::dev_into(x, window, minimum, out, storage, workspace)?;
            }
            Self::Count | Self::Nunique | Self::First | Self::Last => {
                unreachable!("column-native window metric")
            }
        }
        Ok(())
    }

    fn variance_values(
        self,
        x: (usize, impl Fn(usize) -> f64),
        window: usize,
        minimum: usize,
        out: &mut [f64],
    ) {
        use volas_numeric::moments::Dispersion;
        let (ddof, kind) = match self {
            Self::Var(ddof) => (ddof, Dispersion::Variance),
            Self::Std(ddof) => (ddof, Dispersion::StandardDeviation),
            Self::Sem(ddof) => (ddof, Dispersion::StandardError),
            _ => unreachable!("variance metric"),
        };
        super::present_var(x, window, minimum, ddof, kind, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn moment_values<const FINITE: bool>(
        self,
        x: &[f64],
        window: usize,
        minimum: usize,
        out: &mut [f64],
        present: &mut [f64],
        normalized: &mut [f64],
        spill: &SpillBudget,
        workspace: &AdmittedWorkspace,
    ) -> Result<()> {
        match self {
            Self::Skew => moments::slide_into::<false, FINITE>(x, window, minimum, out, present, normalized, spill),
            Self::Kurt => moments::slide_into::<true, FINITE>(x, window, minimum, out, present, normalized, spill),
            _ => unreachable!("moment metric"),
        }
        .map_err(|_| workspace.over_budget_for_spill("window expansion scratch"))
    }
}
