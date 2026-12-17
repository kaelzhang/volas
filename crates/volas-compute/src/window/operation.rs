//! Column window requests and the storage used by their kernels.

use std::borrow::Cow;

#[cfg(any(test, volas_test_work))]
use super::layout_work::count_window_layout_work;
use crate::missing::{classify_row, validate_inputs_at, KernelClock, KernelRow, ObservationPlan, column_facts};
use volas_core::missing::JointCellFact;
use volas_core::materialization::{AdmittedWorkspace, MemoryBudget};
use volas_core::{hashmap_table_bytes, Buffer, DType, VolasError};
use volas_core::{Column, DataFrame, NanPolicy, RankMethod, Reduction, ReductionOptions, Result, Scalar, Validity};
use volas_numeric::QuantileMethod;
use crate::Clock;
use volas_numeric::window::PairStatistic;
use volas_numeric::SpillBudget;

use super::scratch::KernelLayout;
use super::sliding_reduction::{project, SlidingObservation, SlidingReduction};
use super::{ewm, moments, order, pair, EwmMetric, WindowError};

mod admission;
mod observation;
mod presence;
use presence::{column_presence, distinct_values, positions};

#[derive(Clone, Copy)]
enum ValiditySpec {
    None,
    MissingPrefix,
    Bitmap { rows: usize },
}

#[derive(Clone, Copy)]
enum BufferKind {
    FixedColumn { dtype: DType, rows: usize, spare: usize, validity: ValiditySpec },
    StrColumn { rows: usize, spare_rows: usize, payload_bytes: u128, spare_bytes: u128, validity: ValiditySpec },
}

impl BufferKind {
    fn f64_with_missing_prefix(rows: usize) -> Self {
        Self::FixedColumn { dtype: DType::F64, rows, spare: 0, validity: ValiditySpec::MissingPrefix }
    }
    fn bytes(self) -> u128 {
        let val = |v: ValiditySpec| match v {
            ValiditySpec::None | ValiditySpec::MissingPrefix => 0,
            ValiditySpec::Bitmap { rows } => rows.div_ceil(64) as u128 * 8,
        };
        match self {
            Self::FixedColumn { dtype, rows, spare, validity } => {
                let elem: u128 = match dtype {
                    DType::Bool => 1,
                    DType::I32 | DType::F32 => 4,
                    _ => 8,
                };
                ((rows + spare) as u128).saturating_mul(elem).saturating_add(val(validity))
            }
            Self::StrColumn { rows, spare_rows, payload_bytes, spare_bytes, validity } => {
                ((rows + spare_rows + 1) as u128 * 8)
                    .saturating_add(payload_bytes)
                    .saturating_add(spare_bytes)
                    .saturating_add(val(validity))
            }
        }
    }
    fn vec_column_owner_bytes(self) -> Option<u128> {
        let (data_owners, validity) = match self {
            Self::FixedColumn { rows, validity, .. } => {
                (if rows > 0 { volas_core::BUFFER_OWNER_BYTES } else { 0 }, validity)
            }
            Self::StrColumn { payload_bytes, validity, .. } => {
                let data = volas_core::BUFFER_OWNER_BYTES
                    + if payload_bytes > 0 { volas_core::BUFFER_OWNER_BYTES } else { 0 };
                (data, validity)
            }
        };
        let mask_owners = match validity {
            ValiditySpec::Bitmap { rows } if rows > 0 => {
                volas_core::BUFFER_OWNER_BYTES + volas_core::VALIDITY_OWNER_BYTES
            }
            _ => 0,
        };
        Some(data_owners + mask_owners)
    }
}

fn na_buffer_kind(dtype: DType, rows: usize) -> BufferKind {
    BufferKind::FixedColumn { dtype, rows, spare: 0, validity: ValiditySpec::Bitmap { rows } }
}

fn optional_gather_kind(source: &Column, positions: impl ExactSizeIterator<Item = Option<usize>>) -> BufferKind {
    let rows = positions.len();
    let validity = ValiditySpec::Bitmap { rows };
    if source.dtype() == DType::Utf8 {
        let payload_bytes: u128 = positions
            .filter_map(|p| p.filter(|&i| source.is_valid(i)).and_then(|i| source.str_at(i)).map(|s| s.len() as u128))
            .sum();
        BufferKind::StrColumn { rows, spare_rows: 0, payload_bytes, spare_bytes: 0, validity }
    } else {
        BufferKind::FixedColumn { dtype: source.dtype(), rows, spare: 0, validity }
    }
}

fn column_owners(output: BufferKind) -> u128 { output.vec_column_owner_bytes().unwrap_or(32 * size_of::<usize>() as u128) }

fn column_peak(output: BufferKind, kernel: u128, token: u128) -> u128 { output.bytes() + token + kernel.max(column_owners(output)) }

fn workspace_owner_bytes(output: BufferKind) -> u128 {
    if matches!(output, BufferKind::FixedColumn { validity: ValiditySpec::MissingPrefix,..}) { 0 } else { AdmittedWorkspace::owner_bytes() }
}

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
    /// Fixed-width (or expanding when `window == usize::MAX`) trailing or centered window.
    Trailing { window: usize, min_periods: usize, center: bool, metric: WindowMetric, options: ReductionOptions },
    /// Exponentially weighted moving window parameterized by decay `alpha`.
    Ewm { alpha: f64, adjust: bool, clock: Clock, min_periods: usize, metric: EwmMetric, nan_policy: NanPolicy },
}

impl WindowRequest {
    /// Quote the structural peak. Exact recovery may use additional request capacity.
    ///
    /// # Errors
    ///
    /// Returns an error if window parameters, operand shapes, dtypes, or values are invalid.
    #[doc(hidden)]
    pub fn peak_bytes(self, source: &Column, other: Option<&Column>) -> Result<u128> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        self.validate_operands(source, other, 0)?;
        let layout = self.layout(source, other)?;
        let token = workspace_owner_bytes(layout.output);
        Ok(column_peak(layout.output, layout.workspace, token))
    }

    /// Bound the structural peak for fixed-width inputs before their values exist.
    /// Conditional exact recovery is admitted separately, as in `peak_bytes`.
    ///
    /// # Errors
    ///
    /// Returns an error if window parameters or dtypes are unsupported or padding overflows.
    #[doc(hidden)]
    pub fn peak_bytes_for_extent(self, rows: usize, dtype: DType, other: Option<DType>) -> Result<u128> {
        self.validate_parameters()?;
        let (output, workspace) = match self {
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last,.. } => {
                if dtype == DType::Utf8 { return Err(VolasError::DType("text window pricing requires the source payload".into(),)); }
                (numeric_output(rows, dtype), 0)
            }
            Self::Trailing { metric: WindowMetric::Count,.. } => { require_numeric_dtype(dtype)?; (numeric_output(rows, DType::I64), 0) }
            Self::Trailing { metric: WindowMetric::Nunique, window,.. } => {
                require_numeric_dtype(dtype)?;
                (numeric_output(rows, DType::I64), KernelLayout::new(WindowMetric::Nunique, rows, window).bytes())
            }
            Self::Trailing { window, center, metric,.. } => {
                require_numeric_dtype(dtype)?;
                let operands = extent_operands(metric.paired(), other)?;
                let forward = forward_padding(rows, window, center);
                let input_len = super::params::padded_len(rows, forward)?;
                let kernel = KernelLayout::new(metric, input_len, window).bytes();
                let copies = operands + usize::from(forward != 0);
                let staged = copies as u128 * bytes::<f64>(input_len);
                let workspace = if let Some(reduction) = metric.reduction() {
                    (staged + kernel).max(SlidingReduction::workspace_bytes(reduction, window.min(rows),))
                } else { staged + kernel + ObservationPlan::scratch_bytes(rows) };
                (numeric_output(rows, DType::F64), workspace)
            }
            Self::Ewm { metric, .. } => {
                require_numeric_dtype(dtype)?;
                let operands = extent_operands(metric.paired(), other)?;
                let workspace = operands as u128 * bytes::<f64>(rows) + ObservationPlan::scratch_bytes(rows);
                (numeric_output(rows, DType::F64), workspace)
            }
        };
        Ok(column_peak(output, workspace, AdmittedWorkspace::owner_bytes(),))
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
        let role = "windowed column bytes";
        let floor = self.size_layout(source, other, false)?;
        let (output, workspace) = floor.preflight();
        if column_peak(output, workspace, workspace_owner_bytes(output)) > budget.remaining() {
            let quote = column_peak(floor.output, floor.workspace, workspace_owner_bytes(floor.output));
            budget.check_transient(source.len(), quote, role)?;
        }
        let sizing = self.size_layout(source, other, true)?;
        let token = workspace_owner_bytes(sizing.output);
        budget.check_transient(source.len(), column_peak(sizing.output, sizing.workspace, token), role)?;
        self.validate_operands(source, other, origin)?;
        let layout = self.layout_from_sizing(source, sizing);
        let exact_quote = column_peak(layout.output, layout.workspace, workspace_owner_bytes(layout.output));
        budget.check_transient(source.len(), exact_quote, role)?;
        if let Some(data) = self.borrowed_statistic_input(source) { return self.run_borrowed_statistic(data, &layout, role, budget); }
        let scope = budget.scope();
        let workspace = scope.workspace(role);
        let output = self.execute(source, other, &layout, &workspace)?;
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
        // All outputs coexist, while inputs and kernel scratch are staged one
        // column at a time. Check these size-derived costs before reading values.
        let mut floor = 0u128;
        let mut transient_floor = 0;
        for source in frame.columns() {
            let sizing = self.size_layout(source, None, false)?;
            let (output, workspace) = sizing.preflight();
            floor = floor.saturating_add(output.bytes() + column_owners(output));
            transient_floor = transient_floor.max(workspace.saturating_sub(column_owners(output)));
        }
        let height = frame.height();
        let width = frame.width();
        let role = "windowed frame bytes";
        if width == 0 { return frame.derive_new_series_columns(Vec::new()); }
        let layout_bytes = bytes::<Layout>(width);
        let column_bytes = bytes::<Column>(width);
        let token = AdmittedWorkspace::owner_bytes();
        budget.check_transient(height, floor + layout_bytes + column_bytes + token + transient_floor, role)?;
        let scope = budget.scope();
        let workspace = scope.workspace(role);
        let mut layouts = workspace.vec(width)?;
        for source in frame.columns() {
            self.validate_operands(source, None, 0)?;
            layouts.try_push(self.layout(source, None)?, &workspace)?;
        }
        let mut columns = workspace.vec(width)?;
        for (source, layout) in frame.columns().iter().zip(layouts.as_slice()) {
            columns.try_push(self.execute(source, None, layout, &workspace)?, &workspace)?;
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

    pub(crate) fn validate_operands(self, source: &Column, other: Option<&Column>, origin: usize) -> Result<()> {
        let (paired, clock, policy) = match self {
            Self::Trailing { metric: WindowMetric::Count,.. } => return source.require_numeric(),
            Self::Trailing { metric: WindowMetric::Rank { .. }, window,.. } => (false, KernelClock::Window { span: window }, self.effective_nan_policy()),
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, options,.. } => {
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
                // These accumulators keep the original integer. The value
                // projected onto the float output is checked at publication.
                return Ok(());
            }
            Self::Trailing { window, metric, options,.. } => (metric.paired(), KernelClock::Window { span: window }, options.nan_policy),
            Self::Ewm { metric, nan_policy, .. } => (metric.paired(), KernelClock::Recursive, nan_policy),
        };
        if paired {
            let Some(right) = other else { return Err(VolasError::Value("a pairwise window requires two inputs".into(),)); };
            validate_inputs_at(&[source, right], &(0..source.len()), origin, clock, policy)?;
        } else { validate_inputs_at(&[source], &(0..source.len()), origin, clock, policy)?; }
        #[cfg(any(test, volas_test_work))]
        {
            let domains = usize::from(source.dtype() == DType::I64)
                + usize::from(other.is_some_and(|right| { paired && right.dtype() == DType::I64 && !std::ptr::eq(source, right) }));
            count_window_layout_work(0, domains * source.len());
        }
        Ok(())
    }

    fn validate_parameters(self) -> Result<()> {
        match self {
            Self::Trailing { window, min_periods, metric,.. } => metric.validate(window, min_periods),
            Self::Ewm { alpha, adjust, metric,.. } => {
                if !adjust && matches!(metric, EwmMetric::Sum) {
                    return Err(VolasError::Value("ewm sum does not support adjust=False".into(),));
                }
                super::validate_alpha(alpha)
            }
        }
    }

    fn layout(self, source: &Column, other: Option<&Column>) -> Result<Layout> {
        Ok(self.layout_from_sizing(source, self.size_layout(source, other, true)?))
    }

    fn layout_from_sizing(self, source: &Column, sizing: SizeLayout) -> Layout {
        #[cfg(any(test, volas_test_work))]
        count_window_layout_work(1, 0);
        if let Self::Trailing { window, min_periods, center, metric: metric @ (WindowMetric::First | WindowMetric::Last), options } = self
        {
            let forward = forward_padding(source.len(), window, center);
            let positions = positions(source, window, min_periods, forward, matches!(metric, WindowMetric::Last), options);
            return Layout::without_scratch(optional_gather_kind(source, positions));
        }
        Layout { output: sizing.output, workspace: sizing.workspace, kernel: sizing.kernel }
    }

    fn execute(
        self,
        source: &Column,
        other: Option<&Column>,
        layout: &Layout,
        workspace: &AdmittedWorkspace,
    ) -> Result<Column> {
        let n = source.len();
        if let Self::Ewm { alpha, adjust, clock, min_periods, metric,.. } = self
        {
            let y = other.filter(|_| metric.paired()).and_then(crate::missing::dense_f64);
            if let Some(x) = crate::missing::dense_f64(source).filter(|_| !metric.paired() || y.is_some())
            {
                let mut values = workspace.vec(n)?;
                for _ in 0..n { values.try_push(0.0, workspace)?; }
                ewm::ewm_into(x, y, alpha, adjust, clock == Clock::Observations, min_periods, metric, values.as_mut_slice())?;
                let missing = metric.first_present(min_periods, alpha).unwrap_or(n).min(n);
                let validity = crate::column_kernel::missing_prefix_validity(n, missing, workspace)?;
                return crate::column_kernel::f64_column_from_admitted(values, validity, workspace);
            }
        }
        let (forward, pair, policy) = match self {
            Self::Trailing { window, min_periods, center, metric, options } => {
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(source, window, min_periods, forward, matches!(metric, WindowMetric::Last), options);
                        return presence::optional_gather_in_workspace(source, positions, workspace);
                    }
                    WindowMetric::Count => {
                        let rows = column_presence(source, window, forward);
                        return integer_output(
                            rows.map(|row| { (row.covered >= min_periods && row.count >= options.min_count).then_some(row.count as i64) }),
                            workspace,
                        );
                    }
                    WindowMetric::Nunique => {
                        return distinct_values(source, window, forward, min_periods, options, workspace);
                    }
                    _ => {}
                }
                if let Some(reduction) = metric.reduction().filter(|_| !converted_pair(metric, source, other))
                {
                    let options = ReductionOptions { min_count: options.min_count.max(min_periods),..options };
                    if let Some((x, y)) = dense_reduction_operands(metric, source, other) {
                        return dense_reduction(metric, x, y, forward, window, options.min_count, layout.kernel, workspace);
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
        let rows = ObservationPlan::classify(0..n, workspace, |row| classify_row(inputs, row, policy))?;
        let row_bytes = rows.allocated_bytes();
        let x = numeric_input(source, forward, &rows, workspace, row_bytes)?;
        let x_bytes = input_bytes(source, x.len(), forward);
        let y = right.map(|col| numeric_input(col, forward, &rows, workspace, row_bytes + x_bytes)).transpose()?;
        let live = row_bytes + x_bytes + right.map_or(0, |col| input_bytes(col, x.len(), forward));
        let right_values = y.as_deref().unwrap_or(&x);
        match self {
            Self::Ewm { alpha, adjust, clock, min_periods, metric,.. } => {
                let mut values = workspace.vec(n)?;
                for _ in 0..n { values.try_push(0.0, workspace)?; }
                let mut validity = crate::column_kernel::AdmittedValidity::new(n, workspace)?;
                ewm::evaluate(&x, right_values, &rows, alpha, adjust, clock, min_periods, metric, values.as_mut_slice(), &mut validity)?;
                drop((x, y, rows));
                let validity = validity.finish(workspace)?;
                crate::column_kernel::f64_column_from_admitted(values, validity, workspace)
            }
            Self::Trailing { window, min_periods, metric, options,.. } => {
                let options = ReductionOptions { min_count: min_periods.max(options.min_count), ..options };
                let mathematical = metric.mathematical_minimum();
                let minimum = mathematical.max(options.min_count);
                let dense_output = matches!(layout.output, BufferKind::FixedColumn { validity: ValiditySpec::None,..});
                let validity = (!dense_output).then(|| crate::column_kernel::AdmittedValidity::new(n, workspace)).transpose()?;
                let mut output = workspace.alloc_vec(x.len(), live)?;
                let staged_output = if forward != 0 { bytes::<f64>(output.capacity()) } else { 0 };
                output = metric.execute(
                    &x,
                    right_values,
                    n,
                    window,
                    minimum,
                    output,
                    workspace,
                    live + staged_output,
                    layout.kernel,
                    false,
                )?;
                drop((x, y));
                let Some(mut valid) = validity else {
                    drop(rows);
                    let mut output = output;
                    output.truncate(n);
                    let values = workspace.adopt_vec(output)?;
                    return crate::column_kernel::f64_column_from_admitted(values, Validity::dense(), workspace);
                };
                let mut samples = Samples::default();
                let mut start = 0;
                let mut end = 0;
                for (row, value) in output.iter_mut().skip(forward).enumerate() {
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
                        samples.present, samples.gaps != 0, samples.nans != 0 && !matches!(metric, WindowMetric::Rank { .. }), options, mathematical,
                    )? {
                        special
                    } else {
                        Some(samples.read(metric, *value))
                    };
                    if let Some(result) = result { *value = result; }
                    valid.push(result.is_some());
                }
                let validity = valid.finish(workspace)?;
                drop(rows);
                let values = if forward == 0 {
                    let mut output = output;
                    output.truncate(n);
                    workspace.adopt_vec(output)?
                } else {
                    let mut values = workspace.vec(n)?;
                    values.try_extend_from_slice(&output[forward..forward + n], workspace)?;
                    drop(output);
                    values
                };
                crate::column_kernel::f64_column_from_admitted(values, validity, workspace)
            }
        }
    }

    fn can_borrow_statistic(self, source: &Column) -> bool {
        source.dtype() == DType::F64 && matches!(
                self,
                Self::Trailing {
                    center: false,
                    metric: WindowMetric::Var(_)
                        | WindowMetric::Std(_)
                        | WindowMetric::Sem(_)
                        | WindowMetric::Skew
                        | WindowMetric::Kurt,..
                }
            )
    }

    fn borrowed_statistic_input(self, source: &Column) -> Option<&[f64]> {
        self.can_borrow_statistic(source).then(|| crate::missing::dense_f64(source)).flatten()
    }

    fn run_borrowed_statistic(self, data: &[f64], layout: &Layout, role: &'static str, budget: &mut MemoryBudget) -> Result<Column> {
        let Self::Trailing { window, min_periods, metric, options,.. } = self
        else { unreachable!("borrowed trailing statistic"); };
        let n = data.len();
        let minimum = metric.mathematical_minimum().max(min_periods).max(options.min_count);
        let scope = budget.scope();
        let workspace = scope.workspace(role);
        let (out, _out_owner) = workspace.vec::<f64>(n)?.into_parts();
        let values = if matches!(metric, WindowMetric::Skew | WindowMetric::Kurt) {
            let spill = workspace.admit_wide_spill()?;
            let (_, normalized) = layout.kernel.moment_buffers();
            let (normalized, _norm_owner) = workspace.vec::<f64>(normalized)?.into_parts();
            metric.moment_values::<true>(data, window, minimum, out, Vec::new(), normalized, &spill, &workspace)?
        } else { metric.variance_values((n, |row| data[row]), window, minimum, out) };
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        drop(_out_owner);
        let admitted_values = workspace.adopt_vec(values)?;
        let validity = crate::column_kernel::missing_prefix_validity(n, missing, &workspace)?;
        let output = crate::column_kernel::f64_column_from_admitted(admitted_values, validity, &workspace)?;
        scope.commit();
        Ok(output)
    }
}

fn converted_pair(metric: WindowMetric, source: &Column, other: Option<&Column>) -> bool {
    converted_pair_types(metric, source, other) && dense_reduction_operands(metric, source, other).is_none()
}

fn converted_pair_types(metric: WindowMetric, source: &Column, other: Option<&Column>) -> bool {
    let widen = |column: &Column| matches!(column.dtype(), DType::I32 | DType::F32 | DType::F64);
    metric.paired() && widen(source) && other.is_some_and(widen)
}

fn dense_reduction_operands<'a>(metric: WindowMetric, source: &'a Column, other: Option<&'a Column>) -> Option<(&'a Column, &'a Column)> {
    use crate::missing::is_dense_float;
    if source.dtype() == DType::F32 && matches!(metric, WindowMetric::Sum) {
        return None;
    }
    let right = if metric.paired() { other? } else { source };
    (is_dense_float(source) && (std::ptr::eq(source, right) || is_dense_float(right))).then_some((source, right))
}

#[allow(clippy::too_many_arguments)]
fn dense_reduction(
    metric: WindowMetric,
    source: &Column,
    right: &Column,
    forward: usize,
    window: usize,
    minimum: usize,
    kernel: KernelLayout,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let n = source.len();
    let padded = n + forward;
    let minimum = metric.mathematical_minimum().max(minimum);
    let mut live = 0;
    let x = dense_input(source, forward, workspace, &mut live)?;
    let y = (!std::ptr::eq(source, right)).then(|| dense_input(right, forward, workspace, &mut live)).transpose()?;
    let right_values = y.as_deref().unwrap_or(&x);
    let (out, _out_owner) = workspace.vec::<f64>(padded)?.into_parts();
    let out = metric.execute(&x, right_values, n, window, minimum, out, workspace, live, kernel, forward == 0)?;
    drop((x, y));
    let validity = if forward == 0 {
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        crate::column_kernel::missing_prefix_validity(n, missing, workspace)?
    } else {
        let mut valid = crate::column_kernel::AdmittedValidity::new(n, workspace)?;
        for row in 0..n {
            let end = row + forward + 1;
            valid.push(end.min(n) - end.saturating_sub(window) >= minimum);
        }
        valid.finish(workspace)?
    };
    drop(_out_owner);
    let values = if forward == 0 {
        let mut out = out;
        out.truncate(n);
        workspace.adopt_vec(out)?
    } else {
        let mut values = workspace.vec(n)?;
        values.try_extend_from_slice(&out[forward..forward + n], workspace)?;
        drop(out);
        values
    };
    crate::column_kernel::f64_column_from_admitted(values, validity, workspace)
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
    if n == 0 { return Ok(Column::f64(Vec::new())); }
    let active = window.min(n);
    let spill = workspace.admit_wide_spill()?;
    let mut state = SlidingReduction::new(reduction, options, source.dtype(), other.map(Column::dtype), active, workspace, &spill, Some(source))?;
    let mut values = workspace.vec(n)?;
    let mut validity = crate::column_kernel::AdmittedValidity::new(n, workspace)?;
    let observation = |row| -> Result<SlidingObservation> {
        let left = source.numeric_scalar_at(row)?;
        Ok(if let Some(other) = other { SlidingObservation::Pair(left, other.numeric_scalar_at(row)?) } else { SlidingObservation::Single(left) })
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
        validity.push(valid);
    }
    drop(state);
    let validity = validity.finish(workspace)?;
    crate::column_kernel::f64_column_from_admitted(values, validity, workspace)
}

#[derive(Default)]
struct Samples { present: usize, gaps: usize, nans: usize, positive_infinity: usize, negative_infinity: usize }

impl Samples {
    fn update(&mut self, inputs: &[&Column], rows: &ObservationPlan, row: usize, entering: bool) {
        self.update_class(column_facts(inputs, row), rows.row(row) != KernelRow::Gap, entering);
    }

    fn update_class(&mut self, class: JointCellFact, present: bool, entering: bool) {
        let update = |count: &mut usize| {
            if entering { *count += 1; } else { *count -= 1; }
        };
        if class == JointCellFact::Na { update(&mut self.gaps); } else if present {
            update(&mut self.present);
            match class {
                JointCellFact::Nan => update(&mut self.nans),
                JointCellFact::PositiveInfinity => update(&mut self.positive_infinity),
                JointCellFact::NegativeInfinity => update(&mut self.negative_infinity),
                JointCellFact::MixedInfinity => {
                    update(&mut self.positive_infinity);
                    update(&mut self.negative_infinity);
                }
                _ => {}
            }
        }
    }

    fn read(&self, metric: WindowMetric, finite: f64) -> f64 {
        use WindowMetric::*;
        if matches!(metric, Rank { .. }) { return finite; }
        match (self.positive_infinity != 0, self.negative_infinity != 0) {
            (false, false) => finite,
            (pos, neg) => match metric {
                Sum | Mean if pos && neg => f64::NAN,
                Sum | Mean if pos => f64::INFINITY,
                Sum | Mean => f64::NEG_INFINITY,
                Min | Max | Median | Quantile { .. } | Mode | Rank { .. } => finite,
                _ => f64::NAN,
            },
        }
    }
}

struct SizeLayout { output: BufferKind, workspace: u128, kernel: KernelLayout, classification_floor: Option<(BufferKind, u128)> }

impl SizeLayout { fn preflight(&self) -> (BufferKind, u128) { self.classification_floor.unwrap_or((self.output, self.workspace)) } }

struct Layout { output: BufferKind, workspace: u128, kernel: KernelLayout }

impl Layout { fn without_scratch(output: BufferKind) -> Self { Self { output, workspace: 0, kernel: KernelLayout::default(), } } }

fn require_numeric_dtype(dtype: DType) -> Result<()> {
    if dtype.is_numeric() || dtype == DType::Bool { Ok(()) } else { Err(VolasError::DType(format!("window input must be numeric, got {dtype}"))) }
}

fn extent_operands(paired: bool, other: Option<DType>) -> Result<usize> {
    if !paired { return Ok(1); }
    let dtype = other.ok_or_else(|| VolasError::Value("a pairwise window requires two inputs".into()))?;
    require_numeric_dtype(dtype)?;
    Ok(2)
}

fn numeric_output(rows: usize, dtype: DType) -> BufferKind {
    BufferKind::FixedColumn { dtype, rows, spare: 0, validity: ValiditySpec::Bitmap { rows } }
}

pub(super) fn bytes<T>(len: usize) -> u128 { len as u128 * size_of::<T>() as u128 }

fn forward_padding(rows: usize, window: usize, center: bool) -> usize { if center { (window - window / 2 - 1).min(rows) } else { 0 } }

fn input_bytes(col: &Column, len: usize, forward: usize) -> u128 {
    if col.dtype() == DType::F64 && col.null_count() == 0 && forward == 0 { 0 } else { bytes::<f64>(len) }
}

fn dense_input<'a>(source: &'a Column, forward: usize, workspace: &AdmittedWorkspace, live: &mut u128) -> Result<Cow<'a, [f64]>> {
    if forward == 0 { if let Some(data) = source.as_f64() { return Ok(Cow::Borrowed(data)); } }
    let rows = source.len() + forward;
    let mut values = workspace.alloc_vec(rows, *live)?;
    if let Some(data) = source.as_f64() { values.extend_from_slice(data); } else { values.extend((0..source.len()).map(|row| source.get_f64(row))); }
    values.resize(rows, f64::NAN);
    *live += bytes::<f64>(values.capacity());
    Ok(Cow::Owned(values))
}

fn numeric_input<'a>(
    col: &'a Column,
    forward: usize,
    rows: &ObservationPlan,
    workspace: &AdmittedWorkspace,
    live: u128,
) -> Result<Cow<'a, [f64]>> {
    if col.null_count() == 0 && forward == 0 { if let Some(values) = col.as_f64() { return Ok(Cow::Borrowed(values)); } }
    let len = col.len() + forward;
    let mut values = workspace.alloc_vec(len, live)?;
    values.extend((0..col.len()).map(|i| { if rows.row(i) != KernelRow::Gap { col.get_f64(i) } else { f64::NAN } }));
    values.resize(len, f64::NAN);
    Ok(Cow::Owned(values))
}

fn integer_output(
    cells: impl ExactSizeIterator<Item = Option<i64>> + Clone,
    workspace: &AdmittedWorkspace,
) -> Result<Column> {
    let len = cells.len();
    let mut values = workspace.vec(len)?;
    let mut valid = crate::column_kernel::AdmittedValidity::new(len, workspace)?;
    for cell in cells {
        values.try_push(cell.unwrap_or_default(), workspace)?;
        valid.push(cell.is_some());
    }
    let validity = valid.finish(workspace)?;
    let buffer = Buffer::from_admitted(values, workspace)?;
    Column::from_i64_buffer(buffer, validity)
}

pub(super) fn distinct_capacity(rows: usize, window: usize) -> usize {
    let active = window.min(rows);
    if active < rows { active.saturating_mul(2) } else { active }
}

pub(super) fn distinct_bytes(capacity: usize) -> u128 {
    hashmap_table_bytes::<u64, usize>(capacity)
}

impl WindowMetric {
    pub(crate) fn validate(self, window: usize, min_periods: usize) -> Result<()> {
        super::validate_window(window, min_periods)?;
        match self {
            Self::Quantile { q, .. } => super::validate_quantile(q),
            Self::Rank { method, .. } => super::validate_rank(method),
            _ => Ok(()),
        }
    }

    pub(crate) fn paired(self) -> bool { matches!(self, Self::Cov(_) | Self::Corr) }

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
        self.reduction().map_or(usize::from(!matches!(self, Self::Nunique)), Reduction::minimum_observations)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        self,
        x: &[f64],
        y: &[f64],
        labels: usize,
        window: usize,
        minimum: usize,
        out: Vec<f64>,
        workspace: &AdmittedWorkspace,
        live: u128,
        layout: KernelLayout,
        finite: bool,
    ) -> Result<Vec<f64>> {
        let rows = x.len();
        if matches!(self, Self::Var(_) | Self::Std(_) | Self::Sem(_)) {
            return Ok(self.variance_values((rows, |row| x[row]), window, minimum, out));
        }
        let fixed = live.saturating_add(layout.bytes());
        let budget = crate::admission::admit_wide_spill(rows, workspace, fixed)?;
        let spill = &budget;
        Ok(match self {
            Self::Sum => super::sum_into(x, window, minimum, out, spill)
                .map_err(|_| crate::admission::spill_error(workspace, "window expansion scratch"))?,
            Self::Mean => super::mean_into(x, window, minimum, out, spill)
                .map_err(|_| crate::admission::spill_error(workspace, "window expansion scratch"))?,
            Self::Var(_) | Self::Std(_) | Self::Sem(_) => unreachable!("dispersion handled before spill admission"),
            Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode => {
                let storage = order::Order::admitted(rows, window, matches!(self, Self::Mode), workspace, live, spill)?;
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
                        |tree, i| { super::rank_value(tree, x[i.min(labels.saturating_sub(1))], method, ascending, pct) },
                        out,
                        storage,
                    ),
                    _ => unreachable!(),
                }
            }
            Self::Min | Self::Max => {
                let indices = workspace.alloc_vec(window.min(rows), live)?;
                super::extremum(x, window, minimum, matches!(self, Self::Min), out, indices.into())
            }
            Self::Skew | Self::Kurt => {
                let (present, normalized) = layout.moment_buffers();
                if finite {
                    let normalized = workspace.alloc_vec(normalized, live)?;
                    self.moment_values::<true>(x, window, minimum, out, Vec::new(), normalized, spill, workspace)?
                } else {
                    let present = workspace.alloc_vec::<f64>(present, live)?;
                    let normalized = workspace.alloc_vec(normalized, live + bytes::<f64>(present.capacity()))?;
                    self.moment_values::<false>(x, window, minimum, out, present, normalized, spill, workspace)?
                }
            }
            Self::Cov(_) | Self::Corr => {
                let capacity = window.min(rows);
                let statistic = match self { Self::Cov(ddof) => PairStatistic::Covariance(ddof), _ => PairStatistic::Correlation, };
                if finite {
                    pair::slide_into::<true>(x, y, window, minimum, statistic, out, Vec::new(), spill)
                } else {
                    let present = workspace.alloc_vec(capacity, live)?;
                    pair::slide_into::<false>(x, y, window, minimum, statistic, out, present, spill)
                }.map_err(|_| crate::admission::spill_error(workspace, "window expansion scratch"))?
            }
            Self::Dev => {
                let storage = order::DevStorage::admitted(rows, window, workspace, live, &budget)?;
                order::dev_into(x, window, minimum, out, storage, workspace)?
            }
            Self::Count | Self::Nunique | Self::First | Self::Last => { unreachable!("column-native window metric") }
        })
    }

    fn variance_values(
        self,
        x: (usize, impl Fn(usize) -> f64),
        window: usize,
        minimum: usize,
        out: Vec<f64>,
    ) -> Vec<f64> {
        use volas_numeric::moments::Dispersion;
        let (ddof, kind) = match self {
            Self::Var(ddof) => (ddof, Dispersion::Variance),
            Self::Std(ddof) => (ddof, Dispersion::StandardDeviation),
            Self::Sem(ddof) => (ddof, Dispersion::StandardError),
            _ => unreachable!("variance metric"),
        };
        super::present_var(x, window, minimum, ddof, kind, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn moment_values<const FINITE: bool>(
        self,
        x: &[f64],
        window: usize,
        minimum: usize,
        out: Vec<f64>,
        present: Vec<f64>,
        normalized: Vec<f64>,
        spill: &SpillBudget,
        workspace: &AdmittedWorkspace,
    ) -> Result<Vec<f64>> {
        match self {
            Self::Skew => moments::slide_into::<false, FINITE>(x, window, minimum, out, present, normalized, spill),
            Self::Kurt => moments::slide_into::<true, FINITE>(x, window, minimum, out, present, normalized, spill),
            _ => unreachable!("moment metric"),
        }.map_err(|_| crate::admission::spill_error(workspace, "window expansion scratch"))
    }
}
