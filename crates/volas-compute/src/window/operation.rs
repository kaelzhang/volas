//! Column window requests and the storage used by their kernels.

use std::borrow::Cow;
use std::collections::HashMap;

use volas_core::{Clock, Column, DataFrame, NanPolicy, Reduction, ReductionOptions, Result, Scalar, ValiditySpec};
use crate::missing::{KernelClock, KernelRow, ObservationPlan, WindowClass, classify_row, validate_inputs};
use volas_core::materialization::{AdmittedWorkspace, MemoryBudget};
use volas_core::{
    AdmittedPlan, BufferKind, DType, Lifetime, MaterializationPlan,
    PlanSlot, SharingMode, VolasError, hashmap_table_bytes,
};
#[cfg(any(test, feature = "test-work"))]
use super::layout_work::count_window_layout_work;
use volas_numeric::{SpillBudget, SpillExhausted};
use volas_numeric::window::PairStatistic;

use super::{EwmMetric, WindowError, ewm, moments, order, pair};
use super::scratch::KernelLayout;
use super::sliding_reduction::{SlidingObservation, SlidingReduction, project};

// Small owners for the result buffers, validity, and the workspace token.
const BOOKKEEPING_BYTES: u128 = 32 * size_of::<usize>() as u128;
// A float column owns one Arc containing Buffer's four-word Allocation.
const FLOAT_COLUMN_OWNER_BYTES: u128 = 6 * size_of::<usize>() as u128;

fn column_bookkeeping(output: BufferKind) -> u128 {
    if matches!(output, BufferKind::FixedColumn { dtype: DType::F64, .. }) {
        AdmittedWorkspace::owner_bytes() + FLOAT_COLUMN_OWNER_BYTES
    } else {
        BOOKKEEPING_BYTES
    }
}

#[derive(Clone, Copy)]
pub enum WindowMetric<'a> {
    Count, Nunique, Sum, Mean, Median, Mode, Min, Max, Skew, Kurt, Dev,
    Var(usize), Std(usize), Sem(usize), Cov(usize), Corr, First, Last,
    Quantile { q: f64, interpolation: &'a str },
    Rank { method: &'a str, ascending: bool, pct: bool },
}

#[derive(Clone, Copy)]
pub enum WindowRequest<'a> {
    Trailing {
        window: usize,
        min_periods: usize,
        center: bool,
        metric: WindowMetric<'a>,
        options: ReductionOptions,
    },
    Ewm {
        alpha: f64,
        adjust: bool,
        clock: Clock,
        min_periods: usize,
        metric: EwmMetric,
        nan_policy: NanPolicy,
    },
}

impl WindowRequest<'_> {
    /// Quote the structural peak. Exact recovery may use additional request capacity.
    pub fn peak_bytes(self, source: &Column, other: Option<&Column>) -> Result<u128> {
        self.validate_parameters()?;
        self.validate_operands(source, other)?;
        let layout = self.layout(source, other)?;
        Ok(layout.output.bytes() + layout.workspace + column_bookkeeping(layout.output))
    }

    /// Bound the structural peak for fixed-width inputs before their values exist.
    /// Conditional exact recovery is admitted separately, as in `peak_bytes`.
    pub fn peak_bytes_for_extent(self, rows: usize, dtype: DType, other: Option<DType>) -> Result<u128> {
        self.validate_parameters()?;
        let (output, workspace) = match self {
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, .. } => {
                if dtype == DType::Utf8 {
                    return Err(VolasError::DType("text window pricing requires the source payload".into()));
                }
                (numeric_output(rows, dtype), 0)
            }
            Self::Trailing { metric: WindowMetric::Count, .. } => {
                require_numeric_dtype(dtype)?;
                (numeric_output(rows, DType::I64), 0)
            }
            Self::Trailing { window, center, metric, .. } => {
                require_numeric_dtype(dtype)?;
                let operands = extent_operands(metric.paired(), other)?;
                let forward = forward_padding(rows, window, center);
                let input_len = rows.checked_add(forward).ok_or_else(|| window_error(WindowError::Padding))?;
                let kernel = KernelLayout::new(metric, input_len, window).bytes();
                let copies = operands + usize::from(forward != 0 || matches!(metric, WindowMetric::Nunique));
                let staged = copies as u128 * bytes::<f64>(input_len);
                let workspace = if let Some(reduction) = metric.reduction() {
                    (staged + kernel).max(SlidingReduction::workspace_bytes(reduction, window.min(rows)))
                } else {
                    staged + kernel + ObservationPlan::scratch_bytes(rows)
                };
                let output = if matches!(metric, WindowMetric::Nunique) { DType::I64 } else { DType::F64 };
                (numeric_output(rows, output), workspace)
            }
            Self::Ewm { metric, .. } => {
                require_numeric_dtype(dtype)?;
                let operands = extent_operands(metric.paired(), other)?;
                let workspace = operands as u128 * bytes::<f64>(rows) + ObservationPlan::scratch_bytes(rows);
                (numeric_output(rows, DType::F64), workspace)
            }
        };
        Ok(output.bytes() + workspace + column_bookkeeping(output))
    }

    pub fn run(self, source: &Column, other: Option<&Column>, budget: &mut MemoryBudget) -> Result<Column> {
        self.validate_parameters()?;
        self.validate_operands(source, other)?;
        let role = "windowed column bytes";
        let sizing = self.size_layout(source, other)?;
        budget.check_transient(
            source.len(),
            sizing.output.bytes() + sizing.minimum_workspace(self) + column_bookkeeping(sizing.output),
            role,
        )?;
        let layout = self.layout(source, other)?;
        let (mut plan, slot) = MaterializationPlan::single(role, source.len(), layout.output);
        let bookkeeping = column_bookkeeping(layout.output);
        let scratch = plan.push_workspace(bookkeeping, layout.workspace);
        let mut scope = budget.scope();
        let (mut admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, scratch)?;
        let workspace = workspace.with_resident(bookkeeping);
        let output = self.execute(source, other, &layout, &workspace, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(output)
    }

    pub fn run_frame(self, frame: &DataFrame, budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.validate_parameters()?;
        // All outputs coexist, while inputs and kernel scratch are staged one
        // column at a time. Check these size-derived costs before reading values.
        let mut floor = 0u128;
        let mut transient_floor = 0;
        for source in frame.columns() {
            source.require_numeric()?;
            self.validate_operands(source, None)?;
            let sizing = self.size_layout(source, None)?;
            floor = floor.saturating_add(sizing.output.bytes());
            transient_floor = transient_floor.max(sizing.minimum_workspace(self));
        }
        let height = frame.height();
        let width = frame.width();
        let role = "windowed frame bytes";
        if width == 0 {
            return frame.derive_new_series_columns(Vec::new());
        }
        let layout_bytes = bytes::<Layout>(width);
        let column_bytes = bytes::<Column>(width);
        let bookkeeping = BOOKKEEPING_BYTES * width as u128;
        budget.check_transient(height, floor + layout_bytes + column_bytes + bookkeeping + transient_floor, role)?;
        let mut scope = budget.scope();
        let mut preparation = MaterializationPlan::new(role, height);
        let layout_slot = preparation.push_workspace(0, layout_bytes + BOOKKEEPING_BYTES);
        let mut preparation = preparation.admit(&mut scope)?;
        let mut layouts = preparation.workspace(layout_slot)?.alloc_vec(width, BOOKKEEPING_BYTES)?;
        preparation.finish();

        let mut plan = MaterializationPlan::new(role, height);
        let first = plan.next_slot();
        let mut transient = 0;
        for source in frame.columns() {
            let layout = self.layout(source, None)?;
            transient = transient.max(layout.workspace);
            plan.push(layout.output, SharingMode::Owned, Lifetime::Persistent);
            layouts.push(layout);
        }
        let scratch = plan.push_workspace(column_bytes + bookkeeping, layout_bytes + transient);
        let (mut admitted, workspace) = plan.admit_with_conditional_workspace(&mut scope, scratch)?;
        let mut columns = workspace.alloc_vec(width, layout_bytes + bookkeeping)?;
        let column_workspace = workspace.with_resident(layout_bytes + column_bytes + bookkeeping);
        for (pos, (source, layout)) in frame.columns().iter().zip(layouts).enumerate() {
            columns.push(self.execute(source, None, &layout, &column_workspace, &mut admitted, first.offset(pos))?);
        }
        let output = frame.derive_new_series_columns(columns)?;
        admitted.finish();
        scope.commit();
        Ok(output)
    }

    fn output_floor(self, source: &Column) -> BufferKind {
        match self {
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, .. } => {
                let rows = source.len();
                let dtype = source.dtype();
                let validity = volas_core::ValiditySpec::None;
                if dtype == DType::Utf8 {
                    BufferKind::StrColumn { rows, spare_rows: 0, payload_bytes: 0, spare_bytes: 0, validity }
                } else {
                    BufferKind::FixedColumn { dtype, rows, spare: 0, validity }
                }
            }
            Self::Trailing { metric: WindowMetric::Count | WindowMetric::Nunique, .. } => {
                numeric_output(source.len(), DType::I64)
            }
            _ => numeric_output(source.len(), DType::F64),
        }
    }

    /// Geometry determined entirely from shapes and dtypes.
    fn size_layout(self, source: &Column, other: Option<&Column>) -> Result<SizeLayout> {
        let n = source.len();
        if other.is_some_and(|other| other.len() != n) {
            return Err(window_error(WindowError::Shape));
        }
        if let Self::Trailing { window, center, metric, .. } = self {
            if let Some(reduction) = metric.reduction() {
                let forward = forward_padding(n, window, center);
                let input_len = n.checked_add(forward).ok_or_else(|| window_error(WindowError::Padding))?;
                if dense_reduction_operands(metric, source, other).is_none() {
                    let staged = SlidingReduction::workspace_bytes(reduction, window.min(n));
                    return Ok(SizeLayout { output: self.output_floor(source), staged, input_len });
                }
                let kernel = KernelLayout::new(metric, input_len, window);
                let staged = kernel.bytes() + input_bytes(source, input_len, forward)
                    + other.filter(|right| metric.paired() && !std::ptr::eq(source, *right))
                        .map_or(0, |right| input_bytes(right, input_len, forward))
                    + if forward == 0 { 0 } else { bytes::<f64>(input_len) };
                return Ok(SizeLayout { output: self.output_floor(source), staged, input_len });
            }
        }
        let (forward, paired, distinct, numeric) = match self {
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, .. } => (0, false, false, false),
            Self::Trailing { metric: WindowMetric::Count, .. } => {
                source.require_numeric()?;
                (0, false, false, false)
            }
            Self::Trailing { window, center, metric, .. } => {
                (forward_padding(n, window, center), metric.paired(), matches!(metric, WindowMetric::Nunique), true)
            }
            Self::Ewm { metric, .. } => (0, matches!(metric, EwmMetric::Cov { .. } | EwmMetric::Corr), false, true),
        };
        let input_len = n.checked_add(forward).ok_or_else(|| window_error(WindowError::Padding))?;
        let mut staged = 0;
        if numeric {
            staged += ObservationPlan::scratch_bytes(n);
            staged += input_bytes(source, input_len, forward);
            if let Some(right) = other.filter(|right| paired && !std::ptr::eq(source, *right)) {
                staged += input_bytes(right, input_len, forward);
            }
            if forward > 0 || distinct {
                staged += bytes::<f64>(input_len);
            }
        }
        Ok(SizeLayout { output: self.output_floor(source), staged, input_len })
    }

    fn validate_operands(self, source: &Column, other: Option<&Column>) -> Result<()> {
        if other.is_some_and(|right| right.len() != source.len()) {
            return Err(window_error(WindowError::Shape));
        }
        let (paired, clock, policy) = match self {
            Self::Trailing { metric: WindowMetric::Count, .. } => return source.require_numeric(),
            Self::Trailing { metric: WindowMetric::Rank { .. }, window, .. } => {
                (false, KernelClock::Window { span: window }, NanPolicy::Propagate)
            }
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, options, .. } => {
                if options.nan_policy == NanPolicy::Raise
                    && (0..source.len()).any(|row| classify_row(&[source], row, options.nan_policy) == KernelRow::NaN)
                {
                    return Err(VolasError::Value("NaN in a window input".into()));
                }
                return Ok(());
            }
            Self::Trailing { metric: WindowMetric::Sum | WindowMetric::Min | WindowMetric::Max, .. }
                if source.dtype() == DType::I64 => {
                // These accumulators keep the original integer. The value
                // projected onto the float output is checked at publication.
                return Ok(());
            }
            Self::Trailing { window, metric, options, .. } => {
                (metric.paired(), KernelClock::Window { span: window }, options.nan_policy)
            }
            Self::Ewm { metric, nan_policy, .. } => (metric.paired(), KernelClock::Recursive, nan_policy),
        };
        if paired {
            let Some(right) = other else {
                return Err(VolasError::Value("a pairwise window requires two inputs".into()));
            };
            validate_inputs(&[source, right], &(0..source.len()), clock, policy)?;
        } else {
            validate_inputs(&[source], &(0..source.len()), clock, policy)?;
        }
        #[cfg(any(test, feature = "test-work"))]
        {
            let domains = usize::from(source.dtype() == DType::I64)
                + usize::from(other.is_some_and(|right| paired && right.dtype() == DType::I64 && !std::ptr::eq(source, right)));
            count_window_layout_work(0, domains * source.len(), 0);
        }
        Ok(())
    }

    fn validate_parameters(self) -> Result<()> {
        match self {
            Self::Trailing { window, min_periods, metric, .. } => metric.validate(window, min_periods),
            Self::Ewm { alpha, adjust, metric, .. } => {
                if !adjust && matches!(metric, EwmMetric::Sum) {
                    return Err(VolasError::Value("ewm sum does not support adjust=False".into()));
                }
                super::validate_alpha(alpha).map_err(window_error)
            }
        }
    }

    fn layout(self, source: &Column, other: Option<&Column>) -> Result<Layout> {
        #[cfg(any(test, feature = "test-work"))]
        count_window_layout_work(1, 0, 0);
        let n = source.len();
        let sizing = self.size_layout(source, other)?;
        #[cfg(any(test, feature = "test-work"))]
        let right = other.filter(|other| !std::ptr::eq(source, *other));
        match self {
            Self::Trailing { window, min_periods, center, metric, options } => {
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(source, window, min_periods, forward, matches!(metric, WindowMetric::Last), options);
                        Ok(Layout::without_scratch(source.optional_gather_kind(positions)))
                    }
                    WindowMetric::Count => Ok(Layout::without_scratch(sizing.output)),
                    _ => {
                        #[cfg(any(test, feature = "test-work"))]
                        if metric.uses_expansions() {
                            inspect_column_span(source);
                            if let Some(right) = right.filter(|_| metric.paired()) {
                                inspect_column_span(right);
                            }
                        }
                        if metric.reduction().is_some() {
                            let kernel = if dense_reduction_operands(metric, source, other).is_some() {
                                KernelLayout::new(metric, sizing.input_len, window)
                            } else {
                                KernelLayout::default()
                            };
                            return Ok(Layout { output: sizing.output, workspace: sizing.staged, kernel });
                        }
                        let kernel = KernelLayout::new(metric, sizing.input_len, window);
                        Ok(Layout { output: sizing.output, workspace: sizing.staged + kernel.bytes(), kernel })
                    }
                }
            }
            Self::Ewm { .. } => Ok(Layout { output: sizing.output, workspace: sizing.staged, kernel: KernelLayout::default() }),
        }
    }

    fn execute(
        self, source: &Column, other: Option<&Column>, layout: &Layout,
        workspace: &AdmittedWorkspace, admitted: &mut AdmittedPlan, slot: PlanSlot,
    ) -> Result<Column> {
        let n = source.len();
        if let Self::Ewm { alpha, adjust, clock, min_periods, metric, .. } = self {
            let y = other.filter(|_| metric.paired()).and_then(crate::column_kernel::dense_f64);
            if let Some(x) = crate::column_kernel::dense_f64(source).filter(|_| !metric.paired() || y.is_some()) {
                let mut values = admitted.alloc_repeat(slot, 0.0, n)?;
                ewm::ewm_into(x, y, alpha, adjust, clock == Clock::Observations, min_periods, metric, &mut values)
                    .map_err(window_error)?;
                let missing = metric.first_present(min_periods, alpha).unwrap_or(n).min(n);
                let validity = admitted.alloc_validity_with_missing_prefix(slot, n, missing)?;
                return Column::f64_with(values, validity);
            }
        }
        let (forward, pair, policy) = match self {
            Self::Trailing { window, min_periods, center, metric, options } => {
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(source, window, min_periods, forward, matches!(metric, WindowMetric::Last), options);
                        return source.optional_gather_admitted(positions, layout.output, admitted, slot);
                    }
                    WindowMetric::Count => {
                        let rows = column_presence(source, window, forward);
                        return integer_output(rows.map(|row| {
                            (row.covered >= min_periods && row.count >= options.min_count)
                                .then_some(row.count as i64)
                        }), admitted, slot);
                    }
                    _ => {}
                }
                if let Some(reduction) = metric.reduction() {
                    let options = ReductionOptions { min_count: options.min_count.max(min_periods), ..options };
                    if let Some((x, y)) = dense_reduction_operands(metric, source, other) {
                        return dense_reduction(metric, x, y, forward, window, options.min_count,
                            layout.kernel, workspace, admitted, slot);
                    }
                    return sliding_values(source, other.filter(|_| metric.paired()), forward, window, reduction, options, workspace, admitted, slot);
                }
                let policy = if matches!(metric, WindowMetric::Rank { .. }) {
                    NanPolicy::Propagate
                } else {
                    options.nan_policy
                };
                (forward, metric.paired(), policy)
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
        let y = y.as_deref().unwrap_or(&x);
        match self {
            Self::Ewm { alpha, adjust, clock, min_periods, metric, .. } => {
                let mut values = admitted.alloc_repeat(slot, 0.0, n)?;
                let mut validity = admitted.alloc_validity_builder(slot, n)?;
                ewm::evaluate(&x, y, &rows, alpha, adjust, clock, min_periods, metric, &mut values, &mut validity)?;
                Column::f64_with(values, validity.finish())
            }
            Self::Trailing { window, min_periods, metric, options, .. } => {
                let minimum = metric.minimum(min_periods.max(options.min_count));
                let mut output = if forward == 0 && !matches!(metric, WindowMetric::Nunique) {
                    admitted.alloc_vec(slot, n)?
                } else {
                    workspace.alloc_vec(x.len(), live)?
                };
                // The floating kernels see all finite participants (and ordered
                // infinities). The row plan supplies readiness and IEEE results.
                let staged_output = if forward != 0 || matches!(metric, WindowMetric::Nunique) {
                    bytes::<f64>(output.capacity())
                } else {
                    0
                };
                output = metric.execute(
                    &x, y, n, window, minimum, output, workspace, live + staged_output, layout.kernel,
                )?;
                let mut samples = Samples::default();
                let mut valid = admitted.alloc_validity_builder(slot, n)?;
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
                    let present = samples.present >= minimum && (options.skipna || samples.gaps == 0) && !rank_gap;
                    if present {
                        *value = samples.read(metric, *value);
                    }
                    valid.extend([present]);
                }
                let validity = valid.finish();
                if matches!(metric, WindowMetric::Nunique) {
                    let mut values = admitted.alloc_vec(slot, n)?;
                    values.extend(output[forward..].iter().enumerate().map(|(i, &value)| {
                        if validity.is_valid(i) { value as i64 } else { 0 }
                    }));
                    Column::i64_with(values, validity)
                } else if forward == 0 {
                    Column::f64_with(output, validity)
                } else {
                    let mut values = admitted.alloc_vec(slot, n)?;
                    values.extend_from_slice(&output[forward..]);
                    Column::f64_with(values, validity)
                }
            }
        }
    }
}

fn dense_reduction_operands<'a>(
    metric: WindowMetric<'_>, source: &'a Column, other: Option<&'a Column>,
) -> Option<(&'a Column, &'a Column)> {
    use crate::column_kernel::is_dense_float;
    let right = if metric.paired() { other? } else { source };
    (is_dense_float(source) && (std::ptr::eq(source, right) || is_dense_float(right)))
        .then_some((source, right))
}

#[allow(clippy::too_many_arguments)]
fn dense_reduction(
    metric: WindowMetric<'_>, source: &Column, right: &Column, forward: usize, window: usize, minimum: usize,
    kernel: KernelLayout, workspace: &AdmittedWorkspace, admitted: &mut AdmittedPlan, slot: PlanSlot,
) -> Result<Column> {
    let n = source.len();
    let padded = n + forward;
    let minimum = metric.minimum(minimum);
    let mut live = 0;
    let x = dense_input(source, forward, workspace, &mut live)?;
    let y = (!std::ptr::eq(source, right)).then(|| dense_input(right, forward, workspace, &mut live)).transpose()?;
    let y = y.as_deref().unwrap_or(&x);
    let out = if forward == 0 {
        admitted.alloc_vec(slot, n)?
    } else {
        let out = workspace.alloc_vec::<f64>(padded, live)?;
        live += bytes::<f64>(out.capacity());
        out
    };
    let mut out = metric.execute(&x, y, n, window, minimum, out, workspace, live, kernel)?;
    if source.dtype() == DType::F32 && matches!(metric, WindowMetric::Sum) {
        for value in &mut out { *value = f64::from(*value as f32); }
    }
    let validity = if forward == 0 {
        let missing = if minimum > window { n } else { minimum.saturating_sub(1) };
        admitted.alloc_validity_with_missing_prefix(slot, n, missing)?
    } else {
        admitted.alloc_validity_from_iter(slot, n, (0..n).map(|row| {
            let end = row + forward + 1;
            end.min(n) - end.saturating_sub(window) >= minimum
        }))?
    };
    let out = if forward == 0 { out } else {
        let mut values = admitted.alloc_vec(slot, n)?;
        values.extend_from_slice(&out[forward..]);
        values
    };
    Column::f64_with(out, validity)
}

#[allow(clippy::too_many_arguments)]
fn sliding_values(
    source: &Column, other: Option<&Column>, forward: usize, window: usize, reduction: Reduction,
    options: ReductionOptions, workspace: &AdmittedWorkspace, admitted: &mut AdmittedPlan, slot: PlanSlot,
) -> Result<Column> {
    let n = source.len();
    if n == 0 { return Ok(Column::f64(Vec::new())); }
    let mut state = SlidingReduction::new(reduction, options, source.dtype(), other.map(Column::dtype), window.min(n), workspace)?;
    let mut values = admitted.alloc_vec(slot, n)?;
    let mut validity = admitted.alloc_validity_builder(slot, n)?;
    let observation = |row| -> Result<SlidingObservation> {
        let left = source.numeric_scalar_at(row)?;
        Ok(if let Some(other) = other {
            SlidingObservation::Pair(left, other.numeric_scalar_at(row)?)
        } else { SlidingObservation::Single(left) })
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
        values.push(if valid { project(value)? } else { 0.0 });
        validity.extend([valid]);
    }
    Column::f64_with(values, validity.finish())
}

#[derive(Default)]
struct Samples {
    present: usize,
    gaps: usize,
    nans: usize,
    positive_infinity: usize,
    negative_infinity: usize,
}

impl Samples {
    fn update(&mut self, inputs: &[&Column], rows: &ObservationPlan, row: usize, entering: bool) {
        let update = |count: &mut usize| {
            if entering { *count += 1; } else { *count -= 1; }
        };
        let class = WindowClass::columns(inputs, row);
        if class == WindowClass::Gap {
            update(&mut self.gaps);
        } else if rows.row(row) != KernelRow::Gap {
            update(&mut self.present);
            match class {
                WindowClass::Nan => update(&mut self.nans),
                WindowClass::Positive => update(&mut self.positive_infinity),
                WindowClass::Negative => update(&mut self.negative_infinity),
                WindowClass::Mixed => {
                    update(&mut self.positive_infinity);
                    update(&mut self.negative_infinity);
                }
                _ => {}
            }
        }
    }

    fn read(&self, metric: WindowMetric<'_>, finite: f64) -> f64 {
        use WindowMetric::*;
        if matches!(metric, Nunique) {
            return if self.present == self.nans { f64::from(u8::from(self.nans != 0)) }
                else { finite + f64::from(u8::from(self.nans != 0)) };
        }
        if matches!(metric, Rank { .. }) {
            return finite;
        }
        if self.nans != 0 {
            return f64::NAN;
        }
        match (self.positive_infinity != 0, self.negative_infinity != 0) {
            (false, false) => finite,
            (pos, neg) => match metric {
                Sum | Mean if pos && neg => f64::NAN,
                Sum | Mean if pos => f64::INFINITY,
                Sum | Mean => f64::NEG_INFINITY,
                Min | Max | Median | Quantile { .. } | Mode | Rank { .. } => finite,
                _ => f64::NAN,
            }
        }
    }
}

struct SizeLayout {
    output: BufferKind,
    staged: u128,
    input_len: usize,
}

impl SizeLayout {
    fn minimum_workspace(&self, request: WindowRequest<'_>) -> u128 {
        if let WindowRequest::Trailing { metric, window, .. } = request {
            self.staged + if metric.reduction().is_some() { 0 } else { KernelLayout::new(metric, self.input_len, window).bytes() }
        } else {
            self.staged
        }
    }
}

struct Layout {
    output: BufferKind,
    workspace: u128,
    kernel: KernelLayout,
}

impl Layout {
    fn without_scratch(output: BufferKind) -> Self {
        Self { output, workspace: 0, kernel: KernelLayout::default() }
    }
}

// Keep the span observation exposed by test-work. Runtime admission is structural.
#[cfg(any(test, feature = "test-work"))]
fn inspect_column_span(source: &Column) {
    count_window_layout_work(0, 0, source.len());
    let span = (0..source.len()).filter(|&i| source.is_valid(i))
        .filter_map(|i| volas_numeric::ieee::lsb_msb_exponent(source.get_f64(i)))
        .fold(None, |bounds: Option<(i32, i32)>, (lo, hi)| {
            Some(bounds.map_or((lo, hi), |(low, high)| (low.min(lo), high.max(hi))))
        });
    let _ = std::hint::black_box(span);
}

fn require_numeric_dtype(dtype: DType) -> Result<()> {
    if dtype.is_numeric() || dtype == DType::Bool {
        Ok(())
    } else {
        Err(VolasError::DType(format!("window input must be numeric, got {dtype}")))
    }
}

fn extent_operands(paired: bool, other: Option<DType>) -> Result<usize> {
    if !paired {
        return Ok(1);
    }
    let dtype = other.ok_or_else(|| VolasError::Value("a pairwise window requires two inputs".into()))?;
    require_numeric_dtype(dtype)?;
    Ok(2)
}

fn numeric_output(rows: usize, dtype: DType) -> BufferKind {
    BufferKind::FixedColumn { dtype, rows, spare: 0, validity: ValiditySpec::Bitmap { rows } }
}

pub(super) fn spill_error(_: SpillExhausted) -> VolasError {
    VolasError::Memory("cannot reserve window expansion scratch".into())
}

pub(super) fn window_error(error: WindowError) -> VolasError {
    VolasError::Value(error.to_string())
}

pub(super) fn bytes<T>(len: usize) -> u128 {
    len as u128 * size_of::<T>() as u128
}

fn forward_padding(rows: usize, window: usize, center: bool) -> usize {
    if center { (window - window / 2 - 1).min(rows) } else { 0 }
}

fn input_bytes(col: &Column, len: usize, forward: usize) -> u128 {
    if col.dtype() == DType::F64 && col.null_count() == 0 && forward == 0 {
        0
    } else {
        bytes::<f64>(len)
    }
}

fn dense_input<'a>(source: &'a Column, forward: usize, workspace: &AdmittedWorkspace, live: &mut u128) -> Result<Cow<'a, [f64]>> {
    if forward == 0 {
        if let Some(data) = source.as_f64() { return Ok(Cow::Borrowed(data)); }
    }
    let rows = source.len() + forward;
    let mut values = workspace.alloc_vec(rows, *live)?;
    if let Some(data) = source.as_f64() {
        values.extend_from_slice(data);
    } else {
        values.extend((0..source.len()).map(|row| source.get_f64(row)));
    }
    values.resize(rows, f64::NAN);
    *live += bytes::<f64>(values.capacity());
    Ok(Cow::Owned(values))
}

fn numeric_input<'a>(col: &'a Column, forward: usize, rows: &ObservationPlan, workspace: &AdmittedWorkspace, live: u128) -> Result<Cow<'a, [f64]>> {
    if col.null_count() == 0 && forward == 0 {
        if let Some(values) = col.as_f64() {
            return Ok(Cow::Borrowed(values));
        }
    }
    let len = col.len() + forward;
    let mut values = workspace.alloc_vec(len, live)?;
    values.extend((0..col.len()).map(|i| if rows.row(i) != KernelRow::Gap { col.get_f64(i) } else { f64::NAN }));
    values.resize(len, f64::NAN);
    Ok(Cow::Owned(values))
}

fn integer_output(
    cells: impl ExactSizeIterator<Item = Option<i64>> + Clone, admitted: &mut AdmittedPlan, slot: PlanSlot,
) -> Result<Column> {
    let values = admitted.alloc_vec(slot, cells.len())?;
    finish_integer(values, cells, admitted, slot)
}

fn finish_integer(
    mut values: Vec<i64>, cells: impl ExactSizeIterator<Item = Option<i64>> + Clone,
    admitted: &mut AdmittedPlan, slot: PlanSlot,
) -> Result<Column> {
    values.extend(cells.clone().map(|value| value.unwrap_or_default()));
    let valid = admitted.alloc_validity_from_iter(slot, cells.len(), cells.map(|value| value.is_some()))?;
    Column::i64_with(values, valid)
}

#[derive(Clone)]
struct PresenceRows<P> {
    rows: usize,
    present: P,
    window: usize,
    forward: usize,
    row: usize,
    start: usize,
    end: usize,
    count: usize,
    first: usize,
    last: Option<usize>,
}

struct Presence {
    covered: usize,
    count: usize,
    first: Option<usize>,
    last: Option<usize>,
}

impl Presence {
    fn position(&self, minimum: usize, last: bool) -> Option<usize> {
        if self.count < minimum {
            None
        } else if last {
            self.last
        } else {
            self.first
        }
    }
}

fn column_presence(source: &Column, window: usize, forward: usize) -> PresenceRows<impl Fn(usize) -> bool + Clone + '_> {
    PresenceRows::new(source.len(), window, forward, move |row| source.is_valid(row))
}

impl<P: Fn(usize) -> bool> PresenceRows<P> {
    fn new(rows: usize, window: usize, forward: usize, present: P) -> Self {
        Self { rows, present, window, forward, row: 0, start: 0, end: 0, count: 0, first: 0, last: None }
    }
}

impl<P: Fn(usize) -> bool> Iterator for PresenceRows<P> {
    type Item = Presence;

    fn next(&mut self) -> Option<Self::Item> {
        if self.row == self.rows {
            return None;
        }
        let right = self.row + self.forward + 1;
        let left = right.saturating_sub(self.window);
        let end = right.min(self.rows);
        while self.end < end {
            if (self.present)(self.end) {
                self.count += 1;
                self.last = Some(self.end);
            }
            self.end += 1;
        }
        while self.start < left {
            if (self.present)(self.start) {
                self.count -= 1;
            }
            self.start += 1;
        }
        self.first = self.first.max(left);
        while self.first < end && !(self.present)(self.first) {
            self.first += 1;
        }
        self.row += 1;
        Some(Presence {
            covered: end - left,
            count: self.count,
            first: (self.first < end).then_some(self.first),
            last: self.last.filter(|&row| row >= left),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.rows - self.row;
        (remaining, Some(remaining))
    }
}

impl<P: Fn(usize) -> bool> ExactSizeIterator for PresenceRows<P> {}

fn positions(
    source: &Column, window: usize, minimum: usize, forward: usize, last: bool, options: ReductionOptions,
) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
    let actual = column_presence(source, window, forward);
    let selected = PresenceRows::new(source.len(), window, forward, move |row| {
        classify_row(&[source], row, options.nan_policy) != KernelRow::Gap
    });
    selected.zip(actual).map(move |(row, actual)| {
        if options.skipna || actual.count == actual.covered {
            row.position(minimum.max(options.min_count), last)
        } else {
            None
        }
    })
}

/// Positions of the first or last valid row in each trailing window.
pub fn edge_positions(
    valid: &[bool], window: usize, min_periods: usize, last: bool,
) -> std::result::Result<Vec<Option<usize>>, WindowError> {
    super::validate_window(window, min_periods)?;
    Ok(PresenceRows::new(valid.len(), window, 0, |row| valid[row])
        .map(|row| row.position(min_periods, last))
        .collect())
}

pub(super) fn distinct_capacity(rows: usize, window: usize) -> usize {
    let active = window.min(rows);
    if active < rows { active.saturating_mul(2) } else { active }
}

pub(super) fn distinct_bytes(capacity: usize) -> u128 {
    // Hashbrown holds one trailing SIMD group of control bytes.
    hashmap_table_bytes::<u64, usize>(capacity) + if capacity > 0 { 16 } else { 0 }
}

impl WindowMetric<'_> {
    #[cfg(any(test, feature = "test-work"))]
    fn uses_expansions(self) -> bool {
        matches!(self, Self::Sum | Self::Mean | Self::Var(_) | Self::Std(_) | Self::Sem(_)
            | Self::Cov(_) | Self::Corr | Self::Skew | Self::Kurt | Self::Dev)
    }

    pub(super) fn validate(self, window: usize, min_periods: usize) -> Result<()> {
        super::validate_window(window, min_periods).map_err(window_error)?;
        match self {
            Self::Quantile { q, interpolation } => super::validate_quantile(q, interpolation).map_err(window_error),
            Self::Rank { method, .. } => super::validate_rank(method).map_err(window_error),
            _ => Ok(()),
        }
    }

    pub(super) fn paired(self) -> bool {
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

    fn minimum(self, minimum: usize) -> usize {
        match self {
            Self::Var(ddof) | Self::Std(ddof) | Self::Sem(ddof) | Self::Cov(ddof) => minimum.max(ddof.saturating_add(1)),
            Self::Corr => minimum.max(2),
            Self::Skew => minimum.max(3),
            Self::Kurt => minimum.max(4),
            Self::Sum | Self::Nunique => minimum,
            _ => minimum.max(1),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        self, x: &[f64], y: &[f64], labels: usize, window: usize, minimum: usize, out: Vec<f64>,
        workspace: &AdmittedWorkspace, live: u128, layout: KernelLayout,
    ) -> Result<Vec<f64>> {
        let rows = x.len();
        let fixed = live.saturating_add(layout.bytes());
        workspace.check(rows, fixed)?;
        let capacity = u128::from(workspace.remaining_bytes().expect("checked window workspace"));
        let budget = SpillBudget::new(capacity - fixed);
        let spill = Some(&budget);
        Ok(match self {
            Self::Sum => super::sum_into(x, window, minimum, out, spill).map_err(spill_error)?,
            Self::Mean => super::mean_into(x, window, minimum, out, spill).map_err(spill_error)?,
            Self::Var(ddof) => super::present_var(x, window, minimum, ddof, 2, |v, _| v, out, spill).map_err(spill_error)?,
            Self::Std(ddof) => super::present_var(x, window, minimum, ddof, 1, |v, _| v.sqrt(), out, spill).map_err(spill_error)?,
            Self::Sem(ddof) => super::present_var(x, window, minimum, ddof, 1, |v, n| (v / n as f64).sqrt(), out, spill).map_err(spill_error)?,
            Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode => {
                let storage = order::Order::admitted(rows, window, matches!(self, Self::Mode), workspace, live)?;
                match self {
                    Self::Median => order::slide_into::<false, false>(x, window, minimum, |tree, _| tree.median(), out, storage),
                    Self::Mode => order::slide_into::<true, false>(x, window, minimum, |tree, _| tree.mode(), out, storage),
                    Self::Quantile { q, interpolation } => order::slide_into::<false, false>(
                        x, window, minimum, |tree, _| super::sorted_quantile(tree, q, interpolation), out, storage,
                    ),
                    Self::Rank { method, ascending, pct } => order::slide_into::<false, false>(
                        x, window, 1, |tree, i| super::rank_value(tree, x[i.min(labels.saturating_sub(1))], method, ascending, pct), out, storage,
                    ),
                    _ => unreachable!(),
                }
            }
            Self::Min | Self::Max => {
                let indices = workspace.alloc_vec(window.min(rows), live)?;
                super::extremum(x, window, minimum, matches!(self, Self::Min), out, indices.into())
            }
            Self::Nunique => {
                let capacity = distinct_capacity(rows, window);
                workspace.check(rows, live + distinct_bytes(capacity))?;
                let mut counts = HashMap::new();
                counts.try_reserve(capacity).map_err(|_| VolasError::Memory("cannot reserve window distinct counts".into()))?;
                super::nunique_into(x, window, 0, out, counts)
            }
            Self::Skew | Self::Kurt => {
                let capacity = window.min(rows);
                let present = workspace.alloc_vec(capacity, live)?;
                let normalized = workspace.alloc_vec(capacity, live + bytes::<f64>(capacity))?;
                if matches!(self, Self::Skew) {
                    moments::slide_into::<false>(x, window, minimum, out, present, normalized, spill).map_err(spill_error)?
                } else {
                    moments::slide_into::<true>(x, window, minimum, out, present, normalized, spill).map_err(spill_error)?
                }
            }
            Self::Cov(_) | Self::Corr => {
                let capacity = window.min(rows);
                let present = workspace.alloc_vec(capacity, live)?;
                let normalized = workspace.alloc_vec(capacity, live + bytes::<(f64, f64)>(capacity))?;
                let statistic = match self {
                    Self::Cov(ddof) => PairStatistic::Covariance(ddof),
                    _ => PairStatistic::Correlation,
                };
                pair::slide_into(x, y, window, minimum, statistic, out, present, normalized, spill).map_err(spill_error)?
            }
            Self::Dev => {
                let storage = order::DevStorage::admitted(rows, window, workspace, live, &budget)?;
                order::dev_into(x, window, minimum, out, storage)?
            }
            Self::Count | Self::First | Self::Last => unreachable!("column-native window metric"),
        })
    }
}
