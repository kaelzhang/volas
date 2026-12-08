//! Column window requests and the storage used by their kernels.

use std::borrow::Cow;
use std::collections::HashMap;

use volas_core::{Column, DataFrame, Result};
use volas_core::column::plan::plan_column_op;
use volas_core::materialization::{AdmittedWorkspace, MemoryBudget};
use volas_core::{
    AdmittedPlan, BufferKind, ColumnOp, ColumnOpAction, DType, Lifetime, MaterializationPlan,
    PlanSlot, SharingMode, VolasError, WindowOutputKind, hashmap_table_bytes,
};
#[cfg(any(test, feature = "test-work"))]
use super::layout_work::count_window_layout_work;
use volas_numeric::{SpillBudget, SpillExhausted};
use volas_numeric::window::PairStatistic;

use super::{EwmMetric, WindowError, ewm, moments, order, pair};
use super::scratch::KernelLayout;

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
    Trailing { window: usize, min_periods: usize, center: bool, metric: WindowMetric<'a> },
    Ewm { alpha: f64, adjust: bool, ignore_na: bool, min_periods: usize, metric: EwmMetric },
}

impl WindowRequest<'_> {
    /// Quote the structural peak. Exact recovery may use additional request capacity.
    pub fn peak_bytes(self, source: &Column, other: Option<&Column>) -> Result<u128> {
        self.validate_parameters()?;
        let layout = self.layout(source, other)?;
        Ok(layout.output.bytes() + layout.workspace + column_bookkeeping(layout.output))
    }

    pub fn run(self, source: &Column, other: Option<&Column>, budget: &mut MemoryBudget) -> Result<Column> {
        self.validate_parameters()?;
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
                output_kind(source, WindowOutputKind::I64)
            }
            _ => output_kind(source, WindowOutputKind::F64),
        }
    }

    /// Geometry determined entirely from shapes and dtypes.
    fn size_layout(self, source: &Column, other: Option<&Column>) -> Result<SizeLayout> {
        let n = source.len();
        if other.is_some_and(|other| other.len() != n) {
            return Err(window_error(WindowError::Shape));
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
            source.require_numeric()?;
            staged += input_bytes(source, input_len, forward);
            if let Some(right) = other.filter(|right| paired && !std::ptr::eq(source, *right)) {
                right.require_numeric()?;
                staged += input_bytes(right, input_len, forward);
            }
            if forward > 0 || distinct {
                staged += bytes::<f64>(input_len);
            }
        }
        Ok(SizeLayout { output: self.output_floor(source), staged, input_len })
    }

    fn validate_parameters(self) -> Result<()> {
        match self {
            Self::Trailing { window, min_periods, metric, .. } => metric.validate(window, min_periods),
            Self::Ewm { alpha, adjust, metric, .. } => {
                if !adjust && matches!(metric, EwmMetric::Sum) {
                    return Err(VolasError::Value("ewm sum is not implemented with adjust=False (pandas raises too)".into()));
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
        let right = other.filter(|other| !std::ptr::eq(source, *other));
        match self {
            Self::Trailing { window, min_periods, center, metric } => {
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(source, window, min_periods, forward, matches!(metric, WindowMetric::Last));
                        Ok(Layout::without_scratch(source.optional_gather_kind(positions)))
                    }
                    WindowMetric::Count => Ok(Layout::without_scratch(sizing.output)),
                    _ => {
                        let op = if metric.paired() { "a pairwise window statistic" } else { metric.name() };
                        check_input(source, op)?;
                        if let Some(right) = right.filter(|_| metric.paired()) {
                            check_input(right, op)?;
                        }
                        #[cfg(any(test, feature = "test-work"))]
                        if metric.uses_expansions() {
                            inspect_column_span(source);
                            if let Some(right) = right.filter(|_| metric.paired()) {
                                inspect_column_span(right);
                            }
                        }
                        let kernel = KernelLayout::new(metric, sizing.input_len, window);
                        Ok(Layout { output: sizing.output, workspace: sizing.staged + kernel.bytes(), kernel })
                    }
                }
            }
            Self::Ewm { metric, .. } => {
                let paired = matches!(metric, EwmMetric::Cov { .. } | EwmMetric::Corr);
                let op = if other.is_some() && paired { "a pairwise window statistic" } else { "ewm" };
                check_input(source, op)?;
                if let Some(right) = right.filter(|_| paired) {
                    check_input(right, op)?;
                }
                Ok(Layout { output: sizing.output, workspace: sizing.staged, kernel: KernelLayout::default() })
            }
        }
    }

    fn execute(
        self, source: &Column, other: Option<&Column>, layout: &Layout,
        workspace: &AdmittedWorkspace, admitted: &mut AdmittedPlan, slot: PlanSlot,
    ) -> Result<Column> {
        let n = source.len();
        let right = other.filter(|other| !std::ptr::eq(source, *other));
        match self {
            Self::Ewm { alpha, adjust, ignore_na, min_periods, metric } => {
                let x = numeric_input(source, 0, workspace, 0)?;
                let y = right.filter(|_| matches!(metric, EwmMetric::Cov { .. } | EwmMetric::Corr))
                    .map(|col| numeric_input(col, 0, workspace, input_bytes(source, n, 0))).transpose()?;
                let mut out = admitted.alloc_repeat(slot, f64::NAN, n)?;
                ewm::ewm_into(&x, y.as_deref(), alpha, adjust, ignore_na, min_periods, metric, &mut out)
                    .map_err(window_error)?;
                Ok(Column::f64(out))
            }
            Self::Trailing { window, min_periods, center, metric } => {
                let forward = forward_padding(n, window, center);
                let last = matches!(metric, WindowMetric::Last);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(source, window, min_periods, forward, last);
                        source.optional_gather_admitted(positions, layout.output, admitted, slot)
                    }
                    WindowMetric::Count => {
                        let rows = column_presence(source, window, forward);
                        integer_output(rows.map(|row| (row.covered >= min_periods.max(1)).then_some(row.count as i64)), admitted, slot)
                    }
                    _ => {
                        let x = numeric_input(source, forward, workspace, 0)?;
                        let x_bytes = input_bytes(source, x.len(), forward);
                        let right = right.filter(|_| metric.paired());
                        let y = right.map(|col| numeric_input(col, forward, workspace, x_bytes)).transpose()?;
                        let live = x_bytes + right.map_or(0, |col| input_bytes(col, x.len(), forward));
                        if matches!(metric, WindowMetric::Nunique) {
                            let values = admitted.alloc_vec(slot, n)?;
                            let staged = workspace.alloc_vec(x.len(), live)?;
                            let out = metric.execute(
                                &x, &x, n, window, min_periods, staged, workspace,
                                live + bytes::<f64>(x.len()), layout.kernel,
                            )?;
                            return finish_integer(values, out[forward..].iter().map(|&x| (!x.is_nan()).then_some(x as i64)), admitted, slot);
                        }
                        let mut values = admitted.alloc_vec(slot, n)?;
                        if forward == 0 {
                            values = metric.execute(
                                &x, y.as_deref().unwrap_or(&x), n, window, min_periods, values,
                                workspace, live, layout.kernel,
                            )?;
                        } else {
                            let staged = workspace.alloc_vec(x.len(), live)?;
                            let out = metric.execute(
                                &x, y.as_deref().unwrap_or(&x), n, window, min_periods, staged,
                                workspace, live + bytes::<f64>(x.len()), layout.kernel,
                            )?;
                            values.extend_from_slice(&out[forward..]);
                        }
                        Ok(Column::f64(values))
                    }
                }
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
            self.staged + KernelLayout::new(metric, self.input_len, window).bytes()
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

fn output_kind(source: &Column, kind: WindowOutputKind) -> BufferKind {
    let ColumnOpAction::Materialize { persistent, .. } = plan_column_op(source, ColumnOp::WindowAgg(kind)) else {
        unreachable!("window output layout always materializes")
    };
    persistent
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

fn check_input(source: &Column, op: &str) -> Result<()> {
    source.require_numeric()?;
    source.check_f64_domain(op)?;
    #[cfg(any(test, feature = "test-work"))]
    count_window_layout_work(0, usize::from(source.dtype() == DType::I64) * source.len(), 0);
    Ok(())
}

fn input_bytes(col: &Column, len: usize, forward: usize) -> u128 {
    if col.dtype() == DType::F64 && forward == 0 { 0 } else { bytes::<f64>(len) }
}

fn numeric_input<'a>(col: &'a Column, forward: usize, workspace: &AdmittedWorkspace, live: u128) -> Result<Cow<'a, [f64]>> {
    if forward == 0 {
        if let Some(values) = col.as_f64() {
            return Ok(Cow::Borrowed(values));
        }
    }
    let len = col.len() + forward;
    let mut values = workspace.alloc_vec(len, live)?;
    values.extend((0..col.len()).map(|i| if col.is_valid(i) { col.get_f64(i) } else { f64::NAN }));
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
    let float = source.dtype().is_float();
    PresenceRows::new(source.len(), window, forward, move |row| {
        source.is_valid(row) && (!float || source.get_f64(row).is_finite())
    })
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
    source: &Column, window: usize, minimum: usize, forward: usize, last: bool,
) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
    column_presence(source, window, forward).map(move |row| row.position(minimum, last))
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

    fn paired(self) -> bool {
        matches!(self, Self::Cov(_) | Self::Corr)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Nunique => "nunique",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Median => "median",
            Self::Mode => "mode",
            Self::Min => "min",
            Self::Max => "max",
            Self::Skew => "skew",
            Self::Kurt => "kurt",
            Self::Dev => "dev",
            Self::Var(_) => "var",
            Self::Std(_) => "std",
            Self::Sem(_) => "sem",
            Self::Cov(_) => "cov",
            Self::Corr => "corr",
            Self::First => "first",
            Self::Last => "last",
            Self::Quantile { .. } => "quantile",
            Self::Rank { .. } => "rank",
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute(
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
                        x, window, minimum, |tree, i| super::rank_value(tree, x[i.min(labels.saturating_sub(1))], method, ascending, pct), out, storage,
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
                super::nunique_into(x, window, minimum, out, counts)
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
            Self::Count | Self::First | Self::Last => {
                let mut out = out;
                let last = matches!(self, Self::Last);
                let rows = PresenceRows::new(rows, window, 0, |row| x[row].is_finite());
                out.extend(rows.map(|row| {
                    if matches!(self, Self::Count) {
                        return if row.covered >= minimum.max(1) { row.count as f64 } else { f64::NAN };
                    }
                    row.position(minimum, last).map_or(f64::NAN, |pos| x[pos])
                }));
                out
            }
        })
    }
}
