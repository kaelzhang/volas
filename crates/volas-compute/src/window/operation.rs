//! Column window requests and the storage used by their kernels.

use std::borrow::Cow;
use std::collections::HashMap;

use volas_core::{Column, DataFrame, Result};
use volas_core::materialization::MemoryBudget;
use volas_core::column::plan::plan_column_op;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{
    AdmittedPlan, BufferKind, ColumnOp, ColumnOpAction, DType, Lifetime, MaterializationPlan,
    PlanSlot, SharingMode, VolasError, WindowOutputKind, hashmap_table_bytes,
};
use volas_numeric::ieee::lsb_msb_exponent;
use volas_numeric::wide::{Wide, WideSum};
use volas_numeric::window::PairStatistic;

use super::{EwmMetric, WindowError, ewm, moments, order, pair};

// Small owners for the result buffers, validity, and the workspace token.
const BOOKKEEPING_BYTES: u128 = 32 * size_of::<usize>() as u128;

#[derive(Clone, Copy)]
pub enum WindowMetric<'a> {
    Count, Nunique, Sum, Mean, Median, Mode, Min, Max, Skew, Kurt,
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
    pub fn peak_bytes(self, source: &Column, other: Option<&Column>) -> Result<u128> {
        let layout = self.layout(source, other)?;
        Ok(layout.output.bytes() + layout.workspace + BOOKKEEPING_BYTES)
    }

    pub fn run(self, source: &Column, other: Option<&Column>, budget: &mut MemoryBudget) -> Result<Column> {
        let layout = self.layout(source, other)?;
        let (mut plan, slot) = MaterializationPlan::single("windowed column bytes", source.len(), layout.output);
        let scratch = plan.push_workspace(BOOKKEEPING_BYTES, layout.workspace);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let workspace = admitted.workspace(scratch)?;
        let output = self.execute(source, other, &layout, &workspace, &mut admitted, slot)?;
        admitted.finish();
        scope.commit();
        Ok(output)
    }

    pub fn run_frame(self, frame: &DataFrame, budget: &mut MemoryBudget) -> Result<DataFrame> {
        self.validate_parameters()?;
        // The dense outputs alone bound the result from below by dtype: refuse a
        // frame they already exceed before any layout reads a column's values.
        let mut floor = 0u128;
        for source in frame.columns() {
            source.require_numeric()?;
            floor = floor.saturating_add(self.output_floor(source).bytes());
        }
        budget.check_transient(frame.height(), floor, "windowed frame bytes")?;
        let mut plan = MaterializationPlan::new("windowed frame bytes", frame.height());
        let first = plan.next_slot();
        let mut transient = 0;
        for source in frame.columns() {
            source.require_numeric()?;
            let layout = self.layout(source, None)?;
            transient = transient.max(layout.workspace);
            plan.push(layout.output, SharingMode::Owned, Lifetime::Persistent);
        }
        let scratch = plan.push_workspace(
            bytes::<Column>(frame.width()) + BOOKKEEPING_BYTES * frame.width() as u128, transient,
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        let workspace = admitted.workspace(scratch)?;
        let mut columns = workspace.alloc_vec(frame.width(), 0)?;
        let column_workspace = workspace.with_resident(bytes::<Column>(frame.width()));
        for (pos, source) in frame.columns().iter().enumerate() {
            let layout = self.layout(source, None)?;
            columns.push(self.execute(source, None, &layout, &column_workspace, &mut admitted, first.offset(pos))?);
        }
        let output = frame.derive_new_series_columns(columns)?;
        admitted.finish();
        scope.commit();
        Ok(output)
    }

    /// The dense output of `source` without validity: no smaller than its result.
    fn output_floor(self, source: &Column) -> BufferKind {
        let dtype = match self {
            Self::Trailing { metric: WindowMetric::First | WindowMetric::Last, .. } => source.dtype(),
            Self::Trailing { metric: WindowMetric::Count | WindowMetric::Nunique, .. } => DType::I64,
            _ => DType::F64,
        };
        BufferKind::FixedColumn { dtype, rows: source.len(), spare: 0, validity: volas_core::ValiditySpec::None }
    }

    fn validate_parameters(self) -> Result<()> {
        match self {
            Self::Trailing { window, min_periods, metric, .. } => {
                super::validate_window(window, min_periods).map_err(window_error)?;
                match metric {
                    WindowMetric::Quantile { q, interpolation } => super::validate_quantile(q, interpolation).map_err(window_error),
                    WindowMetric::Rank { method, .. } => super::validate_rank(method).map_err(window_error),
                    _ => Ok(()),
                }
            }
            Self::Ewm { alpha, adjust, metric, .. } => {
                if !adjust && matches!(metric, EwmMetric::Sum) {
                    return Err(VolasError::Value("ewm sum is not implemented with adjust=False (pandas raises too)".into()));
                }
                super::validate_alpha(alpha).map_err(window_error)
            }
        }
    }

    fn layout(self, source: &Column, other: Option<&Column>) -> Result<Layout> {
        self.validate_parameters()?;
        let n = source.len();
        if let Some(other) = other {
            if other.len() != n {
                return Err(window_error(WindowError::Shape));
            }
        }
        let right = other.filter(|other| !std::ptr::eq(source, *other));
        match self {
            Self::Trailing { window, min_periods, center, metric } => {
                let forward = forward_padding(n, window, center);
                match metric {
                    WindowMetric::First | WindowMetric::Last => {
                        let positions = positions(source, window, min_periods, forward, matches!(metric, WindowMetric::Last));
                        Ok(Layout::without_scratch(source.optional_gather_kind(positions)))
                    }
                    WindowMetric::Count => {
                        source.require_numeric()?;
                        Ok(Layout::without_scratch(output_kind(source, WindowOutputKind::I64)))
                    }
                    _ => {
                        let op = if metric.paired() { "a pairwise window statistic" } else { metric.name() };
                        check_input(source, op)?;
                        if let Some(right) = right.filter(|_| metric.paired()) {
                            check_input(right, op)?;
                        }
                        let input_len = n.checked_add(forward).ok_or_else(|| window_error(WindowError::Padding))?;
                        let left_bytes = input_bytes(source, input_len, forward);
                        let right_bytes = right.filter(|_| metric.paired())
                            .map_or(0, |col| input_bytes(col, input_len, forward));
                        let staged = if forward > 0 || matches!(metric, WindowMetric::Nunique) {
                            bytes::<f64>(input_len)
                        } else {
                            0
                        };
                        let expansion = metric.expansion_layout(source, right.filter(|_| metric.paired()), window);
                        let workspace = left_bytes + right_bytes + staged
                            + metric.kernel_bytes(input_len, window) + expansion.bytes();
                        let output = output_kind(source, if matches!(metric, WindowMetric::Nunique) {
                            WindowOutputKind::I64
                        } else {
                            WindowOutputKind::F64
                        });
                        Ok(Layout { output, workspace, expansion })
                    }
                }
            }
            Self::Ewm { metric, .. } => {
                let paired = matches!(metric, EwmMetric::Cov { .. } | EwmMetric::Corr);
                let op = if other.is_some() && paired { "a pairwise window statistic" } else { "ewm" };
                check_input(source, op)?;
                let right_bytes = if let Some(right) = right.filter(|_| paired) {
                    check_input(right, op)?;
                    input_bytes(right, n, 0)
                } else {
                    0
                };
                Ok(Layout {
                    output: output_kind(source, WindowOutputKind::F64),
                    workspace: input_bytes(source, n, 0) + right_bytes,
                    expansion: ExpansionLayout::default(),
                })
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
                        let rows = PresenceRows::new(source, window, forward);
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
                                live + bytes::<f64>(x.len()), layout.expansion,
                            )?;
                            return finish_integer(values, out[forward..].iter().map(|&x| (!x.is_nan()).then_some(x as i64)), admitted, slot);
                        }
                        let mut values = admitted.alloc_vec(slot, n)?;
                        if forward == 0 {
                            values = metric.execute(
                                &x, y.as_deref().unwrap_or(&x), n, window, min_periods, values,
                                workspace, live, layout.expansion,
                            )?;
                        } else {
                            let staged = workspace.alloc_vec(x.len(), live)?;
                            let out = metric.execute(
                                &x, y.as_deref().unwrap_or(&x), n, window, min_periods, staged,
                                workspace, live + bytes::<f64>(x.len()), layout.expansion,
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

struct Layout {
    output: BufferKind,
    workspace: u128,
    expansion: ExpansionLayout,
}

impl Layout {
    fn without_scratch(output: BufferKind) -> Self {
        Self { output, workspace: 0, expansion: ExpansionLayout::default() }
    }
}

#[derive(Clone, Copy, Default)]
struct ExpansionLayout {
    spills: u128,
    auxiliary: u128,
}

impl ExpansionLayout {
    fn bytes(self) -> u128 {
        self.spills + self.auxiliary
    }
}

/// The binary lattice occupied by the nonzero finite values of the source.
fn significand_span(source: &Column) -> usize {
    let mut low = i32::MAX;
    let mut high = i32::MIN;
    for i in 0..source.len() {
        if source.is_valid(i) {
            if let Some((lsb, msb)) = lsb_msb_exponent(source.get_f64(i)) {
                low = low.min(lsb);
                high = high.max(msb);
            }
        }
    }
    if low <= high { (high - low + 1) as usize } else { 1 }
}

fn output_kind(source: &Column, kind: WindowOutputKind) -> BufferKind {
    let ColumnOpAction::Materialize { persistent, .. } = plan_column_op(source, ColumnOp::WindowAgg(kind)) else {
        unreachable!("window output layout always materializes")
    };
    persistent
}

fn window_error(error: WindowError) -> VolasError {
    VolasError::Value(error.to_string())
}

fn bytes<T>(len: usize) -> u128 {
    len as u128 * size_of::<T>() as u128
}

fn forward_padding(rows: usize, window: usize, center: bool) -> usize {
    if center { (window - window / 2 - 1).min(rows) } else { 0 }
}

fn check_input(source: &Column, op: &str) -> Result<()> {
    source.require_numeric()?;
    source.check_f64_domain(op)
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
struct PresenceRows<'a> {
    source: &'a Column,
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

impl<'a> PresenceRows<'a> {
    fn new(source: &'a Column, window: usize, forward: usize) -> Self {
        Self { source, window, forward, row: 0, start: 0, end: 0, count: 0, first: 0, last: None }
    }

    fn present(&self, row: usize) -> bool {
        self.source.is_valid(row)
            && (!self.source.dtype().is_float() || self.source.get_f64(row).is_finite())
    }
}

impl Iterator for PresenceRows<'_> {
    type Item = Presence;

    fn next(&mut self) -> Option<Self::Item> {
        if self.row == self.source.len() {
            return None;
        }
        let right = self.row + self.forward + 1;
        let left = right.saturating_sub(self.window);
        let end = right.min(self.source.len());
        while self.end < end {
            if self.present(self.end) {
                self.count += 1;
                self.last = Some(self.end);
            }
            self.end += 1;
        }
        while self.start < left {
            if self.present(self.start) {
                self.count -= 1;
            }
            self.start += 1;
        }
        self.first = self.first.max(left);
        while self.first < end && !self.present(self.first) {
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
        let remaining = self.source.len() - self.row;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for PresenceRows<'_> {}

fn positions(
    source: &Column, window: usize, minimum: usize, forward: usize, last: bool,
) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
    PresenceRows::new(source, window, forward).map(move |row| {
        if row.count < minimum {
            None
        } else if last {
            row.last
        } else {
            row.first
        }
    })
}

fn distinct_capacity(rows: usize, window: usize) -> usize {
    let active = window.min(rows);
    if active < rows { active.saturating_mul(2) } else { active }
}

fn distinct_bytes(capacity: usize) -> u128 {
    // Hashbrown holds one trailing SIMD group of control bytes.
    hashmap_table_bytes::<u64, usize>(capacity) + if capacity > 0 { 16 } else { 0 }
}

impl WindowMetric<'_> {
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

    fn kernel_bytes(self, rows: usize, window: usize) -> u128 {
        if rows == 0 {
            return 0;
        }
        match self {
            Self::Median | Self::Quantile { .. } | Self::Rank { .. } | Self::Mode => {
                order::scratch_bytes(rows, window, matches!(self, Self::Mode))
            }
            Self::Min | Self::Max => bytes::<usize>(window.min(rows)),
            Self::Nunique => distinct_bytes(distinct_capacity(rows, window)),
            Self::Skew | Self::Kurt => 2 * bytes::<f64>(window.min(rows)),
            Self::Cov(_) | Self::Corr => pair::recovery_bytes(rows, window),
            Self::Count | Self::First | Self::Last | Self::Sum | Self::Mean
            | Self::Var(_) | Self::Std(_) | Self::Sem(_) => 0,
        }
    }

    fn expansion_layout(self, source: &Column, other: Option<&Column>, window: usize) -> ExpansionLayout {
        let active = source.len().min(window);
        if active == 0 {
            return ExpansionLayout::default();
        }
        let (degree, expansions, boxed, quotient) = match self {
            Self::Sum => (1, 3, 2, false),
            Self::Mean => (1, 3, 2, true),
            Self::Var(_) | Self::Std(_) | Self::Sem(_) => (2, 6, 4, false),
            Self::Cov(_) | Self::Corr => (2, 12, 2, false),
            Self::Skew => (3, 15, 2, true),
            Self::Kurt => (4, 15, 2, false),
            _ => return ExpansionLayout::default(),
        };
        let span = significand_span(source).max(other.map_or(1, significand_span));
        let count_bits = (active.ilog2() + 1) as usize;
        // Exact sums and their centered polynomials are on the input lattice.
        // Each non-overlapping word consumes at least one occupied bit. The
        // degree accounts for powers and count factors. The extra bits allow
        // for subtraction, small polynomial coefficients and the next update.
        let bits = degree * (span + count_bits + 1) + 8;
        let terms = bits + 4;
        let capacity = terms.next_power_of_two().max(2 * WideSum::INLINE_WORDS);
        let spills = bytes::<Wide>(capacity) * expansions;
        // Center promotion can briefly retain native overflow words while it
        // rebuilds. Exact division also keeps the old and new residual buffers
        // live if the midpoint terms grow the buffer.
        let overflow = bytes::<f64>(capacity) * 2;
        let residual = if quotient { bytes::<Wide>(capacity) * 2 } else { 0 };
        let auxiliary = bytes::<WideSum>(boxed) + overflow + residual;
        ExpansionLayout { spills, auxiliary }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        self, x: &[f64], y: &[f64], labels: usize, window: usize, minimum: usize, out: Vec<f64>,
        workspace: &AdmittedWorkspace, live: u128, expansion: ExpansionLayout,
    ) -> Result<Vec<f64>> {
        let rows = x.len();
        workspace.check(rows, live + self.kernel_bytes(rows, window) + expansion.bytes())?;
        let kernel = || Ok(match self {
            Self::Sum => super::sum_into(x, window, minimum, out),
            Self::Mean => super::mean_into(x, window, minimum, out),
            Self::Var(ddof) => super::present_var(x, window, minimum, ddof, 2, |v, _| v, out),
            Self::Std(ddof) => super::present_var(x, window, minimum, ddof, 1, |v, _| v.sqrt(), out),
            Self::Sem(ddof) => super::present_var(x, window, minimum, ddof, 1, |v, n| (v / n as f64).sqrt(), out),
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
                    moments::slide_into::<false>(x, window, minimum, out, present, normalized)
                } else {
                    moments::slide_into::<true>(x, window, minimum, out, present, normalized)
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
                pair::slide_into(x, y, window, minimum, statistic, out, present, normalized)
            }
            Self::Count | Self::First | Self::Last => unreachable!("typed window result"),
        });
        if expansion.spills == 0 {
            return kernel();
        }
        WideSum::with_spill_workspace(expansion.spills, kernel).ok_or_else(|| {
            VolasError::Memory("cannot reserve window expansion scratch".into())
        })?
    }
}
