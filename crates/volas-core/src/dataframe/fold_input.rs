//! Schema proofs for raw fine bars and their projected aggregate columns.
use super::*;
use crate::{
    AdmittedPlan, BufferKind, CombineOp, DType, FoldPlan, Lifetime, MaterializationPlan,
    MemoryBudget, PlanSlot, ReductionOptions, RowGroups, SharingMode,
};
use std::borrow::Cow;

#[derive(Clone, Debug, PartialEq, Eq)]
struct SourceColumn {
    name: String,
    dtype: DType,
    op: CombineOp,
}

#[derive(Clone, Debug)]
struct FoldTarget {
    names: Arc<Vec<String>>,
    ops: Vec<(usize, usize, CombineOp)>,
    leading: bool,
}

/// The raw schema, reduction options and optional projected destination.
#[derive(Clone, Debug)]
pub struct FoldLayout {
    raw: Arc<Vec<String>>,
    source: Arc<Vec<SourceColumn>>,
    target: Option<FoldTarget>,
    options: ReductionOptions,
}

/// Complete raw rows admitted against one layout.
pub struct AdmittedBars<'a, 'p> {
    rows: Cow<'a, DataFrame>,
    layout: &'p FoldLayout,
}

impl AdmittedBars<'_, '_> {
    pub fn rows(&self) -> &DataFrame { &self.rows }

    pub fn bar(&self, row: usize) -> Result<AdmittedBar<'_, '_>> {
        if row >= self.rows.height {
            return Err(schema_error());
        }
        let rows = if self.rows.height == 1 {
            Cow::Borrowed(self.rows.as_ref())
        } else {
            Cow::Owned(self.rows.derive_slice(row, row + 1, Derivation::NewSeries)?)
        };
        Ok(AdmittedBar { rows, layout: self.layout })
    }
}

/// A single immutable raw bar whose dtypes and positions have been admitted.
///
/// ```compile_fail
/// use std::borrow::Cow;
/// use volas_core::{AdmittedBar, Column, CombineOp, DataFrame, FoldLayout};
/// let frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.])], None).unwrap();
/// let layout = FoldLayout::new(&frame, |_| CombineOp::Sum, Default::default()).unwrap();
/// let _ = AdmittedBar { rows: Cow::Borrowed(&frame), layout: &layout };
/// ```
pub struct AdmittedBar<'a, 'p> {
    rows: Cow<'a, DataFrame>,
    layout: &'p FoldLayout,
}

/// Planned one-row outputs for a first bar.
pub struct BarReduction<'a, 'p> {
    rows: &'a DataFrame,
    layout: &'p FoldLayout,
    folds: Vec<FoldPlan<'static, 'a>>,
    columns: PlanSlot,
}

/// A bar reduced to the output schema and labelled on the aggregate's grid.
pub struct ReducedBar<'p> {
    rows: DataFrame,
    layout: &'p FoldLayout,
}

impl<'p> BarReduction<'_, 'p> {
    pub fn execute(self, index: Index, admitted: &mut AdmittedPlan) -> Result<ReducedBar<'p>> {
        if index.len() != 1 {
            return Err(schema_error());
        }
        let mut columns = admitted.alloc_vec(self.columns, self.rows.width())?;
        for fold in self.folds {
            columns.push(fold.execute(admitted).map_err(|(_, e)| e)?);
        }
        Ok(ReducedBar { rows: self.rows.same_schema(columns, index, 0)?, layout: self.layout })
    }
}

impl FoldLayout {
    /// Bind the aggregation to the raw schema. Projection checks output dtypes.
    pub fn new(
        raw: &DataFrame,
        operation: impl Fn(&str) -> CombineOp,
        options: ReductionOptions,
    ) -> Result<Self> {
        let mut source = crate::reserve_rows(raw.width() - raw.computed.len(), "fold source columns")?;
        for (name, col) in raw.names.iter().zip(&raw.columns) {
            if raw.computed.contains_key(name.as_str()) {
                continue;
            }
            let op = operation(name);
            let dtype = col.dtype();
            if !op.supports(dtype) {
                return Err(op.unsupported(dtype));
            }
            source.push(SourceColumn { name: name.clone(), dtype, op });
        }
        Ok(Self { raw: raw.names.clone(), source: Arc::new(source), target: None, options })
    }

    fn check_schema(&self, frame: &DataFrame, output: bool) -> Result<()> {
        let mut schema = self.source.iter();
        for (name, col) in frame.names.iter().zip(&frame.columns) {
            if frame.computed.contains_key(name.as_str()) {
                continue;
            }
            let expected = schema.next().filter(|column| &column.name == name).ok_or_else(schema_error)?;
            let dtype = if output { expected.op.result_dtype(expected.dtype) } else { expected.dtype };
            if col.dtype() != dtype {
                return Err(VolasError::DType(format!("fold column {name:?} requires {dtype}, got {}", col.dtype())));
            }
        }
        if schema.next().is_some() {
            return Err(schema_error());
        }
        Ok(())
    }

    fn target_for(&self, frame: &DataFrame) -> Result<FoldTarget> {
        self.check_schema(frame, true)?;
        let mut ops = crate::reserve_rows(self.source.len(), "fold target columns")?;
        for (dst, name) in frame.names.iter().enumerate() {
            if !frame.computed.contains_key(name.as_str()) {
                let from = ops.len();
                ops.push((dst, from, self.source[from].op));
            }
        }
        let leading = ops.iter().all(|&(dst, from, _)| dst == from);
        Ok(FoldTarget { names: frame.names.clone(), ops, leading })
    }

    /// Check a displayed destination against the result of each raw aggregation.
    pub fn project(&self, frame: &DataFrame) -> Result<Self> {
        Ok(Self { target: Some(self.target_for(frame)?), ..self.clone() })
    }

    /// Check that this layout still describes the selected frame.
    pub fn matches(&self, frame: &DataFrame) -> bool {
        match &self.target {
            Some(target) => Arc::ptr_eq(&target.names, &frame.names) && self.check_schema(frame, true).is_ok(),
            None => Arc::ptr_eq(&self.raw, &frame.names) && self.check_schema(frame, false).is_ok(),
        }
    }

    /// Admit rows against the raw schema and bind their result layout to
    /// `target` when the caller has a displayed frame.
    pub fn admit_cached<'a, 'p>(
        cache: &'p mut Option<Self>,
        target: Option<&DataFrame>,
        raw: &DataFrame,
        rows: &'a DataFrame,
        operation: impl Fn(&str) -> CombineOp,
        options: ReductionOptions,
    ) -> Result<AdmittedBars<'a, 'p>> {
        let reuse = cache.as_ref().is_some_and(|p| {
            p.options == options
                && p.source.iter().all(|col| operation(&col.name) == col.op)
                && Arc::ptr_eq(&p.raw, &raw.names)
                && p.check_schema(raw, false).is_ok()
                && match target {
                    Some(frame) => p.target.is_some() && p.matches(frame),
                    None => p.target.is_none(),
                }
        });
        let rows = raw.admit_data_rows(rows)?;
        if !reuse {
            let mut next = Self::new(raw, operation, options)?;
            if let Some(target) = target {
                next.target = Some(next.target_for(target)?);
            }
            *cache = Some(next);
        }
        Ok(AdmittedBars { rows, layout: cache.as_ref().expect("checked fold layout") })
    }

    /// Admit schema, values and labels against the raw frame.
    pub fn admit<'a, 'p>(&'p self, raw: &DataFrame, rows: &'a DataFrame) -> Result<AdmittedBars<'a, 'p>> {
        self.check_schema(raw, false)?;
        Ok(AdmittedBars { rows: raw.admit_data_rows(rows)?, layout: self })
    }

    /// Bind an entire raw bucket to the projected forming row.
    pub fn check_refold<'a>(&'a self, frame: &'a mut DataFrame, rows: &'a DataFrame) -> Result<super::FormingFold<'a>> {
        let target = self.target.as_ref().filter(|_| self.matches(frame)).ok_or_else(schema_error)?;
        self.check_schema(rows, false)?;
        if !rows.computed.is_empty() {
            return Err(schema_error());
        }
        let row = last(frame)?;
        frame.check_refold_forming_row(row, rows, &target.ops, self.options)
    }
}

impl AdmittedBar<'_, '_> {
    pub fn rows(&self) -> &DataFrame { self.rows.as_ref() }

    pub fn reduction_options(&self) -> ReductionOptions { self.layout.options }

    /// Include the first-bar result buffers in a larger materialization plan.
    pub fn plan_reduction(&self, mat: &mut MaterializationPlan) -> Result<BarReduction<'_, '_>> {
        let rows = self.rows.as_ref();
        let groups = RowGroups::single(&[0], 1).map_err(|(_, e)| e)?;
        let columns = mat.push(
            BufferKind::RawWords { count: rows.width(), elem_bytes: std::mem::size_of::<Column>() },
            SharingMode::Owned,
            Lifetime::Persistent,
        );
        let mut folds = crate::reserve_rows(rows.width(), "bar fold plans")?;
        for (source, col) in self.layout.source.iter().zip(&rows.columns) {
            folds.push(groups.plan_fold(mat, col, source.op, self.layout.options, 0, 0).map_err(|(_, e)| e)?);
        }
        Ok(BarReduction { rows, layout: self.layout, folds, columns })
    }

    pub fn reduced(&self, index: Index) -> Result<ReducedBar<'_>> {
        let mut mat = MaterializationPlan::new("cumulated frame bytes", 1);
        let plan = self.plan_reduction(&mut mat)?;
        let mut admitted = mat.admit(&mut MemoryBudget::host_default())?;
        let bar = plan.execute(index, &mut admitted)?;
        admitted.finish();
        Ok(bar)
    }

    pub fn operation(&self, column: usize) -> Option<CombineOp> {
        self.layout.source.get(column).map(|column| column.op)
    }

    /// Prepare raw row growth after binding the raw destination.
    pub fn prepare_append_cached<'f, 'r>(
        &'r self,
        frame: &'f mut DataFrame,
        cache: &'f mut Option<FoldLayout>,
    ) -> Result<AdmittedAppend<'f, 'r>> {
        let reuse = cache.as_ref().is_some_and(|p| Arc::ptr_eq(&p.source, &self.layout.source) && p.matches(frame));
        if !reuse {
            self.layout.check_schema(frame, false)?;
        }
        if !frame.computed.is_empty() {
            return Err(schema_error());
        }
        if frame.has_retained_inputs() {
            for (name, col) in frame.names.iter().zip(self.rows.columns()) {
                frame.check_lead_values(name, col, 0, 1)?;
            }
        }
        let plan = frame.index.admit_input(&self.rows.index)?.row_plan(0, 0)?;
        let next_layout = (!reuse).then(|| FoldLayout { raw: frame.names.clone(), target: None, ..self.layout.clone() });
        Ok(AdmittedAppend {
            frame, rows: &self.rows, plan,
            layout: next_layout.map(|layout| (cache, layout)),
        })
    }
}

impl ReducedBar<'_> {
    pub fn rows(&self) -> &DataFrame { &self.rows }

    pub fn into_frame(self) -> DataFrame { self.rows }

    pub fn append_new_with_budget(&self, frame: &mut DataFrame, budget: Option<&mut MemoryBudget>) -> Result<()> {
        let projected;
        let target = match &self.layout.target {
            Some(target) if self.layout.matches(frame) => target,
            _ => {
                projected = self.layout.target_for(frame)?;
                &projected
            }
        };
        if frame.has_retained_inputs() {
            for &(dst, from, _) in &target.ops {
                frame.check_lead_values(&frame.names[dst], &self.rows.columns[from], 0, 1)?;
            }
        }
        let plan = frame.index.plan_append(&self.rows.index, crate::index::AppendMode::NewRows)?;
        frame.push_rows_with_budget(&self.rows, target.leading, plan, budget)
    }
}

fn schema_error() -> VolasError {
    VolasError::Shape("fold admission schema no longer matches its target".into())
}

fn last(frame: &DataFrame) -> Result<usize> {
    frame.height.checked_sub(1).ok_or_else(schema_error)
}

/// A checked raw row boundary tied to its bar and destination.
pub struct AdmittedAppend<'f, 'r> {
    frame: &'f mut DataFrame,
    rows: &'r DataFrame,
    plan: crate::index::RowPlan<'r>,
    layout: Option<(&'f mut Option<FoldLayout>, FoldLayout)>,
}

impl<'f, 'r> AdmittedAppend<'f, 'r> {
    pub fn replaces(&self) -> bool { self.plan.replaces() }

    pub fn reserve(self, budget: &mut MemoryBudget) -> Result<ReservedAppend<'f, 'r>> {
        let Self { frame, rows, plan, layout } = self;
        let prepared = frame.prepare_row_append(rows, true, &plan, budget)?;
        Ok(ReservedAppend { frame, rows, prepared: Some((plan, prepared)), layout })
    }
}

/// A raw row whose storage and index growth have been reserved.
pub struct ReservedAppend<'f, 'r> {
    frame: &'f mut DataFrame,
    rows: &'r DataFrame,
    prepared: Option<(crate::index::RowPlan<'r>, super::admit_prepare::PreparedRowAppend)>,
    layout: Option<(&'f mut Option<FoldLayout>, FoldLayout)>,
}

impl ReservedAppend<'_, '_> {
    pub fn land(mut self) {
        let (plan, prepared) = self.prepared.take().unwrap();
        self.frame.commit_prepared_rows(self.rows, true, plan, prepared);
        if let Some((cache, layout)) = self.layout.take() {
            *cache = Some(layout);
        }
    }
}

impl Drop for ReservedAppend<'_, '_> {
    fn drop(&mut self) {
        if self.prepared.is_some() {
            for col in &mut self.frame.columns {
                col.finish_growth();
            }
        }
    }
}

mod bound;
pub use bound::CheckpointFold;
pub(super) use bound::PreparedCheckpoint;
