//! Schema proofs for raw fine bars and their projected aggregate columns.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::{
    dataframe::PreparedRowAppend, index::RowPlan, reserve_rows, AdmittedPlan, BufferKind, Column,
    CombineOp, DType, DataFrame, FoldPlan, Index, Lifetime, MaterializationPlan, MemoryBudget,
    PlanSlot, ReductionOptions, Result, RowGroups, SharingMode, SliceMode, VolasError,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct SourceColumn {
    name: String,
    dtype: DType,
    op: CombineOp,
}

/// The raw schema and reduction options for folding fine bars.
#[derive(Clone, Debug)]
pub(crate) struct FoldLayout {
    raw: Arc<Vec<String>>,
    source: Arc<Vec<SourceColumn>>,
    options: ReductionOptions,
}

/// Slice a single row from `frame`, borrowing when `frame.height() == 1`.
pub(crate) fn single_row_slice<'a>(
    frame: &'a DataFrame,
    row: usize,
    out_of_bounds: impl FnOnce() -> VolasError,
    budget: &mut MemoryBudget,
) -> Result<Cow<'a, DataFrame>> {
    if row >= frame.height() {
        return Err(out_of_bounds());
    }
    if frame.height() == 1 {
        Ok(Cow::Borrowed(frame))
    } else {
        Ok(Cow::Owned(frame.slice_rows_in_budget(
            row,
            row + 1,
            SliceMode::ReadOnly,
            budget,
        )?))
    }
}

/// Complete raw rows admitted against one layout.
pub(crate) struct AdmittedBars<'a, 'p> {
    rows: Cow<'a, DataFrame>,
    layout: &'p FoldLayout,
}

impl AdmittedBars<'_, '_> {
    #[cfg(test)]
    pub(crate) fn rows(&self) -> &DataFrame {
        &self.rows
    }

    pub(crate) fn bar(&self, row: usize) -> Result<AdmittedBar<'_, '_>> {
        let rows = single_row_slice(
            self.rows.as_ref(),
            row,
            schema_error,
            &mut MemoryBudget::host_default(),
        )?;
        Ok(AdmittedBar {
            rows,
            layout: self.layout,
        })
    }
}

/// A single immutable raw bar whose dtypes and positions have been admitted.
pub(crate) struct AdmittedBar<'a, 'p> {
    rows: Cow<'a, DataFrame>,
    layout: &'p FoldLayout,
}

/// Planned one-row outputs for a first bar.
pub(crate) struct BarReduction<'a> {
    rows: &'a DataFrame,
    folds: Vec<FoldPlan<'static, 'a>>,
    columns: PlanSlot,
}

/// A bar reduced to the output schema and labelled on the aggregate's grid.
pub(crate) struct ReducedBar {
    rows: DataFrame,
}

impl BarReduction<'_> {
    pub(crate) fn execute(self, index: Index, admitted: &mut AdmittedPlan) -> Result<ReducedBar> {
        if index.len() != 1 {
            return Err(schema_error());
        }
        let mut columns = admitted.alloc_vec(self.columns, self.rows.width())?;
        for fold in self.folds {
            columns.push(fold.execute(admitted).map_err(|(_, e)| e)?);
        }
        Ok(ReducedBar {
            rows: self.rows.same_schema(columns, index)?,
        })
    }
}

impl FoldLayout {
    /// Bind the aggregation to the raw schema. Projection checks output dtypes.
    pub(crate) fn new(
        raw: &DataFrame,
        operation: impl Fn(&str) -> CombineOp,
        options: ReductionOptions,
    ) -> Result<Self> {
        let mut source = reserve_rows(raw.width(), "fold source columns")?;
        for (name, col) in raw.names().iter().zip(raw.columns()) {
            let op = operation(name);
            let dtype = col.dtype();
            if !op.supports(dtype) {
                return Err(op.unsupported(dtype));
            }
            source.push(SourceColumn {
                name: name.clone(),
                dtype,
                op,
            });
        }
        Ok(Self {
            raw: Arc::clone(raw.names_arc()),
            source: Arc::new(source),
            options,
        })
    }

    fn check_schema(&self, frame: &DataFrame) -> Result<()> {
        let mut schema = self.source.iter();
        for (name, col) in frame.names().iter().zip(frame.columns()) {
            let expected = schema
                .next()
                .filter(|column| &column.name == name)
                .ok_or_else(schema_error)?;
            if col.dtype() != expected.dtype {
                return Err(VolasError::DType(format!(
                    "fold column {name:?} requires {}, got {}",
                    expected.dtype,
                    col.dtype()
                )));
            }
        }
        if schema.next().is_some() {
            return Err(schema_error());
        }
        Ok(())
    }

    /// Check that this layout still describes the raw frame.
    #[cfg(test)]
    pub(crate) fn matches(&self, frame: &DataFrame) -> bool {
        Arc::ptr_eq(&self.raw, frame.names_arc()) && self.check_schema(frame).is_ok()
    }

    /// Admit rows against the raw schema, reusing `cache` when the schema and
    /// effective operations still match.
    pub(crate) fn admit_cached<'a, 'p>(
        cache: &'p mut Option<Self>,
        raw: &DataFrame,
        rows: &'a DataFrame,
        operation: impl Fn(&str) -> CombineOp,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<AdmittedBars<'a, 'p>> {
        let reuse = cache.as_ref().is_some_and(|p| {
            p.options == options
                && p.source.iter().all(|col| operation(&col.name) == col.op)
                && Arc::ptr_eq(&p.raw, raw.names_arc())
                && p.check_schema(raw).is_ok()
        });
        let rows = raw.admit_data_rows_in_budget(rows, budget)?;
        if !reuse {
            *cache = Some(Self::new(raw, operation, options)?);
        }
        Ok(AdmittedBars {
            rows,
            layout: cache.as_ref().expect("checked fold layout"),
        })
    }

    /// Admit schema, values and labels against the raw frame.
    #[cfg(test)]
    pub(crate) fn admit<'a, 'p>(
        &'p self,
        raw: &DataFrame,
        rows: &'a DataFrame,
    ) -> Result<AdmittedBars<'a, 'p>> {
        self.check_schema(raw)?;
        Ok(AdmittedBars {
            rows: raw.admit_data_rows(rows)?,
            layout: self,
        })
    }
}

impl AdmittedBar<'_, '_> {
    pub(crate) fn rows(&self) -> &DataFrame {
        self.rows.as_ref()
    }

    /// Include the first-bar result buffers in a larger materialization plan.
    pub(crate) fn plan_reduction(&self, mat: &mut MaterializationPlan) -> Result<BarReduction<'_>> {
        let rows = self.rows.as_ref();
        let groups = RowGroups::single(&[0], 1).map_err(|(_, e)| e)?;
        let columns = mat.push(
            BufferKind::RawWords {
                count: rows.width(),
                elem_bytes: std::mem::size_of::<Column>(),
            },
            SharingMode::Owned,
            Lifetime::Persistent,
        );
        let mut folds = reserve_rows(rows.width(), "bar fold plans")?;
        for (source, col) in self.layout.source.iter().zip(rows.columns()) {
            folds.push(
                groups
                    .plan_fold(mat, col, source.op, self.layout.options, 0, 0)
                    .map_err(|(_, e)| e)?,
            );
        }
        Ok(BarReduction {
            rows,
            folds,
            columns,
        })
    }

    #[cfg(test)]
    pub(crate) fn reduced(&self, index: Index) -> Result<ReducedBar> {
        let mut mat = MaterializationPlan::new("cumulated frame bytes", 1);
        let plan = self.plan_reduction(&mut mat)?;
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope)?;
        let bar = plan.execute(index, &mut admitted)?;
        admitted.finish();
        scope.commit();
        Ok(bar)
    }

    pub(crate) fn operation(&self, column: usize) -> Option<CombineOp> {
        self.layout.source.get(column).map(|column| column.op)
    }

    /// Prepare raw row growth against `frame`.
    pub(crate) fn prepare_append<'f, 'r>(
        &'r self,
        frame: &'f mut DataFrame,
    ) -> Result<AdmittedAppend<'f, 'r>> {
        self.layout.check_schema(frame)?;
        let plan = frame
            .index()
            .admit_input(self.rows.index())?
            .row_plan(0, 0)?;
        Ok(AdmittedAppend {
            frame,
            rows: &self.rows,
            plan,
        })
    }
}

impl ReducedBar {
    #[cfg(test)]
    pub(crate) fn rows(&self) -> &DataFrame {
        &self.rows
    }

    pub(crate) fn into_frame(self) -> DataFrame {
        self.rows
    }
}

fn schema_error() -> VolasError {
    VolasError::Shape("fold admission schema no longer matches its target".into())
}

/// A checked raw row boundary tied to its bar and destination.
pub(crate) struct AdmittedAppend<'f, 'r> {
    frame: &'f mut DataFrame,
    rows: &'r DataFrame,
    plan: RowPlan<'r>,
}

impl<'f, 'r> AdmittedAppend<'f, 'r> {
    pub(crate) fn replaces(&self) -> bool {
        self.plan.replaces()
    }

    pub(crate) fn reserve(self, budget: &mut MemoryBudget) -> Result<ReservedAppend<'f, 'r>> {
        let Self { frame, rows, plan } = self;
        let prepared = frame.prepare_row_append(rows, true, &plan, budget)?;
        Ok(ReservedAppend {
            frame,
            rows,
            prepared: Some((plan, prepared)),
        })
    }
}

/// A raw row whose storage and index growth have been reserved.
pub(crate) struct ReservedAppend<'f, 'r> {
    frame: &'f mut DataFrame,
    rows: &'r DataFrame,
    prepared: Option<(RowPlan<'r>, PreparedRowAppend)>,
}

impl ReservedAppend<'_, '_> {
    pub(crate) fn land(mut self) {
        let (plan, prepared) = self.prepared.take().unwrap();
        self.frame
            .commit_prepared_rows(self.rows, true, plan, prepared);
    }
}

impl Drop for ReservedAppend<'_, '_> {
    fn drop(&mut self) {
        if self.prepared.is_some() {
            self.frame.finish_growth();
        }
    }
}

mod bound;
pub(crate) use bound::CheckpointFold;
