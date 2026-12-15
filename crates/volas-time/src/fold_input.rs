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
    budget: &mut MemoryBudget,
) -> Result<Cow<'a, DataFrame>> {
    volas_core::bounds::check_pos(row, frame.height(), "forming bar row")?;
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

    pub(crate) fn bar(&self) -> Result<AdmittedBar<'_, '_>> {
        if self.rows.height() != 1 {
            return Err(schema_error());
        }
        Ok(AdmittedBar {
            rows: Cow::Borrowed(self.rows.as_ref()),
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

impl BarReduction<'_> {
    pub(crate) fn execute(self, index: Index, admitted: &mut AdmittedPlan) -> Result<DataFrame> {
        if index.len() != 1 {
            return Err(schema_error());
        }
        let mut columns = admitted.alloc_vec(self.columns, self.rows.width())?;
        for fold in self.folds {
            columns.push(fold.execute(admitted).map_err(|(_, e)| e)?);
        }
        self.rows.same_schema(columns, index)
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

    pub(crate) fn operation(&self, column: usize) -> Option<CombineOp> {
        self.layout.source.get(column).map(|column| column.op)
    }

    /// Bind an admitted bar to a raw row landing.
    pub(crate) fn prepare_append<'f, 'r>(
        &'r self,
        frame: &'f mut DataFrame,
    ) -> Result<RowLanding<'f, 'r>> {
        self.layout.check_schema(frame)?;
        RowLanding::for_raw(frame, &self.rows)
    }
}

fn schema_error() -> VolasError {
    VolasError::Shape("fold admission schema no longer matches its target".into())
}

/// An admitted row sequence bound to its target and index layout.
pub(crate) struct RowLanding<'f, 'r> {
    frame: &'f mut DataFrame,
    rows: &'r DataFrame,
    plan: RowPlan<'r>,
}

impl<'f, 'r> RowLanding<'f, 'r> {
    pub(crate) fn for_raw(frame: &'f mut DataFrame, rows: &'r DataFrame) -> Result<Self> {
        let plan = frame.index().admit_input(rows.index())?.row_plan(0, 0)?;
        Ok(Self { frame, rows, plan })
    }

    pub(crate) fn replaces(&self) -> bool {
        self.plan.replaces()
    }

    /// Additional allocation at preparation, and total retained target capacity.
    pub(crate) fn quote(&self, budget: &mut MemoryBudget) -> Result<(u128, u128)> {
        let layout = self.frame.row_growth_layout_in_budget(self.rows, self.replaces(), budget)?;
        let current = DataFrame::allocated_union_bytes_in_budget([&*self.frame], budget)?;
        Ok((layout.peak_bytes.saturating_sub(current), layout.retained_bytes))
    }

    pub(crate) fn prepare(
        self,
        budget: &mut MemoryBudget,
    ) -> Result<PreparedRowAppend<'f, 'r>> {
        self.frame.prepare_row_append(self.rows, true, self.plan, budget)
    }
}

mod bound;
pub(crate) use bound::CheckpointFold;
#[cfg(test)]
pub(crate) use bound::PreparedCheckpoint;
