//! Schema proofs for raw fine bars and their projected aggregate columns.

use std::borrow::Cow;

use volas_core::materialization::state::{share_bytes, StateShare};
use volas_core::{
    dataframe::PreparedRowAppend, index::RowPlan, reserve_rows, AdmittedPlan, BufferKind, Column,
    CombineOp, DType, DataFrame, FoldPlan, Index, Lifetime, MaterializationPlan, MemoryBudget,
    PlanSlot, ReductionOptions, Result, RowGroups, SharingMode, SliceMode, VolasError,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct SourceColumn {
    dtype: DType,
    op: CombineOp,
}

/// The raw schema and reduction options for folding fine bars.
#[derive(Clone, Debug)]
pub(crate) struct FoldLayout {
    raw: StateShare<Vec<String>>,
    source: StateShare<Vec<SourceColumn>>,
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
    _directory: volas_core::MemoryReservation,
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
        self.rows.same_schema(columns, volas_core::index::SharedIndex::try_new(index)?)
    }
}

impl FoldLayout {
    /// Bind the aggregation to the raw schema. Projection checks output dtypes.
    pub(crate) fn new_in_budget(
        raw: &DataFrame,
        operation: impl Fn(&str) -> CombineOp,
        options: ReductionOptions,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        const ROLE: &str = "fold source columns";
        let mut scope = budget.scope();
        scope.charge_persistent(raw.width(), Self::directory_bytes(raw.width()), ROLE)?;
        let mut source = reserve_rows(raw.width(), ROLE)?;
        for (name, col) in raw.names().iter().zip(raw.columns()) {
            let op = operation(name);
            let dtype = col.dtype();
            crate::agg::check_aggregation_dtype(op, name, dtype)?;
            source.push(SourceColumn { dtype, op });
        }
        let source = StateShare::try_new(source, None, ROLE)?;
        scope.commit();
        Ok(Self { raw: raw.names_owner().clone(), source, options })
    }

    pub(crate) fn operations(&self) -> impl ExactSizeIterator<Item = (usize, usize, CombineOp)> + Clone + '_ {
        self.source.iter().enumerate().map(|(i, source)| (i, i, source.op))
    }

    fn directory_bytes(capacity: usize) -> u128 {
        capacity as u128 * size_of::<SourceColumn>() as u128
            + share_bytes::<Vec<SourceColumn>>() as u128
    }

    fn retained_bytes(&self) -> u128 {
        Self::directory_bytes(self.source.get().capacity())
    }

    fn check_schema(&self, frame: &DataFrame) -> Result<()> {
        if self.raw.identity() != frame.names_owner().identity() && self.raw.as_slice() != frame.names() {
            return Err(schema_error());
        }
        for ((name, col), expected) in frame.names().iter().zip(frame.columns()).zip(self.source.get()) {
            if col.dtype() != expected.dtype {
                return Err(VolasError::DType(format!(
                    "fold column {name:?} requires {}, got {}",
                    expected.dtype,
                    col.dtype()
                )));
            }
        }
        Ok(())
    }

    /// Check that this layout still describes the raw frame.
    #[cfg(test)]
    pub(crate) fn matches(&self, frame: &DataFrame) -> bool {
        self.raw.identity() == frame.names_owner().identity() && self.check_schema(frame).is_ok()
    }

    pub(crate) fn applies_to(
        &self,
        raw: &DataFrame,
        operation: impl Fn(&str) -> CombineOp,
        options: ReductionOptions,
    ) -> bool {
        self.options == options
            && self.check_schema(raw).is_ok()
            && self.raw.iter().zip(self.source.get()).all(|(name, col)| operation(name) == col.op)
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
        let reuse = cache.as_ref().is_some_and(|layout| layout.applies_to(raw, &operation, options));
        let mut scope = budget.scope();
        let rows = raw.admit_data_rows_in_budget(rows, &mut scope)?;
        if !reuse {
            *cache = Some(Self::new_in_budget(raw, operation, options, &mut scope)?);
        }
        scope.commit();
        Ok(AdmittedBars {
            rows,
            layout: cache.as_ref().expect("checked fold layout"),
        })
    }
}

impl AdmittedBar<'_, '_> {
    pub(crate) fn rows(&self) -> &DataFrame {
        self.rows.as_ref()
    }

    pub(crate) fn layout(&self) -> &FoldLayout {
        self.layout
    }

    /// Include the first-bar result buffers in a larger materialization plan.
    pub(crate) fn plan_reduction(&self, mat: &mut MaterializationPlan, budget: &mut MemoryBudget) -> Result<BarReduction<'_>> {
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
        let (mut folds, directory) = crate::fold_plan::reserve_fold_directory(budget, rows.width(), "bar fold plans")?;
        for (source, col) in self.layout.source.get().iter().zip(rows.columns()) {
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
            _directory: directory,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_bar_fold_refuses_the_actual_plan_directory_without_charging_the_ledger() {
        let width = 7;
        let frame = DataFrame::new(
            (0..width).map(|i| format!("column{i}")).collect(),
            (0..width).map(|i| Column::i64(vec![i as i64])).collect(),
            None,
        ).unwrap();
        let mut source_budget = MemoryBudget::host_default();
        let layout = FoldLayout::new_in_budget(
            &frame, |_| CombineOp::Replace, ReductionOptions::default(), &mut source_budget,
        ).unwrap();
        let first = AdmittedBar { rows: Cow::Borrowed(&frame), layout: &layout };
        let mut mat = MaterializationPlan::new("first bar", 1);
        let mut budget = MemoryBudget::host_default();
        let (result, fired) = crate::agg::allocation::refuse_next_layout(
            width * std::mem::size_of::<FoldPlan<'_, '_>>(),
            std::mem::align_of::<FoldPlan<'_, '_>>(),
            || first.plan_reduction(&mut mat, &mut budget),
        );
        assert!(fired);
        assert!(matches!(result, Err(VolasError::Memory(message)) if message.contains("bar fold plans")));
        assert_eq!(budget.committed(), 0);
        assert_eq!(frame.columns()[width - 1].as_i64().unwrap(), [6]);
    }
}
