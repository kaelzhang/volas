//! Stage checked writes under an exclusive borrow of the physical frame.

use crate::column::{CellReplacement, Column};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::materialization::{
    AdmittedVec, AllocLayout, AllocPlan, AllocSink, MemoryBudget, ValidityLayout, VecLayout,
};

use super::DataFrame;

/// Checked, sink-funded single-scalar write into a [`DataFrame`] column (`V-01`).
pub(super) fn write_admitted_scalar_at_in(
    frame: &mut DataFrame,
    pos: usize,
    row: usize,
    value: crate::Scalar,
    sink: &mut AllocSink<'_, '_>,
) -> Result<()> {
    crate::bounds::check_pos(pos, frame.columns.len(), "column position")?;
    crate::bounds::check_pos(row, frame.height, "row position")?;
    let actual = value.dtype();
    let expected = frame.columns[pos].dtype();
    if actual != expected {
        return Err(VolasError::DType(format!(
            "cannot write a {actual} scalar into a {expected} column"
        )));
    }
    let column = &mut frame.columns[pos];
    column.write_admitted_scalar_in(row, value, sink)?;
    column.finish_growth();
    #[cfg(debug_assertions)]
    frame.debug_check();
    Ok(())
}

/// One cell write: `values` into column `col` at the row positions `rows` — one value
/// (broadcast to every row) or one per row; a later repeat of a row wins.
#[derive(Clone, Debug)]
pub struct CellWrite {
    /// The column position.
    pub col: usize,
    /// The row positions written.
    pub rows: Vec<usize>,
    /// The values written: length 1 (broadcast) or `rows.len()`.
    pub values: Column,
}

struct CheckedWrite {
    col: usize,
    rows: std::ops::Range<usize>,
    values: Column,
}

enum StagedColumn {
    Fixed(Option<Column>, Option<crate::Validity>),
    Text(Column),
}

/// A batch staged against its final target. Dropping it leaves the frame unchanged.
pub struct StagedCellWrites<'a> {
    frame: &'a mut DataFrame,
    writes: AdmittedVec<CheckedWrite>,
    rows: AdmittedVec<usize>,
    columns: AdmittedVec<(usize, StagedColumn)>,
}

impl StagedCellWrites<'_> {
    pub fn frame(&self) -> &DataFrame {
        self.frame
    }

    pub fn land(self) {
        let Self { frame, writes, rows, columns } = self;
        let (columns, _owner) = columns.into_parts();
        for (pos, column) in columns {
            match column {
                StagedColumn::Fixed(values, validity) => frame.columns[pos].install_fixed_scatter((values, validity)),
                StagedColumn::Text(column) => frame.columns[pos] = column,
            }
        }
        for write in writes.as_slice() {
            let target = &mut frame.columns[write.col];
            if target.dtype() != DType::Utf8 {
                target.scatter_fixed(&rows.as_slice()[write.rows.clone()], &write.values);
            }
        }
        for write in writes.as_slice() {
            if frame.columns[write.col].dtype() != DType::Utf8 {
                frame.columns[write.col].finish_growth();
            }
        }
        #[cfg(debug_assertions)]
        frame.debug_check();
    }
}

impl std::fmt::Debug for StagedCellWrites<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedCellWrites").field("writes", &self.writes.len()).finish()
    }
}

impl DataFrame {
    pub fn stage_cell_writes<'a>(
        &'a mut self, writes: &[CellWrite], budget: &mut MemoryBudget,
    ) -> Result<StagedCellWrites<'a>> {
        let mut scope = budget.scope();
        let count = writes.iter().filter(|write| !write.rows.is_empty()).count();
        let row_count = writes.iter().try_fold(0usize, |sum, write| sum.checked_add(write.rows.len()))
            .ok_or_else(|| crate::materialization::capacity_overflow("cell write positions"))?;
        let (checked, rows, mut order) = {
            let mut sink = scope.sink("staged cell writes");
            let mut checked = sink.vec(count)?;
            let mut rows = {
                let mut rows_sink = sink.with_role("cell write positions");
                rows_sink.vec(row_count)?
            };
            let mut order = {
                let mut order_sink = sink.with_role("cell write grouping");
                order_sink.vec(count)?
            };
            for write in writes.iter().filter(|write| !write.rows.is_empty()) {
                crate::bounds::check_pos(write.col, self.columns.len(), "column position")?;
                let n = write.rows.len();
                if write.values.len() != 1 && write.values.len() != n {
                    return Err(VolasError::Shape(format!(
                        "cannot assign {} values to {n} selected rows", write.values.len()
                    )));
                }
                crate::bounds::check_positions(write.rows.iter().copied(), self.height, "row position")?;
                let target = &self.columns[write.col];
                target.check_write_dtype(write.values.dtype())?;
                let values = write.values.convert_for_write_in(target.dtype(), &mut sink)?;
                let start = rows.len();
                rows.try_extend_from_slice(&write.rows, &mut sink)?;
                order.push_reserved((write.col, checked.len()));
                checked.push_reserved(CheckedWrite { col: write.col, rows: start..rows.len(), values });
            }
            (checked, rows, order)
        };
        order.as_mut_slice().sort_unstable();
        let groups = order.as_slice().chunk_by(|a, b| a.0 == b.0);
        let group_count = groups.clone().count();
        let mut persistent = VecLayout::<(usize, StagedColumn)>::new(group_count)
            .exact_bytes()?;
        let mut max_text_scratch = 0u128;
        for group in groups.clone() {
            let target = &self.columns[group[0].0];
            if target.dtype() == DType::Utf8 {
                let writes = group.iter().map(|&(_, i)| {
                    let write = &checked.as_slice()[i];
                    (&rows.as_slice()[write.rows.clone()], &write.values)
                });
                let (out_bytes, scratch_bytes) = target.text_staging_bytes_and_scratch(writes);
                persistent = persistent.saturating_add(out_bytes);
                max_text_scratch = max_text_scratch.max(scratch_bytes);
            } else {
                let from = group
                    .iter()
                    .flat_map(|&(_, i)| {
                        let write = &checked.as_slice()[i];
                        rows.as_slice()[write.rows.clone()].iter().copied()
                    })
                    .min()
                    .expect("nonempty column group");
                let missing = group.iter().any(|&(_, i)| checked.as_slice()[i].values.has_missing());
                let (values, validity) = target.scatter_staging_bytes(from, missing)?;
                if values != 0 {
                    persistent = persistent.saturating_add(
                        crate::column::capacity::fixed_buffer_bytes(target.dtype(), self.height),
                    );
                }
                if validity != 0 {
                    persistent = persistent
                        .saturating_add(ValidityLayout::new(self.height).exact_bytes()?);
                }
            }
        }
        let peak = persistent.saturating_add(max_text_scratch);
        // M16(b): fund the floor estimate first, then stage through a direct sink on the same scope.
        {
            use crate::materialization::ExternalLayout;
            let mut floor_plan = AllocPlan::empty();
            floor_plan.output(ExternalLayout::new(self.height, peak))?;
            let floor = floor_plan.fund(&mut scope, "cell write bytes", self.height)?;
            drop(floor);
        }
        let columns = {
            let mut sink = scope.sink("cell write bytes");
            let mut columns = sink.vec(group_count)?;
            for group in groups {
                let col = group[0].0;
                let target = &self.columns[col];
                let writes = || group.iter().map(|&(_, i)| {
                    let write = &checked.as_slice()[i];
                    (&rows.as_slice()[write.rows.clone()], &write.values)
                });
                let candidate = if target.dtype() == DType::Utf8 {
                    StagedColumn::Text(target.stage_text_cells_in(writes(), &mut sink)?)
                } else {
                    let from = writes().flat_map(|(rows, _)| rows.iter().copied()).min().expect("nonempty checked write");
                    let missing = writes().any(|(_, values)| values.has_missing());
                    let (values, validity) = target.stage_cell_scatter_in(
                        from,
                        missing,
                        &mut sink,
                    )?;
                    StagedColumn::Fixed(values, validity)
                };
                columns.push_reserved((col, candidate));
            }
            columns
        };
        scope.commit();
        Ok(StagedCellWrites { frame: self, writes: checked, rows, columns })
    }

    /// Admit and execute per-column replacements on the caller's ledger.
    #[doc(hidden)]
    pub fn replace_cells_in_budget<'a, F: Fn(usize) -> bool, E>(
        &'a self,
        mut plan: impl FnMut(usize, &'a Column) -> Result<std::result::Result<CellReplacement<'a, F>, E>>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<std::result::Result<AdmittedVec<Column>, E>> {
        let mut scope = budget.scope();
        let plans = {
            let mut plan_sink = scope.sink("frame replacement plans");
            let mut plans = plan_sink.vec(self.width())?;
            for (pos, col) in self.columns().iter().enumerate() {
                match plan(pos, col)? {
                    Ok(planned) => plans.push_reserved(planned.prepare(plan_sink.scope_mut().budget_mut())?),
                    Err(error) => {
                        return Ok(Err(error));
                    }
                }
            }
            plans
        };
        let mut persistent = 0u128;
        let mut max_scratch = 0u128;
        let mut max_matched = 0usize;
        for planned in plans.as_slice() {
            let (out, scratch) = planned.output_and_scratch_bytes();
            persistent = persistent.saturating_add(out);
            max_scratch = max_scratch.max(scratch);
            max_matched = max_matched.max(planned.matched_fixed());
        }
        let dir_bytes = VecLayout::<Column>::new(plans.len()).exact_bytes()?;
        let peak = persistent.saturating_add(max_scratch).saturating_add(dir_bytes);
        struct ReplaceColsLayout<'a, F> {
            plans: AdmittedVec<CellReplacement<'a, F>>,
            peak: u128,
            max_matched: usize,
        }
        impl<F: Fn(usize) -> bool> AllocLayout for ReplaceColsLayout<'_, F> {
            type Output = AdmittedVec<Column>;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.peak)
            }
            fn allocate(self, sink: &mut AllocSink<'_, '_>) -> Result<AdmittedVec<Column>> {
                let mut positions = {
                    let mut pos_sink = sink.with_role("replacement positions");
                    pos_sink.vec::<usize>(self.max_matched)?
                };
                let mut columns = sink.vec(self.plans.len())?;
                let (plans_vec, _plans_owner) = self.plans.into_parts();
                for planned in plans_vec {
                    columns.push_reserved(planned.execute_in(sink, &mut positions)?);
                }
                drop(positions);
                Ok(columns)
            }
        }
        let mut alloc_plan = AllocPlan::empty();
        let tok = alloc_plan.output(ReplaceColsLayout { plans, peak, max_matched })?;
        let funded = alloc_plan.fund(&mut scope, "replacement values", self.height)?;
        let columns = funded.alloc(tok)?;
        drop(funded);
        scope.commit();
        Ok(Ok(columns))
    }
}

#[cfg(test)]
impl DataFrame {
    pub(crate) fn write_one(&mut self, col: usize, rows: &[usize], values: &Column) -> Result<()> {
        self.stage_cell_writes(
            &[CellWrite { col, rows: rows.to_vec(), values: values.clone() }],
            &mut MemoryBudget::tracked(),
        )?.land();
        Ok(())
    }
}
