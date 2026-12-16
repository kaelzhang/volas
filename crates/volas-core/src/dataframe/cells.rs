//! Cell writes into a [`DataFrame`]: the one owner of "write values into cells in
//! place" — every positional, label and mask write (`iloc` / `loc` / `iat` / `at`
//! assignment, `df[mask] = v`) lands through it.
//!
//! A write runs in two phases, as rows entering the frame do ([`super::admit`]).
//! [`DataFrame::check_writes`] checks the whole batch first — every column and row in
//! range, every source of a length the rows take and converted losslessly to its
//! column's dtype ([`Column::assignable`]) — and hands back the checked batch holding
//! the frame it was checked against, so it can land nowhere else. [`CellWrites::land`]
//! then writes it in place, by steps that cannot fail. So a refused batch leaves the
//! frame exactly as it was, and a landed one costs O(cells written): each column's
//! buffer is written where it lies (copied once only while shared, copy-on-write), never
//! rebuilt.

use crate::column::{CellReplacement, Column};
use crate::dtype::DType;
use crate::error::{Result, VolasError};

use super::DataFrame;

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

/// Validated, losslessly converted writes for a frame and its shallow candidates.
#[doc(hidden)]
#[derive(Debug)]
pub struct PreparedCellWrites {
    writes: Vec<CellWrite>,
    schema: crate::materialization::state::StateShare<Vec<String>>,
    index: crate::index::SharedIndex,
    credit: crate::MemoryReservation,
}

impl PreparedCellWrites {
    #[doc(hidden)]
    pub fn writes(&self) -> &[CellWrite] {
        &self.writes
    }
}

#[derive(Debug)]
pub(super) enum StagedColumn {
    Fixed(Option<Column>, Option<crate::Validity>),
    Text(Column),
}

pub(super) enum ScatterPlan {
    Fixed { from: usize, missing: bool, bytes: (u128, u128), slot: crate::PlanSlot },
    Text { first: usize, end: usize, plan: crate::column::StringScatterPlan },
}

/// A batch staged against its final target. Dropping it leaves the frame unchanged.
#[derive(Debug)]
pub struct CellWrites<'a> {
    frame: &'a mut DataFrame,
    prepared: PreparedCellWrites,
    staged: Vec<(usize, StagedColumn)>,
    resident: crate::MemoryReservation,
    staging: crate::MemoryReservation,
    imported: crate::MemoryReservation,
}

impl CellWrites<'_> {
    /// The frame before the writes land.
    pub fn frame(&self) -> &DataFrame {
        self.frame
    }

    /// Land the staged writes without allocating.
    pub fn land(self) {
        let Self { frame, prepared, staged, resident, staging, imported } = self;
        for (pos, column) in staged {
            match column {
                StagedColumn::Fixed(values, validity) => {
                    frame.columns[pos].install_fixed_scatter((values, validity));
                }
                StagedColumn::Text(column) => frame.columns[pos] = column,
            }
        }
        for write in &prepared.writes {
            let target = &mut frame.columns[write.col];
            if target.dtype() != DType::Utf8 {
                target.scatter_fixed(&write.rows, &write.values);
            }
        }
        for write in &prepared.writes {
            if frame.columns[write.col].dtype() != DType::Utf8 {
                frame.columns[write.col].finish_growth();
            }
        }
        drop((prepared, staging, imported));
        resident.commit_to_plan();
        #[cfg(debug_assertions)]
        frame.debug_check();
    }
}

fn directory<T>(
    count: usize, scope: &mut crate::BudgetScope<'_>, role: &'static str,
) -> Result<Vec<T>> {
    let bytes = std::alloc::Layout::array::<T>(count)
        .map_err(|_| crate::materialization::capacity_overflow(role))?.size() as u128;
    scope.charge_persistent(count, bytes, role)?;
    crate::reserve_rows(count, role)
}

impl DataFrame {
    /// Validate every nonempty selection and convert its values exactly once.
    #[doc(hidden)]
    pub fn prepare_cell_writes(
        &self,
        writes: Vec<CellWrite>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<PreparedCellWrites> {
        let mut scope = budget.scope();
        let count = writes.iter().filter(|write| !write.rows.is_empty()).count();
        let mut validated = Vec::new();
        for CellWrite { col, rows, values } in writes {
            if rows.is_empty() {
                continue;
            }
            crate::bounds::check_pos(col, self.columns.len(), "column position")?;
            let n = rows.len();
            if values.len() != 1 && values.len() != n {
                return Err(VolasError::Shape(format!(
                    "cannot assign {} values to {n} selected rows", values.len()
                )));
            }
            crate::bounds::check_positions(rows.iter().copied(), self.height, "row position")?;
            let values = self.columns[col].assignable(&values, &mut scope)?;
            if validated.is_empty() {
                validated = directory(count, &mut scope, "validated cell writes")?;
            }
            validated.push(CellWrite { col, rows, values });
        }
        let bytes = scope.added_bytes();
        let credit = crate::MemoryReservation::hold_plan_bytes(&mut scope, bytes, "prepared cell writes")?;
        Ok(PreparedCellWrites { writes: validated, schema: self.names.clone(), index: self.index.clone(), credit })
    }

    /// Stage storage against the original coordinate/schema identity or a shallow candidate.
    #[doc(hidden)]
    pub fn stage_prepared_writes<'a>(
        &'a mut self,
        prepared: PreparedCellWrites,
        budget: &mut crate::MemoryBudget,
    ) -> Result<CellWrites<'a>> {
        if prepared.schema.identity() != self.names.identity()
            || !prepared.index.ptr_eq(&self.index)
            || prepared.writes.iter().any(|write| self.columns.get(write.col)
                .is_none_or(|column| column.dtype() != write.values.dtype()))
        {
            return Err(VolasError::Value("prepared cell writes belong to a different frame schema or index".into()));
        }
        let imported_bytes = prepared.credit.bytes() - prepared.credit.covered_bytes(budget);
        let imported = if imported_bytes == 0 {
            crate::MemoryReservation::default()
        } else {
            crate::MemoryReservation::try_reserve(
                budget, prepared.writes.len(), imported_bytes, "imported prepared cell writes",
            )?
        };
        let mut scope = budget.scope();
        let count = prepared.writes.len();
        let mut order = directory::<(usize, usize)>(count, &mut scope, "cell write grouping")?;
        order.extend(prepared.writes.iter().enumerate().map(|(i, write)| (write.col, i)));
        order.sort_unstable();
        let groups = || order.chunk_by(|a, b| a.0 == b.0);
        let groups_count = groups().count();
        let text_count = order.iter().filter(|&&(col, _)| self.columns[col].dtype() == DType::Utf8).count();
        let mut pairs = directory(text_count, &mut scope, "text cell write views")?;
        let mut plans = directory(groups_count, &mut scope, "cell scatter plans")?;
        let mut mat = crate::MaterializationPlan::new("cell write bytes", self.height);
        for group in groups() {
            let col = group[0].0;
            let target = &self.columns[col];
            let writes = || group.iter().map(|&(_, i)| &prepared.writes[i]);
            let planned = if target.dtype() == DType::Utf8 {
                let first = pairs.len();
                pairs.extend(writes().map(|write| (write.rows.as_slice(), &write.values)));
                let end = pairs.len();
                let plan = target.plan_str_scatter(&pairs[first..end], &mut mat, &scope)?;
                ScatterPlan::Text { first, end, plan }
            } else {
                let from = writes().flat_map(|write| write.rows.iter().copied()).min().expect("validated rows");
                let missing = writes().any(|write| write.values.has_missing());
                let bytes = target.scatter_staging_bytes(from, missing)?;
                let slot = mat.push(
                    crate::BufferKind::Overhead { bytes: bytes.0 + bytes.1 },
                    crate::SharingMode::Owned,
                    crate::Lifetime::Persistent,
                );
                ScatterPlan::Fixed { from, missing, bytes, slot }
            };
            plans.push((col, planned));
        }
        let mut staged = directory(groups_count, &mut scope, "staged cell writes")?;
        let stage_bytes = staged.capacity() as u128 * std::mem::size_of::<(usize, StagedColumn)>() as u128;
        let resident_bytes = mat.persistent_bytes();
        let mut admitted = mat.admit(&mut scope)?;
        for (col, plan) in plans {
            let target = &self.columns[col];
            let column = match plan {
                ScatterPlan::Text { first, end, plan } => StagedColumn::Text(
                    target.scatter_str_admitted(&pairs[first..end], plan, &mut admitted)?,
                ),
                ScatterPlan::Fixed { from, missing, bytes, slot } => {
                    let (values, validity) = target.stage_fixed_scatter(from, missing, bytes, &mut admitted, slot)?;
                    StagedColumn::Fixed(values, validity)
                }
            };
            staged.push((col, column));
        }
        admitted.finish();
        drop(pairs);
        drop(order);
        let resident = crate::MemoryReservation::hold_plan_bytes(&mut scope, resident_bytes, "cell write bytes")?;
        let staging = crate::MemoryReservation::hold_plan_bytes(&mut scope, stage_bytes, "staged cell writes")?;
        drop(scope);
        Ok(CellWrites { frame: self, prepared, staged, resident, staging, imported })
    }

    /// Validate, convert and stage one batch against its publication target.
    #[doc(hidden)]
    pub fn check_writes(
        &mut self,
        writes: Vec<CellWrite>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<CellWrites<'_>> {
        let prepared = self.prepare_cell_writes(writes, budget)?;
        self.stage_prepared_writes(prepared, budget)
    }

    /// Admit and execute per-column replacements on the caller's ledger.
    #[doc(hidden)]
    pub fn replace_cells_in_budget<'a, F: Fn(usize) -> bool, E>(
        &'a self,
        mut plan: impl FnMut(usize, &'a Column) -> Result<std::result::Result<CellReplacement<'a, F>, E>>,
        budget: &mut crate::MemoryBudget,
    ) -> Result<std::result::Result<Vec<Column>, E>> {
        let mut scope = budget.scope();
        let mut plans = directory(self.width(), &mut scope, "frame replacement plans")?;
        for (pos, col) in self.columns().iter().enumerate() {
            match plan(pos, col)? {
                Ok(planned) => plans.push(planned.prepare(&mut scope)?),
                Err(error) => return Ok(Err(error)),
            }
        }
        let mut ops = directory(plans.len(), &mut scope, "frame replacement operations")?;
        ops.extend(plans.iter().map(CellReplacement::op));
        scope.mark_transient();
        let mut columns = directory(plans.len(), &mut scope, "frame replacement columns")?;
        let mut admitted = crate::ColumnOpPlan::for_ops(self.columns(), &ops, "replaced frame bytes")
            .admit(&mut scope)?;
        for (pos, planned) in plans.into_iter().enumerate() {
            let input = planned.column;
            let out = planned.execute(admitted.plan_mut())?;
            admitted.record_output(pos, input, &out);
            columns.push(out);
        }
        admitted.finish();
        drop(ops);
        scope.commit();
        Ok(Ok(columns))
    }
}

#[cfg(test)]
impl DataFrame {
    /// One checked-then-landed write (the two phases at once).
    pub(crate) fn write_one(&mut self, col: usize, rows: &[usize], values: &Column) -> Result<()> {
        self.check_writes(
            vec![CellWrite { col, rows: rows.to_vec(), values: values.clone() }],
            &mut crate::MemoryBudget::host_default(),
        )?
            .land();
        Ok(())
    }
}
