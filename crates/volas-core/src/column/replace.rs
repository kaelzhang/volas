//! Scalar replacement (pandas `replace`): the rows a predicate selects are
//! counted first, the rewritten column is admitted, and only then are the rows
//! listed and written.

use super::*;
use crate::materialization::MemoryBudget;

/// A scalar replacement planned for one column: the rows `hit` selects, counted
/// before anything row-sized is allocated, and the one-row cell written there.
pub struct CellReplacement<'a, F> {
    pub(crate) column: &'a Column,
    pub(super) hit: F,
    pub(super) matched: usize,
    pub(super) payload: u128,
    pub(super) value: Option<Column>,
}

impl Column {
    /// Plan replacing the rows `hit` selects with the one-row `value`, which is
    /// built only when a row matches (an unmatched column never needs it). Scans
    /// the rows, allocating nothing row-sized.
    #[doc(hidden)]
    pub fn plan_replace<F: Fn(usize) -> bool, E>(
        &self,
        hit: F,
        value: impl FnOnce() -> std::result::Result<Column, E>,
    ) -> Result<std::result::Result<CellReplacement<'_, F>, E>> {
        let matched = (0..self.len()).filter(|&i| hit(i)).count();
        let value = if matched == 0 {
            None
        } else {
            let cell = match value() {
                Ok(cell) => cell,
                Err(error) => return Ok(Err(error)),
            };
            if cell.len() != 1 {
                return Err(VolasError::Shape(format!(
                    "replacement cell must have length 1, got {}",
                    cell.len()
                )));
            }
            Some(cell)
        };
        let payload = replacement_payload(self, &hit, value.as_ref());
        Ok(Ok(CellReplacement { column: self, hit, matched, payload, value }))
    }
}

fn replacement_payload(
    column: &Column, hit: &impl Fn(usize) -> bool, value: Option<&Column>,
) -> u128 {
    match (&column.data, value) {
            (ColumnValues::Str(v), Some(cell)) => {
                let valid = &column.validity;
                let written = match &cell.data {
                    ColumnValues::Str(s) if cell.validity.is_valid(0) => s.get(0).len() as u128,
                    _ => 0,
                };
                (0..column.len()).map(|i| if hit(i) { written } else if valid.is_valid_in_bounds(i) { v.get(i).len() as u128 } else { 0 }).sum()
            }
            _ => 0,
    }
}

impl<F: Fn(usize) -> bool> CellReplacement<'_, F> {
    /// Replace after admitting the rewritten column against `budget`; a refused
    /// plan allocates nothing.
    pub fn run_in_budget(self, budget: &mut MemoryBudget) -> Result<Column> {
        let mut scope = budget.scope();
        let planned = self.prepare(scope.budget_mut())?;
        let out = planned.execute(scope.budget_mut())?;
        scope.commit();
        Ok(out)
    }

    /// [`run_in_budget`](Self::run_in_budget) against the host's physical memory.
    pub fn run(self) -> Result<Column> {
        self.run_in_budget(&mut MemoryBudget::tracked())
    }

    pub(crate) fn prepare(mut self, budget: &mut MemoryBudget) -> Result<Self> {
        if let Some(cell) = &self.value {
            if cell.dtype() != self.column.dtype() {
                let converted = self.column.assignable(cell, budget)?;
                self.payload = replacement_payload(self.column, &self.hit, Some(&converted));
                self.value = Some(converted);
            }
        }
        Ok(self)
    }

    pub(crate) fn output_and_scratch_bytes(&self) -> (u128, u128) {
        let Some(cell) = &self.value else {
            return (0, 0);
        };
        let n = self.column.len();
        if let ColumnValues::Str(_) = &self.column.data {
            let cell_valid = cell.validity.is_valid(0);
            let mut has_missing = false;
            let mut has_present = false;
            for i in 0..n {
                let valid = if (self.hit)(i) {
                    cell_valid
                } else {
                    self.column.is_valid_in_bounds(i)
                };
                if valid {
                    has_present = true;
                } else {
                    has_missing = true;
                }
            }
            let all_missing = has_missing && !has_present;
            let persistent = super::selection::admitted_peak_bytes(
                DType::Utf8,
                n,
                has_missing,
                all_missing,
                self.payload,
            );
            (persistent, 0)
        } else {
            let positions_bytes =
                (self.matched as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
            let will_have_missing = self.column.has_missing() || !cell.is_valid_in_bounds(0);
            let persistent = super::selection::admitted_peak_bytes(
                self.column.dtype(),
                n,
                will_have_missing,
                false,
                self.payload,
            );
            (persistent, positions_bytes)
        }
    }

    pub(crate) fn matched_fixed(&self) -> usize {
        if self.value.is_none() || matches!(self.column.data, ColumnValues::Str(_)) {
            0
        } else {
            self.matched
        }
    }

    /// The write, funded on `budget`: the matched rows in one exactly sized
    /// buffer, then one copy-on-write scatter of the cell.
    pub(crate) fn execute(self, budget: &mut MemoryBudget) -> Result<Column> {
        use crate::materialization::{AllocLayout, AllocPlan};
        if self.value.is_none() {
            return Ok(self.column.clone());
        }
        let (persistent, scratch) = self.output_and_scratch_bytes();
        let peak = persistent.saturating_add(scratch);
        let max_matched = self.matched_fixed();
        let rows = self.column.len();
        struct ReplaceLayout<'a, F> {
            rep: CellReplacement<'a, F>,
            peak: u128,
            max_matched: usize,
        }
        impl<F: Fn(usize) -> bool> AllocLayout for ReplaceLayout<'_, F> {
            type Output = Column;
            fn exact_bytes(&self) -> Result<u128> {
                Ok(self.peak)
            }
            fn allocate(self, sink: &mut crate::AllocSink<'_, '_>) -> Result<Column> {
                let mut positions = {
                    let mut pos_sink = sink.with_role("replacement positions");
                    pos_sink.vec::<usize>(self.max_matched)?
                };
                let out = self.rep.execute_in(sink, &mut positions)?;
                drop(positions);
                Ok(out)
            }
        }
        let mut plan = AllocPlan::empty();
        let tok = plan.output(ReplaceLayout { rep: self, peak, max_matched })?;
        let mut scope = budget.scope();
        let funded = plan.fund(&mut scope, "replacement values", rows)?;
        let out = funded.alloc(tok)?;
        drop(funded);
        scope.commit();
        Ok(out)
    }

    pub(crate) fn execute_in(
        self,
        sink: &mut crate::AllocSink<'_, '_>,
        positions: &mut crate::materialization::AdmittedVec<usize>,
    ) -> Result<Column> {
        let Some(cell) = self.value else { return Ok(self.column.clone()) };
        if let ColumnValues::Str(src) = &self.column.data {
            let n = self.column.len();
            let cell_valid = cell.validity.is_valid(0);
            let cell_text = match &cell.data {
                ColumnValues::Str(s) if cell_valid => s.get(0),
                _ => "",
            };
            let mut has_missing = false;
            let mut has_present = false;
            for i in 0..n {
                let valid = if (self.hit)(i) { cell_valid } else { self.column.is_valid_in_bounds(i) };
                if valid { has_present = true; } else { has_missing = true; }
            }
            let all_missing = has_missing && !has_present;
            let payload = usize::try_from(self.payload)
                .map_err(|_| crate::materialization::capacity_overflow("replacement string bytes"))?;
            let off_cap = n.checked_add(1)
                .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
            let mut offsets = {
                let mut off_sink = sink.with_role("string offsets");
                let mut v = off_sink.vec::<i64>(off_cap)?;
                v.push_reserved(0);
                v
            };
            let mut data = {
                let mut data_sink = sink.with_role("replacement string bytes");
                data_sink.vec::<u8>(payload)?
            };
            for i in 0..n {
                let (valid, text) = if (self.hit)(i) {
                    (cell_valid, cell_text)
                } else if self.column.is_valid_in_bounds(i) {
                    (true, src.get(i))
                } else {
                    (false, "")
                };
                if valid {
                    let start = data.len();
                    data.resize_within_capacity(start + text.len(), 0);
                    data.as_mut_slice()[start..].copy_from_slice(text.as_bytes());
                }
                let end = i64::try_from(data.len())
                    .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                offsets.push_reserved(end);
            }
            let validity = if all_missing {
                Validity::missing_prefix(n, n)
            } else if has_missing {
                let mut vb = sink.validity(n)?;
                vb.extend((0..n).map(|i| if (self.hit)(i) { cell_valid } else { self.column.is_valid_in_bounds(i) }))?;
                vb.finish()?
            } else {
                Validity::dense()
            };
            let strings = StrBuffer::try_from_buffers(
                sink.buffer(offsets)?,
                sink.buffer(data)?,
                &validity,
            )?;
            return Column::from_str_buffer(strings, validity);
        }
        positions.clear();
        for i in 0..self.column.len() {
            if (self.hit)(i) {
                positions.push_reserved(i);
            }
        }
        let mut out = self.column.clone();
        if let Some(from) = positions.as_slice().iter().copied().min() {
            let staged = out.stage_cell_scatter_in(from, cell.has_missing(), sink)?;
            out.install_fixed_scatter(staged);
            out.scatter_fixed(positions.as_slice(), &cell);
            out.finish_growth();
        }
        positions.clear();
        Ok(out)
    }
}
