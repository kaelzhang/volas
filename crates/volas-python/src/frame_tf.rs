//! Python boundary for live time-frame folding: delegates all forming-bar
//! invariants to `volas_time::FormingBar` and publishes folded coarse rows onto
//! `volas_directive::live::LiveFrame`.

use pyo3::prelude::*;
use volas_core::{DataFrame, IndexKind, MemoryBudget};

use crate::errors::pyerr;
use crate::frame::PyDataFrame;

impl PyDataFrame {
    /// Stage a `FormingBar::follow` transition from `inner`'s current forming row
    /// to `after` (or `empty_next`), returning the updated `FormingBar` before the
    /// caller commits the frame mutation.
    pub(crate) fn stage_tf_follow(
        inner: &volas_directive::live::LiveFrame,
        tfs: &volas_time::FormingBar,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> PyResult<Box<volas_time::FormingBar>> {
        let before = inner
            .frame()
            .height()
            .checked_sub(1)
            .map(|last| inner.data_slice(last, last + 1).map_err(pyerr))
            .transpose()?;
        let mut staged = Box::new(tfs.clone());
        staged
            .follow(before.as_ref(), after, empty_next, budget)
            .map_err(pyerr)?;
        Ok(staged)
    }

    /// Fold incoming fine bars into a time-frame `PyDataFrame` atomically.
    ///
    /// Delegates bar validation, ordering, rollover, and aggregation to
    /// [`volas_time::FormingBar::fold_batch`], then publishes the resulting coarse
    /// rows onto [`volas_directive::live::LiveFrame::append_folded`]. On any error,
    /// both `self.inner` and `self.tf` remain unchanged.
    pub(crate) fn fold_append(&mut self, fine: &DataFrame) -> PyResult<()> {
        self.fold_append_in_budget(fine, &mut MemoryBudget::host_default())
    }

    pub(crate) fn fold_append_in_budget(
        &mut self,
        fine: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> PyResult<()> {
        self.inner.check_data_rows(fine).map_err(pyerr)?;
        let frame = self.inner.frame();
        let target_tz = match frame.index().kind() {
            IndexKind::Datetime(_, tz) => tz.clone(),
            _ => fine.index().tz(),
        };
        let target_index_name = frame.index().name().map(str::to_owned);
        let tf = self.tf.as_deref_mut().expect("fold_append on a plain frame");
        tf.fold_batch_into(
            &mut self.inner,
            fine,
            &target_tz,
            target_index_name.as_deref(),
            budget,
            |inner, name, value| inner.check_history_integer(name, value),
            |inner, rows, replaces_forming, b| {
                if rows.height() > 0 {
                    inner.append_folded_in(rows, replaces_forming, b).map_err(pyerr)?;
                }
                Ok(())
            },
            pyerr,
        )
    }
}

#[cfg(test)]
mod tests;
