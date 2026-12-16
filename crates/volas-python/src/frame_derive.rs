//! The binding's projection of live-frame derivations: maps a Python selection
//! onto the visible rows of the physical [`LiveFrame`], delegating continuation
//! and data-only derivations to `LiveFrame`, and keeps a frame's [`FormingBar`]
//! where the result is still a time-frame frame of the same bars.

use pyo3::prelude::*;
use volas_core::index::{RowSelection, RowStride};
use volas_core::{DataFrame, MemoryBudget, MemoryReservation};
use volas_directive::live::{Derivation, LiveFrame, TfDerivation};
use volas_time::FormingBar;

use crate::errors::pyerr;
use crate::frame::{visible_frame_in, Fresh, PyDataFrame};

/// A selection of the visible rows, by position.
pub(crate) enum RowSel {
    /// A regularly spaced selection in traversal order.
    Stride(RowStride),
    /// The rows at these positions, in this order.
    Positions(Vec<usize>),
}

impl RowSel {
    /// The rows `[start, end)`.
    pub(crate) fn range(start: usize, end: usize) -> Self {
        Self::Stride(RowStride::new(start, end.saturating_sub(start), 1))
    }

    /// The positions these rows are, in order.
    pub(crate) fn positions(self) -> PyResult<Vec<usize>> {
        match self {
            RowSel::Stride(stride) => stride.positions().map_err(pyerr),
            RowSel::Positions(p) => Ok(p),
        }
    }

    pub(crate) fn checked_positions(self, budget: &MemoryBudget) -> PyResult<Vec<usize>> {
        if let Self::Stride(stride) = &self {
            let (_, count, _) = stride.parts();
            budget.check_transient(count, count as u128 * size_of::<usize>() as u128, "selected row positions")
                .map_err(pyerr)?;
        }
        self.positions()
    }

    pub(crate) fn selection(&self) -> RowSelection<'_> {
        match self {
            RowSel::Stride(stride) => RowSelection::Stride(*stride),
            RowSel::Positions(p) => RowSelection::Positions(p),
        }
    }
}

impl Fresh<'_> {
    /// The visible rows `[a, b)` as the contiguous selection of the physical live frame
    /// (its hidden margin, if any, serving as the lead — always [`Derivation::Continue`]).
    pub(crate) fn contiguous_in(
        &self,
        a: usize,
        b: usize,
        budget: &mut MemoryBudget,
    ) -> PyResult<LiveFrame> {
        let (start, len) = self.range();
        let (a, b) = (a.min(len), b.max(a).min(len));
        self.physical()
            .slice_rows(start + a, start + b, budget)
            .map_err(pyerr)
    }

    /// Derive the visible rows from this fresh view under `mode`, charging
    /// continuation allocations to `budget`:
    /// - [`Derivation::Continue`]: contiguous continuation of the visible rows (retains
    ///   source origin, cached columns, checkpoints, and lead from the physical frame).
    /// - [`Derivation::NewSeries`]: data columns only of the visible rows starting a new
    ///   series (`origin = 0`, fresh stale cause, no cached columns, no lead).
    pub(crate) fn derive_data_in(
        &self,
        mode: Derivation,
        budget: &mut MemoryBudget,
    ) -> PyResult<LiveFrame> {
        let (start, len) = self.range();
        match mode {
            Derivation::Continue => self
                .physical()
                .slice_rows(start, start + len, budget)
                .map_err(pyerr),
            Derivation::NewSeries => {
                let data = self.data_columns_in(budget)?.into_owned();
                LiveFrame::new(data).map_err(pyerr)
            }
        }
    }


    /// The data columns over the visible rows, borrowing an unchanged whole frame.
    pub(crate) fn data_columns_in(&self, budget: &mut MemoryBudget) -> PyResult<std::borrow::Cow<'_, DataFrame>> {
        let live = self.physical();
        let frame = live.frame();
        let (start, len) = self.range();
        if !live.has_computed() {
            return visible_frame_in(frame, (start, len), budget);
        }
        let mut scope = budget.scope();
        let names = frame.names().iter().filter(|name| !live.is_computed(name));
        let count = names.clone().count();
        let bytes = names.clone().map(|name| name.len() as u128 + size_of::<String>() as u128).sum();
        scope.charge_persistent(count, bytes, "data projection names").map_err(pyerr)?;
        scope.mark_transient();
        let mut kept = volas_core::reserve_rows(count, "data projection names").map_err(pyerr)?;
        kept.extend(names.cloned());
        let result = frame.project_in_budget(&kept, start, start + len, &mut scope).map_err(pyerr)?;
        drop(kept);
        scope.commit();
        Ok(std::borrow::Cow::Owned(result))
    }
}

impl PyDataFrame {
    /// Finalize a derived `PyDataFrame` from a pure tabular `DataFrame` (new series),
    /// using the caller's `MemoryBudget`.
    pub(crate) fn derive_new_series_in(
        &self,
        df: DataFrame,
        tf_rule: TfDerivation<'_>,
        credit: Option<MemoryReservation>,
        budget: &mut MemoryBudget,
    ) -> PyResult<PyDataFrame> {
        let live = LiveFrame::from_projected_in(df, credit, budget).map_err(pyerr)?;
        Self::derive_frame_in(live, Derivation::NewSeries, self.tf.as_deref(), tf_rule, budget)
    }

    /// Adopt an already-accounted structural result before releasing its live buffers.
    pub(crate) fn derive_transformed_in(
        &self, tf_rule: TfDerivation<'_>, budget: &mut MemoryBudget,
        transform: impl FnOnce(&mut MemoryBudget) -> PyResult<DataFrame>,
    ) -> PyResult<PyDataFrame> {
        let (frame, credit) = budget.transient(|scope| -> PyResult<_> {
            let frame = transform(scope)?;
            let output = DataFrame::allocated_storage_bytes_in_budget(
                frame.columns().iter(), Some(frame.index()), scope,
            ).map_err(pyerr)?;
            let bytes = scope.added_bytes().min(output);
            let credit = MemoryReservation::hold_plan_bytes(scope, bytes, "derived frame storage")
                .map_err(pyerr)?;
            Ok((frame, credit))
        })?;
        self.derive_new_series_in(frame, tf_rule, Some(credit), budget)
    }

    /// THE single binding owner that finalizes a derived `PyDataFrame`:
    /// every derivation declares `mode` ([`Derivation::Continue`] vs
    /// [`Derivation::NewSeries`]) and how `FormingBar` transitions (`tf_rule`). A
    /// `NewSeries` derivation never leaks a non-zero `origin`, cached directives, lead
    /// history, or `stale_by_write`; schema directive-identity uniqueness is enforced
    /// once here and any bounded window wrapper is dropped.
    pub(crate) fn derive_frame_in(
        inner: LiveFrame,
        mode: Derivation,
        source_tf: Option<&FormingBar>,
        tf_rule: TfDerivation<'_>,
        budget: &mut MemoryBudget,
    ) -> PyResult<PyDataFrame> {
        if mode == Derivation::NewSeries {
            debug_assert!(
                inner.origin() == 0
                    && !inner.has_computed()
                    && inner.lead_rows() == 0
                    && !inner.is_stale_by_write(),
                "NewSeries derivation must start from origin 0 without continuation",
            );
        }
        let tf = tf_rule
            .apply(source_tf, &inner, budget)
            .map_err(pyerr)?;
        Ok(Self::from_parts(inner, tf))
    }

    /// The visible rows `sel` selects as a derived frame: a contiguous selection
    /// continues the cached columns ([`Derivation::Continue`]), any other starts a new
    /// series ([`Derivation::NewSeries`]); a time-frame frame's model is kept where the
    /// result is still one of its bars.
    pub(crate) fn derive_rows(&self, view: &Fresh, sel: &RowSel) -> PyResult<PyDataFrame> {
        self.derive_rows_in(view, sel, &mut MemoryBudget::host_default())
    }

    pub(crate) fn derive_rows_in(
        &self,
        view: &Fresh,
        sel: &RowSel,
        budget: &mut MemoryBudget,
    ) -> PyResult<PyDataFrame> {
        let selection = sel.selection();
        let range = selection.contiguous_range();
        let mut scope = budget.scope();
        if let RowSel::Positions(positions) = sel {
            crate::frame_index::fund_positions(positions, "selected row positions", &mut scope)?;
        }
        scope.mark_transient();
        let (inner, mode) = match (range, selection) {
            (Some((a, b)), _) => (view.contiguous_in(a, b, &mut scope)?, Derivation::Continue),
            (None, RowSelection::Stride(stride)) => {
                let (first, len, step) = stride.parts();
                let physical = RowStride::new(view.range().0 + first, len, step);
                let inner = gather_live_in(&mut scope, |budget| {
                    view.physical().take_data_stride_in_budget(physical, budget)
                })?;
                (inner, Derivation::NewSeries)
            }
            (None, RowSelection::Positions(positions)) => {
                let start = view.range().0;
                let inner = if start == 0 {
                    gather_live_in(&mut scope, |budget| view.physical().take_data_in_budget(positions, budget))?
                } else {
                    scope.charge_persistent(
                        positions.len(), positions.len() as u128 * size_of::<usize>() as u128,
                        "derived row positions",
                    ).map_err(pyerr)?;
                    scope.mark_transient();
                    let mut physical = volas_core::reserve_rows(positions.len(), "derived row positions")
                        .map_err(pyerr)?;
                    physical.extend(positions.iter().map(|&i| start + i));
                    gather_live_in(&mut scope, |budget| view.physical().take_data_in_budget(&physical, budget))?
                };
                (inner, Derivation::NewSeries)
            }
        };
        let ends_forming = range.is_some_and(|(a, b)| b > a && b == view.rows());
        let tf_rule = if ends_forming { TfDerivation::Keep } else { TfDerivation::Relabel };
        let result = Self::derive_frame_in(inner, mode, self.tf.as_deref(), tf_rule, &mut scope)?;
        scope.commit();
        Ok(result)
    }
}

/// Transfer the Core gather's settled census to the Python result on the same ledger.
fn gather_live_in(
    budget: &mut MemoryBudget,
    gather: impl FnOnce(&mut MemoryBudget) -> volas_core::Result<DataFrame>,
) -> PyResult<LiveFrame> {
    budget.transient(|scope| {
        let frame = gather(scope).map_err(pyerr)?;
        let bytes = scope.added_bytes();
        let credit = MemoryReservation::hold_plan_bytes(scope, bytes, "gathered frame bytes").map_err(pyerr)?;
        LiveFrame::from_projected_in(frame, Some(credit), scope).map_err(pyerr)
    })
}

/// The error of a 2-D selection of rows that are not contiguous naming cached column
/// `name`: such a selection is a new series, which does not carry it.
pub(crate) fn uncarried_cached(name: &str) -> PyErr {
    crate::errors::key_err(format!(
        "'{name}' is a cached directive column: a selection of rows that are not contiguous is \
         a new series, which does not carry it. Read its values as a Series — \
         df.loc[rows, '{name}'] — or compute it on the selected frame."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_sel_positions_moves_without_copy() {
        let positions: Vec<usize> = (0..4096).collect();
        let ptr = positions.as_ptr();
        let sel = RowSel::Positions(positions);
        let (out, _, bytes) = crate::entry_budget::measure(|| sel.positions().unwrap());
        assert_eq!(out.len(), 4096);
        assert_eq!(out.as_ptr(), ptr, "RowSel::positions copied instead of moving");
        assert_eq!(bytes, 0, "RowSel::positions allocated {bytes} bytes on move");
    }
}
