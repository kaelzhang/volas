//! Extract Python row selectors and pass visible coordinates to Directive.

use pyo3::prelude::*;
use volas_core::index::RowStride;
use volas_core::{AdmittedVec, MemoryBudget};
use volas_directive::live::RowSelection;

use crate::errors::{pyerr, service_pyerr};
use crate::frame::{Fresh, PyDataFrame};

/// A selection of the visible rows, by position.
pub(crate) enum RowSel {
    Contiguous(std::ops::Range<usize>),
    /// A regularly spaced selection in traversal order.
    Stride(RowStride),
    /// The rows at these positions, in this order, charged to the caller's budget until drop.
    Positions(AdmittedVec<usize>),
}

/// Materialize `stride` into an admitted position buffer charged to `budget` until drop.
pub(crate) fn stride_positions(
    stride: RowStride, role: &'static str, budget: &mut MemoryBudget,
) -> PyResult<AdmittedVec<usize>> {
    let (first, count, step) = stride.parts();
    if step == 0 {
        return Err(pyerr(volas_core::VolasError::Value("row stride cannot be zero".into())));
    }
    let last = first as i128 + step as i128 * count.saturating_sub(1) as i128;
    if count > 0 && usize::try_from(last).is_err() {
        return Err(pyerr(volas_core::VolasError::Index("row stride is out of bounds".into())));
    }
    let mut scope = budget.scope();
    let out = {
        let mut sink = scope.sink(role);
        let mut out = sink.vec(count).map_err(pyerr)?;
        for idx in 0..count {
            let pos = first.wrapping_add_signed(step.wrapping_mul(idx as isize));
            out.try_push(pos, &mut sink).map_err(pyerr)?;
        }
        out
    };
    scope.commit();
    Ok(out)
}

impl RowSel {
    /// The rows `[start, end)`.
    pub(crate) fn range(start: usize, end: usize) -> Self {
        Self::Contiguous(start..end)
    }

    pub(crate) fn checked_positions(self, budget: &mut MemoryBudget) -> PyResult<AdmittedVec<usize>> {
        match self {
            Self::Positions(p) => Ok(p),
            Self::Contiguous(range) => {
                let mut scope = budget.scope();
                let out = {
                    let mut sink = scope.sink("selected row positions");
                    let mut out = sink.vec(range.len()).map_err(pyerr)?;
                    for pos in range {
                        out.try_push(pos, &mut sink).map_err(pyerr)?;
                    }
                    out
                };
                scope.commit();
                Ok(out)
            }
            Self::Stride(stride) => stride_positions(stride, "selected row positions", budget),
        }
    }

    pub(crate) fn selection(&self) -> RowSelection<'_> {
        match self {
            RowSel::Contiguous(range) => RowSelection::Contiguous(range.clone()),
            RowSel::Stride(stride) => RowSelection::Strided(*stride),
            RowSel::Positions(p) => RowSelection::Positions(p.as_slice()),
        }
    }
}

impl PyDataFrame {
    pub(crate) fn derive_rows(&self, view: &Fresh, sel: &RowSel) -> PyResult<PyDataFrame> {
        self.derive_rows_in(view, sel, &mut MemoryBudget::tracked())
    }

    pub(crate) fn derive_rows_in(
        &self, view: &Fresh, sel: &RowSel, budget: &mut MemoryBudget,
    ) -> PyResult<PyDataFrame> {
        let result = view.physical().select_rows(sel.selection(), budget).map_err(service_pyerr)?;
        Ok(Self::from_live(result))
    }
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
