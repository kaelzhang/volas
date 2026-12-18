//! Extract Python row selectors and pass visible coordinates to Directive.

use pyo3::prelude::*;
use volas_core::index::RowStride;
use volas_core::MemoryBudget;
use volas_directive::live::RowSelection;

use crate::errors::{pyerr, service_pyerr};
use crate::frame::{Fresh, PyDataFrame};

/// A selection of the visible rows, by position.
pub(crate) enum RowSel {
    Contiguous(std::ops::Range<usize>),
    /// A regularly spaced selection in traversal order.
    Stride(RowStride),
    /// The rows at these positions, in this order.
    Positions(Vec<usize>),
}

impl RowSel {
    /// The rows `[start, end)`.
    pub(crate) fn range(start: usize, end: usize) -> Self {
        Self::Contiguous(start..end)
    }

    /// The positions these rows are, in order.
    pub(crate) fn positions(self) -> PyResult<Vec<usize>> {
        match self {
            RowSel::Contiguous(range) => RowStride::new(range.start, range.len(), 1).positions().map_err(pyerr),
            RowSel::Stride(stride) => stride.positions().map_err(pyerr),
            RowSel::Positions(p) => Ok(p),
        }
    }

    pub(crate) fn checked_positions(self, budget: &MemoryBudget) -> PyResult<Vec<usize>> {
        match self {
            Self::Positions(p) => Ok(p),
            Self::Contiguous(range) => {
                let ws = budget.workspace("selected row positions");
                let mut out = ws.vec(range.len()).map_err(pyerr)?;
                for pos in range {
                    out.try_push(pos, &ws).map_err(pyerr)?;
                }
                Ok(out.into_parts().0)
            }
            Self::Stride(stride) => {
                let (_, count, _) = stride.parts();
                let ws = budget.workspace("selected row positions");
                let mut out = ws.vec(count).map_err(pyerr)?;
                for pos in stride.positions().map_err(pyerr)? {
                    out.try_push(pos, &ws).map_err(pyerr)?;
                }
                Ok(out.into_parts().0)
            }
        }
    }

    pub(crate) fn selection(&self) -> RowSelection<'_> {
        match self {
            RowSel::Contiguous(range) => RowSelection::Contiguous(range.clone()),
            RowSel::Stride(stride) => RowSelection::Strided(*stride),
            RowSel::Positions(p) => RowSelection::Positions(p),
        }
    }
}

impl PyDataFrame {
    pub(crate) fn derive_rows(&self, view: &Fresh, sel: &RowSel) -> PyResult<PyDataFrame> {
        self.derive_rows_in(view, sel, &mut MemoryBudget::host_default())
    }

    pub(crate) fn derive_rows_in(
        &self, view: &Fresh, sel: &RowSel, budget: &mut MemoryBudget,
    ) -> PyResult<PyDataFrame> {
        let mut scope = budget.scope();
        if let RowSel::Positions(positions) = sel {
            crate::frame_index::fund_positions(positions, "selected row positions", &mut scope)?;
        }
        scope.mark_transient();
        let result = view.physical().select_rows(sel.selection(), &mut scope).map_err(service_pyerr)?;
        scope.commit();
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
