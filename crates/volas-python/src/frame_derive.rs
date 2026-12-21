//! Extract Python row selectors and pass visible coordinates to Directive.

use pyo3::prelude::*;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryHold, MemoryReservation};
use volas_core::index::RowStride;
use volas_directive::live::RowSelection;

use crate::errors::{pyerr, service_pyerr};
use crate::frame::{Fresh, PyDataFrame};

/// Exact-capacity `Vec<T>` paired with its AR7 [`MemoryHold`].
///
/// Field order is load-bearing (AR7 §5.2): `data` drops strictly BEFORE `_hold` refunds.
#[derive(Debug)]
pub(crate) struct HeldVec<T> {
    data: Vec<T>,
    _hold: MemoryHold,
}

impl<T> HeldVec<T> {
    #[inline]
    pub(crate) fn try_from_reservation(
        data: Vec<T>,
        res: MemoryReservation,
    ) -> volas_core::Result<Self> {
        let hold = match res.into_hold() {
            Ok(hold) => hold,
            Err(e) => {
                drop(data);
                return Err(e);
            }
        };
        Ok(Self { data, _hold: hold })
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        self.data.as_slice()
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_mut_slice()
    }

    #[inline]
    pub(crate) fn into_parts(self) -> (Vec<T>, MemoryHold) {
        (self.data, self._hold)
    }
}

impl<T> std::ops::Deref for HeldVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.data.as_slice()
    }
}

/// A selection of the visible rows, by position.
pub(crate) enum RowSel {
    Contiguous(std::ops::Range<usize>),
    /// A regularly spaced selection in traversal order.
    Stride(RowStride),
    /// The rows at these positions, in this order, charged to the caller's budget until drop.
    Positions(HeldVec<usize>),
}

/// Materialize `stride` into a funded position buffer charged to `budget` until drop.
pub(crate) fn stride_positions(
    stride: RowStride, role: &'static str, budget: &mut MemoryBudget,
) -> PyResult<HeldVec<usize>> {
    let (first, count, step) = stride.parts();
    if step == 0 {
        return Err(pyerr(volas_core::VolasError::Value("row stride cannot be zero".into())));
    }
    let last = first as i128 + step as i128 * count.saturating_sub(1) as i128;
    if count > 0 && usize::try_from(last).is_err() {
        return Err(pyerr(volas_core::VolasError::Index("row stride is out of bounds".into())));
    }
    let mut res = budget.try_reserve(0, role).map_err(pyerr)?;
    let mut out = try_alloc_exact_vec::<usize>(count, &mut res, role).map_err(pyerr)?;
    for idx in 0..count {
        let pos = first.wrapping_add_signed(step.wrapping_mul(idx as isize));
        out.push(pos);
    }
    HeldVec::try_from_reservation(out, res).map_err(pyerr)
}

impl RowSel {
    /// The rows `[start, end)`.
    pub(crate) fn range(start: usize, end: usize) -> Self {
        Self::Contiguous(start..end)
    }

    pub(crate) fn checked_positions(self, budget: &mut MemoryBudget) -> PyResult<HeldVec<usize>> {
        match self {
            Self::Positions(p) => Ok(p),
            Self::Contiguous(range) => {
                let mut res = budget.try_reserve(0, "selected row positions").map_err(pyerr)?;
                let mut out = try_alloc_exact_vec::<usize>(range.len(), &mut res, "selected row positions")
                    .map_err(pyerr)?;
                out.extend(range);
                HeldVec::try_from_reservation(out, res).map_err(pyerr)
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
