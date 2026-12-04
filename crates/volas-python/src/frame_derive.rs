//! The binding's projection of the one derivation owner — `volas_core::DataFrame`'s
//! derivations (`volas-core/src/dataframe/derive.rs` states what each keeps). This module
//! only maps a Python selection onto the visible rows of the physical frame, hands it the
//! directive layer's replay of a recursion's carried states ([`Replayer`]), and keeps a
//! frame's wrappers where the result is still a frame of that kind:
//!
//! - a **time-frame** frame's model (its time frame, aggregators and open period) is kept
//!   by a result that is still a time-frame frame of the same bars: a selection ending at
//!   the forming row keeps the open period; any other selection of bars in time order is
//!   the time-frame frame of its rows, its last one the forming bar (the constructor's
//!   seed rule); a projection, a rename and a time-zone change whose bars are still
//!   periods of the frame's grid carry the open period over. Rows out of time order are
//!   rejected; labels that are not periods of the grid give a plain frame.
//! - a **bounded window** is kept by `copy()` / `DataFrame(wf)` alone: a frame derived
//!   from a windowed frame is an unbounded frame of its visible rows (the hidden margin
//!   only serves as the lead of its cached columns).

use std::collections::HashMap;

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use volas_core::index::RowStride;
use volas_core::{DataFrame, Derivation};
use volas_directive::Replayer;

#[allow(unused_imports)]
use crate::*;

/// How a derived frame keeps or updates a time-frame source's [`TfState`].
pub(crate) enum TfDerivation<'a> {
    /// Drop any time-frame state (plain frame result).
    Drop,
    /// Keep the source's time-frame state unchanged (same bars, same open period).
    Keep,
    /// Project the open period onto the derived frame's data columns.
    Project,
    /// Re-seed from the derived rows when they still form a strict `DatetimeIndex`,
    /// else drop.
    Relabel,
    /// Rename the open period's columns and cumulators.
    Rename(&'a HashMap<String, String>),
    /// Re-zone the open period's bars if every bar stays on the target grid.
    Rezone(&'a dyn Fn(&DataFrame) -> volas_core::Result<DataFrame>),
    /// Install a freshly built time-frame state (coarser `cumulate`).
    Replace(Box<TfState>),
}

/// A selection of the visible rows, by position.
pub(crate) enum RowSel {
    /// The rows `[start, end)`.
    Range(usize, usize),
    /// A regularly spaced selection in traversal order.
    Stride(RowStride),
    /// The rows at these positions, in this order.
    Positions(Vec<usize>),
}

impl RowSel {
    /// The rows a boolean `mask` over the visible rows selects.
    pub(crate) fn mask(mask: &[bool]) -> RowSel {
        RowSel::Positions(mask.iter().enumerate().filter_map(|(i, &b)| b.then_some(i)).collect())
    }

    /// The positions these rows are, in order.
    pub(crate) fn positions(&self) -> PyResult<Vec<usize>> {
        match self {
            RowSel::Range(a, b) => RowStride::new(*a, b.saturating_sub(*a), 1).positions().map_err(pyerr),
            RowSel::Stride(stride) => stride.positions().map_err(pyerr),
            RowSel::Positions(p) => Ok(p.clone()),
        }
    }

    /// The contiguous range these rows are, if they are one (in order, at least one row).
    fn range(&self) -> Option<(usize, usize)> {
        match self {
            RowSel::Range(a, b) => Some((*a, (*b).max(*a))),
            RowSel::Stride(stride) => {
                let (first, len, _) = stride.parts();
                (len == 1).then_some((first, first + 1))
            }
            RowSel::Positions(p) => match p.as_slice() {
                [first, ..] if p.windows(2).all(|w| w[1] == w[0] + 1) => Some((*first, first + p.len())),
                _ => None,
            },
        }
    }
}

impl Fresh<'_> {
    /// The visible rows `[a, b)` as the contiguous selection of the physical frame (its
    /// hidden margin, if any, serving as the lead — always [`Derivation::Continue`]).
    pub(crate) fn contiguous(&self, a: usize, b: usize) -> PyResult<DataFrame> {
        let (start, len) = self.range();
        let (a, b) = (a.min(len), b.max(a).min(len));
        self.physical().rows(start + a, start + b, &Replayer).map_err(pyerr)
    }

    /// Derive the visible rows from this fresh view under `mode`:
    /// - [`Derivation::Continue`]: contiguous continuation of the visible rows (retains
    ///   source origin, cached columns, checkpoints, and lead from the physical frame).
    /// - [`Derivation::NewSeries`]: data columns only of the visible rows starting a new
    ///   series (`origin = 0`, fresh stale cause, no cached columns, no lead).
    pub(crate) fn derive_data(&self, mode: Derivation) -> PyResult<DataFrame> {
        let (start, len) = self.range();
        match mode {
            Derivation::Continue => self.physical().rows(start, start + len, &Replayer).map_err(pyerr),
            Derivation::NewSeries => {
                self.physical().derive_data(start, start + len, Derivation::NewSeries).map_err(pyerr)
            }
        }
    }
}

impl PyDataFrame {
    /// THE single binding owner that finalizes a derived `PyDataFrame`:
    /// every derivation declares `mode` ([`Derivation::Continue`] vs
    /// [`Derivation::NewSeries`]) and how `TfState` transitions (`tf_rule`). A
    /// `NewSeries` derivation never leaks a non-zero `origin`, cached directives, lead
    /// history, or `stale_by_write`; schema directive-identity uniqueness is enforced
    /// once here and any bounded window wrapper is dropped.
    pub(crate) fn derive_frame(
        &self,
        inner: DataFrame,
        mode: Derivation,
        tf_rule: TfDerivation<'_>,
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
        Self::validate_schema(&inner)?;
        let tf = match tf_rule {
            TfDerivation::Drop => None,
            TfDerivation::Keep => self.tf.clone(),
            TfDerivation::Project => match &self.tf {
                Some(t) => Some(Box::new(t.projected(&inner)?)),
                None => None,
            },
            TfDerivation::Relabel => match &self.tf {
                Some(t) => t.relabelled(&inner)?.map(Box::new),
                None => None,
            },
            TfDerivation::Rename(mapping) => match &self.tf {
                Some(t) => Some(Box::new(t.renamed(mapping)?)),
                None => None,
            },
            TfDerivation::Rezone(rezone) => match &self.tf {
                Some(t) => t.rezoned(&inner, rezone)?.map(Box::new),
                None => None,
            },
            TfDerivation::Replace(t) => Some(t),
        };
        Ok(PyDataFrame { inner, tf, window: None })
    }

    /// The visible rows `sel` selects as a derived frame (see the module docs): a
    /// contiguous selection continues the cached columns ([`Derivation::Continue`]), any
    /// other starts a new series ([`Derivation::NewSeries`]); a time-frame frame's model
    /// is kept where the result is still one of its bars.
    pub(crate) fn derive_rows(&self, view: &Fresh, sel: &RowSel) -> PyResult<PyDataFrame> {
        let range = sel.range();
        let (inner, mode) = match (range, sel) {
            (Some((a, b)), _) => (view.contiguous(a, b)?, Derivation::Continue),
            (None, RowSel::Stride(stride)) => {
                let (first, len, step) = stride.parts();
                let physical = RowStride::new(view.range().0 + first, len, step);
                (view.physical().take_data_stride(physical).map_err(pyerr)?, Derivation::NewSeries)
            }
            (None, RowSel::Positions(p)) => {
                let start = view.range().0;
                let df = if start == 0 {
                    view.physical().take_data(p)
                } else {
                    let physical: Vec<usize> = p.iter().map(|&i| start + i).collect();
                    view.physical().take_data(&physical)
                }.map_err(pyerr)?;
                (df, Derivation::NewSeries)
            }
            (None, RowSel::Range(..)) => unreachable!("a range is contiguous"), // LCOV_EXCL_LINE
        };
        let ends_forming = range.is_some_and(|(a, b)| b > a && b == view.rows());
        let tf_rule = if ends_forming { TfDerivation::Keep } else { TfDerivation::Relabel };
        self.derive_frame(inner, mode, tf_rule)
    }

    /// The visible rows a boolean `mask` over them selects ([`derive_rows`](Self::derive_rows)).
    pub(crate) fn masked(&self, mask: &[bool]) -> PyResult<PyDataFrame> {
        let view = self.read()?;
        if mask.len() != view.rows() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "boolean mask length {} != frame height {}",
                mask.len(),
                view.rows()
            )));
        }
        self.derive_rows(&view, &RowSel::mask(mask))
    }
}

/// The error of a 2-D selection of rows that are not contiguous naming cached column
/// `name`: such a selection is a new series, which does not carry it.
pub(crate) fn uncarried_cached(name: &str) -> PyErr {
    PyKeyError::new_err(format!(
        "'{name}' is a cached directive column: a selection of rows that are not contiguous is \
         a new series, which does not carry it. Read its values as a Series — \
         df.loc[rows, '{name}'] — or compute it on the selected frame."
    ))
}
