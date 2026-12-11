//! The `volas.Series` pyclass and its positional `.iloc` accessor.

use std::sync::Arc;

use pyo3::prelude::*;
use volas_core::Series;

use crate::errors::pyerr;
use crate::series_support::col_to_series;

/// ``volas.Series`` — a single named, indexed column (usually obtained from
/// ``df['col']`` or a directive like ``df['ma:5']``).
///
/// Supports validity-aware reductions (``mean`` / ``sum`` / ``min`` / ``max`` /
/// ``std`` / ``var`` / ``median``), element-wise arithmetic / comparison /
/// boolean operators (``+ - * /``, ``< <= == != >= >``, ``& | ^ ~``) against a
/// scalar or another equal-length Series, the TA-Lib math transforms
/// (``sin`` / ``sqrt`` / ``ln`` / …), and ``shift`` / ``diff`` / ``fillna`` /
/// ``isna`` / ``notna`` / ``dropna``. Index by position via ``s.iloc[...]`` or
/// label via ``s.loc[...]``; export with ``to_numpy`` / ``to_list``.
///
/// Usage::
///
///     close = df['close']
///     close.mean()            # mean
///     (close - df['open'])    # element-wise difference
///     close.shift(1)          # lag by one bar
///     close.iloc[-1]          # last value
#[pyclass(name = "Series", module = "volas_rs")]
pub struct PySeries {
    pub(crate) inner: Series,
}

impl PySeries {
    /// A new Series whose data and index are gathered by `idx` (backs
    /// `sort_values` and any fancy-index reorder).
    pub(crate) fn reindexed(&self, idx: &[usize]) -> PyResult<PySeries> {
        let index = Arc::new(self.inner.index().take(idx).map_err(pyerr)?);
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                self.inner.data().take(idx).map_err(pyerr)?,
                index,
            )
            .map_err(pyerr)?,
        })
    }

    /// A new Series with the `[start, end)` row slice of both data and index
    /// (backs `head` / `tail`).
    pub(crate) fn sliced(&self, start: usize, end: usize) -> PyResult<PySeries> {
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                self.inner.data().slice(start, end).map_err(pyerr)?,
                Arc::new(self.inner.index().try_slice(start, end).map_err(pyerr)?),
            )
            .map_err(pyerr)?,
        })
    }

    /// Directional fill (`forward` = ffill, else bfill), dtype-aware over every
    /// dtype (int / bool / str / datetime / float). Shared by `ffill` / `bfill`.
    pub(crate) fn fill_dir(&self, forward: bool) -> PyResult<PySeries> {
        col_to_series(
            &self.inner,
            self.inner.data().fill_dir(forward).map_err(pyerr)?,
        )
    }
}
