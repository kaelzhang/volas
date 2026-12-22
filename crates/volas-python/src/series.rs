//! The `volas.Series` pyclass and its positional `.iloc` accessor.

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
    /// A new Series with the `[start, end)` row slice of both data and index
    /// (backs `head` / `tail`).
    pub(crate) fn sliced(&self, start: usize, end: usize) -> PyResult<PySeries> {
        let mut budget = crate::try_tracked()?;
        crate::series_support::select_series_in(
            &self.inner,
            crate::frame_derive::RowSel::range(start, end),
            &mut budget,
        )
    }

    /// Directional fill (`forward` = ffill, else bfill), dtype-aware over every
    /// dtype (int / bool / str / datetime / float). Shared by `ffill` / `bfill`.
    pub(crate) fn fill_dir(&self, forward: bool) -> PyResult<PySeries> {
        let budget = crate::try_tracked()?;
        col_to_series(
            &self.inner,
            self.inner
                .data()
                .unary_funded(
                    volas_core::UnaryOp::FillDir { forward },
                    &budget,
                )
                .map_err(pyerr)?,
        )
    }
}
