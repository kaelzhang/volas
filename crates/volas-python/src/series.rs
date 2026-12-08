//! The `volas.Series` pyclass and its positional `.iloc` accessor.

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use volas_core::{Column, Series};

#[allow(unused_imports)]
use crate::*;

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

pub(crate) fn validate_quantile(q: f64) -> PyResult<()> {
    if !(0.0..=1.0).contains(&q) {
        return Err(PyValueError::new_err("quantile: q must be in [0, 1]"));
    }
    Ok(())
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
            ).map_err(pyerr)?,
        })
    }

    /// A new Series with the `[start, end)` row slice of both data and index
    /// (backs `head` / `tail`).
    pub(crate) fn sliced(&self, start: usize, end: usize) -> PyResult<PySeries> {
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                self.inner.data().slice(start, end).map_err(pyerr)?,
                Arc::new(self.inner.index().slice(start, end)),
            ).map_err(pyerr)?,
        })
    }

    /// Directional fill (`forward` = ffill, else bfill), dtype-aware over every
    /// dtype (int / bool / str / datetime / float). Shared by `ffill` / `bfill`.
    pub(crate) fn fill_dir(&self, forward: bool) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().fill_dir(forward).map_err(pyerr)?)
    }
}

pub(crate) use volas_core::CellKey;

pub(crate) fn cell_key(col: &Column, row: usize) -> Option<CellKey<'_>> {
    col.cell_key(row)
}

fn mark_duplicates_typed<K: Eq + std::hash::Hash + Copy>(
    n: usize,
    last: bool,
    key_at: impl Fn(usize) -> K,
) -> PyResult<Vec<bool>> {
    let mut out = if last {
        volas_core::repeat_rows(false, n, "duplicate flags").map_err(pyerr)?
    } else {
        volas_core::reserve_rows(n, "duplicate flags").map_err(pyerr)?
    };
    let out_bytes = out.capacity() as u128;
    let budget = volas_core::MemoryBudget::host_default();
    let mut seen: volas_core::SeededHashSet<K> = Default::default();
    if last {
        for i in (0..n).rev() {
            let k = key_at(i);
            if seen.contains(&k) {
                out[i] = true;
            } else {
                if seen.len() == seen.capacity() {
                    volas_core::grow_hashset_with_base(&budget, out_bytes, &mut seen, n, "duplicate value set")
                        .map_err(pyerr)?;
                }
                seen.insert(k);
            }
        }
    } else {
        for i in 0..n {
            let k = key_at(i);
            if seen.contains(&k) {
                out.push(true);
            } else {
                if seen.len() == seen.capacity() {
                    volas_core::grow_hashset_with_base(&budget, out_bytes, &mut seen, n, "duplicate value set")
                        .map_err(pyerr)?;
                }
                seen.insert(k);
                out.push(false);
            }
        }
    }
    Ok(out)
}

/// Duplicate mask honoring `keep`: with `'first'`, later occurrences are True;
/// with `'last'`, earlier ones are. NA cells share one "missing" identity.
pub(crate) fn duplicated_mask_keep(col: &Column, keep: &str) -> PyResult<Vec<bool>> {
    let last = match keep {
        "first" => false,
        "last" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "keep must be 'first' or 'last', got {other:?}"
            )))
        }
    };
    let n = col.len();
    match col.view() {
        ColumnView::I32(v, val) => mark_duplicates_typed(n, last, |i| {
            val.is_valid(i).then_some(v[i])
        }),
        ColumnView::I64(v, val) => mark_duplicates_typed(n, last, |i| {
            val.is_valid(i).then_some(v[i])
        }),
        ColumnView::Bool(v, val) => mark_duplicates_typed(n, last, |i| {
            val.is_valid(i).then_some(v[i])
        }),
        ColumnView::Datetime(v, val) => mark_duplicates_typed(n, last, |i| {
            val.is_valid(i).then(|| v[i])
        }),
        ColumnView::Str(v, val) => mark_duplicates_typed(n, last, |i| {
            val.is_valid(i).then(|| v.get(i))
        }),
        _ => mark_duplicates_typed(n, last, |i| cell_key(col, i)),
    }
}

/// Whether every value in `col` is distinct (stopping on the first duplicate).
pub(crate) fn is_unique_column(col: &Column) -> PyResult<bool> {
    let n = col.len();
    let mut seen: volas_core::SeededHashSet<Option<CellKey<'_>>> = Default::default();
    let budget = volas_core::MemoryBudget::host_default();
    for i in 0..n {
        let key = cell_key(col, i);
        if seen.contains(&key) {
            return Ok(false);
        }
        if seen.len() == seen.capacity() {
            volas_core::grow_hashset_in_budget(&budget, &mut seen, n, "unique value set")
                .map_err(pyerr)?;
        }
        seen.insert(key);
    }
    Ok(true)
}
