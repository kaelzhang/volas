//! `Series` structural ops (sort, head/tail, unique, value_counts, dedup,
//! reset_index, rename, to_frame, monotonicity checks).

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use volas_core::{
    Column, Index, Series,
};

#[allow(unused_imports)]
use crate::*;

#[pymethods]
impl PySeries {

    /// The distinct values in order of first appearance (pandas `unique`), as a
    /// **`Series`** that preserves the dtype and `volas.NA` (a variable-length
    /// column result stays a `Series`, not a numpy array that would collapse a
    /// nullable int/bool to float64 + NaN). One missing slot is kept if
    /// the series has any NA; the result carries a fresh `RangeIndex` (the distinct
    /// values have no row correspondence to the original).
    pub(crate) fn unique(&self) -> PyResult<PySeries> {
        let idx = self.inner.data().unique_indices();
        Ok(PySeries {
            inner: Series::new(
                self.inner.name().map(str::to_owned),
                self.inner.data().take(&idx).map_err(pyerr)?,
                Arc::new(Index::new(None, volas_core::IndexKind::Range { start: 0, len: idx.len() }).map_err(pyerr)?),
            ).map_err(pyerr)?,
        })
    }

    /// Sort by value (pandas `sort_values`), stable; `na_position` places the
    /// missing values `'last'` (default) or `'first'`; the index follows.
    #[pyo3(signature = (ascending = true, na_position = "last"))]
    pub(crate) fn sort_values(&self, ascending: bool, na_position: &str) -> PyResult<PySeries> {
        let perm = self.inner.data().argsort(ascending);
        let perm = match na_position {
            "last" => perm,
            "first" => {
                // argsort sinks NA last; rotate the NA block to the front, both
                // halves keeping their stable order.
                let (mut nas, present): (Vec<usize>, Vec<usize>) =
                    perm.into_iter().partition(|&i| !self.inner.data().is_valid(i));
                nas.extend(present);
                nas
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "sort_values: na_position must be 'first' or 'last', got {other:?}"
                )))
            }
        };
        self.reindexed(&perm)
    }

    /// First `n` rows (pandas `head` = `iloc[:n]`, so a negative `n` drops the
    /// last `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn head(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PySeries> {
        let (a, b) = head_tail_window(n, self.inner.len(), true);
        self.sliced(a, b)
    }

    /// Last `n` rows (pandas `tail` = `iloc[-n:]`, so a negative `n` drops the
    /// first `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn tail(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize) -> PyResult<PySeries> {
        let (a, b) = head_tail_window(n, self.inner.len(), false);
        self.sliced(a, b)
    }

    /// Counts of unique values, most frequent first, indexed by the value
    /// (pandas `value_counts`). Discrete dtypes only: volas has no float index,
    /// so a float series must be rounded / astype'd first. Datetime labels must
    /// be increasing in the requested order.
    #[pyo3(signature = (normalize = false, sort = true, ascending = false, dropna = true))]
    pub(crate) fn value_counts(
        &self,
        normalize: bool,
        sort: bool,
        ascending: bool,
        dropna: bool,
    ) -> PyResult<PySeries> {
        if !dropna {
            // an NA bucket would need an NA index label, which int/str indexes
            // forbid by design (the NA-label guard) — fail loud, not silently drop.
            return Err(PyValueError::new_err(
                "value_counts(dropna=False) is unsupported: a volas index has no                  missing-label slot; count NA separately via isna().sum()",
            ));
        }
        let n = self.inner.len();
        let col = self.inner.data();
        let mut order: Vec<CellKey<'_>> = Vec::new();
        let mut counts: volas_core::SeededHashMap<CellKey<'_>, i64> = Default::default();
        let mut sample: volas_core::SeededHashMap<CellKey<'_>, usize> = Default::default();
        for i in 0..n {
            let Some(key) = cell_key(col, i) else { continue };
            match counts.get_mut(&key) {
                Some(c) => *c += 1,
                None => {
                    counts.insert(key, 1);
                    sample.insert(key, i);
                    order.push(key);
                }
            }
        }
        // most frequent first (or ascending); ties keep first-appearance order.
        if sort {
            if ascending {
                order.sort_by_key(|k| counts[k]);
            } else {
                order.sort_by_key(|k| std::cmp::Reverse(counts[k]));
            }
        }
        let positions: Vec<usize> = order.iter().map(|k| sample[k]).collect();
        let labels = col.take(&positions).map_err(pyerr)?;
        let index = match labels.view() {
            ColumnView::I64(v, _) => Index::new(None, volas_core::IndexKind::Int64(v.to_vec().into())).map_err(pyerr)?,
            ColumnView::I32(v, _) => Index::new(None, volas_core::IndexKind::Int64(v.iter().map(|&x| x as i64).collect())).map_err(pyerr)?,
            ColumnView::Bool(v, _) => Index::new(None, volas_core::IndexKind::Int64(v.iter().map(|&b| b as i64).collect())).map_err(pyerr)?,
            ColumnView::Str(v, _) => Index::new(None, volas_core::IndexKind::Str(v.clone())).map_err(pyerr)?,
            // the labels are the column's values: instants in the zone of a datetime
            // column, never the zone of this series' own row index
            ColumnView::Datetime(v) => {
                // Counting already removed duplicates and NaT. Only the
                // requested output order can violate the DatetimeIndex contract.
                Index::new(None, volas_core::IndexKind::Datetime(v.to_vec().into(), volas_core::Tz::DATETIME_COLUMN))
                    .map_err(|_| PyTypeError::new_err(
                        concat!(
                            "datetime value_counts requires increasing timestamp labels. ",
                            "Use Series.value_counts(sort=False) when distinct timestamps first appear in time order.",
                        ),
                    ))?
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "value_counts needs discrete labels; volas has no float index — \
                     round or astype the series first",
                ))
            }
        };
        let data = if normalize {
            let total: i64 = counts.values().sum();
            Column::f64(order.iter().map(|k| counts[k] as f64 / total as f64).collect())
        } else {
            Column::i64(order.iter().map(|k| counts[k]).collect())
        };
        Ok(PySeries { inner: Series::new(None, data, Arc::new(index)).map_err(pyerr)? })
    }

    /// The most frequent value(s), ascending, on a fresh RangeIndex (pandas `mode`).
    pub(crate) fn mode(&self) -> PyResult<PySeries> {
        let col = self.inner.data();
        let mut positions = mode_positions(col);
        positions.sort_unstable();
        // ascending by value (the tied values are distinct, so the order is total)
        let tied = col.take(&positions).map_err(pyerr)?;
        let data = tied.take(&tied.argsort(true)).map_err(pyerr)?;
        let h = positions.len();
        Ok(PySeries { inner: Series::new(self.inner.name().map(str::to_owned), data, Arc::new(Index::new(None, volas_core::IndexKind::Range { start: 0, len: h }).map_err(pyerr)?)).map_err(pyerr)? })
    }

    /// The `n` largest values, descending (pandas `nlargest`).
    pub(crate) fn nlargest(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: i64) -> PyResult<PySeries> {
        let n = non_negative("n", n)?;
        self.extreme_rows(n, false)
    }

    /// The `n` smallest values, ascending (pandas `nsmallest`).
    pub(crate) fn nsmallest(&self, #[pyo3(from_py_with = crate::convert::extract_integer)] n: i64) -> PyResult<PySeries> {
        let n = non_negative("n", n)?;
        self.extreme_rows(n, true)
    }

    /// Drop duplicate values, keeping the `keep` occurrence (`'first'` |
    /// `'last'`; pandas `drop_duplicates`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn drop_duplicates(&self, keep: &str) -> PyResult<PySeries> {
        let dup = duplicated_mask_keep(self.inner.data(), keep)?;
        let positions: Vec<usize> = (0..self.inner.len()).filter(|&i| !dup[i]).collect();
        let index = Arc::new(self.inner.index().take(&positions).map_err(pyerr)?);
        let data = self.inner.data().take(&positions).map_err(pyerr)?;
        Ok(PySeries { inner: Series::new(self.inner.name().map(str::to_owned), data, index).map_err(pyerr)? })
    }

    /// True for each duplicate occurrence other than the `keep` one (`'first'` |
    /// `'last'`; pandas `duplicated`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn duplicated(&self, keep: &str) -> PyResult<PySeries> {
        bool_series(&self.inner, duplicated_mask_keep(self.inner.data(), keep)?)
    }

    /// Whether the values are monotonically non-decreasing, NA-free (pandas).
    #[getter]
    pub(crate) fn is_monotonic_increasing(&self) -> bool {
        self.inner.data().is_monotonic(true)
    }

    /// Whether the values are monotonically non-increasing, NA-free (pandas).
    #[getter]
    pub(crate) fn is_monotonic_decreasing(&self) -> bool {
        self.inner.data().is_monotonic(false)
    }

    /// Whether every value is distinct (pandas `is_unique`); NA cells count as
    /// one shared "missing" value.
    #[getter]
    pub(crate) fn is_unique(&self) -> bool {
        !duplicated_mask_keep(self.inner.data(), "first")
            .expect("'first' is valid")
            .iter()
            .any(|&d| d)
    }

    /// Restore a RangeIndex. `drop=True` returns a Series; otherwise (pandas)
    /// the old index becomes an `'index'` column of a 2-column DataFrame.
    #[pyo3(signature = (drop = false))]
    pub(crate) fn reset_index(&self, py: Python<'_>, drop: bool) -> PyResult<Py<PyAny>> {
        let h = self.inner.len();
        if drop {
            let s = PySeries {
                inner: Series::new(
                    self.inner.name().map(str::to_owned),
                    self.inner.data().clone(),
                    Arc::new(Index::new(None, volas_core::IndexKind::Range { start: 0, len: h }).map_err(pyerr)?),
                ).map_err(pyerr)?,
            };
            return Ok(Py::new(py, s)?.into_any());
        }
        let label = self.inner.index().name().unwrap_or("index").to_string();
        let vname = self.inner.name().map(str::to_owned).unwrap_or_else(|| "0".to_string());
        let df = volas_core::DataFrame::new(
            vec![label, vname],
            vec![self.inner.index().to_column().map_err(pyerr)?, self.inner.data().clone()],
            Some(Index::new(None, volas_core::IndexKind::Range { start: 0, len: h }).map_err(pyerr)?),
        )
        .map_err(pyerr)?;
        // the index label and the value name are two data columns: one directive
        // identity each, enforced by `PyDataFrame::plain`
        Ok(Py::new(py, PyDataFrame::plain(df)?)?.into_any())
    }

    /// Sort by index labels (pandas `sort_index`).
    #[pyo3(signature = (ascending = true))]
    pub(crate) fn sort_index(&self, ascending: bool) -> PyResult<PySeries> {
        let perm = self.inner.index().argsort(ascending).map_err(pyerr)?;
        let index = Arc::new(self.inner.index().take(&perm).map_err(pyerr)?);
        let data = self.inner.data().take(&perm).map_err(pyerr)?;
        Ok(PySeries { inner: Series::new(self.inner.name().map(str::to_owned), data, index).map_err(pyerr)? })
    }

    /// A copy with a new name (pandas scalar `rename`).
    #[pyo3(signature = (name = None))]
    pub(crate) fn rename(&self, name: Option<String>) -> PyResult<PySeries> {
        Ok(PySeries {
            inner: self.inner.with_name(name),
        })
    }

    /// An independent copy (pandas `copy`; columns are copy-on-write).
    pub(crate) fn copy(&self) -> PyResult<PySeries> {
        Ok(PySeries { inner: self.inner.clone() })
    }

    /// This series as a 1-column DataFrame (pandas `to_frame`).
    #[pyo3(signature = (name = None))]
    pub(crate) fn to_frame(&self, name: Option<String>) -> PyResult<PyDataFrame> {
        let col_name = name
            .or_else(|| self.inner.name().map(str::to_owned))
            .unwrap_or_else(|| "0".to_string());
        let df = volas_core::DataFrame::new(
            vec![col_name],
            vec![self.inner.data().clone()],
            Some(self.inner.index().as_ref().clone()),
        )
        .map_err(pyerr)?;
        PyDataFrame::plain(df)
    }
}

impl PySeries {
    /// Derive exactly the returned rows; rows after the cutoff have no index constraint.
    fn extreme_rows(&self, n: usize, ascending: bool) -> PyResult<PySeries> {
        let positions = self.inner.data().top_positions(n, ascending).map_err(pyerr)?;
        self.reindexed(&positions)
    }
}

/// First-appearance row positions of every tied mode in `col` (zero-copy keys).
pub(crate) fn mode_positions(col: &Column) -> Vec<usize> {
    let mut counts: volas_core::SeededHashMap<CellKey<'_>, (usize, usize)> = Default::default();
    let mut top = 0usize;
    for i in 0..col.len() {
        let Some(key) = cell_key(col, i) else { continue };
        let entry = counts.entry(key).or_insert((0, i));
        entry.0 += 1;
        top = top.max(entry.0);
    }
    counts
        .into_values()
        .filter_map(|(c, pos)| (c == top).then_some(pos))
        .collect()
}

/// Row index of the smallest-value mode in `col`, or `None` when all cells are missing.
pub(crate) fn first_mode_row(col: &Column) -> Option<usize> {
    let positions = mode_positions(col);
    positions.into_iter().min_by(|&a, &b| cmp_present_cells(col, a, b))
}

fn cmp_present_cells(col: &Column, a: usize, b: usize) -> std::cmp::Ordering {
    match col.view() {
        ColumnView::F64(v) => v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal),
        ColumnView::F32(v) => v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal),
        ColumnView::I64(v, _) => v[a].cmp(&v[b]),
        ColumnView::I32(v, _) => v[a].cmp(&v[b]),
        ColumnView::Bool(v, _) => v[a].cmp(&v[b]),
        ColumnView::Str(v, _) => v.get(a).cmp(v.get(b)),
        ColumnView::Datetime(v) => v[a].cmp(&v[b]),
    }
}
