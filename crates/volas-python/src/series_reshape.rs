//! `Series` structural ops (sort, head/tail, unique, value_counts, dedup,
//! reset_index, rename, to_frame, monotonicity checks).

use volas_core::index::SharedIndex;

use pyo3::prelude::*;
use volas_core::budget::try_alloc_exact_vec;
#[cfg(test)]
use volas_core::budget::MemoryBudget;
use volas_core::{
    Column, ColumnView, DType, Index, IndexKind, Series, Tz,
};

use crate::convert::head_tail_window;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::series::PySeries;
use crate::frame_derive::RowSel;
use crate::frame_index::{filtered_rows, fund_positions, index_order_in, top_positions_in};
use crate::series_support::{col_to_series, select_series_in};

#[pymethods]
impl PySeries {
    /// The distinct values in order of first appearance (pandas `unique`), as a
    /// **`Series`** that preserves the dtype and `volas.NA` (a variable-length
    /// column result stays a `Series`, not a numpy array that would collapse a
    /// nullable int/bool to float64 + NaN). One missing slot is kept if
    /// the series has any NA; the result carries a fresh `RangeIndex` (the distinct
    /// values have no row correspondence to the original).
    pub(crate) fn unique(&self, py: Python<'_>) -> PyResult<PySeries> {
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let col = self.inner.data();
            let raw_positions = col.unique_indices_funded(&budget).map_err(pyerr)?;
            let positions = fund_positions(&raw_positions, "unique value positions", &mut budget)?;
            drop(raw_positions);
            let mut res = budget.try_reserve(0, "unique values").map_err(pyerr)?;
            let data = col.gather_funded(positions.as_slice(), &mut res).map_err(pyerr)?;
            drop(res);
            Ok(PySeries {
                inner: Series::from_column(self.inner.name().map(str::to_owned), data).map_err(pyerr)?,
            })
        })
    }

    /// Sort by value (pandas `sort_values`), stable; `na_position` places the
    /// missing values `'last'` (default) or `'first'`; the index follows.
    #[pyo3(signature = (ascending = true, na_position = "last", *, nan_position = "last"))]
    pub(crate) fn sort_values(
        &self,
        py: Python<'_>,
        ascending: bool,
        na_position: &str,
        nan_position: &str,
    ) -> PyResult<PySeries> {
        let options = volas_core::SortOptions {
            ascending,
            na_position: placement("na_position", na_position)?,
            nan_position: placement("nan_position", nan_position)?,
        };
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let raw = self.inner.data().argsort_funded(options, &budget).map_err(pyerr)?;
            let order = fund_positions(&raw, "sort positions", &mut budget)?;
            select_series_in(&self.inner, RowSel::Positions(order), &mut budget)
        })
    }

    /// First `n` rows (pandas `head` = `iloc[:n]`, so a negative `n` drops the
    /// last `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn head(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize,
    ) -> PyResult<PySeries> {
        let (a, b) = head_tail_window(n, self.inner.len(), true);
        self.sliced(a, b)
    }

    /// Last `n` rows (pandas `tail` = `iloc[-n:]`, so a negative `n` drops the
    /// first `-n` rows — Python slicing semantics).
    #[pyo3(signature = (n = 5))]
    pub(crate) fn tail(
        &self,
        #[pyo3(from_py_with = crate::convert::extract_integer)] n: isize,
    ) -> PyResult<PySeries> {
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
        py: Python<'_>,
        normalize: bool,
        sort: bool,
        ascending: bool,
        dropna: bool,
    ) -> PyResult<PySeries> {
        let col = self.inner.data();
        if matches!(col.dtype(), DType::F64 | DType::F32) {
            return Err(pyerr(volas_core::VolasError::DType(
                "value_counts needs discrete labels; volas has no float index — \
                 round or astype the series first"
                    .into(),
            )));
        }
        if !dropna && col.has_missing() {
            return Err(pyerr(volas_core::VolasError::Value(
                "value_counts(dropna=False) is unsupported: a volas index has no \
                 missing-label slot; count NA separately via isna().sum()"
                    .into(),
            )));
        }
        py.detach(|| {
            let budget = crate::try_tracked()?;
            let (values, counts) = col.value_counts_funded(dropna, sort, ascending, &budget).map_err(pyerr)?;
            let index = match values.view() {
                ColumnView::I64(..) | ColumnView::Str(..) => Index::from_column_tz_funded(&values, Tz::Naive, &budget).map_err(pyerr)?,
                ColumnView::I32(..) | ColumnView::Bool(..) => {
                    let i64_vals = values
                        .astype_funded(volas_core::CastTarget::DType(DType::I64), &budget)
                        .map_err(pyerr)?;
                    Index::from_column_tz_funded(&i64_vals, Tz::Naive, &budget).map_err(pyerr)?
                }
                ColumnView::Datetime(..) => {
                    Index::from_column_tz_funded(&values, Tz::DATETIME_COLUMN, &budget)
                        .map_err(|error| if matches!(error, volas_core::VolasError::Memory(_)) {
                            pyerr(error)
                        } else { pyerr(volas_core::VolasError::DType(
                            concat!(
                                "datetime value_counts requires increasing timestamp labels. ",
                                "Use Series.value_counts(sort=False) when distinct timestamps first appear in time order.",
                            ).into(),
                        )) })?
                }
                _ => unreachable!("floats rejected above"), // LCOV_EXCL_LINE
            };
            let data = if normalize {
                let total = col.count() as f64;
                let ColumnView::I64(c, _) = counts.view() else {
                    unreachable!("value_counts returns i64 counts"); // LCOV_EXCL_LINE
                };
                let mut res = budget.try_reserve(0, "normalized value counts").map_err(pyerr)?;
                let mut out = try_alloc_exact_vec::<f64>(c.len(), &mut res, "normalized value counts").map_err(pyerr)?;
                for &n in c.iter() {
                    out.push(n as f64 / total);
                }
                let bytes = (out.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<f64>() as u128)
                    .min(u64::MAX as u128) as u64;
                let carved = res.carve_retained(bytes, "normalized value counts").map_err(pyerr)?;
                let buf = volas_core::Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)?;
                Column::from_f64_buffer(buf, volas_core::Validity::dense()).map_err(pyerr)?
            } else {
                counts
            };
            Ok(PySeries { inner: Series::new(None, data, SharedIndex::try_new_funded(index).map_err(pyerr)?).map_err(pyerr)? })
        })
    }

    /// The most frequent value(s), ascending, on a fresh RangeIndex (pandas `mode`).
    pub(crate) fn mode(&self, py: Python<'_>) -> PyResult<PySeries> {
        py.detach(|| {
            let budget = crate::try_tracked()?;
            let data = self.inner.data().mode_funded(true, &budget).map_err(pyerr)?;
            let h = data.len();
            Ok(PySeries {
                inner: Series::new(
                    self.inner.name().map(str::to_owned),
                    data,
                    SharedIndex::try_new_funded(
                        Index::new(None, IndexKind::Range { start: 0, len: h }).map_err(pyerr)?,
                    ).map_err(pyerr)?,
                )
                .map_err(pyerr)?,
            })
        })
    }

    /// The `n` largest values, descending (pandas `nlargest`).
    pub(crate) fn nlargest(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = crate::convert::extract_count)] n: crate::convert::PyCount,
    ) -> PyResult<PySeries> {
        let n = n.into_non_negative("n")?;
        py.detach(|| self.extreme_rows(n, false))
    }

    /// The `n` smallest values, ascending (pandas `nsmallest`).
    pub(crate) fn nsmallest(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = crate::convert::extract_count)] n: crate::convert::PyCount,
    ) -> PyResult<PySeries> {
        let n = n.into_non_negative("n")?;
        py.detach(|| self.extreme_rows(n, true))
    }

    /// Drop duplicate values, keeping the `keep` occurrence (`'first'` |
    /// `'last'`; pandas `drop_duplicates`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn drop_duplicates(&self, py: Python<'_>, keep: &str) -> PyResult<PySeries> {
        let dup_keep = crate::convert::parse_duplicate_keep(keep)?;
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let dup = self.inner.data().duplicated_funded(dup_keep, &budget).map_err(pyerr)?;
            let ColumnView::Bool(flags, _) = dup.view() else {
                unreachable!("Column::duplicated returns a bool column");
            };
            let rows = filtered_rows(self.inner.len(), |row| !flags[row], &mut budget)?;
            select_series_in(&self.inner, rows, &mut budget)
        })
    }

    /// True for each duplicate occurrence other than the `keep` one (`'first'` |
    /// `'last'`; pandas `duplicated`).
    #[pyo3(signature = (keep = "first"))]
    pub(crate) fn duplicated(&self, py: Python<'_>, keep: &str) -> PyResult<PySeries> {
        let dup_keep = crate::convert::parse_duplicate_keep(keep)?;
        py.detach(|| {
            let budget = crate::try_tracked()?;
            let dup = self
                .inner
                .data()
                .duplicated_funded(dup_keep, &budget)
                .map_err(pyerr)?;
            col_to_series(&self.inner, dup)
        })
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
    pub(crate) fn is_unique(&self) -> PyResult<bool> {
        let budget = crate::try_tracked()?;
        self.inner.data().is_unique_funded(&budget).map_err(pyerr)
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
                    SharedIndex::try_new(
                        Index::new(None, volas_core::IndexKind::Range { start: 0, len: h })
                            .map_err(pyerr)?,
                    ).map_err(pyerr)?,
                )
                .map_err(pyerr)?,
            };
            return Ok(Py::new(py, s)?.into_any());
        }
        let label = self.inner.index().name().unwrap_or("index").to_string();
        let vname = self
            .inner
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| "0".to_string());
        let index_col = match self.inner.index().kind() {
            volas_core::IndexKind::Int64(v) => volas_core::Column::i64(v.as_slice().to_vec()),
            volas_core::IndexKind::Datetime(v, _) => {
                volas_core::Column::datetime(v.as_slice().to_vec()).map_err(pyerr)?
            }
            volas_core::IndexKind::Str(v) => {
                volas_core::Column::from_str_buffer(v.clone(), volas_core::Validity::dense())
                    .map_err(pyerr)?
            }
            volas_core::IndexKind::Range { start, len } => {
                volas_core::Column::i64((0..*len).map(|i| start.wrapping_add(i as i64)).collect())
            }
            volas_core::IndexKind::IntRange(r) => {
                volas_core::Column::i64(r.iter().collect())
            }
        };
        let df = volas_core::DataFrame::new(
            vec![label, vname],
            vec![index_col, self.inner.data().clone()],
            Some(
                Index::new(None, volas_core::IndexKind::Range { start: 0, len: h })
                    .map_err(pyerr)?,
            ),
        )
        .map_err(pyerr)?;
        // the index label and the value name are two data columns: one directive
        // identity each, enforced by `PyDataFrame::plain`
        Ok(Py::new(py, PyDataFrame::plain(df)?)?.into_any())
    }

    /// Sort by index labels (pandas `sort_index`).
    #[pyo3(signature = (ascending = true))]
    pub(crate) fn sort_index(&self, py: Python<'_>, ascending: bool) -> PyResult<PySeries> {
        py.detach(|| {
            let mut budget = crate::try_tracked()?;
            let positions = index_order_in(self.inner.index(), ascending, &mut budget)?;
            select_series_in(&self.inner, RowSel::Positions(positions), &mut budget)
        })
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
        Ok(PySeries {
            inner: self.inner.clone(),
        })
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
        let mut budget = crate::try_tracked()?;
        let positions = top_positions_in(self.inner.data(), n, ascending, &mut budget)?;
        select_series_in(&self.inner, RowSel::Positions(positions), &mut budget)
    }
}

fn placement(parameter: &str, value: &str) -> PyResult<volas_core::Placement> {
    match value {
        "first" => Ok(volas_core::Placement::First),
        "last" => Ok(volas_core::Placement::Last),
        _ => Err(crate::errors::val_err(format!(
            "{parameter} must be 'first' or 'last', got {value:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datetime_value_counts_shares_label_buffer_without_copy() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let n = 4096usize;
            let col = Column::datetime((0..n as i64).collect()).unwrap();
            let index = SharedIndex::try_new(Index::new(None, IndexKind::Range { start: 0, len: n }).unwrap()).unwrap();
            let series = PySeries { inner: Series::new(None, col.clone(), index).unwrap() };

            let (core_res, _, core_bytes) = crate::entry_budget::measure(|| {
                let budget = MemoryBudget::tracked();
                col.value_counts_funded(true, false, false, &budget).unwrap()
            });
            drop(core_res);

            let (vc, _, series_bytes) = crate::entry_budget::measure(|| {
                series.value_counts(py, false, false, false, true).unwrap()
            });
            assert_eq!(vc.inner.len(), n);
            assert!(matches!(vc.inner.index().kind(), IndexKind::Datetime(..)));
            let extra = series_bytes.saturating_sub(core_bytes);
            assert!(
                extra < n * std::mem::size_of::<i64>(),
                "datetime value_counts copied label buffer: series_bytes={series_bytes}, core_bytes={core_bytes}, extra={extra}"
            );

            // Non-increasing datetime labels still map to the value_counts DType error.
            let unsorted = Column::datetime(vec![10, 20, 20]).unwrap();
            let s_unsorted = PySeries {
                inner: Series::new(
                    None,
                    unsorted,
                    SharedIndex::try_new(Index::new(None, IndexKind::Range { start: 0, len: 3 }).unwrap()).unwrap(),
                )
                .unwrap(),
            };
            let Err(err) = s_unsorted.value_counts(py, false, true, false, true) else {
                panic!("unsorted datetime value_counts should fail");
            };
            assert!(err.to_string().contains("datetime value_counts requires increasing timestamp labels"));
        });
    }
}
