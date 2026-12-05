//! The `volas.Series` pyclass and its positional `.iloc` accessor.

use volas_core::ColumnView;
use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PySlice;
use volas_core::{Column, DType, Series};
use volas_numeric::moments;

#[allow(unused_imports)]
use crate::*;

/// ``volas.Series`` — a single named, indexed column (usually obtained from
/// ``df['col']`` or a directive like ``df['ma:5']``).
///
/// Supports NaN-skipping reductions (``mean`` / ``sum`` / ``min`` / ``max`` /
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
///     close.mean()            # NaN-skipping mean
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

    /// Box a float statistic as the column's float dtype: `np.float32` for an f32
    /// column, else `np.float64` (pandas: `f32.mean() -> np.float32`).
    pub(crate) fn box_float(&self, py: Python<'_>, value: f64) -> PyResult<Py<PyAny>> {
        if self.inner.data().dtype() == DType::F32 {
            np_f32(py, value as f32)
        } else {
            np_f64(py, value)
        }
    }

    // Raw f64 reduction values (the public methods box these as numpy scalars;
    // `describe` reuses them, so they stay unboxed here). Each is float64 math, so
    // an int64 past 2^53 raises through `to_f64_domain`.
    pub(crate) fn mean_f64(&self) -> PyResult<f64> {
        let v = non_nan(self.inner.data(), "mean")?;
        Ok(moments::mean(&v))
    }
    /// The variance over `n - ddof` (`ddof = 1`: the sample variance).
    pub(crate) fn var_ddof_f64(&self, ddof: usize) -> PyResult<f64> {
        Ok(moments::var_ddof(&self.f64_domain("var")?, ddof))
    }
    /// The sample standard deviation ([`moments::std_ddof`] with `ddof = 1`).
    pub(crate) fn std_f64(&self) -> PyResult<f64> {
        Ok(moments::std_ddof(&self.f64_domain("var")?, 1))
    }
    pub(crate) fn std_ddof_f64(&self, ddof: usize) -> PyResult<f64> {
        Ok(moments::std_ddof(&self.f64_domain("var")?, ddof))
    }
    pub(crate) fn median_f64(&self) -> PyResult<f64> {
        let mut v = non_nan(self.inner.data(), "median")?;
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(moments::sorted_median(&v))
    }
    /// The values as `f64` for the float64 operation `op` (raises past 2^53).
    pub(crate) fn f64_domain(&self, op: &str) -> PyResult<Vec<f64>> {
        self.inner.data().to_f64_domain(op).map_err(pyerr)
    }
    /// The `q`-quantile as a raw f64 (linear interpolation, NaN-skipping).
    pub(crate) fn quantile_f64(&self, q: f64) -> PyResult<f64> {
        if !(0.0..=1.0).contains(&q) {
            return Err(PyValueError::new_err("quantile: q must be in [0, 1]"));
        }
        let mut v = non_nan(self.inner.data(), "quantile")?;
        if v.is_empty() {
            return Ok(f64::NAN);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(moments::sorted_quantile(&v, q))
    }

    /// The boolean mask for a `where` / `mask` condition, validating it matches
    /// this series' length (pandas requires equal-shape conditionals).
    pub(crate) fn cond_mask(&self, cond: &PySeries) -> PyResult<Vec<bool>> {
        if !matches!(cond.inner.data().view(), ColumnView::Bool(..)) {
            return Err(PyTypeError::new_err(format!(
                "where/mask: `cond` must be a boolean Series, got {}",
                cond.inner.data().dtype()
            )));
        }
        let c = bool_mask_vec(cond.inner.data())?;
        if c.len() != self.inner.len() {
            return Err(PyValueError::new_err(format!(
                "Array conditional must be same shape as self ({} != {})",
                c.len(),
                self.inner.len()
            )));
        }
        // the condition pairs with `self` by position, so its labels must align
        require_aligned(self.inner.index(), cond.inner.index())?;
        Ok(c)
    }

    /// `where` (`invert = false`) / `mask` (`invert = true`) shared core: pick
    /// `self` where the (possibly inverted) condition holds, else `other`, in the
    /// promoted dtype. `mask` is `where(!cond)`.
    pub(crate) fn select_where(
        &self,
        cond: &PySeries,
        other: Option<&Bound<'_, PyAny>>,
        invert: bool,
    ) -> PyResult<PySeries> {
        let mut c = self.cond_mask(cond)?;
        if invert {
            c.iter_mut().for_each(|b| *b = !*b);
        }
        self.select_with(&c, other)
    }

    /// Keep `self` where `keep[i]` is true, else take the resolved `other` (the
    /// typed-scalar / Series / default-NA fill). The shared core of `where` /
    /// `mask` / `fillna`, so all three resolve a fill the same dtype-typed way
    /// (str scalar, parsed timestamp, NA-preserving) instead of funnelling to f64.
    pub(crate) fn select_with(&self, keep: &[bool], other: Option<&Bound<'_, PyAny>>) -> PyResult<PySeries> {
        // The fill is read first, whatever the data ([`Fill::of`]): a value that is no
        // fill, or a misaligned Series, raises even when every cell is kept.
        let fill = Fill::of(other, &self.inner)?;
        // Lazy: if every cell is kept, no fill is applied, so whether the fill suits
        // the dtype is irrelevant — return self unchanged (dtype intact), matching the
        // per-column DataFrame surface.
        if keep.iter().all(|&b| b) {
            return Ok(PySeries { inner: self.inner.clone() });
        }
        col_to_series(&self.inner, fill.apply(self.inner.data(), keep)?)
    }

    /// Apply an element-wise `f64 -> f64` map, preserving name and index. The single
    /// guard for the whole Math Transform family: a `str` / `datetime` column would
    /// funnel through `to_f64_vec` to silent `NaN` (str) or `sin(epoch-as-f64)`
    /// (datetime), which the contract forbids, so it raises here.
    pub(crate) fn map_f64(&self, f: impl Fn(f64) -> f64) -> PyResult<PySeries> {
        self.inner.data().require_numeric().map_err(pyerr)?;
        let data = Column::f64(self.f64_domain("a math transform")?.iter().map(|&x| f(x)).collect());
        Ok(PySeries {
            inner: Series::new(self.inner.name().map(str::to_owned), data, Arc::clone(self.inner.index())).map_err(pyerr)?,
        })
    }

    /// Directional fill (`forward` = ffill, else bfill), dtype-aware over every
    /// dtype (int / bool / str / datetime / float). Shared by `ffill` / `bfill`.
    pub(crate) fn fill_dir(&self, forward: bool) -> PyResult<PySeries> {
        col_to_series(&self.inner, self.inner.data().fill_dir(forward).map_err(pyerr)?)
    }
}

/// `series.iloc[...]` positional indexer.
#[pyclass(module = "volas_rs")]
pub struct SeriesILoc {
    pub(crate) inner: Series,
}

#[pymethods]
impl SeriesILoc {
    pub(crate) fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(i) = position_key(key)? {
            let i = norm_idx(i, self.inner.len())?;
            return np_scalar_to_py(py, self.inner.data(), i);
        }
        if let Ok(slice) = key.cast::<PySlice>() {
            return Ok(Py::new(py, slice_series(&self.inner, slice)?)?.into_any());
        }
        Err(PyIndexError::new_err(
            "iloc key must be an integer or slice",
        ))
    }
}

/// A borrowed, value-exact, hashable key for a present cell (`None` for missing).
/// Numeric integers share keys across storage dtypes; other floats use bits.
/// Signed zeros share the integer zero key. Backs
/// value_counts / mode / isin / duplicated / replace without allocating Strings.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CellKey<'a> {
    Int(i64),
    Float(u64),
    Bool(bool),
    Str(&'a str),
    Datetime(i64),
}

pub(crate) fn cell_key(col: &Column, i: usize) -> Option<CellKey<'_>> {
    if !col.is_valid(i) {
        return None;
    }
    // Integral floats share an integer key only inside the exact int64 domain.
    // Never cast an integer to float: adjacent large integers must stay distinct.
    let float = |x: f64| {
        if x.fract() == 0.0 && x >= i64::MIN as f64 && x < -(i64::MIN as f64) {
            CellKey::Int(x as i64)
        } else {
            CellKey::Float(x.to_bits())
        }
    };
    Some(match col.view() {
        ColumnView::F64(v) => float(v[i]),
        ColumnView::F32(v) => float(v[i] as f64),
        ColumnView::I64(v, _) => CellKey::Int(v[i]),
        ColumnView::I32(v, _) => CellKey::Int(v[i] as i64),
        ColumnView::Bool(v, _) => CellKey::Bool(v[i]),
        ColumnView::Str(v, _) => CellKey::Str(v.get(i)),
        ColumnView::Datetime(v) => CellKey::Datetime(v[i]),
    })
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
        ColumnView::Datetime(v) => mark_duplicates_typed(n, last, |i| v[i]),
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
