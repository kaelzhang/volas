//! pandas interop: a column, an index and a frame as their pandas forms
//! (`to_pandas`), and a `pandas.DataFrame` as a volas frame (`from_pandas`). pandas is
//! imported lazily by the callers, so volas stays pandas-free at import.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use volas_core::{Column, ColumnView, DType, DataFrame, Index, Series, Tz, Validity};

use crate::coerce::{expect_list, list_to_column, missing_flags};
use crate::frame_input::{
    materialize_plans, numpy_kind_bytes, numpy_kind_dtype, object_array_min_bytes, ColumnBudget,
    ColumnPlan,
};
use crate::masked_array::{read_masked_arrays, MaskedLayout};
use crate::sequence::{admit_cells, declared_cells, Held, LIST_SLOT};
#[allow(unused_imports)]
use crate::*;

/// A column as a pandas array for `to_pandas`. With `nullable`, an int/bool
/// column becomes a pandas masked `Int64` / `Int32` / `boolean` (a faithful,
/// lossless NA round-trip); otherwise integers use the NumPy export (NA becomes
/// NaN) while bool with NA remains masked `boolean` with `pd.NA`.
pub(crate) fn column_to_pandas<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyModule>,
    col: &Column,
    name: Option<&str>,
    nullable: bool,
) -> PyResult<Bound<'py, PyAny>> {
    // A datetime column holds UTC instants: pandas gets `datetime64[ns, UTC]` (the
    // NumPy export has no zone slot), under either backend.
    if let ColumnView::Datetime(_) = col.view() {
        return pd
            .call_method1("array", (column_to_numpy(py, col, name)?,))?
            .call_method1("tz_localize", (Tz::DATETIME_COLUMN.name(),));
    }
    // A bool column holding a missing cell has no NumPy form (see
    // `column_to_numpy`), so it is pandas' masked `boolean` under either backend —
    // `pd.NA`, never a truthy `nan`.
    let bool_na = matches!(col.view(), ColumnView::Bool(_, val) if val.has_nulls());
    if !nullable && !bool_na {
        return column_to_numpy(py, col, name);
    }
    let arrays = pd.getattr("arrays")?;
    let mask = |val: &Validity, n: usize| {
        crate::numpy_array::from_vec(py, (0..n).map(|i| !val.is_valid(i)).collect::<Vec<bool>>())
    };
    match col.view() {
        ColumnView::I64(v, val) => {
            arrays.call_method1("IntegerArray", (crate::numpy_array::from_vec(py, v.to_vec())?, mask(val, v.len())?))
        }
        ColumnView::I32(v, val) => {
            arrays.call_method1("IntegerArray", (crate::numpy_array::from_vec(py, v.to_vec())?, mask(val, v.len())?))
        }
        ColumnView::Bool(v, val) => {
            arrays.call_method1("BooleanArray", (crate::numpy_array::from_vec(py, v.to_vec())?, mask(val, v.len())?))
        }
        // A str column exports as the pandas string dtype under the
        // nullable backend, so its declared dtype survives a round-trip even
        // when all-NA / empty (an object array of None carries no dtype).
        ColumnView::Str(v, val) => {
            let items: Vec<Bound<'_, PyAny>> = (0..v.len())
                .map(|i| {
                    if val.is_valid(i) {
                        v.get(i).into_pyobject(py).unwrap().into_any()
                    } else {
                        py.None().into_bound(py)
                    }
                })
                .collect();
            let list = PyList::new(py, items)?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", "string")?;
            pd.call_method("array", (list,), Some(&kwargs))
        }
        // float (NaN in-band) has no nullable masked form here.
        _ => column_to_numpy(py, col, name),
    }
}

/// Materialized byte footprint of exporting one column to pandas.
fn pandas_export_column_bytes(col: &Column, nullable: bool) -> u128 {
    let h = col.len();
    match col.view() {
        ColumnView::F64(_) | ColumnView::F32(_) | ColumnView::Datetime(_) => {
            volas_core::dtype_storage_bytes(col.dtype(), h)
        }
        ColumnView::I64(_, val) | ColumnView::I32(_, val) => {
            if nullable {
                volas_core::dtype_storage_bytes(col.dtype(), h).saturating_add(h as u128)
            } else if val.has_nulls() {
                volas_core::dtype_storage_bytes(volas_core::DType::F64, h)
            } else {
                volas_core::dtype_storage_bytes(col.dtype(), h)
            }
        }
        ColumnView::Bool(_, val) => {
            let mask = if nullable || val.has_nulls() { h as u128 } else { 0 };
            (h as u128).saturating_add(mask)
        }
        ColumnView::Str(_, _) => col.storage_bytes().max((h as u128).saturating_mul(LIST_SLOT as u128)),
    }
}

fn pandas_export_index_bytes(index: &Index, height: usize) -> u128 {
    if index.range_parameters().is_some() { 0 } else { index.slice_bytes(0, height) }
}

/// Admit cumulative bytes of exporting every column and index of `df` to pandas.
pub(crate) fn admit_to_pandas(df: &DataFrame, nullable: bool) -> PyResult<()> {
    let h = df.height();
    let col_bytes = volas_core::sum_column_bytes(df.columns(), |c| pandas_export_column_bytes(c, nullable));
    let idx_bytes = pandas_export_index_bytes(df.index(), h);
    volas_core::admit_bytes(h, col_bytes.saturating_add(idx_bytes), "pandas export bytes").map_err(pyerr)
}

/// Admit cumulative bytes of exporting a `Series` and its index to pandas.
pub(crate) fn admit_series_to_pandas(series: &Series, nullable: bool) -> PyResult<()> {
    let h = series.len();
    let col_bytes = pandas_export_column_bytes(series.data(), nullable);
    let idx_bytes = pandas_export_index_bytes(series.index(), h);
    volas_core::admit_bytes(h, col_bytes.saturating_add(idx_bytes), "pandas export bytes").map_err(pyerr)
}

/// Whether a `to_pandas` `dtype_backend` asks for pandas' nullable arrays: `'numpy'`
/// (an int column with NA exports as float64 + NaN; a bool one with NA stays masked
/// `boolean` + `pd.NA`) or `'numpy_nullable'` (a faithful, lossless masked `Int64` /
/// `boolean` / `string`). Mirrors pandas' own `dtype_backend`.
pub(crate) fn nullable_backend(dtype_backend: &str) -> PyResult<bool> {
    match dtype_backend {
        "numpy" => Ok(false),
        "numpy_nullable" => Ok(true),
        other => Err(PyValueError::new_err(format!(
            "dtype_backend must be 'numpy' or 'numpy_nullable', got {other:?}"
        ))),
    }
}

/// A row index as a `pandas.Index` for `to_pandas`: its labels ([`index_values`]), an
/// aware DatetimeIndex restored to its display zone (the NumPy labels are UTC-naive) —
/// a faithful round-trip with `from_pandas` — and its name carried.
pub(crate) fn index_to_pandas<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyModule>,
    index: &Index,
) -> PyResult<Bound<'py, PyAny>> {
    let mut labels = if let Some((first, step, len)) = index.range_parameters() {
        let stop = first as i128 + step as i128 * len as i128;
        pd.call_method1("RangeIndex", (first, stop, step))?
    } else {
        pd.call_method1("Index", (index_values(py, index)?,))?
    };
    if let Some(tz) = crate::timezone::to_python(py, &index.tz())? {
        labels = labels.call_method1("tz_localize", ("UTC",))?.call_method1("tz_convert", (&tz,))?;
    }
    if let Some(name) = index.name() {
        labels = labels.call_method1("rename", (name,))?;
    }
    Ok(labels)
}

/// `DataFrame.from_pandas`: build a volas frame from a `pandas.DataFrame` — the faithful
/// inverse of [`column_to_pandas`] / `to_pandas`. Each column is built directly into a
/// [`Column`] (including nullable `Int64` / `Int32` / `boolean` / `string` columns via
/// the internal [`masked_pandas_column`] helper), then the index is carried natively.
/// pandas is imported lazily here, so volas stays pandas-free at import.
pub(crate) fn frame_from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
    let pd = py.import("pandas")?;
    let ctx = PandasInspectCtx::new(&pd)?;

    let mut seen = std::collections::HashSet::new();
    let mut labels = Vec::new();
    for c in crate::sequence::sequence_iter(&pdf.getattr("columns")?)? {
        let c = c?;
        let name = c.str()?.to_string();
        if !seen.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "duplicate column name {name:?} after stringification"
            )));
        }
        labels.push((c, name));
    }
    let idx = pdf.getattr("index")?;
    let is_range = idx.is_instance(&pd.getattr("RangeIndex")?)?;
    let mut names = Vec::with_capacity(labels.len());
    let mut col_plans = Vec::with_capacity(labels.len());
    for (c, name) in labels {
        let series = pdf.get_item(&c)?;
        col_plans.push(PandasColumnPlan::inspect(&ctx, &series)?);
        names.push(name);
    }
    let index_plan = if is_range { None } else { Some(PandasColumnPlan::inspect(&ctx, &idx)?) };
    let datetime_index = matches!(index_plan, Some(PandasColumnPlan::Datetime { .. }));
    let (cols, used) = materialize_plans(col_plans, index_plan.as_ref(), None)?;

    // The index is built as an index directly — never routed through the column
    // namespace, where it would collide with (and replace) a same-named column. An
    // unnamed pandas index stays unnamed.
    let idx_name = {
        let n = idx.getattr("name")?;
        if n.is_none() { None } else { Some(n.str()?.to_string()) }
    };
    let index = match index_plan {
        None => {
            let len = idx.len()?;
            let first = idx.getattr("start")?.extract::<i64>()?;
            let step = idx.getattr("step")?.extract::<i128>()?;
            if (first, step) == (0, 1) {
                Index::positional(len).map_err(pyerr)?.with_name(idx_name)
            } else {
                Index::integer_range(idx_name, first, step, len).map_err(pyerr)?
            }
        }
        Some(plan) => {
            let eb = plan.budget();
            volas_core::admit_bytes(eb.rows, used.saturating_add(eb.peak), "frame input bytes")
                .map_err(pyerr)?;
            let col = plan.build()?;
            Index::from_column(&col).map_err(pyerr)?.with_name(idx_name)
        }
    };
    // Index construction validates labels; keep the named default RangeIndex too.
    let mut inner = DataFrame::new(names, cols, Some(index)).map_err(pyerr)?;

    // The imported instants are already true UTC; re-attach a tz-aware index's display
    // zone directly (tz_convert would hit the naive-axis guard; localize would shift).
    if datetime_index {
        if let Some(tz) = idx.getattr("tz").ok().filter(|t| !t.is_none()) {
            let zone = crate::scalar::tz_from_py(&tz)?;
            inner = inner.set_index_tz(zone).map_err(pyerr)?;
        }
    }
    PyDataFrame::plain(inner)
}

/// Lazily resolved pandas type-inspection handles, borrowed across all columns of one
/// `from_pandas` call.
struct PandasInspectCtx<'py> {
    types: Bound<'py, PyAny>,
    base_masked_cls: Bound<'py, PyAny>,
    sparse_dtype_cls: Bound<'py, PyAny>,
}

impl<'py> PandasInspectCtx<'py> {
    fn new(pd: &Bound<'py, PyModule>) -> PyResult<Self> {
        let types = pd.getattr("api")?.getattr("types")?;
        let base_masked_cls = pd
            .getattr("core")?
            .getattr("arrays")?
            .getattr("masked")?
            .getattr("BaseMaskedArray")?;
        let sparse_dtype_cls = pd.getattr("SparseDtype")?;
        Ok(Self { types, base_masked_cls, sparse_dtype_cls })
    }
}

/// Resolve the underlying NumPy `dtype` descriptor of an extension pandas dtype
/// without assuming `.numpy_dtype` exists (handles `SparseDtype.subtype` and
/// `CategoricalDtype.categories.dtype` as well).
fn resolve_numpy_descr<'py>(dtype: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyArrayDescr>>> {
    for attr in ["numpy_dtype", "subtype"] {
        if let Some(d) = dtype.getattr_opt(attr)?.and_then(|d| d.cast_into::<PyArrayDescr>().ok()) {
            return Ok(Some(d));
        }
    }
    Ok(dtype
        .getattr_opt("categories")?
        .and_then(|c| c.getattr_opt("dtype").ok().flatten())
        .and_then(|d| d.cast_into::<PyArrayDescr>().ok()))
}

#[derive(Clone, Copy)]
enum MaskedListKind {
    I32,
    I64,
    Bool,
    Str,
}

impl MaskedListKind {
    fn dtype(self) -> DType {
        match self {
            Self::I32 => DType::I32,
            Self::I64 => DType::I64,
            Self::Bool => DType::Bool,
            Self::Str => DType::Utf8,
        }
    }

    fn retained_bytes(self, len: usize) -> u128 {
        let n = len as u128;
        let valid = len.div_ceil(8) as u128;
        match self {
            Self::I32 => n.saturating_mul(4).saturating_add(valid),
            Self::I64 => n.saturating_mul(8).saturating_add(valid),
            Self::Bool => n.saturating_add(valid),
            Self::Str => n.saturating_add(1).saturating_mul(8).saturating_add(valid),
        }
    }
}

/// Single plan for one `pandas.Series` or non-Range `pandas.Index`: inspected once,
/// admitted before any expansion (`isna()`, `to_numpy()`, `tolist()`), and materialized
/// directly along the planned branch.
enum PandasColumnPlan<'py> {
    Datetime {
        obj: Bound<'py, PyAny>,
        budget: ColumnBudget,
    },
    BaseMasked {
        data: Bound<'py, PyUntypedArray>,
        mask: Bound<'py, PyUntypedArray>,
        layout: MaskedLayout,
        budget: ColumnBudget,
    },
    MaskedList {
        obj: Bound<'py, PyAny>,
        declared: Option<usize>,
        kind: MaskedListKind,
        budget: ColumnBudget,
    },
    ObjectList {
        obj: Bound<'py, PyAny>,
        declared: Option<usize>,
        budget: ColumnBudget,
    },
    ToNumpy {
        obj: Bound<'py, PyAny>,
        budget: ColumnBudget,
    },
}

impl<'py> PandasColumnPlan<'py> {
    fn inspect(ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let declared = declared_cells(obj)?;
        let len = declared.unwrap_or(0);
        let n = len as u128;
        let dtype = obj.getattr("dtype")?;

        // 1. datetime (naive or tz-aware) -> UTC instants via `.values`.
        if ctx.types.call_method1("is_datetime64_any_dtype", (&dtype,))?.extract::<bool>()? {
            let bytes = n.saturating_mul(8);
            let budget = ColumnBudget::owned(len, bytes, bytes, Some(DType::Datetime));
            return Ok(Self::Datetime { obj: obj.clone(), budget });
        }

        // 2. Extension dtypes (`Int*`, `UInt*`, `Float*`, `boolean`, `string`, `Sparse`,
        //    `Categorical`, `ArrowDtype`, or nullable test doubles).
        if ctx.types.call_method1("is_extension_array_dtype", (&dtype,))?.extract::<bool>()? {
            if let Some(arr) = obj.getattr_opt("array")? {
                if arr.is_instance(&ctx.base_masked_cls)? {
                    let data = arr.getattr("_data")?.cast_into::<PyUntypedArray>()?;
                    let mask = arr.getattr("_mask")?.cast_into::<PyUntypedArray>()?;
                    let d = data.dtype();
                    let layout = MaskedLayout::from_dtype(d.kind(), d.itemsize());
                    let dlen = data.len();
                    let retained = layout.retained_bytes(dlen);
                    let budget = ColumnBudget::owned(dlen, retained, retained, layout.output_dtype());
                    return Ok(Self::BaseMasked { data, mask, layout, budget });
                }
            }

            let is_sparse = dtype.is_instance(&ctx.sparse_dtype_cls)?;
            if !is_sparse {
                let is_int = ctx.types.call_method1("is_integer_dtype", (&dtype,))?.extract::<bool>()?;
                let is_bool = ctx.types.call_method1("is_bool_dtype", (&dtype,))?.extract::<bool>()?;
                let is_str = ctx.types.call_method1("is_string_dtype", (&dtype,))?.extract::<bool>()?;
                if is_int || is_bool || is_str {
                    let kind = if is_int {
                        let is_i32 = resolve_numpy_descr(&dtype)?
                            .is_some_and(|d| d.kind() == b'i' && d.itemsize() == 4);
                        if is_i32 { MaskedListKind::I32 } else { MaskedListKind::I64 }
                    } else if is_bool {
                        MaskedListKind::Bool
                    } else {
                        MaskedListKind::Str
                    };
                    let retained = kind.retained_bytes(len);
                    // isna().to_numpy() (n) + missing_flags Vec<bool> (n) + tolist() (LIST_SLOT*n) + column
                    let peak = n
                        .saturating_mul(2u128.saturating_add(LIST_SLOT as u128))
                        .saturating_add(retained);
                    let budget = ColumnBudget::owned(len, peak, retained, Some(kind.dtype()));
                    return Ok(Self::MaskedList { obj: obj.clone(), declared, kind, budget });
                }
            }

            // Sparse, Categorical, ArrowDtype(float), or any other extension dtype ->
            // `to_numpy()` allocates a dense NumPy array alongside the output column.
            // Note: pandas `SparseArray.to_numpy()` widens narrow/i32 integer subtypes
            // to `int64`, so integer subtypes allocate 8 B/elem in both buffers.
            let (src_bytes, retained, out_dt) = match resolve_numpy_descr(&dtype)? {
                Some(descr) => {
                    let widen_sparse_int = is_sparse && matches!(descr.kind(), b'i' | b'u');
                    let src_width = if widen_sparse_int { 8 } else { descr.itemsize().max(1) };
                    let src = n.saturating_mul(src_width as u128);
                    let (ret, out_dt) = if widen_sparse_int {
                        (n.saturating_mul(8), Some(DType::I64))
                    } else if descr.kind() == b'O' {
                        (n.saturating_mul(LIST_SLOT as u128), None)
                    } else {
                        (
                            numpy_kind_bytes(descr.kind(), descr.itemsize(), len),
                            numpy_kind_dtype(descr.kind(), descr.itemsize()),
                        )
                    };
                    (src, ret, out_dt)
                }
                None => (n.saturating_mul(8), n.saturating_mul(8), None),
            };
            let peak = src_bytes.saturating_add(retained);
            let budget = ColumnBudget::owned(len, peak, retained, out_dt);
            return Ok(Self::ToNumpy { obj: obj.clone(), budget });
        }

        // 3. Plain `object` dtype -> `tolist()` + `list_to_column`.
        let descr = dtype.cast::<PyArrayDescr>()?;
        if descr.kind() == b'O' {
            let retained = if len > 0 {
                match obj.getattr_opt("values")?.and_then(|v| v.cast_into::<PyUntypedArray>().ok()) {
                    Some(array) => object_array_min_bytes(&array, len)?,
                    None => n,
                }
            } else {
                0
            };
            let peak = n.saturating_mul(LIST_SLOT as u128).saturating_add(retained);
            let budget = ColumnBudget::owned(len, peak, retained, None);
            return Ok(Self::ObjectList { obj: obj.clone(), declared, budget });
        }

        // 4. Native NumPy dtype -> zero-copy `to_numpy()` + typed column conversion.
        let retained = numpy_kind_bytes(descr.kind(), descr.itemsize(), len);
        let budget = ColumnBudget::owned(
            len,
            retained,
            retained,
            numpy_kind_dtype(descr.kind(), descr.itemsize()),
        );
        Ok(Self::ToNumpy { obj: obj.clone(), budget })
    }
}

impl ColumnPlan for PandasColumnPlan<'_> {
    fn budget(&self) -> ColumnBudget {
        match self {
            Self::Datetime { budget, .. }
            | Self::BaseMasked { budget, .. }
            | Self::MaskedList { budget, .. }
            | Self::ObjectList { budget, .. }
            | Self::ToNumpy { budget, .. } => *budget,
        }
    }

    fn admit_single(&self) -> PyResult<()> {
        match self {
            Self::Datetime { budget, .. } | Self::ToNumpy { budget, .. } => {
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::BaseMasked { budget, .. } => {
                volas_core::admit_bytes(budget.rows, budget.peak, "column values").map_err(pyerr)
            }
            Self::MaskedList { declared, budget, .. } | Self::ObjectList { declared, budget, .. } => {
                admit_cells(*declared, LIST_SLOT, "column values")?;
                if let Some(n) = *declared {
                    volas_core::admit_bytes(n, budget.peak, "column values").map_err(pyerr)?;
                }
                Ok(())
            }
        }
    }

    fn build(self) -> PyResult<Column> {
        self.admit_single()?;
        match self {
            Self::Datetime { obj, .. } => pyany_to_column(&obj.getattr("values")?),
            Self::BaseMasked { data, mask, layout, .. } => read_masked_arrays(&data, &mask, layout),
            Self::MaskedList { obj, kind, .. } => masked_pandas_column(&obj, kind),
            Self::ObjectList { obj, .. } => {
                let raw = obj.call_method0("tolist")?;
                let list = expect_list(&raw, "pandas object column tolist()")?;
                list_to_column(list)
            }
            Self::ToNumpy { obj, .. } => pyany_to_column(&obj.call_method0("to_numpy")?),
        }
    }
}

/// Extract present items from a pandas `tolist()` `PyList`, writing `filler` at masked
/// positions so missing cells are never converted, admitting storage against host memory.
fn masked_list_items<'py, T: FromPyObjectOwned<'py> + Held>(
    list: &Bound<'py, PyList>,
    masked: &[bool],
    filler: impl Fn() -> T,
    storage: &'static str,
) -> PyResult<Vec<T>> {
    let mut out = volas_core::reserve_rows::<T>(list.len(), storage).map_err(pyerr)?;
    let mut held = 0u128;
    for (cell, &m) in list.iter().zip(masked) {
        let value = if m { filler() } else { cell.extract::<T>().map_err(Into::into)? };
        let heap = value.heap();
        if heap != 0 {
            held += heap as u128;
            let bytes = list.len() as u128 * std::mem::size_of::<T>() as u128 + held;
            volas_core::admit_bytes(list.len(), bytes, storage).map_err(pyerr)?;
        }
        out.push(value);
    }
    Ok(out)
}

/// Internal helper for `from_pandas` nullable `Int64` / `Int32` / `boolean` / `string`
/// columns that do not expose a `BaseMaskedArray` (e.g. `StringDtype`, `ArrowDtype`, or
/// test doubles). Callers admit declared length and peak bytes via `PandasColumnPlan`
/// before entering here.
fn masked_pandas_column(s: &Bound<'_, PyAny>, kind: MaskedListKind) -> PyResult<Column> {
    let raw_mask = s.call_method0("isna")?;
    let mask = if raw_mask.is_instance_of::<PyUntypedArray>() {
        raw_mask
    } else {
        raw_mask.call_method0("to_numpy")?
    };
    let masked = missing_flags(&mask)?;
    let raw = s.call_method0("tolist")?;
    let list = expect_list(&raw, "pandas column tolist()")?;
    Column::check_missing_mask(list.len(), &masked).map_err(pyerr)?;
    let dense = match kind {
        MaskedListKind::I32 => Column::i32(masked_list_items(list, &masked, || 0i32, "int32 values")?),
        MaskedListKind::I64 => Column::i64(masked_list_items(list, &masked, || 0i64, "int64 values")?),
        MaskedListKind::Bool => Column::bool(masked_list_items(list, &masked, || false, "bool values")?),
        MaskedListKind::Str => Column::str(masked_list_items(list, &masked, String::new, "str values")?),
    };
    dense.with_missing_mask(&masked).map_err(pyerr)
}
