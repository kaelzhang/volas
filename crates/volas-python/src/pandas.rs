//! pandas interop: a column, an index and a frame as their pandas forms
//! (`to_pandas`), and a `pandas.DataFrame` as a volas frame (`from_pandas`). pandas is
//! imported lazily by the callers, so volas stays pandas-free at import.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList, PyType};
use volas_core::{Column, ColumnView, DType, DataFrame, Index, IndexKind, Series, Tz, Validity};

use crate::array_like::NumpyKind;
use crate::coerce::{
    expect_list, list_to_column, missing_flags, plain_ndarray_to_column, CoerceDepth,
};
use crate::frame_budget::materialize_plans;
use crate::frame_input::{
    check_planned, object_array_bytes, object_values, ColumnBudget, ColumnPlan, Layout, Planned, PlannedSource,
};
use crate::masked_array::{MaskedPair, PANDAS_MASKED};
use crate::materializes::Materializes;
use crate::sequence::{admit_cells, declared_cells, masked_str_column_from_list, LIST_SLOT};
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

fn fixed_dense_bytes(dtype: volas_core::DType, rows: usize) -> u128 {
    volas_core::BufferKind::FixedColumn {
        dtype,
        rows,
        spare: 0,
        validity: volas_core::ValiditySpec::None,
    }
    .bytes()
}

/// Materialized byte footprint of exporting one column to pandas.
fn pandas_export_column_bytes(col: &Column, nullable: bool) -> u128 {
    let h = col.len();
    match col.view() {
        ColumnView::F64(_) | ColumnView::F32(_) | ColumnView::Datetime(_) => {
            fixed_dense_bytes(col.dtype(), h)
        }
        ColumnView::I64(_, val) | ColumnView::I32(_, val) => {
            if nullable {
                fixed_dense_bytes(col.dtype(), h).saturating_add(h as u128)
            } else if val.has_nulls() {
                fixed_dense_bytes(volas_core::DType::F64, h)
            } else {
                fixed_dense_bytes(col.dtype(), h)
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
    } else if matches!(index.kind(), IndexKind::Str(_)) && index.is_empty() {
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", "str")?;
        pd.call_method("Index", (index_values(py, index)?,), Some(&kwargs))?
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
    let type_error = || PyTypeError::new_err("expected a pandas.DataFrame with columns and an index");
    let columns = pdf.getattr_opt("columns")?.ok_or_else(type_error)?;
    let ctx = PandasInspectCtx::new(&pd)?;

    let mut seen = std::collections::HashSet::new();
    let mut labels = Vec::new();
    for c in crate::sequence::sequence_iter(&columns)? {
        let c = c?;
        let name = c.str()?.to_string();
        if !seen.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "duplicate column name {name:?} after stringification"
            )));
        }
        labels.push((c, name));
    }
    let idx = pdf.getattr_opt("index")?.ok_or_else(type_error)?;
    let is_range = idx.is_instance(&pd.getattr("RangeIndex")?)?;
    let mut names = Vec::with_capacity(labels.len());
    let mut col_plans = Vec::with_capacity(labels.len());
    for (c, name) in labels {
        let series = pdf.get_item(&c)?;
        col_plans.push(PandasColumnPlan::inspect(&ctx, &series, false)?);
        names.push(name);
    }
    let index_plan = if is_range { None } else { Some(PandasColumnPlan::inspect(&ctx, &idx, true)?) };
    let typed_datetime = index_plan.as_ref().is_some_and(|plan| plan.budget().dtype() == Some(DType::Datetime));
    let (cols, labels, _) = materialize_plans(col_plans, index_plan, None)?;

    // The index is built as an index directly — never routed through the column
    // namespace, where it would collide with (and replace) a same-named column. An
    // unnamed pandas index stays unnamed.
    let idx_name = {
        let n = idx.getattr("name")?;
        if n.is_none() { None } else { Some(n.str()?.to_string()) }
    };
    let index = match labels {
        None => pandas_range_index(&idx, idx_name)?,
        Some(col) => {
            let zone = if typed_datetime { crate::convert::labels_zone(&idx)? } else { None };
            Index::from_column_tz(&col, zone.unwrap_or(Tz::Naive)).map_err(pyerr)?.with_name(idx_name)
        }
    };
    // Index construction validates labels; keep the named default RangeIndex too.
    PyDataFrame::plain(DataFrame::new(names, cols, Some(index)).map_err(pyerr)?)
}

fn pandas_range_index(idx: &Bound<'_, PyAny>, name: Option<String>) -> PyResult<Index> {
    let len = idx.len()?;
    let first = match idx.getattr("start")?.extract::<i64>() {
        Err(error) if len == 0 && error.is_instance_of::<PyOverflowError>(idx.py()) =>
            return Ok(Index::positional(0).map_err(pyerr)?.with_name(name)),
        first => first?,
    };
    let raw_step = idx.getattr("step")?;
    let step = match raw_step.extract::<i128>() {
        Err(error) if len <= 1 && error.is_instance_of::<PyOverflowError>(idx.py()) =>
            if raw_step.lt(0)? { -1 } else { 1 },
        step => step?,
    };
    if (first, step) == (0, 1) {
        Ok(Index::positional(len).map_err(pyerr)?.with_name(name))
    } else {
        Index::integer_range(name, first, step, len).map_err(pyerr)
    }
}

/// Lazily resolved pandas type-inspection handles, borrowed across all columns of one
/// `from_pandas` call.
struct PandasInspectCtx<'py> {
    types: Bound<'py, PyAny>,
    base_masked_cls: Bound<'py, PyAny>,
    sparse_dtype_cls: Bound<'py, PyAny>,
    categorical_dtype_cls: Bound<'py, PyAny>,
    interval_dtype_cls: Bound<'py, PyAny>,
    arrow_dtype_cls: Bound<'py, PyAny>,
    series_cls: Bound<'py, PyAny>,
    pd: Bound<'py, PyModule>,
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
        let categorical_dtype_cls = pd.getattr("CategoricalDtype")?;
        let interval_dtype_cls = pd.getattr("IntervalDtype")?;
        let arrow_dtype_cls = pd.getattr("ArrowDtype")?;
        let series_cls = pd.getattr("Series")?;
        Ok(Self {
            types,
            base_masked_cls,
            sparse_dtype_cls,
            categorical_dtype_cls,
            interval_dtype_cls,
            arrow_dtype_cls,
            series_cls,
            pd: pd.clone(),
        })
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

/// The NumPy layouts pandas' `to_numpy()` hands back for values of the extension dtype
/// `dtype`, asked of pandas itself through its public constructors: without a filled or
/// missing cell (an empty array of the dtype), and with one (a sparse array of its fill
/// value, a categorical of its missing code, another array of its missing value) — an
/// `int8` categorical is `int8`, or `float64` with a missing cell.
fn to_numpy_layouts(ctx: &PandasInspectCtx<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<((NumpyKind, usize), (NumpyKind, usize))> {
    let py = dtype.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    let array = ctx.pd.getattr("array")?;
    let empty = array.call((PyList::empty(py),), Some(&kwargs))?;
    let filled = if dtype.is_instance(&ctx.sparse_dtype_cls)? {
        let cells = PyList::new(py, [dtype.getattr("fill_value")?])?;
        ctx.pd.getattr("arrays")?.getattr("SparseArray")?.call((cells,), Some(&kwargs))?
    } else if dtype.is_instance(&ctx.categorical_dtype_cls)? {
        ctx.pd.getattr("Categorical")?.call_method("from_codes", (PyList::new(py, [-1])?,), Some(&kwargs))?
    } else {
        array.call((PyList::new(py, [py.None()])?,), Some(&kwargs))?
    };
    let layout = |array: Bound<'_, PyAny>| -> PyResult<(NumpyKind, usize)> {
        let values = array.call_method0("to_numpy")?.cast_into::<PyUntypedArray>()?;
        let dtype = values.dtype();
        Ok((NumpyKind::of_dtype(&dtype), dtype.itemsize()))
    };
    Ok((layout(empty)?, layout(filled)?))
}

/// The bytes a column built from `len` values of NumPy layout `(kind, itemsize)` retains:
/// for `object` values, a string column's offsets and validity (its text admitted when
/// it is copied), more than any other column of their cells holds.
fn converted_bytes((kind, itemsize): (NumpyKind, usize), len: usize) -> u128 {
    match kind {
        NumpyKind::Object => crate::sequence::str_column_bytes(len, 0, true),
        _ => Materializes::numpy(kind, itemsize).retained_bytes(itemsize, len),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum MaskedListKind {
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

/// Single plan for one `pandas.Series`, non-Range `pandas.Index` or pandas array:
/// inspected once, admitted before any expansion (`isna()`, `to_numpy()`, `tolist()`),
/// and materialized directly along the planned branch, the object and every
/// conversion's result checked against the plan's contract before volas allocates from
/// it.
pub(crate) struct PandasColumnPlan<'py> {
    obj: Bound<'py, PyAny>,
    /// The object's dtype when it was planned: the route [`PandasRead`] reads that dtype.
    dtype: Bound<'py, PyAny>,
    /// The object's type (the route reads that type), rows, the layout of what its
    /// conversion hands back, and price; its name in a refusal is `pandas Index`,
    /// `pandas Series` or `pandas array`.
    contract: PlannedSource<'py>,
    read: PandasRead<'py>,
}

/// How a planned pandas object is read.
enum PandasRead<'py> {
    /// An Arrow-backed datetime array, read as the Arrow array its `__arrow_array__()`
    /// hands back: of the type it handed back when planned, of the Arrow type its dtype
    /// declares.
    ArrowDatetime { array: Bound<'py, PyAny>, returned: Bound<'py, PyType>, arrow_type: Bound<'py, PyAny> },
    Datetime,
    BaseMasked { pair: Box<MaskedPair<'py>> },
    MaskedList { declared: Option<usize>, kind: MaskedListKind },
    ObjectList { empty_index: bool, declared: Option<usize> },
    ToNumpy,
}

impl<'py> PandasColumnPlan<'py> {
    pub(crate) fn for_array_like(obj: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        let Some(dtype) = obj.getattr_opt("dtype")? else { return Ok(None) };
        let native_dtype = dtype.cast::<PyArrayDescr>().ok();
        if native_dtype.is_some_and(|dtype| NumpyKind::of_dtype(dtype) != NumpyKind::Object) {
            return Ok(None);
        }
        let Some(pd) = crate::array_like::loaded_module(obj.py(), "pandas")? else { return Ok(None) };
        let is_index = obj.is_instance(&pd.getattr("Index")?)?;
        if native_dtype.is_some() && !(is_index && obj.len()? == 0) {
            return Ok(None);
        }
        let extension_array = pd.getattr("api")?.getattr("extensions")?.getattr("ExtensionArray")?;
        if is_index || obj.is_instance(&pd.getattr("Series")?)? || obj.is_instance(&extension_array)? {
            Self::inspect(&PandasInspectCtx::new(&pd)?, obj, is_index).map(Some)
        } else {
            Ok(None)
        }
    }

    fn inspect(ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>, is_index: bool) -> PyResult<Self> {
        let source = if is_index {
            "pandas Index"
        } else if obj.is_instance(&ctx.series_cls)? {
            "pandas Series"
        } else {
            "pandas array"
        };
        let dtype = obj.getattr("dtype")?;
        let (budget, read, text, layout) = Self::inspect_read(ctx, obj, &dtype, is_index)?;
        let contract = PlannedSource::new(source, layout, budget).typed(obj);
        let contract = match text {
            Some(text) => contract.with_text(text),
            None => contract,
        };
        Ok(Self { obj: obj.clone(), dtype, contract, read })
    }

    /// The price of `obj` of dtype `dtype`, how it is read, the bytes of the column built
    /// from its cells when they were read, and the layout of what its conversion hands
    /// back.
    #[allow(clippy::type_complexity)]
    fn inspect_read(
        ctx: &PandasInspectCtx<'py>,
        obj: &Bound<'py, PyAny>,
        dtype: &Bound<'py, PyAny>,
        is_index: bool,
    ) -> PyResult<(ColumnBudget, PandasRead<'py>, Option<u128>, Layout)> {
        let declared = declared_cells(obj)?;
        let len = declared.unwrap_or(0);
        let n = len as u128;

        // 1. datetime (naive or tz-aware) -> UTC instants via `.values`.
        if ctx.types.call_method1("is_datetime64_any_dtype", (dtype,))?.extract::<bool>()? {
            let bytes = n.saturating_mul(8);
            let budget = ColumnBudget::owned(len, bytes, bytes, Materializes::To(DType::Datetime));
            if dtype.is_instance(&ctx.arrow_dtype_cls)? {
                let array = obj.getattr_opt("array")?.unwrap_or_else(|| obj.clone());
                let returned = array.call_method0("__arrow_array__")?.get_type();
                let arrow_type = dtype.getattr("pyarrow_dtype")?;
                return Ok((budget, PandasRead::ArrowDatetime { array, returned, arrow_type }, None, Layout::Any));
            }
            // `.values` is the instants' `datetime64` array, whatever their zone
            return Ok((budget, PandasRead::Datetime, None, Layout::Exact(NumpyKind::Instant, 8)));
        }

        // 2. Extension dtypes (`Int*`, `UInt*`, `Float*`, `boolean`, `string`, `Sparse`,
        //    `Categorical`, `ArrowDtype`, or nullable test doubles). An `Interval` one, of
        //    any subtype, has no volas dtype: refused from its dtype, never converted.
        if ctx.types.call_method1("is_extension_array_dtype", (dtype,))?.extract::<bool>()? {
            if dtype.is_instance(&ctx.interval_dtype_cls)? {
                return Err(crate::coerce::column_value_error());
            }
            let arr = obj.getattr_opt("array")?.unwrap_or_else(|| obj.clone());
            if arr.is_instance(&ctx.base_masked_cls)? {
                let data = arr.getattr("_data")?.cast_into::<PyUntypedArray>()?;
                let mask = arr.getattr("_mask")?.cast_into::<PyUntypedArray>()?;
                let pair = MaskedPair::admit_declared(PANDAS_MASKED, data, mask, declared)?;
                let retained = pair.retained_bytes();
                let budget = ColumnBudget::owned(pair.len(), retained, retained, Materializes::To(pair.output_dtype()));
                return Ok((budget, PandasRead::BaseMasked { pair: Box::new(pair) }, None, Layout::Any));
            }

            let is_sparse = dtype.is_instance(&ctx.sparse_dtype_cls)?;
            if !is_sparse {
                let is_int = ctx.types.call_method1("is_integer_dtype", (dtype,))?.extract::<bool>()?;
                let is_bool = ctx.types.call_method1("is_bool_dtype", (dtype,))?.extract::<bool>()?;
                let is_str = ctx.types.call_method1("is_string_dtype", (dtype,))?.extract::<bool>()?;
                if is_int || is_bool || is_str {
                    let kind = if is_int {
                        let is_i32 = resolve_numpy_descr(dtype)?
                            .is_some_and(|d| NumpyKind::of_dtype(&d) == NumpyKind::Signed && d.itemsize() == 4);
                        if is_i32 { MaskedListKind::I32 } else { MaskedListKind::I64 }
                    } else if is_bool {
                        MaskedListKind::Bool
                    } else {
                        MaskedListKind::Str
                    };
                    // a `string[python]` array's cells are Python objects read in place;
                    // another string array's text exists only once `tolist()` makes it
                    let text = match kind {
                        MaskedListKind::Str => python_string_cells(&arr)?
                            .map(|cells| object_array_bytes(&cells))
                            .transpose()?
                            .filter(|price| price.read)
                            .map(|price| price.bytes.max(kind.retained_bytes(len))),
                        _ => None,
                    };
                    let retained = text.unwrap_or_else(|| kind.retained_bytes(len));
                    // isna().to_numpy() (n) + missing_flags Vec<bool> (n) + tolist() (LIST_SLOT*n) + column
                    let peak = n
                        .saturating_mul(2u128.saturating_add(LIST_SLOT as u128))
                        .saturating_add(retained);
                    let budget = ColumnBudget::owned(len, peak, retained, Materializes::To(kind.dtype()));
                    return Ok((budget, PandasRead::MaskedList { declared, kind }, text, Layout::Any));
                }
            }

            // Sparse, Categorical, ArrowDtype(float), or any other extension dtype ->
            // `to_numpy()` allocates a dense NumPy array alongside the output column. Its
            // layout is one of the two pandas produces for the dtype ([`to_numpy_layouts`]),
            // priced at the wider in both buffers (`object` values listed by `tolist()`
            // first). Only a `datetime64` one keeps its dtype (a missing instant is `NaT`).
            let (src_bytes, retained, out, layout) = match resolve_numpy_descr(dtype)? {
                Some(descr) => {
                    let kind = NumpyKind::of_dtype(&descr);
                    Materializes::numpy(kind, descr.itemsize()).refuse()?;
                    let (plain, filled) = to_numpy_layouts(ctx, dtype)?;
                    let width = plain.1.max(filled.1) as u128;
                    let listed = [plain, filled].iter().any(|&(kind, _)| kind == NumpyKind::Object);
                    let slots = if listed { n.saturating_mul(LIST_SLOT as u128) } else { 0 };
                    let retained = converted_bytes(plain, len).max(converted_bytes(filled, len));
                    // the dtype is decided when both layouts pandas hands back materialize to it
                    let (plain_out, filled_out) =
                        (Materializes::numpy(plain.0, plain.1), Materializes::numpy(filled.0, filled.1));
                    let out = if kind == NumpyKind::Instant {
                        Materializes::To(DType::Datetime)
                    } else if plain_out == filled_out {
                        plain_out
                    } else {
                        Materializes::Undecided
                    };
                    (n.saturating_mul(width).saturating_add(slots), retained, out, Layout::Either(plain, filled))
                }
                None => (n.saturating_mul(8), n.saturating_mul(8), Materializes::Undecided, Layout::Any),
            };
            let peak = src_bytes.saturating_add(retained);
            let budget = ColumnBudget::owned(len, peak, retained, out);
            return Ok((budget, PandasRead::ToNumpy, None, layout));
        }

        // 3. Plain `object` dtype -> `tolist()` + `list_to_column`, the cells of its
        //    `object` values read in place.
        let descr = dtype.cast::<PyArrayDescr>()?;
        let kind = NumpyKind::of_dtype(descr);
        if kind == NumpyKind::Object {
            let price = object_values(obj, len)?.map(|values| object_array_bytes(&values)).transpose()?;
            let retained = price.map_or(n, |price| price.bytes);
            let text = price.filter(|price| price.read).map(|price| price.bytes);
            let peak = n.saturating_mul(2 * LIST_SLOT as u128).saturating_add(retained);
            let empty_index = is_index && len == 0;
            let out = if empty_index { Materializes::To(DType::Utf8) } else { Materializes::Undecided };
            let budget = ColumnBudget::owned(len, peak, retained, out);
            return Ok((budget, PandasRead::ObjectList { empty_index, declared }, text, Layout::Any));
        }

        // 4. Native NumPy dtype -> zero-copy `to_numpy()` + typed column conversion.
        let out = Materializes::numpy(kind, descr.itemsize());
        out.refuse()?;
        let retained = out.retained_bytes(descr.itemsize(), len);
        let budget = ColumnBudget::owned(len, retained, retained, out);
        // a NumPy-backed object's `to_numpy()` is its own values
        Ok((budget, PandasRead::ToNumpy, None, Layout::of(descr)))
    }
}

impl ColumnPlan for PandasColumnPlan<'_> {
    fn budget(&self) -> ColumnBudget {
        self.contract.budget()
    }

    fn admit_single(&self) -> PyResult<()> {
        let budget = &self.contract.budget();
        match &self.read {
            PandasRead::ArrowDatetime { .. } | PandasRead::Datetime | PandasRead::ToNumpy => {
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            PandasRead::BaseMasked { .. } => {
                volas_core::admit_bytes(budget.rows, budget.peak, "column values").map_err(pyerr)
            }
            PandasRead::MaskedList { declared, .. } | PandasRead::ObjectList { declared, .. } => {
                admit_cells(*declared, LIST_SLOT, "column values")?;
                if let Some(n) = *declared {
                    volas_core::admit_bytes(n, budget.peak, "column values").map_err(pyerr)?;
                }
                Ok(())
            }
        }
    }

    /// The object still of the planned type and dtype; its own length still the planned
    /// rows; a masked array's two buffers still the admitted pair.
    fn check_source(&self) -> PyResult<()> {
        self.contract.check_type(&self.obj)?;
        if !self.obj.getattr("dtype")?.eq(&self.dtype)? {
            return Err(self.contract.changed_dtype());
        }
        if let PandasRead::BaseMasked { pair } = &self.read {
            pair.check()?;
        }
        self.contract.check_rows(declared_cells(&self.obj)?.unwrap_or(0))
    }

    fn materialize(self, max_bytes: u64) -> PyResult<Column> {
        self.admit_single()?;
        let contract = self.contract.within(max_bytes);
        let planned = Some(&contract);
        match self.read {
            PandasRead::ArrowDatetime { array, returned, arrow_type } => {
                let arrow = array.call_method0("__arrow_array__")?;
                if !arrow.get_type().is(&returned) {
                    return Err(contract.returned_other("__arrow_array__()", &arrow, "Arrow")?);
                }
                if !arrow.getattr("type")?.eq(&arrow_type)? {
                    return Err(contract.changed_dtype());
                }
                contract.check_rows(declared_cells(&arrow)?.unwrap_or(0))?;
                crate::arrow::column_from_arrow_obj(
                    &arrow, volas_arrow::ImportOptions { copy: true, max_bytes: Some(max_bytes) },
                )
            }
            PandasRead::Datetime => crate::coerce::datetime_array_like_column(&self.obj, planned),
            PandasRead::BaseMasked { pair } => pair.read(),
            PandasRead::MaskedList { kind, .. } => masked_pandas_column(&self.obj, kind, planned),
            PandasRead::ObjectList { empty_index, .. } => {
                if empty_index {
                    return Ok(Column::str(Vec::new()));
                }
                let raw = self.obj.call_method0("tolist")?;
                let list = expect_list(&raw, "pandas object column tolist()")?;
                contract.check_rows(list.len())?;
                pandas_object_column(list, planned)
            }
            PandasRead::ToNumpy => {
                // the route reads a NumPy `ndarray` (never a subclass, a masked array, an
                // Arrow array or a list) of the planned layout and rows
                let values = self.obj.call_method0("to_numpy")?;
                let array = contract.check_values("to_numpy()", &values)?;
                plain_ndarray_to_column(array, CoerceDepth::ROOT.descend()?, planned)
            }
        }
    }
}

/// The cells of a pandas `string[python]` array (`StringArray`): its `object` NumPy
/// values, read in place; `None` for another string array.
fn python_string_cells<'py>(arr: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
    Ok(arr
        .getattr_opt("_ndarray")?
        .and_then(|cells| cells.cast_into::<PyUntypedArray>().ok())
        .filter(|cells| cells.ndim() == 1 && NumpyKind::of_dtype(&cells.dtype()) == NumpyKind::Object))
}

/// pandas represents missing cells in object columns as scalar NaNs; a string column is
/// admitted against the `planned` source's priced bytes.
fn pandas_object_column(list: &Bound<'_, PyList>, planned: Planned) -> PyResult<Column> {
    let is_nan = |item: &Bound<'_, PyAny>| -> PyResult<bool> {
        if let Ok(value) = item.cast::<PyFloat>() {
            return Ok(value.value().is_nan());
        }
        if crate::array_like::is_numpy_scalar(item)
            && crate::array_like::numpy_dtype(item)?.is_some_and(|dtype| NumpyKind::of_dtype(&dtype) == NumpyKind::Float)
        {
            return Ok(item.extract::<f64>()?.is_nan());
        }
        Ok(false)
    };
    let mut items = list.iter();
    for (i, item) in items.by_ref().enumerate() {
        if is_nan(&item)? {
            let normalized = list.get_slice(0, i);
            normalized.append(list.py().None())?;
            for item in items {
                if is_nan(&item)? {
                    normalized.append(list.py().None())?;
                } else {
                    normalized.append(item)?;
                }
            }
            return list_to_column(&normalized, planned);
        }
    }
    list_to_column(list, planned)
}

/// Extract present items from a pandas `tolist()` `PyList`, writing `filler` at masked
/// positions so missing cells are never converted, admitting storage against host memory.
fn masked_list_items<'py, T: FromPyObjectOwned<'py> + Copy>(
    list: &Bound<'py, PyList>,
    masked: &[bool],
    filler: impl Fn() -> T,
    storage: &'static str,
) -> PyResult<Vec<T>> {
    let mut out = volas_core::reserve_rows::<T>(list.len(), storage).map_err(pyerr)?;
    for (cell, &m) in list.iter().zip(masked) {
        out.push(if m { filler() } else { cell.extract::<T>().map_err(Into::into)? });
    }
    Ok(out)
}

/// Internal helper for `from_pandas` nullable `Int64` / `Int32` / `boolean` / `string`
/// columns that do not expose a `BaseMaskedArray` (e.g. `StringDtype`, `ArrowDtype`, or
/// test doubles). Callers admit declared length and peak bytes via `PandasColumnPlan`
/// before entering here; the cells `tolist()` hands back must be the `planned` rows, a
/// string column's bytes those it was priced at.
fn masked_pandas_column(
    s: &Bound<'_, PyAny>,
    kind: MaskedListKind,
    planned: Planned,
) -> PyResult<Column> {
    let raw_mask = s.call_method0("isna")?;
    let mask = if raw_mask.is_instance_of::<PyUntypedArray>() {
        raw_mask
    } else {
        raw_mask.call_method0("to_numpy")?
    };
    let masked = missing_flags(&mask)?;
    let raw = s.call_method0("tolist")?;
    let list = expect_list(&raw, "pandas column tolist()")?;
    check_planned(planned, list.len())?;
    Column::check_missing_mask(list.len(), &masked).map_err(pyerr)?;
    let dense = match kind {
        MaskedListKind::I32 => Column::i32(masked_list_items(list, &masked, || 0i32, "int32 values")?),
        MaskedListKind::I64 => Column::i64(masked_list_items(list, &masked, || 0i64, "int64 values")?),
        MaskedListKind::Bool => Column::bool(masked_list_items(list, &masked, || false, "bool values")?),
        MaskedListKind::Str => return masked_str_column_from_list(list, &masked, planned),
    };
    dense.with_missing_mask(&masked).map_err(pyerr)
}
