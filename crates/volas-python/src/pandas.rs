//! pandas input: a `pandas.DataFrame` as a volas frame (`from_pandas`), and a pandas
//! `Series`, `Index` or extension array as a column wherever volas reads one (a dict of
//! columns, an assignment, an index). The export to pandas (`to_pandas`) is
//! [`crate::pandas_export`]'s. pandas is imported lazily by the callers, so volas stays
//! pandas-free at import.
//!
//! A pandas input is planned from what pandas publishes — its type, its dtype and its
//! length — and read by its public conversions; the private backing a build may read
//! directly is [`crate::pandas_buffers`]'s alone.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyType};
use volas_core::{BufferKind, Column, DType, DataFrame, Index, Tz, ValiditySpec};

use crate::array_like::NumpyKind;
use crate::coerce::{expect_list, plain_ndarray_to_column, CoerceDepth};
use crate::frame_budget::{materialize_plans, preflight};
use crate::frame_input::{check_planned, object_array_bytes, object_values, ColumnBudget, ColumnPlan, Layout, PlannedSource};
use crate::materializes::Materializes;
use crate::sequence::{admit_cells, declared_cells, CellLayout, LIST_SLOT};
#[allow(unused_imports)]
use crate::*;

/// `DataFrame.from_pandas`: build a volas frame from a `pandas.DataFrame` — the faithful
/// inverse of `to_pandas` ([`crate::pandas_export::frame_to_pandas`]). Every column and
/// the index are refused by what they declare before any of them is read
/// ([`preflight`]); then each is planned and built by the one pandas plan
/// ([`PandasColumnPlan`]) a dict column, an assignment and an index use, and the index is
/// carried natively. pandas is imported lazily here, so volas stays pandas-free at import.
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
    if pdf.is_instance(&pd.getattr("DataFrame")?)? {
        for dtype in crate::sequence::sequence_iter(&pdf.getattr("dtypes")?)? {
            let materializes = declared_dtype(&ctx, &dtype?)?;
            crate::frame_input::check_column_dtype(materializes, None)?;
        }
    }
    preflight(&[], (!is_range).then_some(&idx), None)?;
    let mut names = Vec::with_capacity(labels.len());
    let mut series = Vec::with_capacity(labels.len());
    for (c, name) in labels {
        series.push(pdf.get_item(&c)?);
        names.push(name);
    }
    preflight(&series, (!is_range).then_some(&idx), None)?;
    let col_plans = series.iter().map(|s| PandasColumnPlan::inspect(&ctx, s, false)).collect::<PyResult<Vec<_>>>()?;
    let index_plan = if is_range { None } else { Some(PandasColumnPlan::inspect(&ctx, &idx, true)?) };
    let typed_datetime = index_plan.as_ref().is_some_and(|plan| plan.budget().dtype() == Some(DType::Datetime));
    let (cols, labels, _) = materialize_plans(col_plans, index_plan, None, &names)?;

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
        let sparse_dtype_cls = pd.getattr("SparseDtype")?;
        let categorical_dtype_cls = pd.getattr("CategoricalDtype")?;
        let interval_dtype_cls = pd.getattr("IntervalDtype")?;
        let arrow_dtype_cls = pd.getattr("ArrowDtype")?;
        let series_cls = pd.getattr("Series")?;
        Ok(Self {
            types,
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
        NumpyKind::Bool | NumpyKind::Signed | NumpyKind::Unsigned | NumpyKind::Float
        | NumpyKind::Complex | NumpyKind::Instant | NumpyKind::Duration | NumpyKind::FixedText
        | NumpyKind::VarText | NumpyKind::Binary | NumpyKind::Other =>
            Materializes::numpy(kind, itemsize).retained_bytes((kind, itemsize), len),
    }
}

/// Whether the pandas `dtype` holds Arrow or pandas intervals, which have no volas dtype:
/// recognized from the dtype's public type alone, before any pandas predicate or
/// conversion runs on it.
fn interval_dtype(ctx: &PandasInspectCtx<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<bool> {
    if dtype.is_instance(&ctx.interval_dtype_cls)? {
        return Ok(true);
    }
    if !dtype.is_instance(&ctx.arrow_dtype_cls)? {
        return Ok(false);
    }
    let arrow_type = dtype.getattr("pyarrow_dtype")?;
    dtype.py().import("pyarrow")?.getattr("types")?.call_method1("is_interval", (arrow_type,))?.is_truthy()
}

/// What the pandas input `v` declares it materializes to, from its public type and dtype
/// alone — no value, no length, no conversion: a NumPy dtype its own
/// ([`Materializes::numpy`]), an extension dtype nothing yet (its plan decides); an
/// interval dtype refused here. `None` for an object that is no pandas `Series`, `Index`
/// or extension array (or with pandas not loaded).
pub(crate) fn declared(v: &Bound<'_, PyAny>) -> PyResult<Option<Materializes>> {
    let Some(pd) = crate::array_like::loaded_module(v.py(), "pandas")? else { return Ok(None) };
    if !is_pandas_input(&pd, v)? {
        return Ok(None);
    }
    declared_dtype(&PandasInspectCtx::new(&pd)?, &v.getattr("dtype")?).map(Some)
}

fn declared_dtype(ctx: &PandasInspectCtx<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<Materializes> {
    if interval_dtype(ctx, dtype)? {
        return Err(crate::coerce::column_value_error());
    }
    Ok(match dtype.cast::<PyArrayDescr>() {
        Ok(descr) => Materializes::numpy(NumpyKind::of_dtype(descr), descr.itemsize()),
        Err(_) => Materializes::Undecided,
    })
}

/// Whether `v` is a pandas `Index`, `Series` or extension array.
fn is_pandas_input(pd: &Bound<'_, PyModule>, v: &Bound<'_, PyAny>) -> PyResult<bool> {
    let extension_array = pd.getattr("api")?.getattr("extensions")?.getattr("ExtensionArray")?;
    Ok(v.is_instance(&pd.getattr("Index")?)? || v.is_instance(&pd.getattr("Series")?)? || v.is_instance(&extension_array)?)
}

/// The bytes a nullable column of `rows` cells of `dtype` retains: its values and a
/// validity bitmap (a float's missing cell is `NaN`), a string one its offsets and
/// bitmap — its text admitted from the frame's budget as it is copied.
fn nullable_bytes(dtype: DType, rows: usize) -> u128 {
    match dtype {
        DType::Utf8 => crate::sequence::str_column_bytes(rows, 0, true),
        dtype => {
            let validity = if dtype.is_float() || rows == 0 { ValiditySpec::None } else { ValiditySpec::Bitmap { rows } };
            BufferKind::FixedColumn { dtype, rows, spare: 0, validity }.bytes()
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
    /// A nullable `Int*` / `UInt*` / `Float*` / `boolean` or string array of this
    /// dtype: read from its private backing when the build adapter finds one
    /// ([`crate::pandas_buffers`]), else through its public `tolist()`.
    Nullable { declared: Option<usize>, dtype: DType, public_mask: bool },
    ObjectList { empty_index: bool, declared: Option<usize> },
    ToNumpy,
}

impl<'py> PandasColumnPlan<'py> {
    /// The plan of a pandas `Series`, `Index` or extension array — a NumPy-backed one
    /// read by its own `to_numpy(copy=False)` at its NumPy width, the same plan a dict
    /// column, an assignment, an index and `from_pandas` use; `None` for any other object,
    /// and for a non-empty `object` one, whose cells are read as an array-like's.
    pub(crate) fn for_array_like(obj: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        let Some(pd) = crate::array_like::loaded_module(obj.py(), "pandas")? else { return Ok(None) };
        if !is_pandas_input(&pd, obj)? {
            return Ok(None);
        }
        let is_index = obj.is_instance(&pd.getattr("Index")?)?;
        let objects = obj
            .getattr("dtype")?
            .cast::<PyArrayDescr>()
            .is_ok_and(|descr| NumpyKind::of_dtype(descr) == NumpyKind::Object);
        if objects && !(is_index && declared_cells(obj)? == Some(0)) {
            return Ok(None);
        }
        Self::inspect(&PandasInspectCtx::new(&pd)?, obj, is_index).map(Some)
    }

    /// A Python-backed nullable string array returns an existing scalar through
    /// indexing. Count it without asking for its private buffer or building an array.
    pub(crate) fn read_text_price(&mut self) -> PyResult<()> {
        if !matches!(self.read, PandasRead::Nullable { dtype: DType::Utf8, public_mask: false, .. }) {
            return Ok(());
        }
        let array = self.obj.getattr_opt("array")?.unwrap_or_else(|| self.obj.clone());
        let pd = self.obj.py().import("pandas")?;
        if !array.get_type().is(&pd.getattr("arrays")?.getattr("StringArray")?) {
            return Ok(());
        }
        let rows = self.contract.rows();
        if array.len()? != rows {
            return Ok(());
        }
        let mut utf8 = crate::sequence::Utf8Counter::default();
        let mut payload = 0u128;
        let mut missing = false;
        for row in 0..rows {
            let cell = array.get_item(row)?;
            if let Ok(text) = cell.cast::<PyString>() {
                payload = payload.saturating_add(utf8.count(text)? as u128);
            } else {
                missing = true;
            }
        }
        self.contract.price_text_column(crate::sequence::str_column_bytes(rows, payload, missing));
        Ok(())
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

        // 0. An interval dtype (pandas' own, or an Arrow one) has no volas dtype: refused
        //    from its type, before any predicate or conversion runs on it.
        if interval_dtype(ctx, dtype)? {
            return Err(crate::coerce::column_value_error());
        }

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
        //    `Categorical`, `ArrowDtype`, or nullable test doubles), planned from their
        //    public dtype and length.
        if ctx.types.call_method1("is_extension_array_dtype", (dtype,))?.extract::<bool>()? {
            let is_sparse = dtype.is_instance(&ctx.sparse_dtype_cls)?;
            let predicate = |name: &str| -> PyResult<bool> { ctx.types.call_method1(name, (dtype,))?.extract() };
            let arrow_float = dtype.is_instance(&ctx.arrow_dtype_cls)? && predicate("is_float_dtype")?;
            if !is_sparse && !arrow_float {
                let nullable = if predicate("is_string_dtype")? {
                    Some(DType::Utf8)
                } else if predicate("is_bool_dtype")? {
                    Some(DType::Bool)
                } else if predicate("is_integer_dtype")? || predicate("is_float_dtype")? {
                    // the width its public NumPy dtype keeps, as a NumPy array of it reads
                    resolve_numpy_descr(dtype)?
                        .and_then(|descr| Materializes::numpy(NumpyKind::of_dtype(&descr), descr.itemsize()).dtype())
                } else {
                    None
                };
                if let Some(out) = nullable {
                    let retained = nullable_bytes(out, len);
                    // tolist() (LIST_SLOT*n), the int64 / float64 a narrow dtype is read
                    // through, and the column; a private backing's direct read holds less
                    let wide = match out {
                        DType::I32 => nullable_bytes(DType::I64, len),
                        DType::F32 => nullable_bytes(DType::F64, len),
                        DType::I64 | DType::F64 | DType::Bool | DType::Utf8 | DType::Datetime => 0,
                    };
                    // A compatible object or a Series subclass may supply its own
                    // public missing mask and must see its conversion callbacks.
                    let public_mask = !is_pandas_input(&ctx.pd, obj)?
                        || (obj.is_instance(&ctx.series_cls)? && !obj.get_type().is(&ctx.series_cls));
                    let mask_bytes = if public_mask { 2 * n } else { 0 };
                    let peak = n.saturating_mul(LIST_SLOT as u128).saturating_add(wide)
                        .saturating_add(retained).saturating_add(mask_bytes);
                    let budget = ColumnBudget::owned(len, peak, retained, Materializes::To(out));
                    let read = PandasRead::Nullable { declared, dtype: out, public_mask };
                    return Ok((budget, read, None, Layout::Any));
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
        let retained = out.retained_bytes((kind, descr.itemsize()), len);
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
            PandasRead::Nullable { declared, .. } | PandasRead::ObjectList { declared, .. } => {
                admit_cells(*declared, LIST_SLOT, "column values")?;
                if let Some(n) = *declared {
                    volas_core::admit_bytes(n, budget.peak, "column values").map_err(pyerr)?;
                }
                Ok(())
            }
        }
    }

    /// The object still of the planned type and dtype, its own length still the planned
    /// rows. A private backing is checked by the build adapter that reads it.
    fn check_source(&self) -> PyResult<()> {
        self.contract.check_type(&self.obj)?;
        if !self.obj.getattr("dtype")?.eq(&self.dtype)? {
            return Err(self.contract.changed_dtype());
        }
        if matches!(self.read, PandasRead::Nullable { public_mask: false, .. }) {
            // The checked numeric backing validates rank before its row count.
            return Ok(());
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
            PandasRead::Nullable { dtype, public_mask, .. } => nullable_column(&self.obj, dtype, &contract, public_mask),
            PandasRead::ObjectList { empty_index, .. } => {
                if empty_index {
                    return Ok(Column::str(Vec::new()));
                }
                let raw = self.obj.call_method0("tolist")?;
                let list = expect_list(&raw, "pandas object column tolist()")?;
                contract.check_rows(list.len())?;
                // pandas spells a missing cell of an `object` column as a float `NaN` too
                CellLayout::read_object(list.iter(), list.len())?.build(|| list.iter(), planned)
            }
            PandasRead::ToNumpy => {
                // the route reads a NumPy `ndarray` (never a subclass, a masked array, an
                // Arrow array or a list) of the planned layout and rows, pandas' own
                // values where it holds NumPy ones
                let kwargs = PyDict::new(self.obj.py());
                kwargs.set_item("copy", false)?;
                let values = self.obj.call_method("to_numpy", (), Some(&kwargs))?;
                let array = contract.check_values("to_numpy()", &values)?;
                plain_ndarray_to_column(array, CoerceDepth::ROOT.descend()?, planned)
            }
        }
    }
}

/// A nullable pandas column of the planned `dtype`: read directly from the private
/// `(values, mask)` pair the build adapter admits ([`crate::pandas_buffers::masked_pair`])
/// or from the `object` cells of a `string[python]` array — the text copied from those
/// checked cells within what the frame leaves the column — else from the cells its
/// public `tolist()` hands back, each read by the declared dtype's scalar rules (a
/// missing cell missing). A narrow dtype is read through its wide one.
fn nullable_column(
    obj: &Bound<'_, PyAny>, dtype: DType, contract: &PlannedSource<'_>, public_mask: bool,
) -> PyResult<Column> {
    let mask = if public_mask { Some(read_public_mask(obj, contract)?) } else { None };
    let arr = obj.getattr_opt("array")?.unwrap_or_else(|| obj.clone());
    if dtype == DType::Utf8 {
        if let Some(cells) = crate::pandas_buffers::string_cells(&arr, contract.rows())? {
            contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
            let cells = cells.cast::<numpy::PyArray1<Py<PyAny>>>()?;
            let py = obj.py();
            let read = || (0..contract.rows()).map_while(|i| {
                if mask.as_ref().is_some_and(|mask| mask[i]) { Some(py.None().into_bound(py)) }
                else { cells.get_owned([i]).map(|cell| cell.into_bound(py)) }
            });
            return crate::sequence::declared_column(read, contract.rows(), DType::Utf8, Some(contract));
        }
    } else if !public_mask {
        if let Some(pair) = crate::pandas_buffers::masked_pair(&arr, dtype)? {
            contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
            pair.check_declared_rows(contract.rows())?;
            return pair.read();
        }
    }
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    let raw = obj.call_method0("tolist")?;
    let list = expect_list(&raw, "pandas column tolist()")?;
    check_planned(Some(contract), list.len())?;
    let read_as = match dtype {
        DType::I32 => DType::I64,
        DType::F32 => DType::F64,
        DType::I64 | DType::F64 | DType::Bool | DType::Utf8 | DType::Datetime => dtype,
    };
    let cells = || list.iter().enumerate().map(|(i, cell)| {
        if mask.as_ref().is_some_and(|mask| mask[i]) { obj.py().None().into_bound(obj.py()) } else { cell }
    });
    let col = crate::sequence::declared_column(cells, list.len(), read_as, Some(contract))?;
    if read_as == dtype { Ok(col) } else { col.convert_lossless(dtype).map_err(pyerr) }
}

fn read_public_mask(obj: &Bound<'_, PyAny>, contract: &PlannedSource<'_>) -> PyResult<Vec<bool>> {
    let raw = obj.call_method0("isna")?;
    let flags = if raw.is_instance_of::<PyUntypedArray>() { raw } else { raw.call_method0("to_numpy")? };
    if flags.is_instance_of::<PyUntypedArray>() {
        admit_cells(declared_cells(&flags)?, 1, "missing-value flags")?;
    }
    let mask = match crate::numpy_input::numpy_bools(&flags)? {
        Some(mask) => mask,
        None => crate::sequence::sequence_items(&flags, "missing-value flags")?,
    };
    if obj.is_instance(&obj.py().import("pandas")?.getattr("Series")?)? {
        contract.check_rows(mask.len())?;
    }
    Column::check_missing_mask(contract.rows(), &mask).map_err(pyerr)?;
    Ok(mask)
}
