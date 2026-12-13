//! pandas input: a `pandas.DataFrame` as a volas frame (`from_pandas`), and a pandas
//! `Series`, `Index` or extension array as a column wherever volas reads one (a dict of
//! columns, an assignment, an index). The export to pandas (`to_pandas`) is
//! [`crate::pandas_export`]'s. pandas is imported lazily by the callers, so volas stays
//! pandas-free at import.
//!
//! A pandas input is planned from what pandas publishes — its type, its dtype and its
//! length — and read by its public conversions; private backing reads are checked
//! against the admitted plan before allocating.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyType};
use volas_core::{Column, DType, DataFrame, FloatNaNMode, Index, MaterializationPlan, MemoryBudget, Tz};

use crate::array_like::{Materializes, NumpyKind};
use crate::arrow::arrow_materializes;
use crate::coerce::{expect_list, plain_ndarray_to_column, CoerceDepth};
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::frame_budget::{materialize_plans, note_column_declaration_error};
use crate::frame_input::{
    check_column_dtype, check_index_dtype, declared as input_declared, fixed_bytes, mask_bytes,
    object_array_bytes, object_values, ColumnBudget, ColumnPlan, Layout, PlannedSource,
};
use crate::masked_array::{MaskedPair, PANDAS_MASKED};
use crate::sequence::{admit_cells, declared_cells, CellLayout, SequenceSnapshot, LIST_SLOT};

/// `DataFrame.from_pandas`: build a volas frame from a `pandas.DataFrame` — the faithful
/// inverse of `to_pandas` ([`crate::pandas_export::frame_to_pandas`]). Check the index
/// declaration first, then the column declarations, before reading any values. The
/// same [`PandasColumnPlan`] builds dict columns, assignments and indices.
pub(crate) fn frame_from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>, mode: Option<FloatNaNMode>) -> PyResult<PyDataFrame> {
    let pd = py.import("pandas")?;
    let type_error = || crate::errors::type_err("expected a pandas.DataFrame with columns and an index");
    let ctx = PandasInspectCtx::new(&pd)?;
    let idx = pdf.getattr_opt("index")?.ok_or_else(type_error)?;
    let is_range = idx.is_instance(&pd.getattr("RangeIndex")?)?;
    if !is_range {
        check_index_dtype(input_declared(&idx)?)?;
    }

    let columns = pdf.getattr_opt("columns")?.ok_or_else(type_error)?;
    let mut seen = std::collections::HashSet::new();
    let mut labels = Vec::new();
    for c in crate::sequence::sequence_iter(&columns)? {
        let c = c?;
        let name = c.str()?.to_string();
        if !seen.insert(name.clone()) {
            let error = crate::errors::val_err(format!(
                "duplicate column name {name:?} after stringification"
            ));
            note_column_declaration_error(py, &error, Some(&name));
            return Err(error);
        }
        labels.push((c, name));
    }
    let is_frame = pdf.is_instance(&pd.getattr("DataFrame")?)?;
    if is_frame {
        for (pos, dtype) in crate::sequence::sequence_iter(&pdf.getattr("dtypes")?)?.enumerate() {
            dtype.and_then(|dtype| declared_dtype(&ctx, &dtype))
                .and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| {
                    note_column_declaration_error(py, error, labels.get(pos).map(|(_, name)| name.as_str()));
                })?;
        }
    }
    let mut names = Vec::with_capacity(labels.len());
    let mut series = Vec::with_capacity(labels.len());
    for (c, name) in labels {
        series.push(pdf.get_item(&c)?);
        names.push(name);
    }
    if !is_frame {
        for (s, name) in series.iter().zip(&names) {
            input_declared(s).and_then(|materializes| check_column_dtype(materializes, None))
                .inspect_err(|error| note_column_declaration_error(py, error, Some(name)))?;
        }
    }
    let col_plans = series.iter().map(|s| PandasColumnPlan::inspect(&ctx, s, false, mode)).collect::<PyResult<Vec<_>>>()?;
    let index_plan = if is_range { None } else { Some(PandasColumnPlan::inspect(&ctx, &idx, true, None)?) };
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
    let raw_start = idx.getattr("start")?;
    let start_int = crate::convert::integer_argument(&raw_start, "start")?;
    let first = match crate::convert::try_py_int_i64(&start_int) {
        Some(v) => v,
        None if len == 0 => return Ok(Index::positional(0).map_err(pyerr)?.with_name(name)),
        None => return Err(pyerr(volas_core::numeric::exact_wide_int_overflow(
            volas_core::numeric::ExactTarget::I64,
            &start_int,
        ))),
    };
    let raw_step = idx.getattr("step")?;
    let step_int = crate::convert::integer_argument(&raw_step, "step")?;
    let step = match step_int.extract::<i128>() {
        Ok(v) => v,
        Err(error) if len <= 1 && error.is_instance_of::<PyOverflowError>(idx.py()) => {
            if step_int.lt(0)? { -1 } else { 1 }
        }
        Err(error) if error.is_instance_of::<PyOverflowError>(idx.py()) => {
            return Err(pyerr(volas_core::VolasError::Overflow(format!(
                "step {step_int} is out of the int64 range"
            ))));
        }
        Err(error) => return Err(error),
    };
    if (first, step) == (0, 1) {
        Ok(Index::positional(len).map_err(pyerr)?.with_name(name))
    } else {
        Index::integer_range(name, first, step, len).map_err(pyerr)
    }
}

/// Cached pandas type-inspection handles, borrowed across all columns of one
/// `from_pandas` call.
struct PandasInspectCtx<'py> {
    types: Bound<'py, PyAny>,
    sparse_dtype_cls: Bound<'py, PyAny>,
    categorical_dtype_cls: Bound<'py, PyAny>,
    interval_dtype_cls: Bound<'py, PyAny>,
    arrow_dtype_cls: Bound<'py, PyAny>,
    numpy_array_cls: Bound<'py, PyAny>,
    extension_array_cls: Bound<'py, PyAny>,
    series_cls: Bound<'py, PyAny>,
    index_cls: Bound<'py, PyAny>,
    pd: Bound<'py, PyModule>,
}

impl<'py> PandasInspectCtx<'py> {
    fn new(pd: &Bound<'py, PyModule>) -> PyResult<Self> {
        let api = pd.getattr("api")?;
        Ok(Self {
            types: api.getattr("types")?,
            sparse_dtype_cls: pd.getattr("SparseDtype")?,
            categorical_dtype_cls: pd.getattr("CategoricalDtype")?,
            interval_dtype_cls: pd.getattr("IntervalDtype")?,
            arrow_dtype_cls: pd.getattr("ArrowDtype")?,
            numpy_array_cls: pd.getattr("arrays")?.getattr("NumpyExtensionArray")?,
            extension_array_cls: api.getattr("extensions")?.getattr("ExtensionArray")?,
            series_cls: pd.getattr("Series")?,
            index_cls: pd.getattr("Index")?,
            pd: pd.clone(),
        })
    }

    fn is_pandas_input(&self, v: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(v.is_instance(&self.index_cls)?
            || v.is_instance(&self.series_cls)?
            || v.is_instance(&self.extension_array_cls)?)
    }
}

/// Resolve the underlying NumPy `dtype` descriptor of an extension pandas dtype
/// including the subtype of a sparse dtype.
fn resolve_numpy_descr<'py>(dtype: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyArrayDescr>>> {
    for attr in ["numpy_dtype", "subtype"] {
        if let Some(d) = dtype.getattr_opt(attr)?.and_then(|d| d.cast_into::<PyArrayDescr>().ok()) {
            return Ok(Some(d));
        }
    }
    Ok(None)
}

/// The NumPy layouts pandas' `to_numpy()` hands back for values of the extension dtype
/// `dtype`, asked of pandas itself through its public constructors: without a filled or
/// missing cell (an empty array of the dtype), and with one (a sparse array of its fill
/// value or another array of its missing value).
fn to_numpy_layouts(ctx: &PandasInspectCtx<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<((NumpyKind, usize), (NumpyKind, usize))> {
    let py = dtype.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    let array = ctx.pd.getattr("array")?;
    let empty = array.call((PyList::empty(py),), Some(&kwargs))?;
    let filled = if dtype.is_instance(&ctx.sparse_dtype_cls)? {
        let cells = PyList::new(py, [dtype.getattr("fill_value")?])?;
        ctx.pd.getattr("arrays")?.getattr("SparseArray")?.call((cells,), Some(&kwargs))?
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
        | NumpyKind::VarText | NumpyKind::Bytes | NumpyKind::Void | NumpyKind::Other =>
            Materializes::numpy(kind, itemsize).retained_bytes((kind, itemsize), len) + mask_bytes(len),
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
    if dtype.is_instance(&ctx.arrow_dtype_cls)? {
        return arrow_materializes(&dtype.getattr("pyarrow_dtype")?);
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
/// validity bitmap, a string one its offsets and
/// bitmap — its text admitted from the frame's budget as it is copied.
fn nullable_bytes(dtype: DType, rows: usize) -> u128 {
    match dtype {
        DType::Utf8 => crate::sequence::str_column_bytes(rows, 0, true),
        dtype => fixed_bytes(dtype, rows, true),
    }
}

fn public_list_slots(rows: usize, public_mask: bool) -> u128 {
    // Python `list` + Rust `SequenceSnapshot` handle table (+ optional bool mask).
    let slot = 2 * LIST_SLOT + if public_mask { 2 } else { 0 };
    (rows as u128).saturating_mul(slot as u128)
}

fn public_list_scratch(dtype: DType, rows: usize, public_mask: bool) -> u128 {
    let wide = match dtype {
        DType::I32 => nullable_bytes(DType::I64, rows),
        DType::F32 => nullable_bytes(DType::F64, rows),
        DType::I64 | DType::F64 | DType::Bool | DType::Utf8 | DType::Datetime => 0,
    };
    public_list_slots(rows, public_mask).saturating_add(wide)
}

/// The public array of a Series or Index, or the array itself for a standalone input.
fn pandas_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    Ok(obj.getattr_opt("array")?.unwrap_or_else(|| obj.clone()))
}

fn checked_pandas_array<'py>(obj: &Bound<'py, PyAny>, planned: &Bound<'py, PyType>) -> PyResult<Bound<'py, PyAny>> {
    let array = pandas_array(obj)?;
    if !array.get_type().is(planned) {
        return Err(crate::errors::val_err("pandas backing array changed type after admission"));
    }
    Ok(array)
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
    /// An Arrow-backed array exposes its original physical validity.
    Arrow { values: Bound<'py, PyAny> },
    Categorical { categories: Box<PandasColumnPlan<'py>> },
    SparseMissing { values: Bound<'py, PyUntypedArray>, count: usize, materializes: Materializes, fill_nan: bool },
    Datetime,
    /// The checked backing of an exact pandas nullable numeric or boolean array.
    DirectMasked { array_type: Bound<'py, PyType>, dtype: DType, layout: (NumpyKind, usize) },
    /// The checked backing of an exact pandas StringArray.
    DirectText { array_type: Bound<'py, PyType> },
    /// Public conversion, with the object's missing flags when it supplies them.
    PublicList { declared: Option<usize>, dtype: DType, public_mask: bool },
    ObjectList { empty_index: bool, declared: Option<usize> },
    ToNumpy,
}

impl<'py> PandasColumnPlan<'py> {
    /// Plan a pandas Series, Index or extension array through the same reader in every entry point.
    pub(crate) fn for_array_like(obj: &Bound<'py, PyAny>, mode: Option<FloatNaNMode>) -> PyResult<Option<Self>> {
        let Some(pd) = crate::array_like::loaded_module(obj.py(), "pandas")? else { return Ok(None) };
        if !is_pandas_input(&pd, obj)? {
            return Ok(None);
        }
        let is_index = obj.is_instance(&pd.getattr("Index")?)?;
        Self::inspect(&PandasInspectCtx::new(&pd)?, obj, is_index, mode).map(Some)
    }

    /// A Python-backed nullable string array returns an existing scalar through
    /// indexing. Count it without asking for its private buffer or building an array.
    pub(crate) fn read_text_price(&mut self) -> PyResult<()> {
        let PandasRead::DirectText { array_type } = &self.read else {
            return Ok(());
        };
        let array = pandas_array(&self.obj)?;
        if !array.get_type().is(array_type) {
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

    fn inspect(
        ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>, is_index: bool, mode: Option<FloatNaNMode>,
    ) -> PyResult<Self> {
        Self::inspect_at(ctx, obj, is_index, mode, CoerceDepth::ROOT)
    }

    fn inspect_at(
        ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>, is_index: bool, mode: Option<FloatNaNMode>, depth: CoerceDepth,
    ) -> PyResult<Self> {
        let source = if is_index {
            "pandas Index"
        } else if obj.is_instance(&ctx.series_cls)? {
            "pandas Series"
        } else {
            "pandas array"
        };
        let dtype = obj.getattr("dtype")?;
        // StringArray also derives from NumpyExtensionArray, but its StringDtype
        // must take the nullable string route.
        let read_dtype = if obj.is_instance(&ctx.numpy_array_cls)? {
            dtype.getattr_opt("numpy_dtype")?.unwrap_or_else(|| dtype.clone())
        } else {
            dtype.clone()
        };
        let mode = mode.unwrap_or(if read_dtype.is_instance_of::<PyArrayDescr>() || dtype.is_instance(&ctx.sparse_dtype_cls)? {
            FloatNaNMode::AsNA
        } else {
            FloatNaNMode::Preserve
        });
        let (budget, read, text, layout) = Self::inspect_read(ctx, obj, &read_dtype, (source, is_index), mode, depth)?;
        let contract = PlannedSource::new(source, layout, budget).typed(obj).with_mode(mode);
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
        (source, is_index): (&str, bool),
        mode: FloatNaNMode,
        depth: CoerceDepth,
    ) -> PyResult<(ColumnBudget, PandasRead<'py>, Option<u128>, Layout)> {
        let declared = declared_cells(obj)?;
        let len = declared.unwrap_or(0);
        let n = len as u128;

        // 0. An interval dtype (pandas' own, or an Arrow one) has no volas dtype: refused
        //    from its type, before any predicate or conversion runs on it.
        if interval_dtype(ctx, dtype)? {
            return Err(crate::coerce::column_value_error());
        }

        let arrow_type = dtype.getattr_opt("pyarrow_dtype")?;
        let arrow_string = dtype.getattr_opt("storage")?.is_some_and(|storage| {
            storage.extract::<String>().is_ok_and(|storage| storage == "pyarrow")
        });
        if dtype.is_instance(&ctx.arrow_dtype_cls)? || arrow_string {
            if arrow_string {
                // An owned string column needs its offsets even before pricing text or NA.
                let offsets = crate::sequence::str_column_bytes(len, 0, false);
                volas_core::admit_bytes(len, offsets, "column values").map_err(pyerr)?;
            }
            // The protocol shares the existing Arrow data. Keep that object to
            // recognize an unchanged source at materialization.
            let values = pandas_array(obj)?.call_method0("__arrow_array__")?;
            let actual_type = values.getattr("type")?;
            let changed_dtype = match arrow_type {
                Some(expected) => !actual_type.eq(&expected)?,
                None => arrow_materializes(&actual_type)?.dtype() != Some(DType::Utf8),
            };
            if changed_dtype {
                return Err(crate::errors::val_err(format!("{source} Arrow values have a different dtype")));
            }
            let actual = values.len()?;
            if actual != len {
                return Err(crate::errors::val_err(format!("{source} has {actual} Arrow rows but declares {len}")));
            }
            let budget = crate::arrow::owned_column_budget(&values, mode)?;
            return Ok((budget, PandasRead::Arrow { values }, None, Layout::Any));
        }

        if dtype.is_instance(&ctx.categorical_dtype_cls)? {
            let categories = dtype.getattr("categories")?;
            let categories = Box::new(Self::inspect_at(ctx, &categories, true, Some(mode), depth.descend()?)?);
            let category = categories.budget();
            let retained = category.dtype().map_or(n + mask_bytes(len), |dtype| nullable_bytes(dtype, len));
            let peak = gather_slots(len).saturating_add(category.peak.max(category.retained.saturating_add(retained)));
            let budget = ColumnBudget::owned(len, peak, retained, category.materializes);
            return Ok((budget, PandasRead::Categorical { categories }, None, Layout::Any));
        }

        if dtype.is_instance(&ctx.sparse_dtype_cls)? {
            let fill = dtype.getattr("fill_value")?;
            if ctx.pd.call_method1("isna", (&fill,))?.is_truthy()? {
                let fill_nan = mode == FloatNaNMode::Preserve && crate::array_like::is_float_nan(&fill);
                let values = pandas_array(obj)?.getattr("sp_values")?.cast_into::<PyUntypedArray>()?;
                let descr = dtype.getattr("subtype")?.cast_into::<PyArrayDescr>()?;
                let layout = (NumpyKind::of_dtype(&descr), descr.itemsize());
                let out = Materializes::numpy(layout.0, layout.1);
                out.refuse()?;
                let retained = converted_bytes(layout, len);
                let count = values.len();
                let compact = converted_bytes(layout, count);
                let list = if sparse_values_need_list(out, layout) {
                    count as u128 * LIST_SLOT as u128
                } else {
                    0
                };
                let gather_peak = retained.saturating_add(compact).saturating_add(gather_slots(len))
                    .saturating_add(list.max(count as u128 * size_of::<i32>() as u128));
                let peak = if fill_nan { gather_peak.max(retained.saturating_mul(2)) } else { gather_peak };
                let budget = ColumnBudget::owned(len, peak, retained, out);
                return Ok((budget, PandasRead::SparseMissing { values, count, materializes: out, fill_nan }, None, Layout::of(&descr)));
            }
        }

        // Datetime arrays expose their UTC values at the native resolution.
        if ctx.types.call_method1("is_datetime64_any_dtype", (dtype,))?.extract::<bool>()? {
            let retained = nullable_bytes(DType::Datetime, len);
            let budget = ColumnBudget::owned(len, retained, retained, Materializes::To(DType::Datetime));
            return Ok((budget, PandasRead::Datetime, None, Layout::Exact(NumpyKind::Instant, 8)));
        }

        if ctx.types.call_method1("is_extension_array_dtype", (dtype,))?.extract::<bool>()? {
            let is_sparse = dtype.is_instance(&ctx.sparse_dtype_cls)?;
            let predicate = |name: &str| -> PyResult<bool> { ctx.types.call_method1(name, (dtype,))?.extract() };
            if !is_sparse {
                let nullable = if predicate("is_string_dtype")? {
                    Some((DType::Utf8, None))
                } else if predicate("is_bool_dtype")? {
                    Some((DType::Bool, Some((NumpyKind::Bool, 1))))
                } else if predicate("is_integer_dtype")? || predicate("is_float_dtype")? {
                    // the width its public NumPy dtype keeps, as a NumPy array of it reads
                    resolve_numpy_descr(dtype)?.and_then(|descr| {
                        let layout = (NumpyKind::of_dtype(&descr), descr.itemsize());
                        Materializes::numpy(layout.0, layout.1).dtype().map(|dtype| (dtype, Some(layout)))
                    })
                } else {
                    None
                };
                if let Some((out, layout)) = nullable {
                    // A compatible object or a Series or Index subclass may supply its own
                    // public missing mask and must see its conversion callbacks.
                    let ty = obj.get_type();
                    let public_mask = !ctx.is_pandas_input(obj)?
                        || (obj.is_instance(&ctx.series_cls)? && !ty.is(&ctx.series_cls))
                        || (obj.is_instance(&ctx.index_cls)? && !ty.is(&ctx.index_cls));
                    let direct = match layout {
                        Some(layout) if !public_mask => Self::direct_masked(ctx, obj, out, layout)?,
                        None if !public_mask && out == DType::Utf8 => {
                            let arr = backing_array(ctx, obj)?;
                            let array_type = arr.get_type();
                            (array_type.is(&ctx.pd.getattr("arrays")?.getattr("StringArray")?)
                                && arr.hasattr("_ndarray")?)
                                .then_some(PandasRead::DirectText { array_type })
                        }
                        _ => None,
                    };
                    // Native masks are borrowed. The reader charges a validity bitmap
                    // against the frame's remaining bytes only when it has missing rows.
                    let retained = if matches!(direct, Some(PandasRead::DirectMasked { .. })) {
                        fixed_bytes(out, len, false)
                    } else {
                        nullable_bytes(out, len)
                    };
                    let (peak, read) = direct.map_or_else(
                        || {
                            let peak = retained.saturating_add(public_list_scratch(out, len, public_mask));
                            (peak, PandasRead::PublicList { declared, dtype: out, public_mask })
                        },
                        |read| {
                            let extra = if matches!(read, PandasRead::DirectText { .. }) {
                                (len as u128).saturating_mul(LIST_SLOT as u128)
                            } else {
                                0
                            };
                            (retained.saturating_add(extra), read)
                        },
                    );
                    let budget = ColumnBudget::owned(len, peak, retained, Materializes::To(out));
                    return Ok((budget, read, None, Layout::Any));
                }
            }

            // A sparse array with a present fill or another extension may expand in to_numpy().
            // Price the larger of its published layouts alongside the final column.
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
            let price = object_values(obj, len)?.map(|values| object_array_bytes(&values, mode)).transpose()?;
            let retained = price.map_or(n.saturating_add(mask_bytes(len)), |price| price.bytes);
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
        let mask = if kind == NumpyKind::Float && mode == FloatNaNMode::AsNA
            || kind == NumpyKind::VarText { mask_bytes(len) } else { 0 };
        let retained = out.retained_bytes((kind, descr.itemsize()), len).saturating_add(mask);
        let budget = ColumnBudget::owned(len, retained, retained, out);
        // a NumPy-backed object's `to_numpy()` is its own values
        Ok((budget, PandasRead::ToNumpy, None, Layout::of(descr)))
    }

    fn direct_masked(
        ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>, dtype: DType, layout: (NumpyKind, usize),
    ) -> PyResult<Option<PandasRead<'py>>> {
        let class = match dtype {
            DType::Bool => "BooleanArray",
            DType::I32 | DType::I64 => "IntegerArray",
            DType::F32 | DType::F64 => "FloatingArray",
            DType::Datetime | DType::Utf8 => return Ok(None),
        };
        let arr = backing_array(ctx, obj)?;
        let array_type = arr.get_type();
        if !array_type.is(&ctx.pd.getattr("arrays")?.getattr(class)?)
            || !arr.hasattr("_data")?
            || !arr.hasattr("_mask")?
        {
            return Ok(None);
        }
        Ok(Some(PandasRead::DirectMasked { array_type, dtype, layout }))
    }
}

impl ColumnPlan for PandasColumnPlan<'_> {
    fn budget(&self) -> ColumnBudget {
        self.contract.budget()
    }

    fn admit_single(&self) -> PyResult<()> {
        let budget = &self.contract.budget();
        match &self.read {
            PandasRead::Arrow { .. } | PandasRead::Datetime | PandasRead::ToNumpy => {
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            PandasRead::DirectMasked { .. } | PandasRead::DirectText { .. } | PandasRead::Categorical { .. } | PandasRead::SparseMissing { .. } => {
                volas_core::admit_bytes(budget.rows, budget.peak, "column values").map_err(pyerr)
            }
            PandasRead::PublicList { declared, .. } | PandasRead::ObjectList { declared, .. } => {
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
        if matches!(self.read, PandasRead::DirectMasked { .. }
            | PandasRead::DirectText { .. }
            | PandasRead::PublicList { public_mask: false, .. }) {
            // These readers check the source's rows as they validate their inputs.
            return Ok(());
        }
        self.contract.check_rows(declared_cells(&self.obj)?.unwrap_or(0))
    }

    fn materialize(self, mut budget: MemoryBudget, column_name: Option<&str>) -> PyResult<Column> {
        if !matches!(self.read, PandasRead::DirectMasked { .. }) {
            self.admit_single()?;
            let plan = self.contract.budget();
            budget.check_transient(plan.rows, plan.peak, self.contract.source()).map_err(pyerr)?;
        }
        let sub_budget = budget.workspace(self.contract.source()).sub_budget(self.contract.rows(), 0).map_err(pyerr)?;
        let contract = self.contract.within(sub_budget).with_column_name(column_name);
        let planned = Some(&contract);
        match self.read {
            PandasRead::Arrow { values } => {
                const CONVERSION: &str = "__arrow_array__()";
                let current = pandas_array(&self.obj)?.call_method0("__arrow_array__")?;
                if !current.is(&values) {
                    if !current.get_type().is(values.get_type()) {
                        return Err(contract.returned_other(CONVERSION, &current, "Arrow")?);
                    }
                    if !current.getattr("type")?.eq(values.getattr("type")?)? {
                        return Err(contract.changed_dtype());
                    }
                    contract.check_rows(current.len()?)?;
                    let planned = contract.budget();
                    let current_budget = crate::arrow::owned_column_budget(&current, contract.mode())?;
                    if current_budget.peak > planned.peak || current_budget.retained > planned.retained {
                        return Err(crate::errors::val_err(format!(
                            "{} Arrow values changed their memory use after admission", contract.source()
                        )));
                    }
                }
                let max_bytes = u64::try_from(budget.remaining()).unwrap_or(u64::MAX);
                crate::arrow::column_from_arrow_obj(
                    &current, volas_arrow::ImportOptions { copy: true, max_bytes: Some(max_bytes), nan_to_na: contract.mode() },
                )
            }
            PandasRead::Categorical { categories } => {
                let array = pandas_array(&self.obj)?;
                let codes = array.getattr("codes")?.cast_into::<PyUntypedArray>()?;
                contract.check_rows(codes.len())?;
                let positions = category_positions(codes.as_any(), categories.budget().rows)?;
                let bytes = gather_slots(positions.len());
                let cat_budget = budget.workspace(contract.source()).sub_budget(categories.budget().rows, bytes).map_err(pyerr)?;
                let categories = (*categories).build(cat_budget, column_name)?;
                gather(categories, &positions, bytes, &mut budget)
            }
            PandasRead::SparseMissing { values, count, materializes, fill_nan } => {
                let rows = contract.rows();
                let array = pandas_array(&self.obj)?;
                if !array.getattr("sp_values")?.is(values.as_any()) {
                    return Err(contract.changed_dtype());
                }
                let indices = array.getattr("sp_index")?.call_method0("to_int_index")?.getattr("indices")?;
                let indices = crate::numpy_input::numpy_input::<i32>(&indices)?
                    .ok_or_else(|| crate::errors::type_err("sparse indices must be a 1-D int32 array"))?;
                if values.ndim() != 1 || values.len() != count || indices.len() != count {
                    return Err(crate::errors::val_err("sparse values and indices have different lengths"));
                }
                let mut positions = volas_core::repeat_rows(None, rows, "sparse positions").map_err(pyerr)?;
                let mut place = |at: usize, row: i32| -> PyResult<()> {
                    let row = usize::try_from(row).ok().and_then(|row| positions.get_mut(row))
                        .ok_or_else(|| crate::errors::val_err("sparse index is outside the column"))?;
                    if row.replace(at).is_some() {
                        return Err(crate::errors::val_err("sparse indices must be unique"));
                    }
                    Ok(())
                };
                match indices.values() {
                    crate::numpy_input::NumpyValues::Regular(values) =>
                        values.iter().copied().enumerate().try_for_each(|(i, row)| place(i, row))?,
                    crate::numpy_input::NumpyValues::Strided(values) =>
                        values.enumerate().try_for_each(|(i, row)| place(i, row))?,
                }
                drop(indices);
                let layout = (NumpyKind::of_dtype(&values.dtype()), values.dtype().itemsize());
                contract.check_layout(Some(layout))?;
                let retained = converted_bytes(layout, count);
                let values_budget = ColumnBudget::owned(count, retained, retained, materializes);
                let bytes = gather_slots(rows);
                let scratch = if sparse_values_need_list(materializes, layout) {
                    count as u128 * LIST_SLOT as u128
                } else {
                    0
                };
                let sub = budget.workspace("sparse values").sub_budget(count, bytes.saturating_add(scratch)).map_err(pyerr)?;
                let source = PlannedSource::of_array("sparse values", &values, values_budget)
                    .with_mode(contract.mode()).within(sub);
                let values = plain_ndarray_to_column(&values, CoerceDepth::ROOT.descend()?, Some(&source))?;
                let col = gather(values, &positions, bytes, &mut budget)?;
                drop(positions);
                if !fill_nan || !col.has_missing() { return Ok(col); }
                let cell = if col.dtype() == DType::F32 { Column::f32(vec![f32::NAN]) } else { Column::f64(vec![f64::NAN]) };
                let keep = volas_core::column::selection::Keep::ValidOrBeyondLimit { limit: None };
                volas_core::column::selection::Selection::new(&col, keep, volas_core::column::selection::Replacement::Cell(&cell))
                    .and_then(|s| s.execute(&mut budget)).map_err(pyerr)
            }
            PandasRead::Datetime => crate::coerce::datetime_array_like_column(&self.obj, planned),
            PandasRead::DirectMasked { array_type, dtype, layout } => {
                let array = checked_pandas_array(&self.obj, &array_type)?;
                read_masked(&array, &self.obj, &contract, dtype, layout, &budget)
            }
            PandasRead::DirectText { array_type } => {
                let array = checked_pandas_array(&self.obj, &array_type)?;
                let cells = string_cells(&array, contract.rows())?;
                contract.check_rows(declared_cells(&self.obj)?.unwrap_or(0))?;
                let cells = cells.cast::<numpy::PyArray1<Py<PyAny>>>()?;
                let py = self.obj.py();
                let sentinel = crate::array_like::NaSentinel::from_attr(&self.dtype, "na_value")?;
                let mut cells_vec = volas_core::reserve_rows(contract.rows(), "pandas string cells").map_err(pyerr)?;
                for i in 0..contract.rows() {
                    let cell = cells.get_owned([i]).ok_or_else(|| {
                        crate::errors::val_err("pandas string values changed length during conversion")
                    })?.into_bound(py);
                    cells_vec.push(if sentinel.matches(&cell) { py.None().into_bound(py) } else { cell });
                }
                crate::sequence::declared_column(&cells_vec, DType::Utf8, planned)
            }
            PandasRead::PublicList { dtype, public_mask, .. } => {
                public_nullable_column(&self.obj, dtype, contract, public_mask, &budget)
            }
            PandasRead::ObjectList { empty_index, .. } => {
                if empty_index {
                    return Ok(Column::str(Vec::new()));
                }
                let raw = self.obj.call_method0("tolist")?;
                let list = expect_list(&raw, "pandas object column tolist()")?;
                contract.check_rows(list.len())?;
                // pandas spells a missing cell of an `object` column as a float `NaN` too
                let scratch = (list.len() as u128).saturating_mul(2 * LIST_SLOT as u128);
                let sub = budget.workspace(contract.source()).sub_budget(list.len(), scratch).map_err(pyerr)?;
                let contract = contract.within(sub);
                let snap = SequenceSnapshot::from_list(list, contract.source())?;
                CellLayout::read_snapshot(&snap, contract.mode())?.build_snapshot(&snap, Some(&contract))
            }
            PandasRead::ToNumpy => {
                // the route reads a NumPy `ndarray` (never a subclass, a masked array, an
                // Arrow array or a list) of the planned layout and rows, pandas' own
                // values where it holds NumPy ones
                let kwargs = PyDict::new(self.obj.py());
                kwargs.set_item("copy", false)?;
                let values = self.obj.call_method("to_numpy", (), Some(&kwargs))?;
                let array = contract.check_values("to_numpy()", &values)?;
                let scratch = contract.budget().peak.saturating_sub(contract.budget().retained);
                let sub = budget.workspace(contract.source()).sub_budget(contract.rows(), scratch).map_err(pyerr)?;
                let contract = contract.within(sub);
                plain_ndarray_to_column(array, CoerceDepth::ROOT.descend()?, Some(&contract))
            }
        }
    }
}

fn gather_slots(rows: usize) -> u128 {
    (rows as u128).saturating_mul(size_of::<Option<usize>>() as u128)
}

fn gather(
    categories: Column, positions: &[Option<usize>], slots: u128, budget: &mut MemoryBudget,
) -> PyResult<Column> {
    let result = budget.transient(|scope| {
        scope.charge_persistent(categories.len(), categories.storage_bytes(), "gather source")?;
        scope.charge_persistent(positions.len(), slots, "gather positions")?;
        let kind = categories.optional_gather_kind(positions.iter().copied());
        let (plan, slot) = MaterializationPlan::single("column values", positions.len(), kind);
        let mut admitted = plan.admit(scope)?;
        let out = categories.optional_gather_admitted(positions.iter().copied(), kind, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }).map_err(pyerr)?;
    let mut scope = budget.scope();
    scope.charge_persistent(result.len(), result.storage_bytes(), "column values").map_err(pyerr)?;
    scope.commit();
    Ok(result)
}

fn category_positions(codes: &Bound<'_, PyAny>, categories: usize) -> PyResult<Vec<Option<usize>>> {
    use crate::numpy_input::numpy_input;
    let read = |code: i64| {
        if code == -1 {
            Ok(None)
        } else {
            usize::try_from(code).ok().filter(|&i| i < categories).map(Some)
                .ok_or_else(|| crate::errors::val_err("categorical code is outside the categories"))
        }
    };
    if let Some(codes) = numpy_input::<i8>(codes)? {
        codes.try_map("categorical positions", |code| read(i64::from(code)))
    } else if let Some(codes) = numpy_input::<i16>(codes)? {
        codes.try_map("categorical positions", |code| read(i64::from(code)))
    } else if let Some(codes) = numpy_input::<i32>(codes)? {
        codes.try_map("categorical positions", |code| read(i64::from(code)))
    } else if let Some(codes) = numpy_input::<i64>(codes)? {
        codes.try_map("categorical positions", read)
    } else {
        Err(crate::errors::type_err("categorical codes must be a 1-D signed integer array"))
    }
}

/// Admit the public conversion's full peak before it calls back into Python. Its
/// list and missing flags remain live during conversion, as does the wide column
/// when a narrow dtype is read through it.
fn public_nullable_column(
    obj: &Bound<'_, PyAny>, dtype: DType, contract: PlannedSource<'_>, public_mask: bool, budget: &MemoryBudget,
) -> PyResult<Column> {
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    let scratch = public_list_scratch(dtype, rows, public_mask);
    let peak = contract.budget().retained.saturating_add(scratch);
    budget.check_transient(rows, peak, "column values").map_err(pyerr)?;
    // The scalar list and flags remain live during admission of the typed output.
    let sub = budget.workspace("column values").sub_budget(rows, public_list_slots(rows, public_mask)).map_err(pyerr)?;
    let contract = contract.within(sub);
    let mask = if public_mask { Some(read_public_mask(obj, &contract)?) } else { None };
    nullable_from_list(obj, dtype, &contract, mask.as_deref())
}

fn nullable_from_list(
    obj: &Bound<'_, PyAny>, dtype: DType, contract: &PlannedSource<'_>, mask: Option<&[bool]>,
) -> PyResult<Column> {
    let raw = obj.call_method0("tolist")?;
    let list = expect_list(&raw, "pandas column tolist()")?;
    contract.check_rows(list.len())?;
    let read_as = match dtype {
        DType::I32 => DType::I64,
        DType::F32 => DType::F64,
        DType::I64 | DType::F64 | DType::Bool | DType::Utf8 | DType::Datetime => dtype,
    };
    let sentinel = if dtype == DType::Utf8 {
        crate::array_like::NaSentinel::from_attr(&obj.getattr("dtype")?, "na_value")?
    } else {
        crate::array_like::NaSentinel::new(None)
    };
    let mut cells = SequenceSnapshot::from_list(list, contract.source())?.into_vec();
    for (i, cell) in cells.iter_mut().enumerate() {
        if mask.is_some_and(|mask| mask[i]) || sentinel.matches(cell) {
            *cell = obj.py().None().into_bound(obj.py());
        }
    }
    let col = crate::sequence::declared_column(&cells, read_as, Some(contract))?;
    if read_as == dtype {
        Ok(col)
    } else {
        let mut budget = contract.remaining_budget(col.storage_bytes())?;
        col.convert_lossless(dtype, &mut budget).map_err(pyerr)
    }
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
    if let Some(pd) = crate::array_like::loaded_module(obj.py(), "pandas")? {
        if obj.is_instance(&pd.getattr("Series")?)? {
            contract.check_rows(mask.len())?;
        }
    }
    Column::check_missing_mask(contract.rows(), &mask).map_err(pyerr)?;
    Ok(mask)
}

/// Whether materializing sparse values with `layout` may allocate an intermediate Python list.
fn sparse_values_need_list(out: Materializes, layout: (NumpyKind, usize)) -> bool {
    out.dtype().is_none()
        || layout.0.is_text()
        || (layout.0 == NumpyKind::Float && !matches!(layout.1, 4 | 8))
}

fn backing_array<'py>(ctx: &PandasInspectCtx<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let ty = obj.get_type();
    if ty.is(&ctx.series_cls) || ty.is(&ctx.index_cls) { pandas_array(obj) } else { Ok(obj.clone()) }
}

fn read_masked(
    arr: &Bound<'_, PyAny>, obj: &Bound<'_, PyAny>, contract: &PlannedSource<'_>,
    dtype: DType, layout: (NumpyKind, usize), budget: &MemoryBudget,
) -> PyResult<Column> {
    let backing = |name: &str| -> PyResult<Bound<'_, PyUntypedArray>> {
        let missing = || crate::errors::val_err(format!("{PANDAS_MASKED} is missing its {name} buffer"));
        Ok(arr.getattr_opt(name)?.ok_or_else(missing)?.cast_into::<PyUntypedArray>()?)
    };
    let (data, mask) = (backing("_data")?, backing("_mask")?);
    let pair = MaskedPair::admit_declared(PANDAS_MASKED, data.clone(), mask, None)?;
    let descr = data.dtype();
    if pair.output_dtype() != dtype || (NumpyKind::of_dtype(&descr), descr.itemsize()) != layout {
        return Err(crate::errors::val_err(format!("{PANDAS_MASKED} values changed dtype after admission")));
    }
    let rows = contract.rows();
    contract.check_rows(declared_cells(obj)?.unwrap_or(0))?;
    pair.check_declared_rows(rows)?;
    pair.read(contract.mode(), budget)
}

fn string_cells<'py>(arr: &Bound<'py, PyAny>, rows: usize) -> PyResult<Bound<'py, PyUntypedArray>> {
    let cells = arr.getattr_opt("_ndarray")?
        .ok_or_else(|| crate::errors::val_err("pandas StringArray is missing its _ndarray buffer"))?;
    let invalid = || crate::errors::val_err("pandas StringArray backing must be a 1-D object array of the admitted length");
    let cells = cells.cast_into::<PyUntypedArray>().map_err(|_| invalid())?;
    if cells.ndim() != 1 || NumpyKind::of_dtype(&cells.dtype()) != NumpyKind::Object || cells.len() != rows {
        return Err(invalid());
    }
    Ok(cells)
}

#[cfg(test)]
#[path = "pandas_route_tests.rs"]
mod pandas_route_tests;
