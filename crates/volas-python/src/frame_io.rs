//! `DataFrame` import / export (NumPy, CSV, pandas, Arrow) and directive evaluation.


use volas_core::{datetime::FractionalSeconds, ColumnView};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList, PyString, PyTuple};
use pyo3::Borrowed;
use volas_core::column::F64Export;
use volas_core::{
    Column, DataFrame,
};
use volas_directive::parse;

use crate::format::{
    cell_to_csv, datetime_precision, index_label_csv, push_csv_record, reserve_text,
};
#[allow(unused_imports)]
use crate::*;

/// The frame's 2-D NA mask (row-major `h × w`, `True` where the cell is missing) — the
/// index for an `na_value` fill into an exported NumPy matrix.
fn frame_na_mask<'py>(py: Python<'py>, df: &DataFrame) -> PyResult<Bound<'py, PyAny>> {
    let (h, w) = (df.height(), df.width());
    let count = crate::numpy_array::admit_shape(&[h, w], std::mem::size_of::<bool>())?;
    let cols = df.columns();
    let mut data = volas_core::reserve_rows::<bool>(count, "NA mask cells").map_err(pyerr)?;
    for i in 0..h {
        for c in cols {
            data.push(!c.is_valid(i));
        }
    }
    Ok(crate::numpy_array::matrix_from_vec(py, data, h, w)?.into_any())
}

/// Guard a `fill_into` destination's shape against the expected `(h, w)`.
fn check_fill_shape(shape: &[usize], h: usize, w: usize) -> PyResult<()> {
    if shape != [h, w] {
        return Err(PyValueError::new_err(format!(
            "fill_into: `out` shape {shape:?} does not match the frame's ({h}, {w})"
        )));
    }
    Ok(())
}

/// Built-in lists and tuples need no owned names. Other Python sequences may
/// run user code while iterating, so read them once before validation and writing.
pub(crate) enum FillNames<'py> {
    List(Bound<'py, PyList>),
    Tuple(Bound<'py, PyTuple>),
    Sequence(Vec<String>),
}

impl<'py> FromPyObject<'_, 'py> for FillNames<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let names = if let Ok(list) = obj.cast_exact::<PyList>() {
            Self::List(list.to_owned())
        } else if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
            Self::Tuple(tuple.to_owned())
        } else {
            return Ok(Self::Sequence(crate::sequence::string_items(&obj, "column labels")?));
        };
        names.visit(|_, _| Ok(()))?;
        Ok(names)
    }
}

impl FillNames<'_> {
    fn len(&self) -> usize {
        match self {
            Self::List(names) => names.len(),
            Self::Tuple(names) => names.len(),
            Self::Sequence(names) => names.len(),
        }
    }

    fn visit(&self, mut visit: impl FnMut(usize, &str) -> PyResult<()>) -> PyResult<()> {
        match self {
            Self::List(names) => {
                for (i, name) in names.iter().enumerate() {
                    visit(i, name.extract::<&str>()?)?;
                }
            }
            Self::Tuple(names) => {
                for (i, name) in names.iter().enumerate() {
                    visit(i, name.extract::<&str>()?)?;
                }
            }
            Self::Sequence(names) => {
                for (i, name) in names.iter().enumerate() {
                    visit(i, name)?;
                }
            }
        }
        Ok(())
    }
}

fn visit_fill_columns(
    frame: &DataFrame,
    columns: Option<&FillNames<'_>>,
    mut visit: impl FnMut(usize, usize) -> PyResult<()>,
) -> PyResult<()> {
    if let Some(names) = columns {
        names.visit(|j, name| visit(j, PyDataFrame::column_position(frame, name)?))
    } else {
        for j in 0..frame.width() {
            visit(j, j)?;
        }
        Ok(())
    }
}

trait FillFloat {
    fn from_f64(value: f64) -> Self;
    fn from_f32(value: f32) -> Self;
}

impl FillFloat for f32 {
    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    #[inline]
    fn from_f32(value: f32) -> Self {
        // LLVM elides a float32 → float64 → float32 round trip. Reproduce the
        // bit it sets on signaling NaNs, preserving the payload and sign.
        let bits = value.to_bits();
        let nan = (bits & 0x7fff_ffff) > f32::INFINITY.to_bits();
        f32::from_bits(bits | ((nan as u32) << 22))
    }
}

impl FillFloat for f64 {
    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }

    #[inline]
    fn from_f32(value: f32) -> Self {
        f64::from(value)
    }
}

struct FillColumn<'a, T>(ndarray::ArrayViewMut1<'a, T>);

impl<T: FillFloat> F64Export for FillColumn<'_, T> {
    type Output = ();

    #[inline]
    fn write(mut self, values: impl ExactSizeIterator<Item = f64>) {
        for (cell, value) in self.0.iter_mut().zip(values) {
            *cell = T::from_f64(value);
        }
    }

    #[inline]
    fn try_write(mut self, values: impl ExactSizeIterator<Item = volas_core::Result<f64>>) -> volas_core::Result<()> {
        for (cell, value) in self.0.iter_mut().zip(values) {
            *cell = T::from_f64(value?);
        }
        Ok(())
    }

    #[inline]
    fn write_f32(mut self, values: &[f32]) {
        for (cell, &value) in self.0.iter_mut().zip(values) {
            *cell = T::from_f32(value);
        }
    }
}

fn fill_array<T: FillFloat + numpy::Element>(
    view: &crate::frame::Fresh<'_>,
    columns: Option<&FillNames<'_>>,
    out: &mut crate::numpy_output::NumpyOutput<'_, T>,
) -> PyResult<()> {
    let frame = view.physical();
    let rows = view.rows();
    // The shape first, from NumPy's own description: a destination is never seen as
    // cells before it is known to be the right one.
    check_fill_shape(out.shape(), rows, columns.map_or_else(|| frame.width(), FillNames::len))?;
    let Some(mut array) = out.cells() else { return Ok(()) }; // no cell to write
    // Check the float64 domain of all selected columns before writing any cell.
    visit_fill_columns(frame, columns, |_, source| {
        let (column, start) = view.cells(source);
        column.check_f64_export(start..start + rows, &frame.names()[source]).map_err(pyerr)
    })?;
    visit_fill_columns(frame, columns, |dest, source| {
        let (column, start) = view.cells(source);
        let out = array.column_mut(dest);
        column.export_f64(start..start + rows, Some(&frame.names()[source]), FillColumn(out)).map_err(pyerr)
    })
}

/// Substitute `na_value` into the missing cells (`mask`) of an exported array, in place;
/// a no-op when either the mask or the value is absent.
fn fill_na_2d<'py>(
    arr: Bound<'py, PyAny>,
    mask: Option<&Bound<'py, PyAny>>,
    na_value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let (Some(m), Some(nv)) = (mask, na_value) {
        crate::numpy_export::set_numpy_missing(&arr, m, nv)?;
    }
    Ok(arr)
}

/// A lossless 2-D `object` NumPy array of `df`: each cell its own typed Python value
/// (`volas.Timestamp` / `volas.NA` / str / number) via `scalar_to_py`. Backs the
/// default mixed-frame export — taking a `&DataFrame` so a windowed frame passes
/// its logical M view — built by [`default_matrix_plan`].
fn object_array<'py>(py: Python<'py>, build: &mut crate::export_plan::Build, df: &DataFrame) -> PyResult<Bound<'py, PyAny>> {
    let cols = df.columns();
    let (h, w) = (df.height(), df.width());
    let arr = build.object_array(py, h * w, |i| scalar_to_py(py, &cols[i % w], i / w))?;
    arr.call_method1("reshape", ((h, w),))
}

/// The buffers a frame's default export builds: with a fill over a missing
/// cell, its 2-D NA mask first; then the matrix, typed ([`DefaultExport::Float`],
/// [`DefaultExport::Datetime`]) or every cell boxed into an object array.
fn default_matrix_plan(py: Python<'_>, df: &DataFrame, filled: bool) -> PyResult<crate::export_plan::ExportPlan> {
    use crate::export_plan::{Buffer, ExportPlan};
    let cells = crate::numpy_array::admit_shape(&[df.height(), df.width()], std::mem::size_of::<f64>())?;
    let mut plan = ExportPlan::new(cells);
    if filled && df.columns().iter().any(Column::has_missing) {
        plan.hold(Buffer::Mask(cells));
    }
    match DefaultExport::of(df.columns()) {
        DefaultExport::Float | DefaultExport::Datetime => {
            plan.hold(Buffer::Values { cells, itemsize: 8 });
        }
        DefaultExport::Objects => {
            let objects = df.columns().iter().map(|col| crate::pyheap::cell_objects(py, col, false)).sum::<PyResult<u128>>()?;
            plan.object_array(cells, objects);
        }
    }
    Ok(plan)
}

/// The array a frame's default export (no dtype) builds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DefaultExport {
    /// A checked `float64` matrix: every column numeric or bool (an empty frame
    /// counts — `all` over no columns is true, checked first).
    Float,
    /// A `datetime64[ns]` matrix: every column a datetime.
    Datetime,
    /// A lossless object matrix ([`object_array`]): any other mix.
    Objects,
}

impl DefaultExport {
    fn of(cols: &[Column]) -> Self {
        if cols.iter().all(|c| {
            matches!(c.view(), ColumnView::F64(_) | ColumnView::F32(_) | ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::Bool(..))
        }) {
            Self::Float
        } else if cols.iter().all(|c| matches!(c.view(), ColumnView::Datetime(_))) {
            Self::Datetime
        } else {
            Self::Objects
        }
    }
}

#[pymethods]
impl PyDataFrame {

    /// Evaluate an indicator directive and return its values as a NumPy array.
    ///
    /// A pure, stateless evaluation: it parses and computes the directive and leaves
    /// the frame untouched — no column is created, and no cache is read or written. A
    /// name reads a data column (never a cached directive column, which may be stale) or
    /// a built-in command; a name that is both is ambiguous and raises. A bounded-window
    /// frame returns its visible rows, and computes only a directive it can compute
    /// exactly from the rows it keeps — one that depends on a trailing window of at most
    /// ``max_lookback`` rows; anything else (a recursion, a longer lookback) raises
    /// ``ValueError`` — a declared recursion is read as its column, ``df[directive]``.
    /// For a cached, incrementally-refreshed result use ``df[directive]`` (a Series)
    /// or ``df[directive].to_numpy()``.
    ///
    /// The result is exported exactly like ``Series.to_numpy``: a boolean result
    /// holding a missing truth (e.g. the warm-up rows of ``'close > ma:20'``) raises
    /// unless ``dtype`` / ``na_value`` say what a missing cell is. If missing integers
    /// require default float64 export, a present integer outside ±2⁵³ raises
    /// `TypeError` naming the column. Use `dtype='object'` for exact values and
    /// missing cells, or `dtype='int64'` with an integer fill.
    ///
    /// Args:
    ///     directive (str): the directive, e.g. ``'macd'``, ``'boll.upper:20'``,
    ///         ``'close > open'``.
    ///     dtype (str, optional): the NumPy dtype to export as (``'float64'`` maps a
    ///         missing cell to ``NaN``, ``'object'`` to ``volas.NA``).
    ///     na_value (optional): the value of each missing cell.
    ///
    /// Usage::
    ///
    ///     df.exec('ma:5')   # ndarray of SMA(5); the frame is not modified
    ///     df.exec('close > ma:20', na_value=False)
    ///
    /// Returns:
    ///     numpy.ndarray
    #[pyo3(signature = (directive, dtype = None, na_value = None))]
    pub(crate) fn exec<'py>(
        &self,
        py: Python<'py>,
        directive: &str,
        dtype: Option<&str>,
        na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let node = parse(directive).map_err(directive_err)?;
        let col = self.evaluate(&*self.binding_frame()?, &node, directive)?;
        if dtype.is_none() && na_value.is_none() {
            return column_into_numpy(py, col, directive); // the fresh result, moved without a copy
        }
        let dtype = dtype.map(|dt| PyString::new(py, dt).into_any());
        column_to_numpy_with(py, &col, Some(directive), dtype.as_ref(), na_value.as_ref())
    }

    /// Gets a column from the frame by name, as a Series. A column read: a stale cached
    /// directive column is refreshed first (never computed when absent).
    ///
    /// Args:
    ///     key (str): the column name.
    ///
    /// Returns:
    ///     Series
    pub(crate) fn get_column(&mut self, key: &str) -> PyResult<PySeries> {
        let name = self.column_name(key).ok_or_else(|| pyerr(VolasError::ColumnNotFound(key.to_string())))?;
        if self.inner.is_computed(&name) {
            self.refresh_computed(Some(&name))?;
        }
        self.present_series(name)
    }

    /// A copy of the frame — preserving the cached directive columns / cursor and
    /// (for a tf-aware frame) the cumulation state, so the copy keeps folding.
    pub(crate) fn copy(&self) -> PyResult<PyDataFrame> {
        Ok(Self::from_parts(self.inner.try_clone().map_err(pyerr)?, self.tf.clone(), self.window.clone()))
    }

    /// Convert to a `pandas.DataFrame`. pandas is imported lazily (only here), so
    /// volas stays pandas-free at import. A datetime column holds UTC instants and
    /// exports as `datetime64[ns, UTC]`; the index keeps its own zone.
    /// The `'numpy'` backend promotes integers with missing values to float64
    /// and raises `TypeError` naming the column for a present integer outside
    /// ±2⁵³. Use `dtype_backend='numpy_nullable'` to retain exact integers and NA.
    #[pyo3(signature = (dtype_backend = "numpy"))]
    pub(crate) fn to_pandas<'py>(&self, py: Python<'py>, dtype_backend: &str) -> PyResult<Bound<'py, PyAny>> {
        let view = self.read()?;
        let df = view.as_ref();
        let nullable = crate::pandas::nullable_backend(dtype_backend)?;
        crate::pandas::admit_to_pandas(df, nullable)?;
        let pd = py.import("pandas")?;
        let data = PyDict::new(py);
        for (name, col) in df.names().iter().zip(df.columns()) {
            data.set_item(name, crate::pandas::column_to_pandas(py, &pd, col, Some(name), nullable)?)?;
        }
        // the index in its own zone and under its name ([`index_to_pandas`])
        let kwargs = PyDict::new(py);
        kwargs.set_item("index", crate::pandas::index_to_pandas(py, &pd, df.index())?)?;
        pd.call_method("DataFrame", (data,), Some(&kwargs))
    }

    /// Write the frame as CSV (pandas-subset). With no `path`, returns the CSV
    /// string. Datetime columns are written as formatted strings. Every shape reads
    /// back with `read_csv` (`index_col=0` when the index is written): a record of one
    /// empty field is written `""`, never as an empty line. `sep` follows the
    /// `read_csv` rule (one single-byte character other than a quote or a line
    /// break); `index=False` with no column selected raises `ValueError` — a record
    /// with no field cannot be read back.
    // One parameter per pandas `to_csv` keyword — a struct would break the API.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path = None, sep = ",", index = true, header = true, na_rep = "", columns = None, float_format = None))]
    pub(crate) fn to_csv(
        &self,
        path: Option<std::path::PathBuf>,
        sep: &str,
        index: bool,
        header: bool,
        na_rep: &str,
        columns: Option<&Bound<'_, PyAny>>,
        float_format: Option<&str>,
    ) -> PyResult<Option<String>> {
        let columns = crate::sequence::optional_argument_strings(columns, "columns", "column labels")?;
        // Windowed: emit only the logical M rows (a zero-cost borrow when unbounded)
        // — the CSV never carries the hidden margin.
        let view = self.read()?;
        let df = view.as_ref();
        let ff = parse_ff(float_format)?;
        crate::readers::csv_delimiter(sep)?;
        let names = df.names();
        let positions: Vec<usize> = match &columns {
            Some(cols) => cols
                .iter()
                .map(|n| Self::column_position(df, n))
                .collect::<PyResult<_>>()?,
            None => (0..df.width()).collect(),
        };
        if !index && positions.is_empty() {
            return Err(PyValueError::new_err(
                "to_csv: a record with no field cannot be read back; select a column or write the index",
            ));
        }
        let mut out = String::new();
        let field_count = positions.len() + usize::from(index);
        // Each row needs a newline and one delimiter between consecutive fields.
        let minimum = df.height() as u128 * field_count as u128;
        volas_core::admit_bytes(df.height(), minimum, "CSV bytes").map_err(pyerr)?;
        reserve_text(&mut out, minimum.min(usize::MAX as u128) as usize, "CSV bytes")?;
        let mut fields = volas_core::reserve_rows::<String>(field_count, "CSV fields").map_err(pyerr)?;
        let columns: Vec<_> = positions.iter().map(|&j| {
            let column = &df.columns()[j];
            let precision = match column.view() {
                ColumnView::Datetime(values) => datetime_precision(values.iter().copied()),
                _ => FractionalSeconds::Seconds,
            };
            (column, precision)
        }).collect();
        if header {
            if index {
                // pandas writes the index name, or an empty field for an unnamed index.
                fields.push(df.index().name().unwrap_or("").to_string());
            }
            fields.extend(positions.iter().map(|&j| names[j].clone()));
            push_csv_record(&mut out, &fields, sep)?;
        }
        for i in 0..df.height() {
            fields.clear();
            if index {
                fields.push(index_label_csv(df.index(), i));
            }
            fields.extend(columns.iter().map(|&(column, precision)| cell_to_csv(column, i, na_rep, ff, precision)));
            push_csv_record(&mut out, &fields, sep)?;
        }
        match path {
            Some(p) => {
                std::fs::write(&p, out).map_err(|e| pyerr(VolasError::io(&e, &p)))?;
                Ok(None)
            }
            None => Ok(Some(out)),
        }
    }

    /// Arrow PyCapsule stream protocol — exposes the whole frame to Arrow consumers
    /// (`pa.table(df)`, `pl.from_dataframe(df)`) as a single zero-copy `RecordBatch`.
    /// A `requested_schema` capsule is honoured best-effort: a struct with one field per
    /// column, named as the columns in order, each of a type its column's values can be
    /// represented in, gets the native dtypes, which the consumer casts; an incompatible
    /// request (another field count, name or type family) raises `ValueError`.
    #[pyo3(signature = (requested_schema = None))]
    pub(crate) fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let view = self.read()?;
        let df = view.as_ref();
        crate::arrow::frame_c_stream(py, df.names(), df.columns(), df.height(), requested_schema.as_ref())
    }

    /// Build a volas `DataFrame` from a `pandas.DataFrame` (the inverse of
    /// `df.to_pandas()`). Numeric / bool columns are carried natively; a pandas
    /// **nullable** column (`Int64` / `boolean` / `string`) keeps its dtype + `volas.NA`;
    /// a plain-string `object` column becomes a `str` column (a mixed `object` column is
    /// rejected — volas has no `object` dtype). Datetime columns and a datetime *index*
    /// are carried as native `datetime64[ns]` instants (no string round-trip), and a
    /// tz-aware index keeps its zone for display. pandas is imported lazily, so volas
    /// stays pandas-free at import.
    #[staticmethod]
    pub(crate) fn from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>) -> PyResult<PyDataFrame> {
        crate::pandas::frame_from_pandas(py, pdf)
    }

    /// Build a DataFrame from any object exposing the Arrow stream protocol
    /// (`__arrow_c_stream__`) — a pyarrow `Table`, a polars `DataFrame`, … — matching buffers borrowed by default. Arrow data is immutable.
    /// `copy=False` borrows matching buffers; `copy=True` takes an owned snapshot; the producer and every alias must never write
    /// borrowed memory again while imported objects or views survive. The result carries a fresh `RangeIndex`.
    /// An import that would materialize more than `max_bytes` (at most the host's physical memory, the default) raises `ValueError`.
    #[staticmethod]
    #[pyo3(signature = (data, *, copy = volas_arrow::DEFAULT_IMPORT_COPY, max_bytes = None), text_signature = "(data, *, copy=False, max_bytes=None)")]
    pub(crate) fn from_arrow(data: &Bound<'_, PyAny>, copy: bool, max_bytes: Option<crate::arrow::MaxBytes>) -> PyResult<PyDataFrame> {
        let options = volas_arrow::ImportOptions { copy, max_bytes: max_bytes.map(|m| m.0) };
        let (names, cols, height) = crate::arrow::frame_from_arrow_obj(data, options)?;
        let frame = DataFrame::from_columns(names, cols, height).map_err(pyerr)?;
        PyDataFrame::plain(frame)
    }

    /// Export as a `pyarrow.Table` (zero-copy where dtypes match; requires pyarrow).
    pub(crate) fn to_arrow<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import(pyo3::intern!(py, "pyarrow"))?
            .call_method1(pyo3::intern!(py, "table"), (slf,))
    }

    /// The frame as a 2-D NumPy array (pandas `to_numpy`). The default numeric
    /// float64 export raises `TypeError` naming the column if any present integer
    /// is outside ±2⁵³. Use `dtype="int64"` or `dtype="object"` for exact values,
    /// or request a float dtype to allow rounding. The matrix:
    ///
    /// | frame \\ dtype | `None` (default)        | `"object"`          | int / bool          | float                 |
    /// |---|---|---|---|---|
    /// | numeric / bool | `float64` matrix        | typed-cell object   | exact cast          | cast                  |
    /// | datetime       | 2-D `datetime64[ns]`    | `Timestamp` / `NA`  | **exact epoch-ns** (NaT→`i64::MIN`) | epoch-ns as float (lossy past 2⁵³, NaT→NaN) |
    /// | mixed          | object (typed cells)    | typed-cell object   | exact cast          | cast (str → error)    |
    /// | contains str   | object (typed cells)    | str kept            | **error**           | **error**             |
    ///
    /// So `dtype="object"` is always lossless (each cell its own typed value —
    /// `Timestamp` / `volas.NA` / str / number). Explicit targets convert each
    /// native column separately (datetime never round-trips through `f64`); a float dtype is
    /// the caller's opt-in lossy export, and a `str` column rejects any numeric
    /// dtype (no numeric meaning) pointing at `dtype="object"`.
    #[pyo3(signature = (dtype = None, na_value = None))]
    pub(crate) fn to_numpy<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&str>,
        na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dtype = dtype.map(|dt| PyString::new(py, dt).into_any());
        self.export_numpy(py, dtype.as_ref(), na_value)
    }

    /// The bytes the export named `export` of the visible rows admits before its
    /// first buffer exists: its plan's peak (`na_value` as the export takes it;
    /// `directive` for `"exec"` / `"exec_object"`). One of [`_export_catalog`]
    /// (`to_numpy`, `to_numpy_object`, `index`, `exec`, `exec_object`); a plan
    /// raises what its export raises. Exposed so the test suite can measure
    /// each plan against the real export's peak.
    #[pyo3(signature = (export, na_value = None, directive = None))]
    pub(crate) fn _export_plan(&self, py: Python<'_>, export: &str, na_value: Option<Bound<'_, PyAny>>, directive: Option<&str>) -> PyResult<u128> {
        use crate::export_plan::{Catalog, FrameExport};
        let export = FrameExport::named(export, na_value.is_some())?;
        let view = self.read()?;
        let df = view.as_ref();
        let fill = na_value.as_ref();
        let plan = match export {
            FrameExport::Numpy => default_matrix_plan(py, df, fill.is_some())?,
            FrameExport::NumpyObject => crate::numpy_export::object_export_plan(py, df.columns(), df.height(), true, fill.is_some())?,
            FrameExport::Index => crate::convert::index_plan(py, &self.meta().labels().index())?,
            FrameExport::Exec | FrameExport::ExecObject => {
                let directive = directive.ok_or_else(|| PyValueError::new_err("an exec plan needs its directive"))?;
                let node = parse(directive).map_err(directive_err)?;
                let col = self.evaluate(&*self.binding_frame()?, &node, directive)?;
                if export == FrameExport::Exec {
                    crate::numpy_export::default_plan(py, &col, fill)?
                } else {
                    crate::numpy_export::object_export_plan(py, std::slice::from_ref(&col), col.len(), false, fill.is_some())?
                }
            }
        };
        Ok(plan.peak())
    }

    /// The exports [`_export_plan`] names.
    #[staticmethod]
    pub(crate) fn _export_catalog() -> Vec<&'static str> {
        use crate::export_plan::{Catalog, FrameExport};
        FrameExport::names()
    }

    /// NumPy array protocol. Exports the same 2-D values as `to_numpy`.
    #[pyo3(signature = (dtype = None, copy = None))]
    pub(crate) fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Py<PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dtype = crate::numpy_export::array_dtype(py, dtype, copy)?;
        self.export_numpy(py, dtype.as_ref(), None)
    }

    /// Write the visible rows straight into a caller-preallocated 2-D NumPy array.
    ///
    /// The export needs no temporary storage that grows with the number of rows
    /// or columns. Each successful call registers a writable NumPy borrow.
    /// Parsing an equivalent directive spelling can also allocate. Passing a
    /// sequence other than a built-in list or tuple as ``columns``
    /// takes one snapshot of the supplied names.
    ///
    /// ``out`` must be a writeable ``float32`` or ``float64`` array of shape
    /// ``(len(df), k)`` — C or Fortran order, or any view with negative or skipping
    /// strides that holds each cell once — where ``k`` is the number of selected
    /// columns. A missing cell becomes ``NaN``. A present integer or datetime
    /// epoch nanosecond count outside ±2⁵³ raises `TypeError` naming the column
    /// and leaves the array unchanged. Use `to_numpy(dtype='int64')` or
    /// `to_numpy(dtype='object')` for exact values. A float32 destination rounds
    /// the checked float64 value.
    ///
    /// Args:
    ///     out (numpy.ndarray): the destination, shape ``(len(df), k)``, dtype
    ///         ``float32`` or ``float64``. It is written in place, so a read-only
    ///         array, one whose memory is not whole aligned elements, or one that
    ///         reaches an element through two indices (a zero or overlapping stride)
    ///         raises ``ValueError`` and is left untouched.
    ///     columns (sequence of str, optional): the columns to export, in order. Defaults
    ///         to every column (a string column raises — there is no float meaning).
    #[pyo3(signature = (out, columns = None))]
    pub(crate) fn fill_into(&self, out: &Bound<'_, PyAny>, columns: Option<FillNames<'_>>) -> PyResult<()> {
        let view = self.read()?;
        let df = view.physical();
        let columns = columns.as_ref();
        // Validate the whole selection before borrowing or writing the output.
        let mut first_string = None;
        visit_fill_columns(df, columns, |_, j| {
            if first_string.is_none() && matches!(view.cells(j).0.view(), ColumnView::Str(..)) {
                first_string = Some(j);
            }
            Ok(())
        })?;
        if let Some(c) = first_string {
            return Err(PyValueError::new_err(format!(
                "fill_into: column \"{}\" is a string column (no float value) — exclude it via columns=",
                df.names()[c]
            )));
        }
        // f32 first (the common NN dtype), then f64; anything else is rejected.
        if let Some(mut arr) = crate::numpy_output::numpy_output::<f32>(out, "fill_into: `out`")? {
            return fill_array(&view, columns, &mut arr);
        }
        if let Some(mut arr) = crate::numpy_output::numpy_output::<f64>(out, "fill_into: `out`")? {
            return fill_array(&view, columns, &mut arr);
        }
        Err(PyTypeError::new_err(
            "fill_into: `out` must be a float32 or float64 2-D NumPy array",
        ))
    }

    /// Value equality (same columns + index + values, `NaN == NaN`).
    pub(crate) fn equals(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Some(other) = borrowed::<PyDataFrame>(other)? else { return Ok(false) };
        let (a, b) = (self.read()?, other.read()?);
        require_comparable_indexes(a.index(), b.index())?;
        Ok(a.equals(&b))
    }
}

impl PyDataFrame {
    /// The NumPy export of the visible rows ([`to_numpy`](Self::to_numpy)) as `dtype`
    /// asks — any NumPy dtype-like: a `to_numpy` spelling, or the descriptor NumPy's
    /// array protocol passes (a subarray dtype kept whole).
    fn export_numpy<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Windowed: export only the logical M rows (a zero-cost borrow when
        // unbounded) — the NN feature matrix is exactly the visible window.
        let view = self.read()?;
        let df = view.as_ref();
        let cols = df.columns();
        if let Some(dt) = dtype {
            return columns_to_numpy_with(py, cols, df.height(), dt, na_value.as_ref(), true);
        }

        // `na_value` fill plumbing: with a value AND any missing cell, build the 2-D NA
        // mask once and substitute `na_value` into the holes of whichever array is built.
        let nv = na_value.as_ref();
        let masked = nv.is_some() && cols.iter().any(Column::has_missing);
        let role = match (DefaultExport::of(cols), masked) {
            (DefaultExport::Objects, false) => "NumPy object array cells",
            (DefaultExport::Objects, true) => "NumPy object array and NA mask cells",
            (_, false) => "NumPy matrix cells",
            (_, true) => "NumPy matrix and NA mask cells",
        };
        let mut build = default_matrix_plan(py, df, nv.is_some())?.admit(role)?;
        let (h, w) = (df.height(), cols.len());
        let mask = masked
            .then(|| -> PyResult<_> {
                build.take(crate::export_plan::Buffer::Mask(h * w))?;
                frame_na_mask(py, df)
            })
            .transpose()?;
        let mask = mask.as_ref();
        let matrix = crate::export_plan::Buffer::Values { cells: h * w, itemsize: 8 };
        let arr = match DefaultExport::of(cols) {
            DefaultExport::Float => {
                build.take(matrix)?;
                let (data, h, w) = df.to_row_major_f64().map_err(pyerr)?;
                crate::numpy_array::matrix_from_vec(py, data, h, w)?.into_any()
            }
            // Built DIRECTLY from the raw i64 ns buffer (ns-exact, NaT = i64::MIN
            // native). The old path boxed each cell into a Python `Timestamp` then
            // let NumPy re-coerce it, which truncated ns and failed outright on a
            // NaT cell.
            DefaultExport::Datetime => {
                build.take(matrix)?;
                let (data, h, w) = df.to_row_major_i64().map_err(pyerr)?;
                crate::numpy_array::matrix_from_vec(py, data, h, w)?.call_method1("view", ("datetime64[ns]",))?
            }
            DefaultExport::Objects => object_array(py, &mut build, df)?,
        };
        build.finish()?;
        fill_na_2d(arr, mask, nv)
    }
}
