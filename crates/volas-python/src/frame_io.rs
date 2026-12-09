//! `DataFrame` import / export (NumPy, CSV, pandas, Arrow) and directive evaluation.


use numpy::PyArrayDescr;
use volas_core::{datetime::FractionalSeconds, ColumnView};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList, PyString, PyTuple};
use pyo3::Borrowed;
use volas_core::{
    Column, DataFrame, IndicatorOptions,
};
use volas_directive::parse;

use crate::convert::PandasBackend;
use crate::format::{
    cell_to_csv, datetime_precision, index_label_csv, push_csv_record, reserve_text,
};
#[allow(unused_imports)]
use crate::*;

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

fn fill_array<T: numpy::Element + Copy>(
    view: &crate::frame::Fresh<'_>,
    columns: Option<&FillNames<'_>>,
    out: &Bound<'_, PyAny>,
    fill: Option<&Bound<'_, PyAny>>,
    dtype: volas_core::DType,
    convert: impl Fn(f64) -> T,
    cell: impl Fn(&Column, usize) -> T,
) -> PyResult<()> {
    let frame = view.physical();
    let rows = view.rows();
    use numpy::PyUntypedArrayMethods;
    let width = columns.map_or_else(|| frame.width(), FillNames::len);
    check_fill_shape(out.cast::<numpy::PyArray2<T>>()?.shape(), rows, width)?;
    let missing = fill.is_some() && visit_fill_missing(view, columns)?;
    let mut filler = f64::NAN;
    if let Some(value) = fill.filter(|_| missing) {
        let target = if dtype == volas_core::DType::F32 {
            numpy::dtype::<f32>(value.py())
        } else {
            numpy::dtype::<f64>(value.py())
        };
        filler = crate::export_target::flexible::admit_fill(value, &target)?.extract()?;
    }
    visit_fill_columns(frame, columns, |_, source| {
        let (col, start) = view.cells(source);
        crate::export_target::check_float(col, start..start + rows, if dtype == volas_core::DType::F32 { 24 } else { 53 })
    })?;
    let mut output = crate::numpy_output::numpy_output::<T>(out, "fill_into: `out`")?
        .ok_or_else(|| PyTypeError::new_err("the destination dtype changed during fill admission"))?;
    check_fill_shape(output.shape(), rows, width)?;
    let Some(mut array) = output.cells() else { return Ok(()) };
    visit_fill_columns(frame, columns, |dest, source| {
        let (col, start) = view.cells(source);
        for (offset, slot) in array.column_mut(dest).iter_mut().enumerate() {
            let row = start + offset;
            *slot = if col.is_valid(row) { cell(col, row) } else { convert(filler) };
        }
        Ok(())
    })
}

fn visit_fill_missing(view: &crate::frame::Fresh<'_>, columns: Option<&FillNames<'_>>) -> PyResult<bool> {
    let mut missing = false;
    visit_fill_columns(view.physical(), columns, |_, source| {
        let (col, start) = view.cells(source);
        missing |= (start..start + view.rows()).any(|row| !col.is_valid(row));
        Ok(())
    })?;
    Ok(missing)
}

#[pymethods]
impl PyDataFrame {

    /// Evaluate an indicator directive and return its values as a NumPy array.
    ///
    /// A pure, stateless evaluation leaves the frame untouched. A matching cached
    /// directive requires the same calculation options. Name resolution uses data
    /// columns and built-in commands. A name that is both is ambiguous and raises.
    /// A bounded-window frame returns its visible rows and only evaluates directives it
    /// can compute exactly from the rows it keeps — a trailing window of at most
    /// ``max_lookback`` rows; anything else (a recursion, a longer lookback) raises
    /// ``ValueError`` — a declared recursion is read as its column, ``df[directive]``.
    /// For a cached, incrementally-refreshed result use ``df[directive]`` (a Series)
    /// or ``df[directive].to_numpy()``.
    ///
    /// The result is exported exactly like ``Series.to_numpy``: a boolean result
    /// holding a missing truth (e.g. the warm-up rows of ``'close > ma:20'``) raises
    /// ``TypeError`` unless ``dtype`` or ``na_value`` specifies the missing representation.
    /// A nullable integer result follows the same rule.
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
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (directive, dtype = None, na_value = None, *, nan_policy = "propagate", ignore_na = true, window_basis = "observations"))]
    pub(crate) fn exec<'py>(
        &self,
        py: Python<'py>,
        directive: &str,
        dtype: Option<&str>,
        na_value: Option<Bound<'py, PyAny>>,
        nan_policy: &str,
        ignore_na: bool,
        window_basis: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = crate::reduction::indicator_options(nan_policy, ignore_na, window_basis)?;
        let dtype = dtype.map(|name| -> PyResult<_> {
            let dtype = py.import("numpy")?.call_method1("dtype", (name,))?.cast_into::<PyArrayDescr>()?;
            Ok(dtype.into_any())
        }).transpose()?;
        let col = self.evaluate_export(directive, options)?;
        if dtype.is_none() && na_value.is_none() {
            return column_into_numpy(py, col, directive);
        }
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

    /// Convert to a `pandas.DataFrame`, keeping the index and its zone.
    /// The default `'numpy_nullable'` uses pandas nullable dtypes, preserves
    /// exact integers, and distinguishes NA from valid floating-point NaN.
    /// `'pyarrow'` uses Arrow-backed columns and preserves their validity.
    /// `'numpy'` writes both floating-point states as NaN, promotes integers with
    /// NA to float64, and raises `OverflowError` if a present integer in such a
    /// column lies outside ±2⁵³. NumPy-backed datetime columns use `datetime64[ns, UTC]`.
    #[pyo3(signature = (dtype_backend = "numpy_nullable"))]
    pub(crate) fn to_pandas<'py>(&self, py: Python<'py>, dtype_backend: &str) -> PyResult<Bound<'py, PyAny>> {
        let view = self.read()?;
        crate::pandas_export::frame_to_pandas(py, view.as_ref(), dtype_backend)
    }

    /// Write the frame as CSV (pandas-subset). With no `path`, returns the CSV
    /// string. Datetime columns are written as formatted strings. Every shape reads
    /// back with `read_csv` (`index_col=0` when the index is written): a record of one
    /// empty field is written `""`, never as an empty line. `na_rep` defaults to
    /// the empty string. `sep` follows the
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
                ColumnView::Datetime(values, valid) => datetime_precision(
                    (0..values.len()).filter(|&row| valid.is_valid(row)).map(|row| values[row]),
                ),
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
    #[pyo3(signature = (pdf, *, nan_to_na = None))]
    pub(crate) fn from_pandas(py: Python<'_>, pdf: &Bound<'_, PyAny>, nan_to_na: Option<bool>) -> PyResult<PyDataFrame> {
        crate::pandas::frame_from_pandas(py, pdf, crate::reduction::nan_mode(nan_to_na))
    }

    /// Build a DataFrame from any object exposing the Arrow stream protocol
    /// (`__arrow_c_stream__`) — a pyarrow `Table`, a polars `DataFrame`, … — matching buffers borrowed by default. Arrow data is immutable.
    /// `copy=False` borrows matching buffers; `copy=True` takes an owned snapshot; the producer and every alias must never write
    /// borrowed memory again while imported objects or views survive. The result carries a fresh `RangeIndex`.
    /// An import that would materialize more than `max_bytes` (at most the host's physical memory, the default) raises `ValueError`.
    #[staticmethod]
    #[pyo3(signature = (data, *, copy = volas_arrow::DEFAULT_IMPORT_COPY, max_bytes = None, nan_to_na = None), text_signature = "(data, *, copy=False, max_bytes=None, nan_to_na=None)")]
    pub(crate) fn from_arrow(data: &Bound<'_, PyAny>, copy: bool, max_bytes: Option<crate::arrow::MaxBytes>, nan_to_na: Option<bool>) -> PyResult<PyDataFrame> {
        let options = volas_arrow::ImportOptions { copy, max_bytes: max_bytes.map(|m| m.0), nan_to_na: crate::reduction::nan_mode(nan_to_na).unwrap_or(volas_core::FloatNaNMode::Preserve) };
        let (names, cols, height) = crate::arrow::frame_from_arrow_obj(data, options)?;
        let frame = DataFrame::from_columns(names, cols, height).map_err(pyerr)?;
        PyDataFrame::plain(frame)
    }

    /// Export as a `pyarrow.Table` (zero-copy where dtypes match; requires pyarrow).
    pub(crate) fn to_arrow<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import(pyo3::intern!(py, "pyarrow"))?
            .call_method1(pyo3::intern!(py, "table"), (slf,))
    }

    /// Export visible rows as a 2-D NumPy array.
    /// A homogeneous frame keeps its dtype. A mixed frame uses Python objects.
    /// With a nullable integer or boolean column, omitting both `dtype` and
    /// `na_value` raises `TypeError`. An inexact numeric cast raises `OverflowError`.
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

    /// Export visible rows with an independent boolean mask of missing cells.
    pub(crate) fn to_masked_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let view = self.read()?;
        crate::numpy_export::to_masked(py, view.as_ref().columns(), view.as_ref().height(), true)
    }

    /// The bytes the export named `export` of the visible rows admits before its
    /// first buffer exists: its plan's peak (`na_value` as the export takes it;
    /// `directive` for the `exec` exports; `dtype` for `"to_numpy_dtype"` /
    /// `"exec_dtype"`, which need it). One of [`_export_catalog`]; a plan raises
    /// what its export raises. Exposed so the test suite can measure each plan
    /// against the real export's peak.
    #[pyo3(signature = (export, na_value = None, directive = None, dtype = None))]
    pub(crate) fn _export_plan<'py>(
        &self,
        py: Python<'py>,
        export: &str,
        na_value: Option<Bound<'py, PyAny>>,
        directive: Option<&str>,
        dtype: Option<&str>,
    ) -> PyResult<u128> {
        use crate::export_plan::{Catalog, FrameExport};
        let export = FrameExport::requested(export, na_value.is_some(), dtype.is_some())?;
        let view = self.read()?;
        let df = view.as_ref();
        let fill = na_value.as_ref();
        let explicit = |cols: &[Column], height: usize, dtype: &str, frame: bool| -> PyResult<u128> {
            let dtype = PyString::new(py, dtype).into_any();
            crate::numpy_export::explicit_export(py, cols, height, &dtype, fill, frame)?.peak(cols)
        };
        let exec = || -> PyResult<Column> {
            let directive = directive.ok_or_else(|| PyValueError::new_err("an exec plan needs its directive"))?;
            self.evaluate_export(directive, IndicatorOptions::default())
        };
        let typed = dtype.unwrap_or("object");
        Ok(match export {
            FrameExport::Numpy => crate::numpy_export::matrix_plan(py, df.columns(), df.height(), fill)?.peak(),
            FrameExport::NumpyObject | FrameExport::NumpyDtype => explicit(df.columns(), df.height(), typed, true)?,
            FrameExport::Index => crate::convert::index_plan(py, &self.meta().labels().index())?.peak(),
            FrameExport::Exec => crate::numpy_export::default_plan(py, &exec()?, fill)?.peak(),
            FrameExport::ExecObject | FrameExport::ExecDtype => {
                let col = exec()?;
                explicit(std::slice::from_ref(&col), col.len(), typed, false)?
            }
            FrameExport::Masked => crate::numpy_export::masked_plan(py, df.columns(), df.height(), true)?.peak(),
            FrameExport::Pandas | FrameExport::PandasNumpy | FrameExport::PandasArrow => {
                let backend = match export {
                    FrameExport::PandasNumpy => PandasBackend::Numpy,
                    FrameExport::PandasArrow => PandasBackend::PyArrow,
                    _ => PandasBackend::NumpyNullable,
                };
                crate::pandas_export::frame_plan(py, df, backend)?.peak()
            }
        })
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
    /// The destination must be a writable float32 or float64 array of shape
    /// `(len(df), len(columns))`. An NA becomes NaN unless `na_value` is provided.
    /// The export checks every column before writing. An inexact numeric conversion
    /// raises `OverflowError` and leaves the destination unchanged.
    #[pyo3(signature = (out, columns = None, *, na_value = None))]
    pub(crate) fn fill_into(&self, out: &Bound<'_, PyAny>, columns: Option<FillNames<'_>>, na_value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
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
            return Err(PyTypeError::new_err(format!(
                "fill_into: column \"{}\" is a string column (no float value) — exclude it via columns=",
                df.names()[c]
            )));
        }
        // f32 first (the common NN dtype), then f64; anything else is rejected.
        if out.cast::<numpy::PyArray2<f32>>().is_ok() {
            return fill_array(&view, columns, out, na_value, volas_core::DType::F32, |x| x as f32, |col, row| {
                match col.view() {
                    ColumnView::F32(values, _) => values[row],
                    _ => crate::export_target::float_value(col, row) as f32,
                }
            });
        }
        if out.cast::<numpy::PyArray2<f64>>().is_ok() {
            return fill_array(&view, columns, out, na_value, volas_core::DType::F64, |x| x, crate::export_target::float_value);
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

        crate::numpy_export::matrix_to_numpy(py, cols, df.height(), na_value.as_ref())
    }

    fn evaluate_export(&self, directive: &str, options: IndicatorOptions) -> PyResult<Column> {
        let node = parse(directive).map_err(directive_err)?;
        let frame = self.binding_frame()?;
        let bound = Self::bind(&frame, &node, directive)?;
        if self.inner.has_computed() {
            self.require_cached_options(&volas_directive::stringify(&bound), options)?;
        }
        self.admit_bound(&bound, directive)?;
        let start = self.retained_start();
        let col = if start == 0 {
            volas_directive::exec::execute(&frame, &bound, options)
        } else {
            let (retained, resident) = frame.slice_data_for_execution(start, frame.height(), None, 0).map_err(pyerr)?;
            volas_directive::exec::execute_with_resident(&retained, &bound, options, resident)
        }.map_err(value_err)?;
        let (visible_start, len) = self.logical_range();
        if self.window.is_some() {
            return col.slice(visible_start - start, visible_start - start + len).map_err(pyerr);
        }
        Ok(col)
    }
}
