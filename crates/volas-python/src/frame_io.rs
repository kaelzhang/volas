//! `DataFrame` import / export (NumPy, CSV, pandas, Arrow) and directive evaluation.

use numpy::PyUntypedArrayMethods;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList, PyString, PyTuple};
use pyo3::Borrowed;
use volas_core::{Column, ColumnView, DataFrame, MemoryBudget, VolasError};
use volas_compute::IndicatorOptions;

use crate::convert::borrowed;
use crate::errors::pyerr;
use crate::frame::PyDataFrame;
use crate::numpy_export::{column_into_numpy, column_to_numpy_in, ExplicitTarget};
use crate::pandas_export::PandasBackend;
use crate::parse_ff;
use crate::series::PySeries;
use crate::series_support::require_comparable_indexes;

/// Guard a `fill_into` destination's shape against the expected `(h, w)`.
fn check_fill_shape(shape: &[usize], h: usize, w: usize) -> PyResult<()> {
    if shape != [h, w] {
        return Err(crate::errors::val_err(format!(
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
            return Ok(Self::Sequence(crate::sequence::string_items(
                &obj,
                "column labels",
            )?));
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

#[inline]
fn quiet_f32(value: f32) -> f32 {
    // LLVM elides a float32 → float64 → float32 round trip. Reproduce the
    // bit it sets on signaling NaNs, preserving the payload and sign.
    let bits = value.to_bits();
    let nan = (bits & 0x7fff_ffff) > f32::INFINITY.to_bits();
    f32::from_bits(bits | ((nan as u32) << 22))
}

/// Frozen column selection for `fill_into`. A mutable Python `list` is
/// snapshotted to column indices whenever `na_value` may run Python callbacks;
/// without `na_value`, no callback runs and the zero-allocation borrow suffices.
enum FillSelection<'a, 'py> {
    Borrowed(Option<&'a FillNames<'py>>),
    Snapshot(Vec<usize>),
}

impl FillSelection<'_, '_> {
    fn width(&self, frame: &DataFrame) -> usize {
        match self {
            Self::Borrowed(columns) => columns.map_or_else(|| frame.width(), FillNames::len),
            Self::Snapshot(indices) => indices.len(),
        }
    }

    fn visit(
        &self,
        frame: &DataFrame,
        mut visit: impl FnMut(usize, usize) -> PyResult<()>,
    ) -> PyResult<()> {
        match self {
            Self::Borrowed(columns) => visit_fill_columns(frame, *columns, visit),
            Self::Snapshot(indices) => {
                for (dest, &source) in indices.iter().enumerate() {
                    visit(dest, source)?;
                }
                Ok(())
            }
        }
    }
}

fn fill_array<T: numpy::Element + Copy>(
    view: &crate::frame::Fresh<'_>,
    columns: &FillSelection<'_, '_>,
    out: &Bound<'_, PyAny>,
    fill: Option<&Bound<'_, PyAny>>,
    budget: &MemoryBudget,
    dtype: volas_core::DType,
    (convert, cell): (impl Fn(f64) -> T, impl Fn(&Column, usize) -> T),
) -> PyResult<()> {
    let frame = view.physical().frame();
    let rows = view.rows();
    use numpy::PyUntypedArrayMethods;
    let width = columns.width(frame);
    check_fill_shape(out.cast::<numpy::PyArray2<T>>()?.shape(), rows, width)?;
    let mut filler = f64::NAN;
    if let Some(value) = fill {
        let target = if dtype == volas_core::DType::F32 {
            numpy::dtype::<f32>(value.py())
        } else {
            numpy::dtype::<f64>(value.py())
        };
        if let Some(fill) = crate::export_target::prepare_fill(&target, Some(value), false, budget)? {
            filler = fill.extract()?;
        }
    }
    let exact = volas_core::numeric::ExactTarget::from_dtype(dtype).ok_or_else(|| {
        pyerr(volas_core::VolasError::DType(format!(
            "fill_into needs a float destination, not {dtype}"
        )))
    })?;
    columns.visit(frame, |_, source| {
        let (col, start) = view.cells(source);
        crate::export_target::check_float(
            col,
            start..start + rows,
            exact,
            Some(&frame.names()[source]),
        )
    })?;
    let mut output =
        crate::numpy_output::numpy_output::<T>(out, "fill_into: `out`")?.ok_or_else(|| {
            pyerr(volas_core::VolasError::DType(
                "the destination dtype changed during fill admission".into(),
            ))
        })?;
    check_fill_shape(output.shape(), rows, width)?;
    let Some(mut array) = output.cells() else {
        return Ok(());
    };
    columns.visit(frame, |dest, source| {
        let (col, start) = view.cells(source);
        let mut col_out = array.column_mut(dest).ok_or_else(|| {
            crate::errors::val_err(format!("fill_into: destination column {dest} out of range"))
        })?;
        for (offset, slot) in col_out.iter_mut().enumerate() {
            let row = start + offset;
            *slot = if col.is_valid(row) {
                cell(col, row)
            } else {
                convert(filler)
            };
        }
        Ok(())
    })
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
    ///     dtype (str | numpy.dtype | type, optional): the NumPy dtype to export as
    ///         (any NumPy dtype-like; ``'float64'`` maps a missing cell to ``NaN``,
    ///         ``'object'`` to ``volas.NA``).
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
        dtype: Option<Bound<'py, PyAny>>,
        na_value: Option<Bound<'py, PyAny>>,
        nan_policy: &str,
        ignore_na: bool,
        window_basis: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = crate::reduction::indicator_options(nan_policy, ignore_na, window_basis)?;
        let mut budget = MemoryBudget::host_default();
        let target = dtype.as_ref().map(|dtype| {
            self.prepare_exec_target(py, directive, dtype, na_value.as_ref(), &budget)
        }).transpose()?;
        let (target, bound) = target.map_or((None, None), |(target, bound)| (Some(target), Some(bound)));
        self.with_export(py, directive, bound.as_ref(), options, &mut budget, |col, scope| {
            if let Some(target) = target {
                target.check_dtype(col.dtype())?;
                let names = crate::numpy_export::ColumnNames::Single(Some(directive));
                let cols = std::slice::from_ref(&col);
                target.plan(py, cols, names, col.len(), false, scope)?
                    .build_in(py, cols, names, scope)
            } else if na_value.is_none() {
                column_into_numpy(py, col, scope)
            } else {
                column_to_numpy_in(py, &col, na_value.as_ref(), scope)
            }
        })
    }

    /// Gets a column from the frame by name, as a Series. A column read: a stale cached
    /// directive column is refreshed first (never computed when absent).
    ///
    /// Args:
    ///     key (str): the column name.
    ///
    /// Returns:
    ///     Series
    pub(crate) fn get_column(&mut self, py: Python<'_>, key: &str) -> PyResult<Py<PySeries>> {
        py.detach(|| {
            let name = self
                .column_name(key)
                .ok_or_else(|| pyerr(VolasError::ColumnNotFound(key.to_string())))?;
            let mut budget = MemoryBudget::host_default();
            self.read_column_object_in(&name, &mut budget)
        })
    }

    /// A copy of the frame — preserving the cached directive columns / cursor and
    /// (for a tf-aware frame) the cumulation state, so the copy keeps folding.
    pub(crate) fn copy(&self) -> PyResult<PyDataFrame> {
        self.copy_in(&mut volas_core::MemoryBudget::host_default())
    }

    /// Convert to a `pandas.DataFrame`, keeping the index and its zone.
    /// The default `'numpy_nullable'` uses pandas nullable dtypes, preserves
    /// exact integers, and distinguishes NA from valid floating-point NaN.
    /// `'pyarrow'` uses Arrow-backed columns and preserves their validity.
    /// `'numpy'` writes both floating-point states as NaN, promotes integers with
    /// NA to float64, and raises `PrecisionLossError` (`ValueError`) if a present
    /// integer cannot be represented exactly in float64 (every integer within ±2⁵³
    /// is exact; outside, values like `2**60` are accepted while `2**53 + 1` raises).
    /// NumPy-backed datetime columns use `datetime64[ns, UTC]`.
    #[pyo3(signature = (dtype_backend = "numpy_nullable"))]
    pub(crate) fn to_pandas<'py>(
        &self,
        py: Python<'py>,
        dtype_backend: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut budget = MemoryBudget::host_default();
        let view = self.data_view(&mut budget)?;
        crate::pandas_export::frame_to_pandas(py, view.as_ref(), dtype_backend, &mut budget)
    }

    /// Write CSV to `path`, or return the CSV text. Datetime columns are
    /// formatted as text. A single empty field is quoted so the row survives.
    /// `na_rep` defaults to the empty string. The reader treats empty fields
    /// and its default and custom NA markers as missing, including quoted fields.
    /// To restore labels, specify `index_col` and declare datetime parsing as
    /// needed. CSV inference can change column and index dtypes. A selection
    /// with zero fields raises `ValueError`.
    ///
    /// CSV round trips:
    /// https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#csv-round-trips
    /// https://github.com/kaelzhang/volas/blob/main/docs/zh-CN/interop.md#csv-往返
    // One parameter per pandas `to_csv` keyword — a struct would break the API.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path = None, sep = ",", index = true, header = true, na_rep = "", columns = None, float_format = None))]
    pub(crate) fn to_csv(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
        sep: &str,
        index: bool,
        header: bool,
        na_rep: &str,
        columns: Option<&Bound<'_, PyAny>>,
        float_format: Option<&str>,
    ) -> PyResult<Option<String>> {
        let mut budget = MemoryBudget::host_default();
        let (view, positions, ff, sep_byte) = {
            let mut prep = budget.scope();
            let columns = columns.map(|cols| {
                crate::sequence::argument_strings_in(cols, "columns", "column labels", &mut prep)
            }).transpose()?;
            prep.mark_transient();
            // CSV emits only the visible rows. Names, positions and a copied
            // window coexist during selection.
            let view = self.data_view(&mut prep)?;
            let ff = parse_ff(float_format)?;
            let sep_byte = crate::readers::csv_delimiter(sep)?;
            let positions = columns.as_ref().map(|cols| {
                prep.charge_persistent(
                    cols.len(), cols.len() as u128 * size_of::<usize>() as u128, "CSV column positions",
                ).map_err(pyerr)?;
                let mut positions = volas_core::reserve_rows(cols.len(), "CSV column positions").map_err(pyerr)?;
                for name in cols {
                    positions.push(Self::column_position(&view, name)?);
                }
                Ok::<_, PyErr>(positions)
            }).transpose()?;
            drop(columns);
            prep.commit();
            (view, positions, ff, sep_byte)
        };
        let df = view.as_ref();
        let opts = volas_io::WriteCsvOptions {
            sep: sep_byte,
            na_rep,
            float_format: ff,
            header,
            index,
            columns: positions.as_deref(),
        };
        py.detach(|| match path {
            Some(p) => {
                opts.write_path_in_budget(df, &p, &budget).map_err(pyerr)?;
                Ok(None)
            }
            None => {
                let out = volas_io::frame_to_csv_string(df, &opts, &mut budget).map_err(pyerr)?;
                Ok(Some(out))
            }
        })
    }

    /// Arrow PyCapsule stream protocol — exposes the whole frame to Arrow consumers
    /// (`pa.table(df)`, `pl.from_dataframe(df)`) as a single zero-copy `RecordBatch`.
    /// A `requested_schema` capsule is honoured best-effort: a struct with one field per
    /// column, named as the columns in order, each of a type its column's values can be
    /// represented in, gets the native dtypes, which the consumer casts; an incompatible
    /// request (another field count, name or type family) raises `DTypeError` (a `TypeError`).
    #[pyo3(signature = (requested_schema = None))]
    pub(crate) fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let mut budget = MemoryBudget::host_default();
        let view = self.data_view(&mut budget)?;
        let df = view.as_ref();
        crate::arrow::frame_c_stream(
            py,
            df.names(),
            df.columns(),
            df.height(),
            requested_schema.as_ref(),
            &mut budget,
        )
    }

    /// Build a volas `DataFrame` from a `pandas.DataFrame` (the inverse of
    /// `df.to_pandas()`). Numeric / bool columns are carried natively; a pandas
    /// **nullable** column (`Int64` / `boolean` / `string`) keeps its dtype + `volas.NA`;
    /// a plain-string `object` column becomes a `str` column (a mixed `object` column is
    /// rejected — volas has no `object` dtype). Datetime columns and a datetime *index*
    /// are carried as native `datetime64[ns]` instants (no string round-trip), and a
    /// tz-aware index keeps its zone for display. By default (`nan_to_na=None`), NumPy-backed
    /// floating-point `NaN` values become `volas.NA` while masked/nullable/Arrow columns keep
    /// `NA` and `NaN` distinct; pass `nan_to_na=False` to preserve floating-point `NaN` as a
    /// value or `nan_to_na=True` to convert valid `NaN` to `volas.NA` across all float columns.
    /// pandas is imported lazily, so volas stays pandas-free at import.
    #[staticmethod]
    #[pyo3(signature = (pdf, *, nan_to_na = None))]
    pub(crate) fn from_pandas(
        py: Python<'_>,
        pdf: &Bound<'_, PyAny>,
        nan_to_na: Option<bool>,
    ) -> PyResult<PyDataFrame> {
        crate::pandas::frame_from_pandas(py, pdf, crate::reduction::nan_mode(nan_to_na))
    }

    /// Build a DataFrame from any object exposing the Arrow stream protocol
    /// (`__arrow_c_stream__`) — a pyarrow `Table`, a polars `DataFrame`, … — matching buffers borrowed by default. Arrow data is immutable.
    /// `copy=False` borrows matching buffers; `copy=True` takes an owned snapshot; the producer and every alias must never write
    /// borrowed memory again while imported objects or views survive. The result carries a fresh `RangeIndex`.
    /// An import that would materialize more than `max_bytes` (at most the host's physical memory, the default) raises `ValueError`.
    /// By default (`nan_to_na=None` or `False`), valid floating-point `NaN` is preserved as a value distinct from `volas.NA`; pass `nan_to_na=True` to convert valid `NaN` to `volas.NA`.
    #[staticmethod]
    #[pyo3(signature = (data, *, copy = volas_arrow::DEFAULT_IMPORT_COPY, max_bytes = None, nan_to_na = None), text_signature = "(data, *, copy=False, max_bytes=None, nan_to_na=None)")]
    pub(crate) fn from_arrow(
        data: &Bound<'_, PyAny>,
        copy: bool,
        max_bytes: Option<crate::arrow::MaxBytes>,
        nan_to_na: Option<bool>,
    ) -> PyResult<PyDataFrame> {
        let options = volas_arrow::ImportOptions {
            copy,
            max_bytes: max_bytes.map(|m| m.0),
            nan_to_na: crate::reduction::nan_mode(nan_to_na)
                .unwrap_or(volas_core::FloatNaNMode::Preserve),
        };
        PyDataFrame::plain(crate::arrow::frame_from_arrow_obj(data, options)?)
    }

    /// Export as a `pyarrow.Table` (zero-copy where dtypes match; requires pyarrow).
    pub(crate) fn to_arrow<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        py.import(pyo3::intern!(py, "pyarrow"))?
            .call_method1(pyo3::intern!(py, "table"), (slf,))
    }

    /// Export visible rows as a 2-D NumPy array.
    /// A homogeneous frame keeps its dtype. A mixed frame uses Python objects.
    /// With a nullable integer or boolean column, omitting both `dtype` and
    /// `na_value` raises `TypeError`. An inexact numeric cast raises `PrecisionLossError` (`ValueError`).
    #[pyo3(signature = (dtype = None, na_value = None))]
    pub(crate) fn to_numpy<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.export_numpy(py, dtype.as_ref(), na_value)
    }

    /// Export visible rows with an independent boolean mask of missing cells.
    pub(crate) fn to_masked_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut budget = MemoryBudget::host_default();
        let df = self.data_view(&mut budget)?;
        crate::numpy_export::to_masked_in(py, df.columns(), df.height(), true, &budget)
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
        dtype: Option<Bound<'py, PyAny>>,
    ) -> PyResult<u128> {
        use crate::export_plan::{Catalog, FrameExport};
        let export = FrameExport::requested(export, na_value.is_some(), dtype.is_some())?;
        let mut budget = MemoryBudget::host_default();
        let mut budget = budget.scope();
        let fill = na_value.as_ref();
        let typed = dtype.unwrap_or_else(|| PyString::new(py, "object").into_any());
        match export {
            FrameExport::Index => {
                let labels = self.meta().labels();
                let index = labels.index_in(&mut budget)?;
                let plan = crate::convert::index_plan(py, &index)?;
                plan.check_in("NumPy index labels", &budget)?;
                return Ok(budget.added_bytes() + plan.peak());
            }
            FrameExport::Exec | FrameExport::ExecObject | FrameExport::ExecDtype => {
                let directive = directive
                    .ok_or_else(|| crate::errors::val_err("an exec plan needs its directive"))?;
                let target = if matches!(export, FrameExport::Exec) {
                    None
                } else {
                    Some(self.prepare_exec_target(py, directive, &typed, fill, &budget)?)
                };
                let (target, bound) = target.map_or((None, None), |(target, bound)| (Some(target), Some(bound)));
                return self.with_export(
                    py, directive, bound.as_ref(), IndicatorOptions::default(), &mut budget,
                    |col, scope| match target {
                        Some(target) => {
                            target.check_dtype(col.dtype())?;
                            let names = crate::numpy_export::ColumnNames::Single(Some(directive));
                            let cols = std::slice::from_ref(&col);
                            target.plan(py, cols, names, col.len(), false, scope)?
                                .peak_in(cols, names, scope)
                        }
                        None => crate::numpy_export::exec_default_peak(py, col, fill, scope),
                    },
                );
            }
            _ => {}
        }
        let visible = self.read()?;
        if matches!(export, FrameExport::NumpyObject | FrameExport::NumpyDtype) {
            let target = ExplicitTarget::prepare(
                py, &typed, fill, visible.physical().frame().columns().iter().map(Column::dtype), &budget,
            )?;
            let df = visible.frame_in(&mut budget)?;
            let names = crate::numpy_export::ColumnNames::Frame(df.names());
            let peak = target.plan(py, df.columns(), names, df.height(), true, &budget)?
                .peak(df.columns(), names)?;
            return Ok(budget.added_bytes().saturating_add(peak));
        }
        let df = visible.frame_in(&mut budget)?;
        let peak = match export {
            FrameExport::Numpy => {
                crate::numpy_export::matrix_plan(py, df.columns(), df.height(), fill)?.peak()
            }
            FrameExport::Masked => {
                crate::numpy_export::masked_plan(py, df.columns(), df.height(), true)?.peak()
            }
            FrameExport::Pandas | FrameExport::PandasNumpy | FrameExport::PandasArrow => {
                let backend = match export {
                    FrameExport::PandasNumpy => PandasBackend::Numpy,
                    FrameExport::PandasArrow => PandasBackend::PyArrow,
                    _ => PandasBackend::NumpyNullable,
                };
                crate::pandas_export::frame_plan(py, &df, backend)?.peak()
            }
            _ => unreachable!("index and directive plans use their own inputs"),
        };
        Ok(budget.added_bytes().saturating_add(peak))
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
    /// The export checks every column before writing: every integer within
    /// ±2**24 (float32) or ±2**53 (float64) is exact; outside, an integer or
    /// datetime value raises `PrecisionLossError` (`ValueError`) unless the
    /// destination holds it exactly, leaving the destination unchanged. A finite
    /// float value written to float32 takes the nearest float32 value or raises
    /// `OutOfBoundsError` (`OverflowError`) if it exceeds the float32 range.
    #[pyo3(signature = (out, columns = None, *, na_value = None))]
    pub(crate) fn fill_into(
        &self,
        out: &Bound<'_, PyAny>,
        columns: Option<FillNames<'_>>,
        na_value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let view = self.read()?;
        let df = view.physical().frame();
        let columns = columns.as_ref();
        // Resolve every requested column first (so missing names raise KeyError
        // before dtype checks). Snapshot a mutable list when `na_value` may run
        // Python callbacks; otherwise keep the zero-allocation borrow.
        let mut budget = MemoryBudget::host_default();
        let mut budget = budget.scope();
        let selection = if na_value.is_some() && matches!(columns, Some(FillNames::List(_))) {
            let len = columns.map_or(0, FillNames::len);
            let bytes = (len as u128).saturating_mul(std::mem::size_of::<usize>() as u128);
            budget.charge_persistent(len, bytes, "fill_into columns").map_err(pyerr)?;
            let mut indices = volas_core::reserve_rows(len, "fill_into columns").map_err(pyerr)?;
            visit_fill_columns(df, columns, |_, j| {
                indices.push(j);
                Ok(())
            })?;
            FillSelection::Snapshot(indices)
        } else {
            visit_fill_columns(df, columns, |_, _| Ok(()))?;
            FillSelection::Borrowed(columns)
        };
        if let Ok(arr) = out.cast::<numpy::PyUntypedArray>() {
            crate::export_target::reject_void_dtype(&arr.dtype())?;
        }
        let float_target = numpy::dtype::<f64>(out.py());
        selection.visit(df, |_, j| {
            let dtype = view.cells(j).0.dtype();
            let name = df.names()[j].as_str();
            crate::export_target::admit_dtypes(
                &float_target,
                std::iter::once((dtype, Some(name))),
                |_| format!(
                    "fill_into: column {name:?} is a string column (no float value) — exclude it via columns="
                ),
            )
        })?;
        // f32 first (the common NN dtype), then f64; anything else is rejected.
        if out.cast::<numpy::PyArray2<f32>>().is_ok() {
            return fill_array(
                &view,
                &selection,
                out,
                na_value,
                &budget,
                volas_core::DType::F32,
                (|x| x as f32, |col: &Column, row| match col.view() {
                    ColumnView::F32(values, _) => quiet_f32(values[row]),
                    _ => crate::export_target::float_value(col, row) as f32,
                }),
            );
        }
        if out.cast::<numpy::PyArray2<f64>>().is_ok() {
            return fill_array(
                &view,
                &selection,
                out,
                na_value,
                &budget,
                volas_core::DType::F64,
                (|x| x, crate::export_target::float_value),
            );
        }
        Err(pyerr(volas_core::VolasError::DType(
            "fill_into: `out` must be a float32 or float64 2-D NumPy array".into(),
        )))
    }

    /// Value equality (same columns + index + values, `NaN == NaN`).
    pub(crate) fn equals(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Some(other) = borrowed::<PyDataFrame>(other)? else {
            return Ok(false);
        };
        let mut budget = MemoryBudget::host_default();
        let a = self.data_view(&mut budget)?;
        let b = other.data_view(&mut budget)?;
        require_comparable_indexes(a.index(), b.index())?;
        Ok(a.equals(&b))
    }
}

impl PyDataFrame {
    pub(crate) fn copy_in(&self, budget: &mut volas_core::MemoryBudget) -> PyResult<Self> {
        let inner = self.inner.try_clone(budget).map_err(pyerr)?;
        let tf = self
            .tf
            .as_deref()
            .map(|bar| bar.try_clone(budget).map(Box::new))
            .transpose()
            .map_err(pyerr)?;
        Ok(Self::from_parts(inner, tf))
    }

    /// The NumPy export of the visible rows ([`to_numpy`](Self::to_numpy)) as `dtype`
    /// asks — any NumPy dtype-like: a `to_numpy` spelling, or the descriptor NumPy's
    /// array protocol passes (a subarray dtype kept whole).
    fn export_numpy<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        na_value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        #[cfg(test)]
        crate::entry_budget::record_native_matrix_start();
        let visible = self.read()?;
        let mut budget = MemoryBudget::host_default();
        let target = dtype.map(|dtype| {
            let physical = visible.physical().frame();
            ExplicitTarget::prepare(py, dtype, na_value.as_ref(), physical.columns().iter().map(Column::dtype), &budget)
        }).transpose()?;
        let df = visible.frame_in(&mut budget)?;
        let cols = df.columns();
        if let Some(target) = target {
            let names = crate::numpy_export::ColumnNames::Frame(df.names());
            return target.plan(py, cols, names, df.height(), true, &budget)?
                .build_in(py, cols, names, &budget);
        }
        crate::numpy_export::matrix_to_numpy(py, cols, df.height(), na_value.as_ref(), &budget)
    }

    fn prepare_exec_target<'py>(
        &self,
        py: Python<'py>,
        directive: &str,
        dtype: &Bound<'py, PyAny>,
        fill: Option<&Bound<'py, PyAny>>,
        budget: &MemoryBudget,
    ) -> PyResult<(ExplicitTarget<'py>, volas_directive::Ast)> {
        let bound = volas_directive::parse(directive)
            .and_then(|node| volas_directive::live::bind_live_frame(&self.inner, &node))
            .map_err(pyerr)?;
        let declared = match bound.node() {
            volas_directive::types::Node::Data(name) => {
                self.inner.frame().column(name).ok().map(Column::dtype)
            }
            _ => None,
        };
        Ok((ExplicitTarget::prepare(py, dtype, fill, declared, budget)?, bound))
    }

    fn with_export<T>(
        &self,
        py: Python<'_>,
        directive: &str,
        bound: Option<&volas_directive::Ast>,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
        present: impl FnOnce(Column, &mut MemoryBudget) -> PyResult<T>,
    ) -> PyResult<T> {
        budget.transient(|scope| {
            let inner = &self.inner;
            let col = py.detach(|| inner.evaluate_visible_in(directive, bound, options, scope))
                .map_err(crate::frame_bounded::format_service_error)?;
            present(col, scope)
        })
    }
}

#[cfg(test)]
mod static_export_tests {
    use super::*;

    #[test]
    fn csv_writer_allocation_refusal_leaves_python_path_destinations_untouched() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let frame = PyDataFrame::plain(DataFrame::from_columns(Vec::new(), Vec::new(), 0).unwrap()).unwrap();
            let root = std::env::temp_dir().join(format!("volas-python-csv-prepare-{}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            let existing = root.join("existing.csv");
            let absent = root.join("absent.csv");
            std::fs::write(&existing, b"before").unwrap();
            for target in [&existing, &absent, &existing.join("child.csv")] {
                let target = target.clone();
                let (result, fired) = crate::entry_budget::refuse_next_layout(8192, align_of::<u8>(), || {
                    frame.to_csv(py, Some(target), ",", true, true, "", None, None)
                });
                assert!(fired);
                let error = result.unwrap_err();
                assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
                assert!(error.to_string().contains("CSV writer buffer"));
                assert_eq!(std::fs::read(&existing).unwrap(), b"before");
                assert!(!absent.exists());
            }
            std::fs::remove_dir_all(root).unwrap();
        });
    }

    #[test]
    fn an_invalid_explicit_fill_does_not_allocate_visible_rows() {
        use pyo3::exceptions::PyTypeError;

        crate::entry_budget::initialize();
        Python::attach(|py| {
            let data = DataFrame::new(
                vec!["close".into()],
                vec![Column::f64((0..8000).map(|row| row as f64).collect())],
                None,
            ).unwrap();
            let window = volas_directive::live::WindowState::new(4079, 3921).unwrap();
            let live = volas_directive::live::LiveFrame::with_window(data, window).unwrap();
            let frame = PyDataFrame::from_parts(live, None);
            let descrs = [("U", 42i64.into_pyobject(py).unwrap().into_any()),
                          ("float64", PyString::new(py, "invalid").into_any())];
            for (dtype, fill) in descrs {
                let dtype = PyString::new(py, dtype).into_any();
                let (result, fired) = crate::entry_budget::refuse_next_layout(
                    32_632, std::mem::align_of::<f64>(),
                    || frame.export_numpy(py, Some(&dtype), Some(fill)),
                );
                assert!(!fired, "static fill admission read the visible window");
                let error = result.unwrap_err();
                assert!(error.is_instance_of::<PyTypeError>(py) && error.to_string().contains("na_value"));
            }
        });
    }
}
