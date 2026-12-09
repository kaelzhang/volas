//! pandas export (`DataFrame.to_pandas`, `Series.to_pandas`): each column and the
//! index exported into buffers the result owns, handed to pandas without a copy,
//! by one plan ([`crate::export_plan`]) admitted before the first buffer exists.
//!
//! The plan lists every buffer the export holds at once: each column's exported
//! values (a typed copy, a masked array's values and mask, or each present text
//! boxed into an object array), the index labels, and what pandas itself builds
//! from them: the copy `tz_localize` makes of a datetime column or zoned index
//! (its `tz_convert` is a view). Arrow-backed strings use owned Arrow buffers
//! directly. The constructors take every exported buffer with
//! `copy=False`: they are independent of the volas frame, so neither side's
//! mutation reaches the other. pandas is imported lazily, here only.

use numpy::PyArrayDescr;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind, Series, StrBuffer, Tz, Validity};

use crate::convert::{parse_backend, PandasBackend};
use crate::export_plan::{Buffer, Build, ExportPlan};

/// A pandas text dtype and whether it uses Arrow buffers.
struct TextDtype<'py> {
    dtype: Bound<'py, PyAny>,
    arrow: bool,
}

impl<'py> TextDtype<'py> {
    fn of(dtype: Bound<'py, PyAny>) -> PyResult<Self> {
        let arrow = if dtype.cast::<PyArrayDescr>().is_ok() {
            false
        } else {
            dtype.getattr("storage")?.extract::<String>()?.starts_with("pyarrow")
        };
        Ok(Self { dtype, arrow })
    }
}

/// An Arrow-backed pandas string array takes ownership of exact-size copies
/// of the offsets and payload, plus a validity bitmap if any value is missing.
struct ArrowText<'a> {
    text: &'a StrBuffer,
    valid: Option<&'a Validity>,
}

impl<'a> ArrowText<'a> {
    fn new(text: &'a StrBuffer, valid: Option<&'a Validity>) -> Self {
        Self { text, valid: valid.filter(|valid| valid.has_nulls()) }
    }

    fn list(&self, plan: &mut ExportPlan) {
        let (offsets, data) = self.text.buffers();
        plan.hold(Buffer::Values { cells: offsets.len(), itemsize: size_of::<i64>() });
        plan.hold(Buffer::Values { cells: data.len(), itemsize: size_of::<u8>() });
        if self.valid.is_some() {
            plan.hold(Buffer::Values { cells: self.text.len().div_ceil(8), itemsize: size_of::<u8>() });
        }
    }

    fn array<'py>(
        &self, py: Python<'py>, pd: &Bound<'py, PyModule>, build: &mut Build, dtype: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        fn copy<T: Copy>(source: &[T]) -> PyResult<Vec<T>> {
            let mut values = volas_core::reserve_rows(source.len(), "pandas string cells").map_err(crate::pyerr)?;
            values.extend_from_slice(source);
            Ok(values)
        }

        let arrow = py.import("pyarrow")?;
        let (offsets, data) = self.text.buffers();
        let offsets = build.values(py, || copy(offsets), offsets.len())?;
        let data = build.values(py, || copy(data), data.len())?;
        let flags = match self.valid {
            Some(valid) => {
                let cells = self.text.len().div_ceil(8);
                let bitmap = build.values(py, || {
                    let mut bytes = volas_core::reserve_rows(cells, "pandas string validity").map_err(crate::pyerr)?;
                    bytes.extend((0..self.text.len()).step_by(8).map(|start| {
                        (start..(start + 8).min(self.text.len())).enumerate().fold(0u8, |byte, (bit, row)| {
                            byte | (u8::from(valid.is_valid(row)) << bit)
                        })
                    }));
                    Ok(bytes)
                }, cells)?;
                arrow.call_method1("py_buffer", (bitmap,))?
            }
            None => py.None().into_bound(py),
        };
        let buffers = [
            flags,
            arrow.call_method1("py_buffer", (offsets,))?,
            arrow.call_method1("py_buffer", (data,))?,
        ];
        let array = arrow.getattr("Array")?.call_method1("from_buffers", (
            arrow.call_method0("large_string")?, self.text.len(), buffers,
            self.valid.map_or(0, Validity::null_count),
        ))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", dtype)?;
        kwargs.set_item("copy", false)?;
        pd.call_method("array", (array,), Some(&kwargs))
    }
}

/// A `to_pandas` export: the pandas it exports to, the backend, and how that
/// pandas stores text.
struct Pandas<'py> {
    pd: Bound<'py, PyModule>,
    backend: PandasBackend,
    /// The nullable backend's explicit `string` dtype.
    strings: Option<TextDtype<'py>>,
    /// The dtype pandas infers for an object array of strings.
    inferred: Option<TextDtype<'py>>,
}

impl<'py> Pandas<'py> {
    fn new(py: Python<'py>, backend: PandasBackend, columns: &[Column], index: &Index) -> PyResult<Self> {
        let pd = py.import("pandas")?;
        let strings = if backend == PandasBackend::NumpyNullable {
            Some(TextDtype::of(pd.call_method0("StringDtype")?)?)
        } else {
            None
        };
        let infers_text = matches!(index.kind(), IndexKind::Str(_)) || (backend == PandasBackend::Numpy && columns.iter().any(|col| {
            col.dtype() == volas_core::DType::Utf8 && col.null_count() < col.len()
        }));
        let inferred = if infers_text {
            let sample = py.import("numpy")?.call_method1("array", (PyList::new(py, ["x"])?, "object"))?;
            Some(TextDtype::of(pd.call_method1("Series", (sample,))?.getattr("dtype")?)?)
        } else {
            None
        };
        Ok(Self { pd, backend, strings, inferred })
    }

    fn arrow_column<'a>(&self, col: &'a Column) -> Option<(ArrowText<'a>, &Bound<'py, PyAny>)> {
        let ColumnView::Str(text, valid) = col.view() else { return None };
        let dtype = if self.backend == PandasBackend::NumpyNullable {
            self.strings.as_ref().expect("nullable string dtype")
        } else {
            self.inferred.as_ref().filter(|_| col.null_count() < col.len())?
        };
        dtype.arrow.then(|| (ArrowText::new(text, Some(valid)), &dtype.dtype))
    }

    fn all_null_object(&self, col: &Column) -> bool {
        self.backend == PandasBackend::Numpy && col.dtype() == volas_core::DType::Utf8 && col.null_count() == col.len()
    }

    /// Whether `col` exports as a pandas masked array (values and mask).
    fn masked(&self, col: &Column) -> bool {
        match col.view() {
            ColumnView::I64(..) | ColumnView::I32(..) | ColumnView::F32(..) | ColumnView::F64(..) => self.backend == PandasBackend::NumpyNullable,
            ColumnView::Bool(_, valid) => self.backend == PandasBackend::NumpyNullable || valid.has_nulls(),
            _ => false,
        }
    }

    /// List column values and any mask, localized copy, or string buffers.
    fn list_column(&self, plan: &mut ExportPlan, py: Python<'_>, col: &Column) -> PyResult<()> {
        let n = col.len();
        if self.backend == PandasBackend::PyArrow {
            for buffer in arrow_buffers(col) {
                plan.hold(buffer);
            }
            return Ok(());
        }
        match col.view() {
            ColumnView::Datetime(..) => {
                let naive = plan.hold(Buffer::Values { cells: n, itemsize: 8 });
                plan.hold(Buffer::Values { cells: n, itemsize: 8 });
                plan.release(naive);
            }
            _ if self.masked(col) => {
                let itemsize = crate::numpy_export::source_dtype_size(col.dtype());
                plan.hold(Buffer::Values { cells: n, itemsize });
                plan.hold(Buffer::Mask(n));
            }
            ColumnView::I64(..) | ColumnView::I32(..) if col.has_missing() => {
                col.check_f64_export(0..n, "pandas column").map_err(|error| match error {
                    volas_core::VolasError::DType(message) => pyo3::exceptions::PyOverflowError::new_err(message),
                    error => crate::pyerr(error),
                })?;
                plan.hold(Buffer::Values { cells: n, itemsize: 8 });
            }
            ColumnView::Str(text, valid) => {
                if let Some((arrow, _)) = self.arrow_column(col) {
                    arrow.list(plan);
                } else {
                    plan.boxed_array(n, crate::pyheap::text_objects(py, text, valid)?);
                }
            }
            _ => crate::numpy_export::list_default(plan, py, col, None)?,
        }
        Ok(())
    }

    /// The pandas array of `col` ([`list_column`](Self::list_column)), built
    /// by `build`.
    fn column(&self, py: Python<'py>, build: &mut Build, col: &Column, name: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
        if self.backend == PandasBackend::PyArrow {
            return build.constructed(arrow_buffers(col), || {
                let array = crate::arrow::column_to_pyarrow(py, col)?;
                self.pd
                    .getattr(pyo3::intern!(py, "arrays"))?
                    .getattr(pyo3::intern!(py, "ArrowExtensionArray"))?
                    .call1((array,))
            });
        }
        let n = col.len();
        let uncopied = || -> PyResult<Bound<'py, PyDict>> {
            let kwargs = PyDict::new(py);
            kwargs.set_item("copy", false)?;
            Ok(kwargs)
        };
        match col.view() {
            // A datetime column holds UTC instants: pandas gets
            // `datetime64[ns, UTC]` (NumPy has no zone slot), under either
            // backend; localizing is the one copy pandas makes of it.
            ColumnView::Datetime(..) => {
                let naive = crate::numpy_export::build_default(py, build, col, name, None)?;
                let naive = self.pd.call_method("array", (naive,), Some(&uncopied()?))?;
                build.constructed([Buffer::Values { cells: n, itemsize: 8 }], || {
                    naive.call_method1("tz_localize", (Tz::DATETIME_COLUMN.name(),))
                })
            }
            // A nullable int column is a masked `Int64` / `Int32`, a faithful,
            // lossless NA round-trip. A bool column holding a missing cell has
            // no NumPy form, so it is pandas' masked `boolean` under either
            // backend — `pd.NA`, never a truthy `nan`.
            ColumnView::F64(v, valid) if self.masked(col) => self.masked_array(py, build, "FloatingArray", || Ok(crate::numpy_export::encoded(v, valid, 0.0)), col),
            ColumnView::F32(v, valid) if self.masked(col) => self.masked_array(py, build, "FloatingArray", || Ok(crate::numpy_export::encoded(v, valid, 0.0)), col),
            ColumnView::I64(v, valid) if self.masked(col) => self.masked_array(py, build, "IntegerArray", || Ok(crate::numpy_export::encoded(v, valid, 0)), col),
            ColumnView::I32(v, valid) if self.masked(col) => self.masked_array(py, build, "IntegerArray", || Ok(crate::numpy_export::encoded(v, valid, 0)), col),
            ColumnView::Bool(v, valid) if self.masked(col) => self.masked_array(py, build, "BooleanArray", || Ok(crate::numpy_export::encoded(v, valid, false)), col),
            ColumnView::I64(..) | ColumnView::I32(..) if col.has_missing() => {
                build.values(py, || col.to_f64_vec().map_err(crate::pyerr), n)
            }
            // A text column is the pandas `string` dtype under the nullable
            // backend, so its declared dtype survives a round-trip even when
            // all-NA / empty (an object array of None carries no dtype).
            ColumnView::Str(text, valid) => {
                if let Some((arrow, dtype)) = self.arrow_column(col) {
                    return arrow.array(py, &self.pd, build, dtype);
                }
                let objects = build.object_array(py, n, |row| {
                    if valid.is_valid(row) {
                        Ok(crate::pyheap::text_object(py, text.get(row))?.unbind())
                    } else {
                        Ok(py.None())
                    }
                })?;
                if self.backend == PandasBackend::Numpy {
                    return Ok(objects);
                }
                let kwargs = uncopied()?;
                kwargs.set_item("dtype", &self.strings.as_ref().expect("nullable string dtype").dtype)?;
                self.pd.call_method("array", (objects,), Some(&kwargs))
            }
            // Integers use the NumPy export (NA becomes NaN); a float holds
            // NaN in-band.
            _ => crate::numpy_export::build_default(py, build, col, name, None),
        }
    }

    /// A pandas masked array (`class`) of `values` and the missing mask of
    /// `col`, both taken without a copy.
    fn masked_array<T: numpy::Element + Send + Sync>(
        &self,
        py: Python<'py>,
        build: &mut Build,
        class: &str,
        values: impl FnOnce() -> PyResult<Vec<T>>,
        col: &Column,
    ) -> PyResult<Bound<'py, PyAny>> {
        let values = build.values(py, values, col.len())?;
        let mask = build.mask(py, col)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("copy", false)?;
        self.pd.getattr("arrays")?.getattr(class)?.call((values, mask), Some(&kwargs))
    }

    /// The zone a `to_pandas` index is restored to, when it has one.
    fn zone(py: Python<'py>, index: &Index) -> PyResult<Option<Bound<'py, PyAny>>> {
        crate::timezone::to_python(py, &index.tz())
    }

    fn arrow_labels<'a>(&self, index: &'a Index) -> Option<(ArrowText<'a>, &Bound<'py, PyAny>)> {
        let IndexKind::Str(labels) = index.kind() else { return None };
        let dtype = self.inferred.as_ref()?;
        dtype.arrow.then(|| (ArrowText::new(labels, None), &dtype.dtype))
    }

    /// List the buffers the export of `index` builds: none for a range; the
    /// labels; and for a zoned datetime index their localized copy (which
    /// replaces them), or for a text index pandas stores in Arrow, its
    /// conversion (after which the boxed labels are released).
    fn list_index(&self, plan: &mut ExportPlan, py: Python<'py>, index: &Index) -> PyResult<()> {
        if index.range_parameters().is_some() {
            return Ok(());
        }
        let n = index.len();
        match index.kind() {
            IndexKind::Str(_) => {
                if let Some((arrow, _)) = self.arrow_labels(index) {
                    arrow.list(plan);
                } else {
                    plan.boxed_array(n, crate::pyheap::label_objects(py, index)?);
                }
            }
            _ => {
                let labels = plan.hold(Buffer::Values { cells: n, itemsize: 8 });
                if Self::zone(py, index)?.is_some() {
                    plan.hold(Buffer::Values { cells: n, itemsize: 8 });
                    plan.release(labels);
                }
            }
        }
        Ok(())
    }

    /// The index as a `pandas.Index` ([`list_index`](Self::list_index)): its
    /// labels, an aware DatetimeIndex restored to its display zone (the NumPy
    /// labels are UTC-naive) — a faithful round-trip with `from_pandas` — and
    /// its name carried.
    fn index(&self, py: Python<'py>, build: &mut Build, index: &Index) -> PyResult<Bound<'py, PyAny>> {
        let mut labels = if let Some((first, step, len)) = index.range_parameters() {
            let stop = first as i128 + step as i128 * len as i128;
            self.pd.call_method1("RangeIndex", (first, stop, step))?
        } else {
            let arrow = self.arrow_labels(index);
            let values = match &arrow {
                Some((arrow, dtype)) => arrow.array(py, &self.pd, build, dtype)?,
                None => crate::convert::build_index(py, build, index)?,
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item("copy", false)?;
            if arrow.is_none() && matches!(index.kind(), IndexKind::Str(_)) && index.is_empty() {
                kwargs.set_item("dtype", "str")?;
            }
            let labels = self.pd.call_method("Index", (values,), Some(&kwargs))?;
            match Self::zone(py, index)? {
                Some(zone) => build
                    .constructed([Buffer::Values { cells: index.len(), itemsize: 8 }], || labels.call_method1("tz_localize", ("UTC",)))?
                    .call_method1("tz_convert", (&zone,))?,
                None => labels,
            }
        };
        if let Some(name) = index.name() {
            labels = labels.call_method1("rename", (name,))?;
        }
        Ok(labels)
    }

    fn plan(&self, py: Python<'_>, columns: &[Column], index: &Index, cells: usize) -> PyResult<ExportPlan> {
        let mut plan = ExportPlan::new(cells);
        for col in columns {
            self.list_column(&mut plan, py, col)?;
        }
        self.list_index(&mut plan, py, index)?;
        Ok(plan)
    }

    fn frame_plan(&self, py: Python<'_>, df: &DataFrame) -> PyResult<ExportPlan> {
        self.plan(py, df.columns(), df.index(), df.height().saturating_mul(df.width()))
    }

    fn series_plan(&self, py: Python<'_>, series: &Series) -> PyResult<ExportPlan> {
        self.plan(py, std::slice::from_ref(series.data()), series.index(), series.len())
    }
}

fn arrow_buffers(col: &Column) -> impl Iterator<Item = Buffer> {
    volas_arrow::ColumnExportPlan::new(col).bitmap_allocations().map(Buffer::ArrowBitmap)
}

pub(crate) fn frame_plan(py: Python<'_>, df: &DataFrame, backend: PandasBackend) -> PyResult<ExportPlan> {
    Pandas::new(py, backend, df.columns(), df.index())?.frame_plan(py, df)
}

pub(crate) fn series_plan(py: Python<'_>, series: &Series, backend: PandasBackend) -> PyResult<ExportPlan> {
    Pandas::new(py, backend, std::slice::from_ref(series.data()), series.index())?.series_plan(py, series)
}

/// `DataFrame.to_pandas`: every column and the index exported into buffers the
/// result owns, then one `pandas.DataFrame` built on them without a copy.
pub(crate) fn frame_to_pandas<'py>(py: Python<'py>, df: &DataFrame, dtype_backend: &str) -> PyResult<Bound<'py, PyAny>> {
    let pandas = Pandas::new(py, parse_backend(dtype_backend)?, df.columns(), df.index())?;
    let plan = pandas.frame_plan(py, df)?;
    let mut build = plan.admit("pandas export cells")?;
    let data = PyDict::new(py);
    for (name, col) in df.names().iter().zip(df.columns()) {
        data.set_item(name, pandas.column(py, &mut build, col, Some(name.as_str()))?)?;
    }
    let index = pandas.index(py, &mut build, df.index())?;
    // The default pandas dtype of an all-None object array is already object.
    // Declaring it avoids pandas allocating throwaway arrays while inferring it.
    for (name, _) in df.names().iter().zip(df.columns()).filter(|(_, col)| pandas.all_null_object(col)) {
        let values = data.get_item(name)?.expect("exported column");
        let kwargs = PyDict::new(py);
        kwargs.set_item("index", &index)?;
        kwargs.set_item("dtype", "object")?;
        kwargs.set_item("copy", false)?;
        data.set_item(name, pandas.pd.call_method("Series", (values,), Some(&kwargs))?)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("index", index)?;
    kwargs.set_item("copy", false)?;
    let frame = pandas.pd.call_method("DataFrame", (data,), Some(&kwargs))?;
    build.finish()?;
    Ok(frame)
}

/// `Series.to_pandas`: the values and the index exported into buffers the
/// result owns, then one `pandas.Series` built on them without a copy.
pub(crate) fn series_to_pandas<'py>(py: Python<'py>, series: &Series, dtype_backend: &str) -> PyResult<Bound<'py, PyAny>> {
    let pandas = Pandas::new(py, parse_backend(dtype_backend)?, std::slice::from_ref(series.data()), series.index())?;
    let plan = pandas.series_plan(py, series)?;
    let mut build = plan.admit("pandas export cells")?;
    let values = pandas.column(py, &mut build, series.data(), series.name())?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("index", pandas.index(py, &mut build, series.index())?)?;
    kwargs.set_item("name", series.name())?;
    kwargs.set_item("copy", false)?;
    if pandas.all_null_object(series.data()) {
        kwargs.set_item("dtype", "object")?;
    }
    let out = pandas.pd.call_method("Series", (values,), Some(&kwargs))?;
    build.finish()?;
    Ok(out)
}
