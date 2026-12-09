//! Unified single-plan host-memory admission for Python and pandas frame inputs.
//!
//! Frame construction from Python mappings (`DataFrame(dict)`), pandas frames
//! (`DataFrame.from_pandas`), and datetime conversion (`to_datetime`) inspects every
//! column and optional index into a concrete plan once — a [`PlannedSource`] contract
//! holding everything its build depends on — admits the exact sequential peak
//! ([`FrameBudget`]: including temporary expansions, what plans hold, index
//! construction, and any requested `dtype=` cast) before allocating, and then
//! materializes directly from that same plan, its source verified against the contract.
//!
//! [`FrameBudget`]: crate::frame_budget::FrameBudget

use numpy::{PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyRange, PyString, PyTuple, PyType};
use volas_arrow::ArrowInput;
use volas_core::{CastTarget, Column, DType, FloatNaNMode, TextCastPrice, ValiditySpec};

use crate::array_like::NumpyKind;
use crate::coerce::{column_rank_error, column_value_error, plain_ndarray_to_column, range_column, CoerceDepth, ValuesRoute};
use crate::frame_budget::HeldPeak;
use crate::masked_array::MaskedArrayPlan;
use crate::materializes::Materializes;
use crate::sequence::{
    admit_cells, declared_cells, declared_len, held_rows, is_binary_scalar, is_sequence, CellLayout, TextCells, LIST_SLOT,
};
use crate::{borrowed, pyerr, PySeries};

/// Inspected memory footprint of one planned column or index input.
#[derive(Clone, Copy)]
pub(crate) struct ColumnBudget {
    pub(crate) rows: usize,
    /// Peak bytes held simultaneously while materializing this input (including any
    /// temporary mask, copy, Python list, or `to_numpy()` expansion, and what the plan
    /// holds).
    pub(crate) peak: u128,
    /// Bytes retained by the materialized [`Column`] (`0` when borrowed from a `Series`).
    pub(crate) retained: u128,
    /// Bytes the plan already holds: allocated while it was made and kept until its
    /// input is built (the list of cells a sequence was read into). They are part of
    /// `peak`, and alive while every input before this one is built.
    pub(crate) held: u128,
    /// What the input materializes to, decided before any value is read.
    pub(crate) materializes: Materializes,
    /// `true` when the input shares an existing `volas.Series` buffer.
    pub(crate) borrowed: bool,
    /// The exact text a cast of the column to `str` writes, when its values were read
    /// ([`PyColumnPlan::read_text_price`]); `None` prices the cast at its upper bound.
    pub(crate) text: Option<TextCastPrice>,
}

impl ColumnBudget {
    pub(crate) fn owned(rows: usize, peak: u128, retained: u128, materializes: Materializes) -> Self {
        Self { rows, peak: peak.max(retained), retained, held: 0, materializes, borrowed: false, text: None }
    }

    /// The dtype the input materializes to, when decided before reading it.
    pub(crate) fn dtype(self) -> Option<DType> {
        self.materializes.dtype()
    }

    /// This budget, its plan holding `held` bytes until the column is built from them.
    fn holding(self, held: u128) -> Self {
        Self { held, peak: self.peak.max(self.retained.saturating_add(held)), ..self }
    }

    pub(crate) fn index_peak(self) -> u128 {
        let widening = self.index_widening_bytes();
        self.peak.max(self.retained.saturating_add(widening))
    }

    /// Refuse an index input that has no volas dtype, or whose dtype can label no row
    /// ([`check_index_dtype`]), before a value of it is read.
    pub(crate) fn check_index(self) -> PyResult<()> {
        check_index_dtype(self.materializes)
    }

    /// Refuse a column input that has no volas dtype, or whose dtype `cast` does not
    /// take ([`check_column_dtype`]), before a value of it is read.
    pub(crate) fn check_column(self, cast: Option<CastTarget<'_>>) -> PyResult<()> {
        check_column_dtype(self.materializes, cast)
    }

    pub(crate) fn index_widening_bytes(self) -> u128 {
        if self.dtype() == Some(DType::I32) { (self.rows as u128).saturating_mul(8) } else { 0 }
    }

    /// What an index of this budget retains once built: its labels, widened when they
    /// are `int32`.
    pub(crate) fn index_retained(self) -> u128 {
        self.retained.max(self.index_widening_bytes())
    }
}

/// Refuse an index input of `materializes`: one of no volas dtype, or of a dtype that
/// can label no row ([`DType::check_label`]) — the one rule a declared dtype and a dtype
/// its values decided are refused by.
pub(crate) fn check_index_dtype(materializes: Materializes) -> PyResult<()> {
    materializes.refuse()?;
    materializes.dtype().map_or(Ok(()), |dtype| dtype.check_label().map_err(pyerr))
}

/// Refuse a column input of `materializes`: one of no volas dtype, or of a dtype `cast`
/// does not take ([`CastTarget::check`], a `dtype=` cast and an ingestion alike) — the one
/// rule a declared dtype and a dtype its values decided are refused by.
pub(crate) fn check_column_dtype(materializes: Materializes, cast: Option<CastTarget<'_>>) -> PyResult<()> {
    materializes.refuse()?;
    match (cast, materializes.dtype()) {
        (Some(target), Some(dtype)) => target.check(dtype).map_err(pyerr),
        (Some(_), None) | (None, _) => Ok(()),
    }
}

/// What the input `v` declares it materializes to, read from what it is and its declared
/// dtype alone — no value, no length and no callback of a sequence: a `Series` its
/// dtype, a NumPy array (masked or not) its descriptor's, a `range` int64 (float64 when
/// empty), a pandas object its declared dtype ([`crate::pandas::declared`]), another
/// array-like the dtype it declares ([`Materializes::array_like`]); a list, a tuple, a
/// sequence or an Arrow array, whose values decide, nothing yet.
pub(crate) fn declared(v: &Bound<'_, PyAny>) -> PyResult<Materializes> {
    if let Some(s) = borrowed::<PySeries>(v)? {
        return Ok(Materializes::To(s.inner.data().dtype()));
    }
    if let Ok(array) = v.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        return Ok(Materializes::numpy(NumpyKind::of_dtype(&dtype), dtype.itemsize()));
    }
    if v.is_exact_instance_of::<PyList>() || v.is_exact_instance_of::<PyTuple>() || is_binary_scalar(v) {
        return Ok(Materializes::Undecided);
    }
    if v.is_instance_of::<PyRange>() {
        // an empty range declares no value: labels, it is an empty integer index
        return Ok(match declared_len(v)? {
            Some(0) | None => Materializes::Undecided,
            Some(len) => Materializes::range(len),
        });
    }
    if let Some(materializes) = crate::pandas::declared(v)? {
        return Ok(materializes);
    }
    if v.hasattr("__arrow_c_array__")? {
        return Ok(Materializes::Undecided);
    }
    if crate::arrow::chunked_array_module(v)?.is_some() {
        return crate::arrow::arrow_materializes(&v.getattr("type")?);
    }
    if crate::array_like::dtype_kind(v)?.is_none() {
        return Ok(Materializes::Undecided);
    }
    Ok(Materializes::array_like(v)?.unwrap_or(Materializes::Undecided))
}

/// The error of building the frame column `name` from values its declared dtype does not
/// hold ([`crate::coerce::DeclaredValueError`]), named by the column; any other error as
/// it is.
pub(crate) fn name_column_error(error: PyErr, name: Option<&str>) -> PyErr {
    let py_name = name.filter(|_| Python::attach(|py| error.is_instance_of::<crate::coerce::DeclaredValueError>(py)));
    match py_name {
        Some(name) => {
            let message = Python::attach(|py| error.value(py).str().map(|text| text.to_string()))
                .unwrap_or_else(|_| "values its declared dtype does not hold".to_owned());
            PyTypeError::new_err(format!("column {name:?}: {message}"))
        }
        None => error,
    }
}

/// The element layout a plan priced the values its route reads at, as NumPy
/// `(kind, itemsize)` ([`NumpyKind`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// Any: the values are cells, read one by one (a list, a sequence, `tolist()`).
    Any,
    /// Exactly this layout: a NumPy array read in place, an array-like's declared dtype,
    /// what a conversion of a known dtype hands back.
    Exact(NumpyKind, usize),
    /// Either layout: what a pandas extension array's `to_numpy()` hands back, the first
    /// without a filled or missing cell, the second with one (an `int8` categorical with
    /// a missing cell is `float64`).
    Either((NumpyKind, usize), (NumpyKind, usize)),
}

impl Layout {
    /// The layout of values of NumPy dtype `dtype`.
    pub(crate) fn of(dtype: &Bound<'_, PyArrayDescr>) -> Self {
        Self::Exact(NumpyKind::of_dtype(dtype), dtype.itemsize())
    }

    /// Whether values of layout `now` (`None`: no dtype) are of this layout.
    fn admits(self, now: Option<(NumpyKind, usize)>) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(kind, itemsize) => now == Some((kind, itemsize)),
            Self::Either(plain, filled) => now == Some(plain) || now == Some(filled),
        }
    }
}

/// The contract a plan makes with the build of its input — everything the build
/// depends on, decided while the frame is planned:
/// - what the source is called in a refusal;
/// - its real type, when the build reads the object it was given in place (`type(v)`,
///   never what its `__class__` attribute claims; `None` when the plan holds the
///   values itself — a tuple, the list a sequence was read into);
/// - its rows;
/// - the element layout of the values its route reads ([`Layout`]): the source's own,
///   or what its conversion (`to_numpy()`, `.values`, `numpy.asarray`) hands back. The
///   mask is part of it: a masked array is read as the type it was planned as, a
///   conversion's result must be a NumPy `ndarray` itself (no masked array, no
///   subclass), and a pandas masked array's `(values, mask)` pair is read as admitted;
/// - the bytes it is priced at ([`ColumnBudget`]): its text, when the plan read the
///   cells' text; and the bytes the plan already holds;
/// - once the frame is admitted, the bytes the frame's budget leaves the column
///   ([`PlannedSource::within`]).
///
/// Python code runs between planning an input and reading it (another input's
/// `__len__`, a conversion method), and a NumPy array's shape and dtype, a list's
/// length and items and a pandas object's type, dtype and backing array are all
/// mutable in it. The build therefore checks its source against the whole contract
/// after the last Python call and right before volas allocates from it: any divergence
/// is a `ValueError` naming the source, never a column nobody admitted.
#[derive(Clone)]
pub(crate) struct PlannedSource<'py> {
    source: &'static str,
    ty: Option<Bound<'py, PyType>>,
    layout: Layout,
    text: Option<u128>,
    budget: ColumnBudget,
    available: u128,
    mode: FloatNaNMode,
}

impl<'py> PlannedSource<'py> {
    /// The contract of the source `source` names, read by its route as values of
    /// `layout`, priced at `budget`.
    pub(crate) fn new(source: &'static str, layout: Layout, budget: ColumnBudget) -> Self {
        Self { source, ty: None, layout, text: None, budget, available: 0, mode: FloatNaNMode::Preserve }
    }

    /// The contract of the 1-D NumPy `array` read in place: its type, length and
    /// element layout.
    pub(crate) fn of_array(source: &'static str, array: &Bound<'py, PyUntypedArray>, budget: ColumnBudget) -> Self {
        Self::new(source, Layout::of(&array.dtype()), budget).typed(array.as_any())
    }

    pub(crate) fn with_mode(self, mode: FloatNaNMode) -> Self {
        Self { mode, ..self }
    }

    pub(crate) fn mode(&self) -> FloatNaNMode {
        self.mode
    }

    pub(crate) fn admit_cells(&self, rows: usize, bytes: u128, held: u128) -> PyResult<()> {
        self.admit_text(rows, bytes)?;
        let total = bytes.saturating_add(held.max(self.budget.held));
        volas_core::MemoryBudget::with_cap(Some(self.available as u64))
            .check_transient(rows, total, self.source).map_err(pyerr)
    }

    /// This contract, its source `v` read in place: of the type `v` is now.
    pub(crate) fn typed(self, v: &Bound<'py, PyAny>) -> Self {
        Self { ty: Some(v.get_type()), ..self }
    }

    /// This contract, the source's cells read: the column built from them priced at
    /// `bytes`.
    pub(crate) fn with_text(self, bytes: u128) -> Self {
        Self { text: Some(bytes), ..self }
    }

    /// Price a cast of the column to `str` at the exact text `price` its values were
    /// read to format to.
    pub(crate) fn set_cast_text(&mut self, price: TextCastPrice) {
        self.budget.text = Some(price);
    }

    /// Replace the retained text floor with a checked, readable input's payload.
    pub(crate) fn price_text_column(&mut self, bytes: u128) {
        let scratch = self.budget.peak.saturating_sub(self.budget.retained);
        self.budget.retained = bytes;
        self.budget.peak = scratch.saturating_add(bytes);
        self.text = Some(bytes);
    }

    /// This contract once the frame was admitted: the frame's budget leaves the column
    /// `max_bytes` — the host's physical memory less what the frame's other inputs hold
    /// or were admitted at ([`ColumnPlan::materialize`]'s `max_bytes`).
    pub(crate) fn within(self, max_bytes: u64) -> Self {
        Self { available: u128::from(max_bytes), ..self }
    }

    /// What the source is called in a refusal.
    pub(crate) fn source(&self) -> &'static str {
        self.source
    }

    /// The rows the source was admitted at.
    pub(crate) fn rows(&self) -> usize {
        self.budget.rows
    }

    /// What the contract prices the source at.
    pub(crate) fn budget(&self) -> ColumnBudget {
        self.budget
    }

    /// Refuse `v` once it is of another type than the one planned.
    pub(crate) fn check_type(&self, v: &Bound<'_, PyAny>) -> PyResult<()> {
        match &self.ty {
            Some(ty) if !v.get_type().is(ty) => {
                Err(PyValueError::new_err(format!("{} changed type after admission", self.source)))
            }
            _ => Ok(()),
        }
    }

    /// Refuse values of element layout `now` (`None`: no dtype) other than planned.
    pub(crate) fn check_layout(&self, now: Option<(NumpyKind, usize)>) -> PyResult<()> {
        if self.layout.admits(now) { Ok(()) } else { Err(self.changed_dtype()) }
    }

    /// The refusal of the source once its values are of another dtype than planned.
    pub(crate) fn changed_dtype(&self) -> PyErr {
        PyValueError::new_err(format!("{} values changed dtype after admission", self.source))
    }

    /// Refuse a source of `rows` rows when the contract priced another count.
    pub(crate) fn check_rows(&self, rows: usize) -> PyResult<()> {
        if rows == self.rows() {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "{} changed from {} to {rows} rows after admission",
            self.source,
            self.rows()
        )))
    }

    /// Refuse a NumPy `array` (the source, or the values its route views) that is no
    /// longer 1-D of the planned layout and rows — the changed layout reported before
    /// the row count it changes with it.
    pub(crate) fn check_array(&self, array: &Bound<'_, PyUntypedArray>) -> PyResult<()> {
        if array.ndim() != 1 {
            return Err(column_rank_error());
        }
        let dtype = array.dtype();
        self.check_layout(Some((NumpyKind::of_dtype(&dtype), dtype.itemsize())))?;
        self.check_rows(array.len())
    }

    /// Refuse the source `array` read in place once it is not of the planned type, or
    /// not 1-D of the planned layout and rows.
    pub(crate) fn check_source_array(&self, array: &Bound<'_, PyUntypedArray>) -> PyResult<()> {
        self.check_type(array.as_any())?;
        self.check_array(array)
    }

    /// The NumPy array the conversion `conversion` (`to_numpy()`, `.values`) of the
    /// source handed back, refused unless it is an `ndarray` itself (never a subclass, a
    /// masked array, an Arrow array or a list: a `ValueError` naming what it returned)
    /// of the planned layout and rows.
    pub(crate) fn check_values<'a, 'v>(
        &self,
        conversion: &str,
        values: &'a Bound<'v, PyAny>,
    ) -> PyResult<&'a Bound<'v, PyUntypedArray>> {
        if !values.is_exact_instance_of::<PyUntypedArray>() {
            return Err(self.returned_other(conversion, values, "NumPy")?);
        }
        let array = values.cast::<PyUntypedArray>()?;
        self.check_array(array)?;
        Ok(array)
    }

    /// The refusal of what the conversion `conversion` of the source handed back,
    /// `values`, once it is not the `kind` (`NumPy`, `Arrow`) array the contract reads.
    pub(crate) fn returned_other(&self, conversion: &str, values: &Bound<'_, PyAny>, kind: &str) -> PyResult<PyErr> {
        Ok(PyValueError::new_err(format!(
            "{} {conversion} returned a {}, not the {kind} array it was admitted as",
            self.source,
            values.get_type().fully_qualified_name()?
        )))
    }

    /// Admit a string column of `rows` rows holding `bytes` (offsets, text, validity),
    /// built from this source, before it is allocated. A plan that read the source's
    /// cells priced the column: more bytes mean the cells changed after admission (a
    /// `ValueError` naming the source). A plan that could not read them (the text exists
    /// only through a conversion: `tolist()`, `to_numpy()`, a NumPy `StringDType` array)
    /// priced its rows only: the column may then take what the frame's budget leaves
    /// it, and more is a `MemoryError`.
    pub(crate) fn admit_text(&self, rows: usize, bytes: u128) -> PyResult<()> {
        match self.text {
            Some(priced) if bytes > priced => Err(PyValueError::new_err(format!(
                "{} values changed from {priced} to {bytes} bytes after admission",
                self.source
            ))),
            None if bytes > self.available => Err(PyMemoryError::new_err(format!(
                "cannot reserve {rows} str values: {bytes} bytes exceed the {} bytes the frame's other inputs leave of the host's physical memory",
                self.available
            ))),
            _ => Ok(()),
        }
    }
}

/// A planned source converted by a shared conversion (`None` for an unplanned input).
pub(crate) type Planned<'a> = Option<&'a PlannedSource<'a>>;

/// Refuse `rows` cells a `planned` source's conversion handed back when it was admitted
/// at another count; nothing to check without a plan.
pub(crate) fn check_planned(planned: Planned, rows: usize) -> PyResult<()> {
    planned.map_or(Ok(()), |planned| planned.check_rows(rows))
}

/// One planned column / index input: inspected once, admitted before any allocation, and
/// materialized from the exact same plan (no second estimate).
pub(crate) trait ColumnPlan: Sized {
    fn budget(&self) -> ColumnBudget;

    /// Zero-allocation single-input admission preserving the input owner's exact
    /// `MemoryError` count and role wording.
    fn admit_single(&self) -> PyResult<()>;

    /// Refuse a source that no longer is what this plan's [`PlannedSource`] contract
    /// priced.
    fn check_source(&self) -> PyResult<()>;

    /// Materialize the column following the exact plan inspected at construction; only
    /// reached through [`ColumnPlan::build`], once the source was checked.
    fn materialize(self, max_bytes: u64) -> PyResult<Column>;

    /// Build the column: every allocation from a planned source first checks that the
    /// source still has the extent it was admitted at.
    fn build(self, max_bytes: u64) -> PyResult<Column> {
        self.check_source()?;
        self.materialize(max_bytes)
    }
}

/// How a frame imports an Arrow column: an owned copy, within what the frame leaves it.
pub(crate) fn mask_bytes(rows: usize) -> u128 {
    ValiditySpec::Bitmap { rows }.bytes()
}

/// Guaranteed lower-bound retained bytes for a sequence of `len` Python objects given its
/// first element (never multiplies a variable string length across `len`).
fn sequence_min_bytes(len: usize, first: Option<&Bound<'_, PyAny>>) -> u128 {
    if len == 0 {
        return 0;
    }
    let n = len as u128;
    match first {
        Some(x)
            if x.is_exact_instance_of::<PyFloat>()
                || x.is_exact_instance_of::<PyInt>()
                || x.is_exact_instance_of::<PyString>() =>
        {
            n.saturating_mul(8)
        }
        _ => n,
    }
}

/// What `len` cells priced the column built from them at.
#[derive(Clone, Copy)]
pub(crate) struct CellsPrice {
    /// The bytes the column holds at most.
    pub(crate) bytes: u128,
    /// Whether the cells' text was read ([`TextCells::priced`]): a string column built
    /// from them holds at most `bytes`.
    pub(crate) read: bool,
}

/// The price of `len` cells, `first` among them, the cells read ([`TextCells`]): their
/// text when they build a string column, else [`sequence_min_bytes`].
fn cells_bytes<'py>(len: usize, first: Option<&Bound<'py, PyAny>>, text: Option<TextCells>) -> CellsPrice {
    let min = sequence_min_bytes(len, first);
    match text {
        Some(text) if text.priced() => CellsPrice { bytes: text.column_bytes(len).max(min), read: true },
        Some(_) => CellsPrice { bytes: min, read: false },
        None => CellsPrice { bytes: min, read: true },
    }
}

/// The bytes a column built from the cells of the 1-D NumPy `object` array `array`
/// holds at most, its cells read in place — the one cell of a zero-stride array once,
/// counted `len` times ([`cells_bytes`]). Each cell is read by its index from the array
/// as it is then (a cell past a shorter array's end is not read).
pub(crate) fn object_array_bytes(array: &Bound<'_, PyUntypedArray>, mode: FloatNaNMode) -> PyResult<CellsPrice> {
    let len = array.len();
    let cells = array.cast::<PyArray1<Py<PyAny>>>()?;
    let py = array.py();
    let Some(first) = cells.get_owned([0]).map(|cell| cell.into_bound(py)) else {
        return Ok(cells_bytes(0, None, None));
    };
    let text = if len > 1 && array.strides()[0] == 0 {
        TextCells::read(std::iter::once(Ok(first.clone())), mode)?.map(|text| text.repeated(len))
    } else {
        TextCells::read((0..len).map_while(|i| cells.get_owned([i])).map(|cell| Ok(cell.into_bound(py))), mode)?
    };
    let mut price = cells_bytes(len, Some(&first), text);
    if text.is_none() {
        // Unknown cells may infer a fixed-width nullable column rather than text.
        price.bytes = price.bytes.max((len as u128).saturating_mul(8) + mask_bytes(len));
        price.read = false;
    }
    Ok(price)
}

/// The `object` values `v` holds in place (`.values`, as a pandas `object` Series or
/// Index does): a 1-D NumPy `object` array of its `len` rows; `None` otherwise.
pub(crate) fn object_values<'py>(v: &Bound<'py, PyAny>, len: usize) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
    Ok(v.getattr_opt("values")?
        .and_then(|values| values.cast_into::<PyUntypedArray>().ok())
        .filter(|values| {
            values.ndim() == 1 && NumpyKind::of_dtype(&values.dtype()) == NumpyKind::Object && values.len() == len
        }))
}

/// The cells of a planned sequence column: the caller's list (mutable: checked when it is
/// built), a tuple, or the list its items were read into once the frame was priced — a
/// sequence is read once, and its column is built from the items read.
pub(crate) enum SequenceCells<'py> {
    List(Bound<'py, PyList>),
    Tuple(Bound<'py, PyTuple>),
    Read(Bound<'py, PyList>),
}

impl<'py> SequenceCells<'py> {
    /// The cells' classification ([`CellLayout`]): each cell read once, where it is.
    fn layout(&self, mode: FloatNaNMode) -> PyResult<CellLayout<'py>> {
        match self {
            Self::List(list) | Self::Read(list) => CellLayout::read(list.iter(), list.len(), mode),
            Self::Tuple(tuple) => CellLayout::read(tuple.iter(), tuple.len(), mode),
        }
    }

    /// The exact text a cast to `str` of the column `layout` builds from the cells writes.
    fn text_price(&self, layout: &CellLayout<'py>) -> PyResult<Option<TextCastPrice>> {
        match self {
            Self::List(list) | Self::Read(list) => layout.text_price(list.iter()),
            Self::Tuple(tuple) => layout.text_price(tuple.iter()),
        }
    }

    /// Build the column `layout` classified the cells to, where they are.
    fn build(&self, layout: &CellLayout<'py>, planned: Planned) -> PyResult<Column> {
        match self {
            Self::List(list) | Self::Read(list) => layout.build(|| list.iter(), planned),
            Self::Tuple(tuple) => layout.build(|| tuple.iter(), planned),
        }
    }
}

/// Planned Python column or index input for `DataFrame(dict)` and `to_datetime`: the
/// route each input is read by is decided while it is planned, and its build executes
/// that route — never looking at the input again to pick another (an Arrow array, a
/// masked array or a pandas object it may have grown or turned into since) — checking
/// the source against the plan's [`PlannedSource`] contract first.
pub(crate) enum PyColumnPlan<'py> {
    Borrowed(Column),
    RemaskSeries(Column),
    Masked(MaskedArrayPlan<'py>),
    Pandas(Box<crate::pandas::PandasColumnPlan<'py>>),
    /// An Arrow array (`__arrow_c_array__`), taken at planning: immutable, its import
    /// priced exactly — the most it holds while converting, and what it retains — and,
    /// for a cast to `str`, the exact text of its validated values.
    Arrow { input: ArrowInput, options: volas_arrow::ImportOptions, peak: u128, retained: u128, text: Option<TextCastPrice> },
    ChunkedArrow { value: Bound<'py, PyAny>, arrow_type: Bound<'py, PyAny>, contract: PlannedSource<'py> },
    Range {
        v: Bound<'py, PyAny>,
        len: usize,
    },
    /// A NumPy array (never a masked one) read in place by its element kind.
    PlainNdarray {
        array: Bound<'py, PyUntypedArray>,
        contract: PlannedSource<'py>,
        list_slot: bool,
    },
    /// An array-like declaring a dtype, read by the [`ValuesRoute`] that dtype decided
    /// ([`Materializes::array_like`]; the sequence protocol when it decides nothing) —
    /// none for an array-like volas cannot read: refused when it is built, once the frame
    /// was admitted.
    ArrayLike {
        v: Bound<'py, PyAny>,
        route: Option<ValuesRoute>,
        contract: PlannedSource<'py>,
    },
    /// A list, tuple or other 1-D sequence of declared length, its cells classified
    /// once ([`CellLayout`]): the exact column they build, and the hold of the cells no
    /// exact builtin is.
    Sequence {
        cells: SequenceCells<'py>,
        layout: CellLayout<'py>,
        contract: PlannedSource<'py>,
    },
}

/// An input inspected while its frame is planned: its plan, or a sequence of declared
/// rows — no list, tuple, array or pandas object — read only once every input of the
/// frame was priced ([`FrameBudget::plan`]).
///
/// [`FrameBudget::plan`]: crate::frame_budget::FrameBudget::plan
pub(crate) enum Inspected<'py> {
    Planned(Box<PyColumnPlan<'py>>),
    /// A sequence and the rows it declared: the rows its contract holds it to.
    Pending(Bound<'py, PyAny>, usize, FloatNaNMode),
}

impl<'py> Inspected<'py> {
    /// What the input is priced at: a pending sequence at the least it holds, a list
    /// slot a row.
    pub(crate) fn budget(&self) -> ColumnBudget {
        match self {
            Self::Planned(plan) => plan.budget(),
            Self::Pending(_, rows, _) => {
                let rows = *rows;
                let slots = (rows as u128).saturating_mul(LIST_SLOT as u128);
                ColumnBudget::owned(rows, 0, sequence_min_bytes(rows, None), Materializes::Undecided).holding(slots)
            }
        }
    }

    /// The input's plan: a pending sequence read, once, into the list of cells its column
    /// is built from — exactly the rows it declared (other rows refused as rows changed
    /// after admission), each item decided a cell when it is read, a slot and the cell's
    /// own bytes each, refused before it is kept once the frame's `peak` with them exceeds
    /// the host's memory ([`held_rows`]) — its cells priced like a list's.
    pub(crate) fn read(self, peak: impl FnOnce() -> HeldPeak) -> PyResult<PyColumnPlan<'py>> {
        match self {
            Self::Planned(plan) => Ok(*plan),
            Self::Pending(v, rows, mode) => {
                let peak = peak();
                let (list, held) = held_rows(&v, rows, "sequence", |held, payload| peak.hold(held, payload))?;
                PyColumnPlan::sequence(SequenceCells::Read(list), "sequence", held, mode)
            }
        }
    }
}

/// An array-like's declared element layout: its `dtype.kind` and `dtype.itemsize`
/// (`8` when it declares none).
fn array_like_layout(v: &Bound<'_, PyAny>) -> PyResult<Option<(NumpyKind, usize)>> {
    let Some(kind) = crate::array_like::dtype_kind(v)? else { return Ok(None) };
    let itemsize = v
        .getattr("dtype")?
        .getattr_opt("itemsize")?
        .and_then(|s| s.extract::<usize>().ok())
        .unwrap_or(8);
    Ok(Some((kind, itemsize)))
}

impl<'py> PyColumnPlan<'py> {
    /// Plan the input `v`, refusing — before anything is planned or allocated — an
    /// input no plan can price: one whose element kind volas has no dtype for, and one
    /// whose extent is unknown before it is read (an array-like or sequence without a
    /// length: a column is a list or array of declared, equal length). A sequence is
    /// planned pending, priced at the least it holds — a list slot a row — until it is
    /// read ([`Inspected::read`]).
    pub(crate) fn inspect(v: &Bound<'py, PyAny>, mode: Option<FloatNaNMode>) -> PyResult<Inspected<'py>> {
        Self::inspect_planned(v, mode).map(|plan| match plan {
            Ok(plan) => Inspected::Planned(Box::new(plan)),
            Err(rows) => Inspected::Pending(v.clone(), rows, mode.unwrap_or(FloatNaNMode::Preserve)),
        })
    }

    /// [`PyColumnPlan::inspect`]: `Err` the rows of a sequence, read once the frame is
    /// priced.
    fn inspect_planned(v: &Bound<'py, PyAny>, mode: Option<FloatNaNMode>) -> PyResult<Result<Self, usize>> {
        if let Some(s) = borrowed::<PySeries>(v)? {
            let col = s.inner.data().clone();
            let plan = if mode == Some(FloatNaNMode::AsNA) && col.valid_float_facts().has_nan {
                Self::RemaskSeries(col)
            } else {
                Self::Borrowed(col)
            };
            return Ok(Ok(plan));
        }
        let native_mode = mode.unwrap_or(FloatNaNMode::Preserve);
        if let Ok(array) = v.cast::<PyUntypedArray>() {
            if array.ndim() != 1 {
                return Err(column_rank_error());
            }
            if !v.is_exact_instance_of::<PyUntypedArray>() {
                if let Some(plan) = MaskedArrayPlan::inspect(v, native_mode)? {
                    return Ok(Ok(Self::Masked(plan)));
                }
            }
            let len = array.len();
            let dtype = array.dtype();
            let kind = NumpyKind::of_dtype(&dtype);
            let itemsize = dtype.itemsize();
            let materializes = Materializes::numpy(kind, itemsize);
            materializes.refuse()?;
            // An `object` array's cells are read; a fixed-width Unicode array holds at
            // most its item size of UTF-8 a cell. A `StringDType` array's text is read
            // only by `tolist()`, and priced as it is read.
            let retained = materializes.retained_bytes((kind, itemsize), len);
            let (retained, list_slot, read) = match kind {
                NumpyKind::Object => {
                    let price = object_array_bytes(array, native_mode)?;
                    (price.bytes, true, price.read)
                }
                NumpyKind::FixedText => (retained, true, true),
                NumpyKind::VarText => (retained + mask_bytes(len), true, false),
                // a float NumPy holds at another width (a half, a longdouble) is listed
                NumpyKind::Float => {
                    let mask = if native_mode == FloatNaNMode::AsNA { mask_bytes(len) } else { 0 };
                    (retained + mask, itemsize != 4 && itemsize != 8, false)
                }
                NumpyKind::Instant => (retained + mask_bytes(len), false, false),
                NumpyKind::Bool
                | NumpyKind::Signed
                | NumpyKind::Unsigned
                | NumpyKind::Other
                | NumpyKind::Complex
                | NumpyKind::Duration
                | NumpyKind::Bytes
                | NumpyKind::Void => (retained, false, false),
            };
            let list_bytes = if list_slot { (len as u128).saturating_mul(LIST_SLOT as u128) } else { 0 };
            let peak = retained.saturating_add(list_bytes);
            let budget = ColumnBudget::owned(len, peak, retained, materializes);
            let contract = PlannedSource::of_array("NumPy array", array, budget).with_mode(native_mode);
            let contract = if read { contract.with_text(retained) } else { contract };
            return Ok(Ok(Self::PlainNdarray { array: array.clone(), contract, list_slot }));
        }
        if let Ok(list) = v.cast_exact::<PyList>() {
            return Self::sequence(SequenceCells::List(list.clone()), "Python list", 0, native_mode).map(Ok);
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            return Self::sequence(SequenceCells::Tuple(tuple.clone()), "Python tuple", 0, native_mode).map(Ok);
        }
        if v.is_instance_of::<PyRange>() {
            let len = declared_len(v)?.unwrap_or(0);
            return Ok(Ok(Self::Range { v: v.clone(), len }));
        }
        if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v, mode)? {
            return Ok(Ok(Self::Pandas(Box::new(plan))));
        }
        if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
            let input = crate::arrow::arrow_input(&method)?;
            let options = volas_arrow::ImportOptions { copy: true, max_bytes: None, nan_to_na: native_mode };
            let (peak, retained) = input.import_bytes(options).map_err(crate::arrow::arrow_err)?;
            return Ok(Ok(Self::Arrow { input, options, peak, retained, text: None }));
        }
        if crate::arrow::chunked_array_module(v)?.is_some() {
            let arrow_type = v.getattr("type")?;
            let budget = crate::arrow::owned_column_budget(v, native_mode)?;
            let contract = PlannedSource::new("chunked Arrow array", Layout::Any, budget).typed(v).with_mode(native_mode);
            return Ok(Ok(Self::ChunkedArrow { value: v.clone(), arrow_type, contract }));
        }
        let rank = crate::array_like::rank(v)?;
        if rank.is_some_and(|rank| rank != 1) {
            return Err(column_rank_error());
        }
        let Some(len) = declared_cells(v)? else {
            return Err(unplannable(v)?);
        };
        if let Some((kind, itemsize)) = array_like_layout(v)? {
            // an array-like is read by the route its declared dtype decides
            // ([`Materializes::array_like`]); a dtype that decides nothing (no item size, a
            // kind read as a plain sequence) has its items read by the sequence protocol
            let (route, materializes) = ValuesRoute::of(v, rank)?;
            let mut text = None;
            let (peak, retained) = if kind == NumpyKind::Object {
                // `tolist()` holds a slot a cell; the cells of its `object` values (a
                // pandas `object` Series' or Index's) are read in place
                let slots = (len as u128).saturating_mul(LIST_SLOT as u128);
                let price = object_values(v, len)?.map(|values| object_array_bytes(&values, native_mode)).transpose()?;
                let retained = price.map_or(slots, |price| price.bytes.max(slots));
                if price.is_some_and(|price| price.read) {
                    text = Some(retained);
                }
                (retained.saturating_add(slots), retained)
            } else {
                // the column its dtype decided, or — when its values decide — what values of
                // its declared layout hold
                let priced = if materializes.dtype().is_some() { materializes } else { Materializes::numpy(kind, itemsize) };
                // A plain unsigned ndarray has no mask and an unreadable declaration
                // has no path that can materialize validity.
                let mask = match route {
                    Some(ValuesRoute::Datetime | ValuesRoute::Items(_) | ValuesRoute::Listed) => mask_bytes(len),
                    Some(ValuesRoute::Objects | ValuesRoute::Unsigned) | None => 0,
                };
                let retained = priced.retained_bytes((kind, itemsize), len).saturating_add(mask);
                let scratch = if matches!(route, Some(ValuesRoute::Items(_) | ValuesRoute::Listed)) {
                    (len as u128).saturating_mul(LIST_SLOT as u128)
                } else {
                    0
                };
                (retained + scratch, retained)
            };
            let budget = ColumnBudget::owned(len, peak, retained, materializes);
            let contract = PlannedSource::new("array-like", Layout::Exact(kind, itemsize), budget).typed(v).with_mode(native_mode);
            let contract = match text {
                Some(text) => contract.with_text(text),
                None => contract,
            };
            return Ok(Ok(Self::ArrayLike { v: v.clone(), route, contract }));
        }
        if is_sequence(v)? {
            return Ok(Err(len));
        }
        Err(unplannable(v)?)
    }

    /// This plan read as row labels: an untyped empty list, tuple, sequence or `range`
    /// labels no row as an empty integer index (the float64 an empty list reads as
    /// labels nothing); a dtype the input declares — float or bool, empty or not — is
    /// kept, and refused as labels by its dtype.
    pub(crate) fn into_labels(self) -> Self {
        let untyped_empty = match &self {
            Self::Range { len, .. } => *len == 0,
            Self::Sequence { contract, .. } => contract.rows() == 0,
            Self::Borrowed(_) | Self::RemaskSeries(_) | Self::Masked(_) | Self::Pandas(_) | Self::Arrow { .. } | Self::ChunkedArrow { .. } | Self::PlainNdarray { .. } | Self::ArrayLike { .. } => false,
        };
        if untyped_empty { Self::Borrowed(Column::i64(Vec::new())) } else { self }
    }

    /// Read the exact text a cast of the column to `str` writes from the values the plan
    /// reads in place — a NumPy array's, an Arrow array's validated values, the cells a
    /// sequence was read into — and price the cast at it. Values no plan reads in place
    /// keep the cast's upper bound.
    pub(crate) fn read_text_price(&mut self) -> PyResult<()> {
        match self {
            Self::PlainNdarray { array, contract, .. } => {
                if let Some(price) = crate::numpy_input::numpy_text_price(array.as_any(), contract.mode())? {
                    contract.set_cast_text(price);
                }
            }
            Self::Arrow { input, options, text, .. } => *text = input.text_cast_price(options.nan_to_na).map_err(crate::arrow::arrow_err)?,
            Self::Sequence { cells, layout, contract } => {
                if let Some(price) = cells.text_price(layout)? {
                    contract.set_cast_text(price);
                }
            }
            Self::Pandas(plan) => plan.read_text_price()?,
            Self::Borrowed(_) | Self::RemaskSeries(_) | Self::Masked(_) | Self::Range { .. } | Self::ArrayLike { .. } | Self::ChunkedArrow { .. } => {}
        }
        Ok(())
    }

    /// A sequence plan of `cells` (`source` names them in a refusal), each classified
    /// once: priced at the exact column they build, holding `held` bytes already read
    /// and the hold of their normalized cells until the column is built.
    fn sequence(cells: SequenceCells<'py>, source: &'static str, held: u128, mode: FloatNaNMode) -> PyResult<Self> {
        let layout = cells.layout(mode)?;
        let rows = match &cells {
            SequenceCells::List(list) | SequenceCells::Read(list) => list.len(),
            SequenceCells::Tuple(tuple) => tuple.len(),
        };
        let retained = layout.column_bytes();
        let budget = ColumnBudget::owned(rows, retained, retained, Materializes::To(layout.dtype()))
            .holding(held.saturating_add(layout.held_bytes()));
        let contract = PlannedSource::new(source, Layout::Any, budget).with_mode(mode).with_text(retained);
        Ok(Self::Sequence { cells, layout, contract })
    }
}

/// The refusal of an input no [`PyColumnPlan`] holds: what converting it would raise —
/// bytes and non-1-D values have no column — and, for an array-like or sequence that
/// declares no length, a `TypeError`: its extent is unknown until it is read, so no
/// plan can admit it.
fn unplannable(v: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    if is_binary_scalar(v) {
        return Ok(crate::coerce::binary_column_error());
    }
    if crate::array_like::rank(v)?.is_some_and(|rank| rank != 1) {
        return Ok(column_rank_error());
    }
    if declared_cells(v)?.is_none() && (crate::array_like::dtype_kind(v)?.is_some() || is_sequence(v)?) {
        return Ok(PyTypeError::new_err(
            "column values must have a length: an array-like or sequence without len() cannot be admitted",
        ));
    }
    Ok(column_value_error())
}

impl ColumnPlan for PyColumnPlan<'_> {
    fn budget(&self) -> ColumnBudget {
        match self {
            Self::Borrowed(col) => ColumnBudget {
                rows: col.len(),
                peak: 0,
                retained: 0,
                held: 0,
                materializes: Materializes::To(col.dtype()),
                borrowed: true,
                text: None,
            },
            Self::RemaskSeries(col) => {
                let bytes = crate::pandas_buffers::fixed_bytes(col.dtype(), col.len(), true);
                ColumnBudget::owned(col.len(), bytes, bytes, Materializes::To(col.dtype()))
            }
            Self::Masked(plan) => plan.budget(),
            Self::Pandas(plan) => plan.budget(),
            Self::Arrow { input, peak, retained, text, .. } => {
                ColumnBudget { text: *text, ..ColumnBudget::owned(input.rows(), *peak, *retained, Materializes::Undecided) }
            }
            Self::Range { len, .. } => {
                let bytes = (*len as u128).saturating_mul(8);
                ColumnBudget::owned(*len, bytes, bytes, Materializes::range(*len))
            }
            Self::PlainNdarray { contract, .. }
            | Self::ChunkedArrow { contract, .. }
            | Self::ArrayLike { contract, .. }
            | Self::Sequence { contract, .. } => contract.budget(),
        }
    }

    fn admit_single(&self) -> PyResult<()> {
        match self {
            Self::Masked(plan) => plan.admit_single(),
            Self::Pandas(plan) => plan.admit_single(),
            Self::Range { len, .. } => admit_cells(Some(*len), 8, "int64 values"),
            Self::PlainNdarray { list_slot, contract, .. } => {
                let budget = contract.budget();
                if *list_slot {
                    admit_cells(Some(budget.rows), LIST_SLOT, "NumPy values")?;
                }
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::ArrayLike { contract, .. } => {
                let budget = contract.budget();
                if budget.peak >= (budget.rows as u128).saturating_mul(8) {
                    admit_cells(Some(budget.rows), 8, "NumPy values")?;
                }
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::Borrowed(_) | Self::RemaskSeries(_) | Self::Sequence { .. } | Self::Arrow { .. } | Self::ChunkedArrow { .. } => {
                let b = self.budget();
                volas_core::admit_bytes(b.rows, b.peak, "column values").map_err(pyerr)
            }
        }
    }

    /// A volas `Series`, a `range`, a tuple, a sequence's list read while planning and an
    /// Arrow array cannot change (a tuple's cells are checked as they are built, by the
    /// bytes they were priced at).
    fn check_source(&self) -> PyResult<()> {
        match self {
            Self::Masked(plan) => plan.check_source(),
            Self::Pandas(plan) => plan.check_source(),
            Self::PlainNdarray { array, contract, .. } => contract.check_source_array(array),
            Self::ArrayLike { v, contract, .. } => {
                contract.check_type(v)?;
                contract.check_layout(array_like_layout(v)?)?;
                contract.check_rows(declared_cells(v)?.unwrap_or(0))
            }
            Self::Sequence { cells: SequenceCells::List(list), contract, .. } => contract.check_rows(list.len()),
            Self::ChunkedArrow { value, arrow_type, contract } => {
                contract.check_type(value)?;
                if !value.getattr("type")?.eq(arrow_type)? {
                    return Err(contract.changed_dtype());
                }
                contract.check_rows(value.len()?)
            }
            Self::Sequence { .. } | Self::Borrowed(_) | Self::RemaskSeries(_) | Self::Arrow { .. } | Self::Range { .. } => Ok(()),
        }
    }

    fn materialize(self, max_bytes: u64) -> PyResult<Column> {
        match self {
            Self::Borrowed(col) => Ok(col),
            Self::RemaskSeries(col) => col.fill_nan_in_budget(
                volas_core::Replacement::Missing, &mut volas_core::MemoryBudget::with_cap(Some(max_bytes)),
            ).map_err(pyerr),
            Self::Masked(plan) => plan.build(crate::coerce::CoerceDepth::ROOT, max_bytes),
            Self::Pandas(plan) => (*plan).materialize(max_bytes),
            Self::Arrow { input, options, .. } => input
                .into_column(volas_arrow::ImportOptions { max_bytes: Some(max_bytes), ..options })
                .map_err(crate::arrow::arrow_err),
            Self::ChunkedArrow { value, contract, .. } => crate::arrow::column_from_arrow_obj(
                &value, volas_arrow::ImportOptions { copy: true, max_bytes: Some(max_bytes), nan_to_na: contract.mode() },
            ),
            Self::PlainNdarray { array, contract, list_slot } => {
                let slots = if list_slot { (array.len() as u128).saturating_mul(LIST_SLOT as u128) } else { 0 };
                let available = u128::from(max_bytes).saturating_sub(slots) as u64;
                let contract = contract.within(available);
                plain_ndarray_to_column(&array, CoerceDepth::ROOT.descend()?, Some(&contract))
            }
            Self::ArrayLike { v, route, contract } => {
                let route = route.ok_or_else(column_value_error)?;
                let budget = contract.budget();
                let scratch = budget.peak.saturating_sub(budget.retained);
                let available = u128::from(max_bytes).saturating_sub(scratch) as u64;
                route.read(&v, CoerceDepth::ROOT, Some(&contract.within(available)))
            }
            Self::Sequence { cells, layout, contract } => cells.build(&layout, Some(&contract.within(max_bytes))),
            Self::Range { v, .. } => range_column(&v),
        }
    }
}
