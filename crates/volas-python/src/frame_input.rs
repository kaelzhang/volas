//! Unified single-plan host-memory admission for Python and pandas frame inputs.
//!
//! Frame construction from Python mappings (`DataFrame(dict)`), pandas frames
//! (`DataFrame.from_pandas`), and datetime conversion (`to_datetime`) inspects every
//! column and optional index into a concrete plan once, admits the exact sequential peak
//! (including temporary expansions, index construction, and any requested `dtype=` cast)
//! before allocating, and then materializes directly from that same plan.

use numpy::{PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyRange, PyString, PyTuple, PyType};
use volas_arrow::ArrowInput;
use volas_core::{Column, DType};

use crate::coerce::{
    column_rank_error, column_value_error, list_to_column, plain_ndarray_to_column, range_column,
    unsupported_kind_error, CoerceDepth, ValuesRoute,
};
use crate::masked_array::MaskedArrayPlan;
use crate::sequence::{
    admit_cells, declared_cells, declared_len, is_binary_scalar, is_sequence, listed_rows, TextCells, LIST_SLOT,
};
use crate::{borrowed, pyerr, PySeries};

/// Inspected memory footprint of one planned column or index input.
#[derive(Clone, Copy)]
pub(crate) struct ColumnBudget {
    pub(crate) rows: usize,
    /// Peak bytes held simultaneously while materializing this input (including any
    /// temporary mask, copy, Python list, or `to_numpy()` expansion).
    pub(crate) peak: u128,
    /// Bytes retained by the materialized [`Column`] (`0` when borrowed from a `Series`).
    pub(crate) retained: u128,
    /// Known output [`DType`] when determinable without expanding the input.
    pub(crate) dtype: Option<DType>,
    /// `true` when the input shares an existing `volas.Series` buffer.
    pub(crate) borrowed: bool,
}

impl ColumnBudget {
    pub(crate) fn owned(rows: usize, peak: u128, retained: u128, dtype: Option<DType>) -> Self {
        Self { rows, peak: peak.max(retained), retained, dtype, borrowed: false }
    }

    pub(crate) fn index_peak(self) -> u128 {
        let widening = self.index_widening_bytes();
        self.peak.max(self.retained.saturating_add(widening))
    }

    pub(crate) fn index_widening_bytes(self) -> u128 {
        if self.dtype == Some(DType::I32) { (self.rows as u128).saturating_mul(8) } else { 0 }
    }
}

/// The extent a plan priced its source at: the rows it charged; for a source whose
/// element layout set each row's bytes (a NumPy array read in place, an array-like's
/// declared dtype), that layout as NumPy `(kind, itemsize)`; and, for a source whose
/// cells the plan read (a list, a tuple, a sequence, an `object` array, a pandas
/// `object` or `string[python]` column), the bytes it priced the column built from
/// them at — their text, when they build a string column.
///
/// Python code runs between planning an input and reading it (another input's
/// `__len__`, a conversion method), and a NumPy array's shape and dtype, a list's
/// length and items and a pandas object's backing array are all mutable in it. A
/// source is therefore checked against its extent after the last Python call and right
/// before volas allocates from it: what is read is what was admitted.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Extent {
    rows: usize,
    layout: Option<(u8, usize)>,
    text: Option<u128>,
}

impl Extent {
    pub(crate) fn new(rows: usize, layout: Option<(u8, usize)>) -> Self {
        Self { rows, layout, text: None }
    }

    /// An extent of `rows` rows, whatever their element layout.
    pub(crate) fn rows(rows: usize) -> Self {
        Self::new(rows, None)
    }

    /// The extent of a 1-D NumPy `array` read in place: its length and element layout.
    pub(crate) fn of_array(array: &Bound<'_, PyUntypedArray>) -> Self {
        let dtype = array.dtype();
        Self::new(array.len(), Some((dtype.kind(), dtype.itemsize())))
    }

    /// This extent, its cells read and the column built from them priced at `bytes`.
    pub(crate) fn with_text(self, bytes: u128) -> Self {
        Self { text: Some(bytes), ..self }
    }

    pub(crate) fn row_count(self) -> usize {
        self.rows
    }

    /// The bytes the plan priced the column built from the source's cells at, when it
    /// read them.
    pub(crate) fn text(self) -> Option<u128> {
        self.text
    }

    /// Refuse a NumPy `array` that is no longer 1-D at this extent (its layout compared
    /// only when the extent priced one); `source` names the input in the refusal.
    pub(crate) fn check_array(self, source: &str, array: &Bound<'_, PyUntypedArray>) -> PyResult<()> {
        if array.ndim() != 1 {
            return Err(column_rank_error());
        }
        let now = if self.layout.is_some() { Self::of_array(array) } else { Self::rows(array.len()) };
        self.check(source, now)
    }

    /// Refuse a source of `rows` rows when this extent priced another count.
    pub(crate) fn check_rows(self, source: &str, rows: usize) -> PyResult<()> {
        self.check(source, Self { rows, ..self })
    }

    /// Refuse `rows` cells a `planned` source's conversion handed back when it was
    /// admitted at another count; nothing to check without a plan.
    pub(crate) fn check_planned(planned: Planned, rows: usize) -> PyResult<()> {
        planned.map_or(Ok(()), |planned| planned.extent.check_rows(planned.source, rows))
    }

    /// Refuse a source now at extent `now`: a `ValueError` naming `source`, the changed
    /// element layout reported before the row count it changes with it.
    pub(crate) fn check(self, source: &str, now: Self) -> PyResult<()> {
        if now.layout != self.layout {
            return Err(PyValueError::new_err(format!("{source} values changed dtype after admission")));
        }
        if now.rows != self.rows {
            return Err(PyValueError::new_err(format!(
                "{source} changed from {} to {} rows after admission",
                self.rows, now.rows
            )));
        }
        Ok(())
    }
}

/// Refuse `v`, planned as the type `planned` (the route its plan decided reads that
/// type), once it is of another type: a `ValueError` naming `source`. The type is the
/// object's own (`type(v)`), never what its `__class__` attribute claims.
pub(crate) fn check_type(source: &str, v: &Bound<'_, PyAny>, planned: &Bound<'_, PyType>) -> PyResult<()> {
    if v.get_type().is(planned) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("{source} changed type after admission")))
    }
}

/// A planned source converted by a shared conversion (`None` for an unplanned input).
pub(crate) type Planned<'a> = Option<PlannedSource<'a>>;

/// A planned source being built: its name in a refusal, the [`Extent`] it was admitted
/// at, and the bytes the frame's budget leaves the column built from it — the host's
/// physical memory less what the frame's other inputs hold or were admitted at
/// ([`ColumnPlan::materialize`]'s `max_bytes`).
#[derive(Clone, Copy)]
pub(crate) struct PlannedSource<'a> {
    source: &'a str,
    extent: Extent,
    available: u128,
}

impl<'a> PlannedSource<'a> {
    pub(crate) fn new(source: &'a str, extent: Extent, available: u64) -> Self {
        Self { source, extent, available: u128::from(available) }
    }

    /// What the source is called in a refusal.
    pub(crate) fn source(self) -> &'a str {
        self.source
    }

    /// The rows the source was admitted at.
    pub(crate) fn rows(self) -> usize {
        self.extent.rows
    }

    /// Admit a string column of `rows` rows holding `bytes` (offsets, text, validity),
    /// built from this source, before it is allocated. A plan that read the source's
    /// cells priced the column: more bytes mean the cells changed after admission (a
    /// `ValueError` naming the source). A plan that could not read them (the text exists
    /// only through a conversion: `tolist()`, `to_numpy()`, a NumPy `StringDType` array)
    /// priced its rows only: the column may then take what the frame's budget leaves
    /// it, and more is a `MemoryError`.
    pub(crate) fn admit_text(self, rows: usize, bytes: u128) -> PyResult<()> {
        match self.extent.text {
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

/// One planned column / index input: inspected once, admitted before any allocation, and
/// materialized from the exact same plan (no second estimate).
pub(crate) trait ColumnPlan: Sized {
    fn budget(&self) -> ColumnBudget;

    /// Zero-allocation single-input admission preserving the input owner's exact
    /// `MemoryError` count and role wording.
    fn admit_single(&self) -> PyResult<()>;

    /// Refuse a source that no longer has the [`Extent`] this plan priced it at.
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

/// Retained byte footprint of a typed 1-D array with NumPy dtype `(kind, itemsize)`
/// (a kind volas has a dtype for: callers refuse the others first).
pub(crate) fn numpy_kind_bytes(kind: u8, itemsize: usize, len: usize) -> u128 {
    let n = len as u128;
    match kind {
        b'f' | b'i' => n.saturating_mul(if itemsize == 4 { 4 } else { 8 }),
        b'u' | b'M' => n.saturating_mul(8),
        b'U' | b'T' => n
            .saturating_add(1)
            .saturating_mul(8)
            .saturating_add(n.saturating_mul(itemsize as u128)),
        _ => n,
    }
}

/// Known volas [`DType`] produced by a NumPy dtype `(kind, itemsize)`.
pub(crate) fn numpy_kind_dtype(kind: u8, itemsize: usize) -> Option<DType> {
    match (kind, itemsize) {
        (b'f', 4) => Some(DType::F32),
        (b'f', _) => Some(DType::F64),
        (b'i', 4) => Some(DType::I32),
        (b'i', _) | (b'u', _) => Some(DType::I64),
        (b'b', _) => Some(DType::Bool),
        (b'M', _) => Some(DType::Datetime),
        (b'U' | b'T', _) => Some(DType::Utf8),
        _ => None,
    }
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
    /// Its dtype when every cell is `str` or `None`.
    dtype: Option<DType>,
    /// Whether the cells' text was read ([`TextCells::priced`]): a string column built
    /// from them holds at most `bytes`.
    pub(crate) read: bool,
}

/// The price of `len` cells, `first` among them, the cells read ([`TextCells`]): their
/// text when they build a string column, else [`sequence_min_bytes`].
fn cells_bytes<'py>(len: usize, first: Option<&Bound<'py, PyAny>>, text: Option<TextCells>) -> CellsPrice {
    let min = sequence_min_bytes(len, first);
    match text {
        Some(text) if text.priced() => CellsPrice {
            bytes: text.column_bytes(len).max(min),
            dtype: text.plain().then_some(DType::Utf8),
            read: true,
        },
        Some(_) => CellsPrice { bytes: min, dtype: None, read: false },
        None => CellsPrice { bytes: min, dtype: None, read: true },
    }
}

/// The budget of an exact `PyList` / `PyTuple` of `len` cells, read in place
/// ([`cells_bytes`]); `slots` the bytes of the list a conversion holds meanwhile.
fn sequence_budget<'py>(
    len: usize,
    first: Option<Bound<'py, PyAny>>,
    items: impl Iterator<Item = Bound<'py, PyAny>>,
    slots: u128,
) -> PyResult<(ColumnBudget, bool)> {
    let price = cells_bytes(len, first.as_ref(), TextCells::read(items.map(Ok))?);
    Ok((ColumnBudget::owned(len, price.bytes.saturating_add(slots), price.bytes, price.dtype), price.read))
}

/// The bytes a column built from the cells of the 1-D NumPy `object` array `array`
/// holds at most, its cells read in place — the one cell of a zero-stride array once,
/// counted `len` times ([`cells_bytes`]). Each cell is read by its index from the array
/// as it is then (a cell past a shorter array's end is not read).
pub(crate) fn object_array_bytes(array: &Bound<'_, PyUntypedArray>) -> PyResult<CellsPrice> {
    let len = array.len();
    let cells = array.cast::<PyArray1<Py<PyAny>>>()?;
    let py = array.py();
    let Some(first) = cells.get_owned([0]).map(|cell| cell.into_bound(py)) else {
        return Ok(cells_bytes(0, None, None));
    };
    let text = if len > 1 && array.strides()[0] == 0 {
        TextCells::read(std::iter::once(Ok(first.clone())))?.map(|text| text.repeated(len))
    } else {
        TextCells::read((0..len).map_while(|i| cells.get_owned([i])).map(|cell| Ok(cell.into_bound(py))))?
    };
    Ok(cells_bytes(len, Some(&first), text))
}

/// The `object` values `v` holds in place (`.values`, as a pandas `object` Series or
/// Index does): a 1-D NumPy `object` array of its `len` rows; `None` otherwise.
pub(crate) fn object_values<'py>(v: &Bound<'py, PyAny>, len: usize) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
    Ok(v.getattr_opt("values")?
        .and_then(|values| values.cast_into::<PyUntypedArray>().ok())
        .filter(|values| values.ndim() == 1 && values.dtype().kind() == b'O' && values.len() == len))
}

/// The cells of a planned sequence column: the caller's list (mutable: checked when it is
/// built), a tuple, or the list its items were read into while it was planned — a
/// sequence is read once, and its column is built from the items read.
pub(crate) enum SequenceCells<'py> {
    List(Bound<'py, PyList>),
    Tuple(Bound<'py, PyTuple>),
    Read(Bound<'py, PyList>),
}

/// Planned Python column or index input for `DataFrame(dict)` and `to_datetime`: the
/// route each input is read by is decided while it is planned, and its build executes
/// that route — never looking at the input again to pick another (an Arrow array, a
/// masked array or a pandas object it may have grown or turned into since). An input
/// read in place keeps the type it was planned as ([`check_type`]).
pub(crate) enum PyColumnPlan<'py> {
    Borrowed(Column),
    Masked(MaskedArrayPlan<'py>),
    Pandas(crate::pandas::PandasColumnPlan<'py>),
    /// An Arrow array (`__arrow_c_array__`), taken at planning: immutable, its copy is
    /// priced exactly.
    Arrow { input: ArrowInput, bytes: u128 },
    Range {
        v: Bound<'py, PyAny>,
        len: usize,
    },
    /// A NumPy array (never a masked one) read in place by its element kind.
    PlainNdarray {
        array: Bound<'py, PyUntypedArray>,
        ty: Bound<'py, PyType>,
        extent: Extent,
        list_slot: bool,
        budget: ColumnBudget,
    },
    /// An array-like declaring a dtype, read by the [`ValuesRoute`] that dtype decided
    /// (none for an array-like volas cannot read: refused when it is built, once the
    /// frame was admitted).
    ArrayLike {
        v: Bound<'py, PyAny>,
        ty: Bound<'py, PyType>,
        route: Option<ValuesRoute>,
        extent: Extent,
        budget: ColumnBudget,
    },
    /// A list, tuple or other 1-D sequence of declared length, its cells read.
    Sequence {
        cells: SequenceCells<'py>,
        source: &'static str,
        extent: Extent,
        budget: ColumnBudget,
    },
}

/// An array-like's declared element layout: its `dtype.kind` and `dtype.itemsize`
/// (`8` when it declares none).
fn array_like_layout(v: &Bound<'_, PyAny>) -> PyResult<Option<(u8, usize)>> {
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
    /// length: a column is a list or array of declared, equal length).
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Some(s) = borrowed::<PySeries>(v)? {
            return Ok(Self::Borrowed(s.inner.data().clone()));
        }
        if let Ok(array) = v.cast::<PyUntypedArray>() {
            if array.ndim() != 1 {
                return Err(column_rank_error());
            }
            if !v.is_exact_instance_of::<PyUntypedArray>() {
                if let Some(plan) = MaskedArrayPlan::inspect(v)? {
                    return Ok(Self::Masked(plan));
                }
            }
            let len = array.len();
            let dtype = array.dtype();
            let kind = dtype.kind();
            let itemsize = dtype.itemsize();
            if let Some(refused) = unsupported_kind_error(kind, "") {
                return Err(refused);
            }
            let mut extent = Extent::of_array(array);
            // An `object` array's cells are read; a `<U` array holds at most its item
            // size of UTF-8 a cell. A `StringDType` array's text is read only by `tolist()`.
            let (retained, list_slot, read) = if kind == b'O' {
                let price = object_array_bytes(array)?;
                (price.bytes, true, price.read)
            } else {
                let is_listed = matches!(kind, b'U' | b'T') || (kind == b'f' && itemsize != 4 && itemsize != 8);
                (numpy_kind_bytes(kind, itemsize, len), is_listed, kind == b'U')
            };
            if read {
                extent = extent.with_text(retained);
            }
            let list_bytes = if list_slot { (len as u128).saturating_mul(LIST_SLOT as u128) } else { 0 };
            let peak = retained.saturating_add(list_bytes);
            let budget = ColumnBudget::owned(len, peak, retained, numpy_kind_dtype(kind, itemsize));
            let ty = array.get_type();
            return Ok(Self::PlainNdarray { array: array.clone(), ty, extent, list_slot, budget });
        }
        if let Ok(list) = v.cast_exact::<PyList>() {
            let (budget, read) = sequence_budget(list.len(), list.get_item(0).ok(), list.iter(), 0)?;
            return Ok(Self::sequence(SequenceCells::List(list.clone()), "Python list", budget, read));
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            let slots = (tuple.len() as u128).saturating_mul(LIST_SLOT as u128);
            let (budget, read) = sequence_budget(tuple.len(), tuple.get_item(0).ok(), tuple.iter(), slots)?;
            return Ok(Self::sequence(SequenceCells::Tuple(tuple.clone()), "Python tuple", budget, read));
        }
        if v.is_instance_of::<PyRange>() {
            let len = declared_len(v)?.unwrap_or(0);
            return Ok(Self::Range { v: v.clone(), len });
        }
        if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
            let input = crate::arrow::arrow_input(&method)?;
            let bytes = input.owned_bytes().map_err(crate::arrow::arrow_err)?;
            return Ok(Self::Arrow { input, bytes });
        }
        if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v)? {
            return Ok(Self::Pandas(plan));
        }
        let Some(len) = declared_cells(v)? else {
            return Err(unplannable(v)?);
        };
        let rank = crate::array_like::rank(v)?;
        if rank.is_some_and(|rank| rank != 1) {
            return Err(column_rank_error());
        }
        if let Some((kind, itemsize)) = array_like_layout(v)? {
            let route = ValuesRoute::of(v, rank)?;
            let mut extent = Extent::new(len, Some((kind, itemsize)));
            let (peak, retained) = if kind == b'O' {
                // `tolist()` holds a slot a cell; the cells of its `object` values (a
                // pandas `object` Series' or Index's) are read in place
                let slots = (len as u128).saturating_mul(LIST_SLOT as u128);
                let price = object_values(v, len)?.map(|values| object_array_bytes(&values)).transpose()?;
                let retained = price.map_or(slots, |price| price.bytes.max(slots));
                if price.is_some_and(|price| price.read) {
                    extent = extent.with_text(retained);
                }
                (retained.saturating_add(slots), retained)
            } else {
                let retained = numpy_kind_bytes(kind, itemsize, len);
                (retained, retained)
            };
            let budget = ColumnBudget::owned(len, peak, retained, numpy_kind_dtype(kind, itemsize));
            return Ok(Self::ArrayLike { v: v.clone(), ty: v.get_type(), route, extent, budget });
        }
        if is_sequence(v)? {
            // the sequence is read here, once, at most the `len` it declares, into the
            // list its column is built from (a slot a cell), its cells priced like a list's
            let list = listed_rows(v, Some(len), "sequence")?;
            let slots = (list.len() as u128).saturating_mul(LIST_SLOT as u128);
            let (budget, read) = sequence_budget(list.len(), list.get_item(0).ok(), list.iter(), slots)?;
            return Ok(Self::sequence(SequenceCells::Read(list), "sequence", budget, read));
        }
        Err(unplannable(v)?)
    }

    /// A sequence plan whose cells `budget` priced (their text too, when `read`).
    fn sequence(cells: SequenceCells<'py>, source: &'static str, budget: ColumnBudget, read: bool) -> Self {
        let extent = Extent::rows(budget.rows);
        let extent = if read { extent.with_text(budget.retained) } else { extent };
        Self::Sequence { cells, source, extent, budget }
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
                dtype: Some(col.dtype()),
                borrowed: true,
            },
            Self::Masked(plan) => plan.budget(),
            Self::Pandas(plan) => plan.budget(),
            Self::Arrow { input, bytes } => ColumnBudget::owned(input.rows(), *bytes, *bytes, None),
            Self::Range { len, .. } => {
                let bytes = (*len as u128).saturating_mul(8);
                ColumnBudget::owned(*len, bytes, bytes, Some(DType::I64))
            }
            Self::PlainNdarray { budget, .. }
            | Self::ArrayLike { budget, .. }
            | Self::Sequence { budget, .. } => *budget,
        }
    }

    fn admit_single(&self) -> PyResult<()> {
        match self {
            Self::Masked(plan) => plan.admit_single(),
            Self::Pandas(plan) => plan.admit_single(),
            Self::Range { len, .. } => admit_cells(Some(*len), 8, "int64 values"),
            Self::PlainNdarray { list_slot, budget, .. } => {
                if *list_slot {
                    admit_cells(Some(budget.rows), LIST_SLOT, "NumPy values")?;
                }
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::ArrayLike { budget, .. } => {
                if budget.peak >= (budget.rows as u128).saturating_mul(8) {
                    admit_cells(Some(budget.rows), 8, "NumPy values")?;
                }
                volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::Borrowed(_) | Self::Sequence { .. } | Self::Arrow { .. } => {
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
            Self::PlainNdarray { array, ty, extent, .. } => {
                check_type("NumPy array", array.as_any(), ty)?;
                extent.check_array("NumPy array", array)
            }
            Self::ArrayLike { v, ty, extent, .. } => {
                check_type("array-like", v, ty)?;
                let now = Extent::new(declared_cells(v)?.unwrap_or(0), array_like_layout(v)?);
                extent.check("array-like", now)
            }
            Self::Sequence { cells: SequenceCells::List(list), source, extent, .. } => {
                extent.check_rows(source, list.len())
            }
            Self::Sequence { .. } | Self::Borrowed(_) | Self::Arrow { .. } | Self::Range { .. } => Ok(()),
        }
    }

    fn materialize(self, max_bytes: u64) -> PyResult<Column> {
        match self {
            Self::Borrowed(col) => Ok(col),
            Self::Masked(plan) => plan.build(crate::coerce::CoerceDepth::ROOT, max_bytes),
            Self::Pandas(plan) => plan.materialize(max_bytes),
            Self::Arrow { input, .. } => input
                .into_column(volas_arrow::ImportOptions { copy: true, max_bytes: Some(max_bytes) })
                .map_err(crate::arrow::arrow_err),
            Self::PlainNdarray { array, extent, .. } => {
                let planned = Some(PlannedSource::new("NumPy array", extent, max_bytes));
                plain_ndarray_to_column(&array, CoerceDepth::ROOT.descend()?, planned)
            }
            Self::ArrayLike { v, route, extent, .. } => {
                let route = route.ok_or_else(column_value_error)?;
                route.read(&v, CoerceDepth::ROOT, Some(PlannedSource::new("array-like", extent, max_bytes)))
            }
            Self::Sequence { cells, source, extent, .. } => {
                let planned = Some(PlannedSource::new(source, extent, max_bytes));
                match cells {
                    SequenceCells::List(list) | SequenceCells::Read(list) => list_to_column(&list, planned),
                    SequenceCells::Tuple(tuple) => list_to_column(&PyList::new(tuple.py(), tuple)?, planned),
                }
            }
            Self::Range { v, .. } => range_column(&v),
        }
    }
}

/// Two-phase cumulative admission and materialization across all planned columns, an
/// optional planned index (`extra`), and an optional target `dtype=` cast:
/// - Phase 1 admits any single over-host input via its own zero-allocation `admit_single`,
///   then computes and admits the exact sequential peak across building each column,
///   building `extra`, and casting to `cast_target` before column 0 allocates.
/// - Phase 2 materializes each column from its plan, tracking exact cumulative `used`
///   bytes (returned for downstream index materialization and dtype casting).
pub(crate) fn materialize_plans<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    extra: Option<&E>,
    cast_target: Option<DType>,
) -> PyResult<(Vec<Column>, u128)> {
    let host = u128::from(volas_core::host_memory());
    let mut budgets = Vec::with_capacity(plans.len());
    let mut max_rows = 0usize;
    let mut prefix_retained = 0u128;
    let mut max_peak = 0u128;

    for plan in &plans {
        let b = plan.budget();
        if b.peak > host {
            plan.admit_single()?;
        }
        max_rows = max_rows.max(b.rows);
        max_peak = max_peak.max(prefix_retained.saturating_add(b.peak));
        prefix_retained = prefix_retained.saturating_add(b.retained);
        budgets.push(b);
    }

    let (extra_peak, extra_retained) = match extra {
        Some(item) => {
            let eb = item.budget();
            if eb.peak > host {
                item.admit_single()?;
            }
            max_rows = max_rows.max(eb.rows);
            (eb.index_peak(), eb.retained.max(eb.index_widening_bytes()))
        }
        None => (0, 0),
    };
    max_peak = max_peak.max(prefix_retained.saturating_add(extra_peak));

    if let Some(target) = cast_target {
        let mut cast_live = prefix_retained.saturating_add(extra_retained);
        for b in &budgets {
            if b.dtype != Some(target) {
                let target_bytes = if target == volas_core::DType::Utf8 {
                    volas_core::BufferKind::StrColumn {
                        rows: b.rows,
                        spare_rows: 0,
                        payload_bytes: b.rows as u128,
                        spare_bytes: 0,
                        validity: volas_core::ValiditySpec::None,
                    }
                    .bytes()
                } else {
                    volas_core::BufferKind::FixedColumn {
                        dtype: target,
                        rows: b.rows,
                        spare: 0,
                        validity: volas_core::ValiditySpec::None,
                    }
                    .bytes()
                };
                max_peak = max_peak.max(cast_live.saturating_add(target_bytes));
                cast_live = if b.borrowed {
                    cast_live.saturating_add(target_bytes)
                } else {
                    cast_live.saturating_sub(b.retained).saturating_add(target_bytes)
                };
            }
        }
    }

    volas_core::admit_bytes(max_rows, max_peak, "frame input bytes").map_err(pyerr)?;

    let mut remaining = prefix_retained;
    let mut used = 0u128;
    let mut cols = Vec::with_capacity(plans.len());
    for (plan, b) in plans.into_iter().zip(budgets) {
        remaining = remaining.saturating_sub(b.retained);
        volas_core::admit_bytes(b.rows, used.saturating_add(b.peak), "frame input bytes")
            .map_err(pyerr)?;
        let available = host.saturating_sub(used.saturating_add(remaining).saturating_add(extra_retained));
        let col = plan.build(available as u64)?;
        if !b.borrowed {
            used = used.saturating_add(col.storage_bytes());
            volas_core::admit_bytes(
                col.len(),
                used.saturating_add(remaining).saturating_add(extra_retained),
                "frame input bytes",
            )
            .map_err(pyerr)?;
        }
        cols.push(col);
    }
    Ok((cols, used))
}
