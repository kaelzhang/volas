//! Unified single-plan host-memory admission for Python and pandas frame inputs.
//!
//! Frame construction from Python mappings (`DataFrame(dict)`), pandas frames
//! (`DataFrame.from_pandas`), and datetime conversion (`to_datetime`) inspects every
//! column and optional index into a concrete plan once — a [`PlannedSource`] contract
//! holding everything its build depends on — admits the exact sequential peak
//! ([`FrameBudget`]: including temporary expansions, what plans hold, index
//! construction, and any requested `dtype=` cast) before allocating, and then
//! materializes directly from that same plan, its source verified against the contract.

use numpy::{PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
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
    admit_cells, declared_cells, declared_len, held_rows, is_binary_scalar, is_sequence, TextCells, LIST_SLOT,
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
    /// input is built (the list a sequence was read into, and the objects its iteration
    /// made). They are part of `peak`, and alive while every input before this one is
    /// built.
    pub(crate) held: u128,
    /// Known output [`DType`] when determinable without expanding the input.
    pub(crate) dtype: Option<DType>,
    /// `true` when the input shares an existing `volas.Series` buffer.
    pub(crate) borrowed: bool,
}

impl ColumnBudget {
    pub(crate) fn owned(rows: usize, peak: u128, retained: u128, dtype: Option<DType>) -> Self {
        Self { rows, peak: peak.max(retained), retained, held: 0, dtype, borrowed: false }
    }

    /// This budget, its plan holding `held` bytes until the column is built from them.
    fn holding(self, held: u128) -> Self {
        Self { held, peak: self.peak.max(self.retained.saturating_add(held)), ..self }
    }

    pub(crate) fn index_peak(self) -> u128 {
        let widening = self.index_widening_bytes();
        self.peak.max(self.retained.saturating_add(widening))
    }

    pub(crate) fn index_widening_bytes(self) -> u128 {
        if self.dtype == Some(DType::I32) { (self.rows as u128).saturating_mul(8) } else { 0 }
    }
}

/// The element layout a plan priced the values its route reads at, as NumPy
/// `(kind, itemsize)`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// Any: the values are cells, read one by one (a list, a sequence, `tolist()`).
    Any,
    /// Exactly this layout: a NumPy array read in place, an array-like's declared dtype,
    /// what a conversion of a known dtype hands back.
    Exact(u8, usize),
    /// Any layout of at most this item size: what a pandas extension array's
    /// `to_numpy()` hands back, whose layout its missing cells decide (an integer
    /// categorical with a missing cell is `float64`).
    AtMost(usize),
}

impl Layout {
    /// The layout of values of NumPy dtype `dtype`.
    pub(crate) fn of(dtype: &Bound<'_, PyArrayDescr>) -> Self {
        Self::Exact(dtype.kind(), dtype.itemsize())
    }

    /// Whether values of layout `now` (`None`: no dtype) are of this layout.
    fn admits(self, now: Option<(u8, usize)>) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(kind, itemsize) => now == Some((kind, itemsize)),
            Self::AtMost(width) => now.is_some_and(|(_, itemsize)| itemsize <= width),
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
}

impl<'py> PlannedSource<'py> {
    /// The contract of the source `source` names, read by its route as values of
    /// `layout`, priced at `budget`.
    pub(crate) fn new(source: &'static str, layout: Layout, budget: ColumnBudget) -> Self {
        Self { source, ty: None, layout, text: None, budget, available: 0 }
    }

    /// The contract of the 1-D NumPy `array` read in place: its type, length and
    /// element layout.
    pub(crate) fn of_array(source: &'static str, array: &Bound<'py, PyUntypedArray>, budget: ColumnBudget) -> Self {
        Self::new(source, Layout::of(&array.dtype()), budget).typed(array.as_any())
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
    pub(crate) fn check_layout(&self, now: Option<(u8, usize)>) -> PyResult<()> {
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
        self.check_layout(Some((dtype.kind(), dtype.itemsize())))?;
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
            return Err(PyValueError::new_err(format!(
                "{} {conversion} returned a {}, not the NumPy array it was admitted as",
                self.source,
                values.get_type().fully_qualified_name()?
            )));
        }
        let array = values.cast::<PyUntypedArray>()?;
        self.check_array(array)?;
        Ok(array)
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

/// The frame's budget — the one owner of its peak, the most bytes building it holds at
/// once — and of what its plans may hold. Building a column holds what the columns built
/// before it retain, its own peak, and what every input after it already holds
/// ([`ColumnBudget::held`]: the list a sequence was read into lives from its planning to
/// its build); building the index (after the columns) holds what every column retains
/// and its own peak.
pub(crate) struct FrameBudget {
    columns: Vec<ColumnBudget>,
    index: Option<ColumnBudget>,
}

/// The frame's peak as a plan being read holds `h` bytes: `max(with + h, without)` —
/// the most bytes building an input holds while the plan holds them, and building any
/// other.
#[derive(Clone, Copy)]
struct HeldPeak {
    with: u128,
    without: u128,
    /// The frame's most rows (the count a refusal names).
    rows: usize,
}

impl FrameBudget {
    /// The budget of the frame of `columns` and `index`.
    pub(crate) fn new(columns: Vec<ColumnBudget>, index: Option<ColumnBudget>) -> Self {
        Self { columns, index }
    }

    /// The bytes building each column holds, then the index's.
    fn terms(&self) -> (Vec<u128>, u128) {
        let index_held = self.index.map_or(0, |index| index.held);
        let mut later = self.columns.iter().fold(index_held, |held, b| held.saturating_add(b.held));
        let mut built = 0u128;
        let mut terms = Vec::with_capacity(self.columns.len());
        for b in &self.columns {
            later = later.saturating_sub(b.held);
            terms.push(built.saturating_add(b.peak).saturating_add(later));
            built = built.saturating_add(b.retained);
        }
        (terms, self.index.map_or(0, |index| built.saturating_add(index.index_peak())))
    }

    /// The frame's peak.
    pub(crate) fn peak(&self) -> u128 {
        let (terms, index) = self.terms();
        terms.into_iter().fold(index, u128::max)
    }

    /// The bytes the columns retain once built.
    pub(crate) fn retained(&self) -> u128 {
        self.columns.iter().fold(0, |bytes, b| bytes.saturating_add(b.retained))
    }

    /// The most rows of an input (the count a refusal names).
    pub(crate) fn rows(&self) -> usize {
        self.columns.iter().chain(&self.index).map(|b| b.rows).max().unwrap_or(0)
    }

    /// Plan the frame of the columns `values` and the index `index`: every input is
    /// priced first; then each sequence (no list, tuple, array or pandas object) is read
    /// into the list its plan holds, refused — before it holds past them — once the
    /// frame's peak with what it holds exceeds the host's physical memory (a
    /// `MemoryError`, as the frame's own admission refuses it).
    pub(crate) fn plan<'py>(
        values: &[Bound<'py, PyAny>],
        index: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Vec<PyColumnPlan<'py>>, Option<PyColumnPlan<'py>>)> {
        let inspected = values.iter().map(PyColumnPlan::inspect).collect::<PyResult<Vec<_>>>()?;
        let index = index.map(PyColumnPlan::inspect).transpose()?;
        let mut frame = Self::new(
            inspected.iter().map(Inspected::budget).collect(),
            index.as_ref().map(Inspected::budget),
        );
        let mut columns = Vec::with_capacity(inspected.len());
        for (at, input) in inspected.into_iter().enumerate() {
            let plan = input.read(|| frame.held_peak(Some(at)))?;
            frame.columns[at] = plan.budget();
            columns.push(plan);
        }
        let index = index.map(|input| input.read(|| frame.held_peak(None))).transpose()?;
        Ok((columns, index))
    }

    /// The frame's peak as the plan of column `at` (the index for `None`), not yet read,
    /// holds what it reads: priced at the least it holds besides ([`HeldPeak`]).
    fn held_peak(&self, at: Option<usize>) -> HeldPeak {
        let mut frame = Self::new(self.columns.clone(), self.index);
        let pending = match at {
            Some(at) => &mut frame.columns[at],
            None => frame.index.as_mut().expect("a pending index is planned"),
        };
        *pending = ColumnBudget { held: 0, peak: pending.retained, ..*pending };
        let (terms, index) = frame.terms();
        let most = |terms: &[u128]| terms.iter().copied().fold(0, u128::max);
        let rows = self.rows();
        match at {
            // building it and every column before it, while it holds what it read
            Some(at) => HeldPeak { with: most(&terms[..=at]), without: most(&terms[at + 1..]).max(index), rows },
            None => HeldPeak { with: most(&terms).max(index), without: 0, rows },
        }
    }
}

impl HeldPeak {
    /// Refuse the frame's peak as the plan holds `held` bytes.
    fn hold(self, held: u128) -> PyResult<()> {
        let bytes = self.with.saturating_add(held).max(self.without);
        volas_core::admit_bytes(self.rows, bytes, "frame input bytes").map_err(pyerr)
    }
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
/// built), a tuple, or the list its items were read into once the frame was priced — a
/// sequence is read once, and its column is built from the items read.
pub(crate) enum SequenceCells<'py> {
    List(Bound<'py, PyList>),
    Tuple(Bound<'py, PyTuple>),
    Read(Bound<'py, PyList>),
}

/// Planned Python column or index input for `DataFrame(dict)` and `to_datetime`: the
/// route each input is read by is decided while it is planned, and its build executes
/// that route — never looking at the input again to pick another (an Arrow array, a
/// masked array or a pandas object it may have grown or turned into since) — checking
/// the source against the plan's [`PlannedSource`] contract first.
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
        contract: PlannedSource<'py>,
        list_slot: bool,
    },
    /// An array-like declaring a dtype, read by the [`ValuesRoute`] that dtype decided
    /// (none for an array-like volas cannot read: refused when it is built, once the
    /// frame was admitted).
    ArrayLike {
        v: Bound<'py, PyAny>,
        route: Option<ValuesRoute>,
        contract: PlannedSource<'py>,
    },
    /// A list, tuple or other 1-D sequence of declared length, its cells read.
    Sequence {
        cells: SequenceCells<'py>,
        contract: PlannedSource<'py>,
    },
}

/// An input inspected while its frame is planned: its plan, or a sequence of declared
/// rows — no list, tuple, array or pandas object — read only once every input of the
/// frame was priced ([`FrameBudget::plan`]).
enum Inspected<'py> {
    Planned(Box<PyColumnPlan<'py>>),
    /// A sequence and the rows it declared.
    Pending(Bound<'py, PyAny>, usize),
}

impl<'py> Inspected<'py> {
    /// What the input is priced at: a pending sequence at the least it holds, a list
    /// slot a row.
    fn budget(&self) -> ColumnBudget {
        match self {
            Self::Planned(plan) => plan.budget(),
            Self::Pending(_, rows) => {
                let rows = *rows;
                let slots = (rows as u128).saturating_mul(LIST_SLOT as u128);
                ColumnBudget::owned(rows, 0, sequence_min_bytes(rows, None), None).holding(slots)
            }
        }
    }

    /// The input's plan: a pending sequence read, once, at most the rows it declares,
    /// into the list its column is built from — a slot a cell, and the objects its
    /// iteration made, each refused before it is kept once the frame's `peak` with them
    /// exceeds the host's memory — its cells priced like a list's.
    fn read(self, peak: impl FnOnce() -> HeldPeak) -> PyResult<PyColumnPlan<'py>> {
        match self {
            Self::Planned(plan) => Ok(*plan),
            Self::Pending(v, rows) => {
                let peak = peak();
                let (list, held) = held_rows(&v, rows, "sequence", |held| peak.hold(held))?;
                let (budget, read) = sequence_budget(list.len(), list.get_item(0).ok(), list.iter(), 0)?;
                Ok(PyColumnPlan::sequence(SequenceCells::Read(list), "sequence", budget.holding(held), read))
            }
        }
    }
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
    /// length: a column is a list or array of declared, equal length). A sequence is
    /// planned pending, priced at the least it holds — a list slot a row — until it is
    /// read ([`PyColumnPlan::read_pending`]).
    fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Inspected<'py>> {
        Self::inspect_planned(v).map(|plan| match plan {
            Ok(plan) => Inspected::Planned(Box::new(plan)),
            Err(rows) => Inspected::Pending(v.clone(), rows),
        })
    }

    /// [`PyColumnPlan::inspect`]: `Err` the rows of a sequence, read once the frame is
    /// priced.
    fn inspect_planned(v: &Bound<'py, PyAny>) -> PyResult<Result<Self, usize>> {
        if let Some(s) = borrowed::<PySeries>(v)? {
            return Ok(Ok(Self::Borrowed(s.inner.data().clone())));
        }
        if let Ok(array) = v.cast::<PyUntypedArray>() {
            if array.ndim() != 1 {
                return Err(column_rank_error());
            }
            if !v.is_exact_instance_of::<PyUntypedArray>() {
                if let Some(plan) = MaskedArrayPlan::inspect(v)? {
                    return Ok(Ok(Self::Masked(plan)));
                }
            }
            let len = array.len();
            let dtype = array.dtype();
            let kind = dtype.kind();
            let itemsize = dtype.itemsize();
            if let Some(refused) = unsupported_kind_error(kind, "") {
                return Err(refused);
            }
            // An `object` array's cells are read; a `<U` array holds at most its item
            // size of UTF-8 a cell. A `StringDType` array's text is read only by `tolist()`.
            let (retained, list_slot, read) = if kind == b'O' {
                let price = object_array_bytes(array)?;
                (price.bytes, true, price.read)
            } else {
                let is_listed = matches!(kind, b'U' | b'T') || (kind == b'f' && itemsize != 4 && itemsize != 8);
                (numpy_kind_bytes(kind, itemsize, len), is_listed, kind == b'U')
            };
            let list_bytes = if list_slot { (len as u128).saturating_mul(LIST_SLOT as u128) } else { 0 };
            let peak = retained.saturating_add(list_bytes);
            let budget = ColumnBudget::owned(len, peak, retained, numpy_kind_dtype(kind, itemsize));
            let contract = PlannedSource::of_array("NumPy array", array, budget);
            let contract = if read { contract.with_text(retained) } else { contract };
            return Ok(Ok(Self::PlainNdarray { array: array.clone(), contract, list_slot }));
        }
        if let Ok(list) = v.cast_exact::<PyList>() {
            let (budget, read) = sequence_budget(list.len(), list.get_item(0).ok(), list.iter(), 0)?;
            return Ok(Ok(Self::sequence(SequenceCells::List(list.clone()), "Python list", budget, read)));
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            let slots = (tuple.len() as u128).saturating_mul(LIST_SLOT as u128);
            let (budget, read) = sequence_budget(tuple.len(), tuple.get_item(0).ok(), tuple.iter(), slots)?;
            return Ok(Ok(Self::sequence(SequenceCells::Tuple(tuple.clone()), "Python tuple", budget, read)));
        }
        if v.is_instance_of::<PyRange>() {
            let len = declared_len(v)?.unwrap_or(0);
            return Ok(Ok(Self::Range { v: v.clone(), len }));
        }
        if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
            let input = crate::arrow::arrow_input(&method)?;
            let bytes = input.owned_bytes().map_err(crate::arrow::arrow_err)?;
            return Ok(Ok(Self::Arrow { input, bytes }));
        }
        if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v)? {
            return Ok(Ok(Self::Pandas(plan)));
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
            let mut text = None;
            let (peak, retained) = if kind == b'O' {
                // `tolist()` holds a slot a cell; the cells of its `object` values (a
                // pandas `object` Series' or Index's) are read in place
                let slots = (len as u128).saturating_mul(LIST_SLOT as u128);
                let price = object_values(v, len)?.map(|values| object_array_bytes(&values)).transpose()?;
                let retained = price.map_or(slots, |price| price.bytes.max(slots));
                if price.is_some_and(|price| price.read) {
                    text = Some(retained);
                }
                (retained.saturating_add(slots), retained)
            } else {
                let retained = numpy_kind_bytes(kind, itemsize, len);
                (retained, retained)
            };
            let budget = ColumnBudget::owned(len, peak, retained, numpy_kind_dtype(kind, itemsize));
            let contract = PlannedSource::new("array-like", Layout::Exact(kind, itemsize), budget).typed(v);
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

    /// A sequence plan whose cells `budget` priced (their text too, when `read`).
    fn sequence(cells: SequenceCells<'py>, source: &'static str, budget: ColumnBudget, read: bool) -> Self {
        let contract = PlannedSource::new(source, Layout::Any, budget);
        let contract = if read { contract.with_text(budget.retained) } else { contract };
        Self::Sequence { cells, contract }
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
            Self::PlainNdarray { contract, .. }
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
            Self::PlainNdarray { array, contract, .. } => contract.check_source_array(array),
            Self::ArrayLike { v, contract, .. } => {
                contract.check_type(v)?;
                contract.check_layout(array_like_layout(v)?)?;
                contract.check_rows(declared_cells(v)?.unwrap_or(0))
            }
            Self::Sequence { cells: SequenceCells::List(list), contract } => contract.check_rows(list.len()),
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
            Self::PlainNdarray { array, contract, .. } => {
                let contract = contract.within(max_bytes);
                plain_ndarray_to_column(&array, CoerceDepth::ROOT.descend()?, Some(&contract))
            }
            Self::ArrayLike { v, route, contract } => {
                let route = route.ok_or_else(column_value_error)?;
                route.read(&v, CoerceDepth::ROOT, Some(&contract.within(max_bytes)))
            }
            Self::Sequence { cells, contract } => {
                let contract = contract.within(max_bytes);
                match cells {
                    SequenceCells::List(list) | SequenceCells::Read(list) => list_to_column(&list, Some(&contract)),
                    SequenceCells::Tuple(tuple) => list_to_column(&PyList::new(tuple.py(), tuple)?, Some(&contract)),
                }
            }
            Self::Range { v, .. } => range_column(&v),
        }
    }
}

/// Two-phase cumulative admission and materialization across all planned columns, an
/// optional planned index (`extra`), and an optional target `dtype=` cast:
/// - Phase 1 admits any single over-host input via its own zero-allocation `admit_single`,
///   then admits the frame's peak ([`FrameBudget`]: building each column while the
///   inputs planned after it hold what they hold, building `extra`, casting to
///   `cast_target`) before column 0 allocates.
/// - Phase 2 materializes each column from its plan, tracking exact cumulative `used`
///   bytes (returned for downstream index materialization and dtype casting); each
///   column may take what the frame leaves it: the host's memory less what the columns
///   built retain, what the columns after it are priced at, and what they and `extra`
///   hold.
pub(crate) fn materialize_plans<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    extra: Option<&E>,
    cast_target: Option<DType>,
) -> PyResult<(Vec<Column>, u128)> {
    let host = u128::from(volas_core::host_memory());
    let mut budgets = Vec::with_capacity(plans.len());
    for plan in &plans {
        let b = plan.budget();
        if b.peak > host {
            plan.admit_single()?;
        }
        budgets.push(b);
    }
    let eb = match extra {
        Some(item) => {
            let eb = item.budget();
            if eb.peak > host {
                item.admit_single()?;
            }
            Some(eb)
        }
        None => None,
    };
    let (extra_held, extra_retained) = eb.map_or((0, 0), |eb| (eb.held, eb.retained.max(eb.index_widening_bytes())));
    let frame = FrameBudget::new(budgets, eb);
    let prefix_retained = frame.retained();
    let mut max_peak = frame.peak();
    let frame_rows = frame.rows();
    let budgets = frame.columns;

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

    volas_core::admit_bytes(frame_rows, max_peak, "frame input bytes").map_err(pyerr)?;

    let mut remaining = prefix_retained;
    let mut held_later = budgets.iter().fold(extra_held, |held, b| held.saturating_add(b.held));
    let mut used = 0u128;
    let mut cols = Vec::with_capacity(plans.len());
    for (plan, b) in plans.into_iter().zip(budgets) {
        remaining = remaining.saturating_sub(b.retained);
        held_later = held_later.saturating_sub(b.held);
        volas_core::admit_bytes(b.rows, used.saturating_add(b.peak).saturating_add(held_later), "frame input bytes")
            .map_err(pyerr)?;
        let others = used.saturating_add(remaining).saturating_add(held_later).saturating_add(extra_retained);
        let col = plan.build(host.saturating_sub(others) as u64)?;
        if !b.borrowed {
            used = used.saturating_add(col.storage_bytes());
            volas_core::admit_bytes(
                col.len(),
                used.saturating_add(remaining).saturating_add(held_later).saturating_add(extra_retained),
                "frame input bytes",
            )
            .map_err(pyerr)?;
        }
        cols.push(col);
    }
    Ok((cols, used))
}
