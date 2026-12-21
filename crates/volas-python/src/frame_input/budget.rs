//! Column input budget, layout contract, and `ColumnPlan` trait for single-plan
//! host-memory admission.

use numpy::{
    PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyRange, PyString, PyTuple, PyType};
use volas_core::{
    CastTarget, Column, DType, FloatNaNMode,
};

use crate::array_like::{Materializes, NumpyKind};
use crate::coerce::column_rank_error;
use crate::convert::borrowed;
use crate::errors::pyerr;
use crate::sequence::{declared_len, is_binary_scalar, TextCells};
use crate::series::PySeries;

/// Value bytes plus the word-aligned validity bound for a nullable fixed-width output.
pub(crate) fn fixed_bytes(dtype: DType, rows: usize, nullable: bool) -> u128 {
    use volas_core::materialization::{AllocLayout, BufferLayout};
    let values = match dtype {
        DType::F64 => BufferLayout::<f64>::new(rows).exact_bytes().unwrap_or(u128::MAX),
        DType::I64 | DType::Datetime => BufferLayout::<i64>::new(rows).exact_bytes().unwrap_or(u128::MAX),
        DType::F32 => BufferLayout::<f32>::new(rows).exact_bytes().unwrap_or(u128::MAX),
        DType::I32 => BufferLayout::<i32>::new(rows).exact_bytes().unwrap_or(u128::MAX),
        DType::Bool => BufferLayout::<bool>::new(rows).exact_bytes().unwrap_or(u128::MAX),
        DType::Utf8 => 0,
    };
    let validity = if nullable { mask_bytes(rows) } else { 0 };
    values.saturating_add(validity)
}

/// Exact UTF-8 payload and missingness for a readable column cast to `str`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextCastPrice {
    pub(crate) payload_bytes: u128,
    pub(crate) has_missing: bool,
}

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
    /// Exact text cast price when readable values were inspected for a `str` cast.
    pub(crate) text: Option<TextCastPrice>,
}

impl ColumnBudget {
    pub(crate) fn owned(
        rows: usize,
        peak: u128,
        retained: u128,
        materializes: Materializes,
    ) -> Self {
        Self {
            rows,
            peak: peak.max(retained),
            retained,
            held: 0,
            materializes,
            borrowed: false,
            text: None,
        }
    }

    /// The dtype the input materializes to, when decided before reading it.
    pub(crate) fn dtype(self) -> Option<DType> {
        self.materializes.dtype()
    }

    /// This budget, its plan holding `held` bytes until the column is built from them.
    pub(super) fn holding(self, held: u128) -> Self {
        Self {
            held,
            peak: self.peak.max(self.retained.saturating_add(held)),
            ..self
        }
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
        if self.dtype() == Some(DType::I32) {
            (self.rows as u128).saturating_mul(8)
        } else {
            0
        }
    }

    /// What an index of this budget retains once built: its labels, widened when they
    /// are `int32`.
    pub(crate) fn index_retained(self) -> u128 {
        if self.dtype() == Some(DType::I32) {
            self.index_widening_bytes()
        } else {
            self.retained
        }
    }
}

/// Refuse an index input of `materializes`: one of no volas dtype, or of a dtype that
/// can label no row ([`DType::check_label`]) — the one rule a declared dtype and a dtype
/// its values decided are refused by.
pub(crate) fn check_index_dtype(materializes: Materializes) -> PyResult<()> {
    materializes.refuse()?;
    materializes
        .dtype()
        .map_or(Ok(()), |dtype| dtype.check_label().map_err(pyerr))
}

/// Refuse a column input of `materializes`: one of no volas dtype, or of a dtype `cast`
/// does not take ([`CastTarget::check`], a `dtype=` cast and an ingestion alike) — the one
/// rule a declared dtype and a dtype its values decided are refused by.
pub(crate) fn check_column_dtype(
    materializes: Materializes,
    cast: Option<CastTarget<'_>>,
) -> PyResult<()> {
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
        return Ok(Materializes::numpy(
            NumpyKind::of_dtype(&dtype),
            dtype.itemsize(),
        ));
    }
    if v.is_exact_instance_of::<PyList>()
        || v.is_exact_instance_of::<PyTuple>()
        || is_binary_scalar(v)
    {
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
pub(crate) struct PlannedSource<'py> {
    source: &'static str,
    ty: Option<Bound<'py, PyType>>,
    layout: Layout,
    text: Option<u128>,
    budget: ColumnBudget,
    ledger: Option<volas_core::BudgetLedgerHandle>,
    mode: FloatNaNMode,
    column_name: Option<String>,
}

impl<'py> PlannedSource<'py> {
    /// The contract of the source `source` names, read by its route as values of
    /// `layout`, priced at `budget`.
    pub(crate) fn new(source: &'static str, layout: Layout, budget: ColumnBudget) -> Self {
        Self {
            source,
            ty: None,
            layout,
            text: None,
            budget,
            ledger: None,
            mode: FloatNaNMode::Preserve,
            column_name: None,
        }
    }

    /// The contract of the 1-D NumPy `array` read in place: its type, length and
    /// element layout.
    pub(crate) fn of_array(
        source: &'static str,
        array: &Bound<'py, PyUntypedArray>,
        budget: ColumnBudget,
    ) -> Self {
        Self::new(source, Layout::of(&array.dtype()), budget).typed(array.as_any())
    }

    pub(crate) fn with_mode(self, mode: FloatNaNMode) -> Self {
        Self { mode, ..self }
    }

    pub(crate) fn mode(&self) -> FloatNaNMode {
        self.mode
    }

    pub(crate) fn open_budget(&self) -> volas_core::MemoryBudget {
        match &self.ledger {
            Some(handle) => handle.open_budget(),
            None => volas_core::MemoryBudget::tracked(),
        }
    }

    pub(crate) fn admit_cells(
        &self,
        rows: usize,
        bytes: u128,
        held: u128,
        is_text: bool,
    ) -> PyResult<volas_core::MemoryReservation> {
        self.check_text_price(rows, bytes)?;
        let total = bytes.saturating_add(held.max(self.budget.held));
        let mut budget = self.open_budget();
        let role = if is_text && self.text.is_none() {
            "str values"
        } else {
            self.source
        };
        crate::frame_budget::reserve_in_budget(&mut budget, rows, total, role)
    }

    /// Whether this source's output bytes were not known at planning time (unpriced
    /// variable-width text or undecided object cells whose actual bytes are discovered
    /// when built).
    pub(crate) fn is_unpriced(&self) -> bool {
        self.text.is_none()
            && matches!(
                self.budget.materializes,
                Materializes::To(DType::Utf8) | Materializes::Undecided
            )
    }

    /// This contract, its source `v` read in place: of the type `v` is now.
    pub(crate) fn typed(self, v: &Bound<'py, PyAny>) -> Self {
        Self {
            ty: Some(v.get_type()),
            ..self
        }
    }

    /// This contract, the source's cells read: the column built from them priced at
    /// `bytes`.
    pub(crate) fn with_text(self, bytes: u128) -> Self {
        Self {
            text: Some(bytes),
            ..self
        }
    }

    /// Price a cast of the column to `str` at the exact text `price` its values were
    /// read to format to.
    pub(crate) fn set_cast_text(&mut self, price: TextCastPrice) {
        self.budget.text = Some(price);
    }

    /// Use the serving ledger for this source’s interpreter allocations.
    pub(crate) fn within(self, budget: &volas_core::MemoryBudget) -> Self {
        Self {
            ledger: Some(budget.ledger()),
            ..self
        }
    }

    pub(crate) fn with_column_name(self, column_name: Option<&str>) -> Self {
        Self {
            column_name: column_name.map(str::to_owned),
            ..self
        }
    }

    pub(crate) fn column_name(&self) -> Option<&str> {
        self.column_name.as_deref()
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
            Some(ty) if !v.get_type().is(ty) => Err(crate::errors::val_err(format!(
                "{} changed type after admission",
                self.source
            ))),
            _ => Ok(()),
        }
    }

    /// Refuse values of element layout `now` (`None`: no dtype) other than planned.
    pub(crate) fn check_layout(&self, now: Option<(NumpyKind, usize)>) -> PyResult<()> {
        if self.layout.admits(now) {
            Ok(())
        } else {
            Err(self.changed_dtype())
        }
    }

    /// The refusal of the source once its values are of another dtype than planned.
    pub(crate) fn changed_dtype(&self) -> PyErr {
        crate::errors::val_err(format!(
            "{} values changed dtype after admission",
            self.source
        ))
    }

    /// Refuse a source of `rows` rows when the contract priced another count.
    pub(crate) fn check_rows(&self, rows: usize) -> PyResult<()> {
        if rows == self.rows() {
            return Ok(());
        }
        Err(crate::errors::val_err(format!(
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
    pub(crate) fn returned_other(
        &self,
        conversion: &str,
        values: &Bound<'_, PyAny>,
        kind: &str,
    ) -> PyResult<PyErr> {
        Ok(crate::errors::val_err(format!(
            "{} {conversion} returned a {}, not the {kind} array it was admitted as",
            self.source,
            values.get_type().fully_qualified_name()?
        )))
    }

    fn check_text_price(&self, _rows: usize, bytes: u128) -> PyResult<()> {
        match self.text {
            Some(priced) if bytes > priced => Err(crate::errors::val_err(format!(
                "{} values changed from {priced} to {bytes} bytes after admission",
                self.source
            ))),
            _ => Ok(()),
        }
    }

    /// Admit a string column of `rows` rows holding `bytes` (offsets, text, validity),
    /// built from this source, before it is allocated. Returns any live reservation held
    /// on the serving ledger so callers keep it alive across construction.
    pub(crate) fn admit_text(
        &self,
        rows: usize,
        bytes: u128,
    ) -> PyResult<Option<volas_core::MemoryReservation>> {
        self.check_text_price(rows, bytes)?;
        if self.text.is_none() {
            if let Some(handle) = &self.ledger {
                let mut budget = handle.open_budget();
                return crate::frame_budget::reserve_in_budget(&mut budget, rows, bytes, "str values")
                    .map(Some);
            }
        }
        Ok(None)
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
    fn materialize(
        self,
        budget: &mut volas_core::MemoryBudget,
        column_name: Option<&str>,
    ) -> PyResult<Column>;

    /// Whether this plan's output bytes were not known at planning time and must be
    /// checked against remaining columns' retained bytes as it builds.
    fn unpriced(&self) -> bool {
        false
    }

    /// Build using the headroom left by the enclosing operation.
    fn build_in_budget(
        self,
        budget: &mut volas_core::MemoryBudget,
        column_name: Option<&str>,
        role: &'static str,
    ) -> PyResult<Column> {
        let price = self.budget();
        self.check_source()?;
        let pre_admitted =
            crate::frame_budget::reserve_in_budget(budget, price.rows, price.peak, role)?;
        drop(pre_admitted);
        let column = self.materialize(budget, column_name)?;
        if !price.borrowed {
            let mut scope = budget.scope();
            column.admit_storage_in(&mut scope).map_err(pyerr)?;
            scope.commit();
        }
        Ok(column)
    }

    /// Build the column: every allocation from a planned source first checks that the
    /// source still has the extent it was admitted at.
    fn build(
        self,
        budget: &mut volas_core::MemoryBudget,
        column_name: Option<&str>,
    ) -> PyResult<Column> {
        self.check_source()?;
        self.materialize(budget, column_name)
    }
}

/// Word-aligned byte footprint of a validity bitmap covering `rows` cells.
pub(crate) fn mask_bytes(rows: usize) -> u128 {
    use volas_core::materialization::{AllocLayout, ValidityLayout};
    ValidityLayout::new(rows).exact_bytes().unwrap_or(u128::MAX)
}

/// Guaranteed lower-bound retained bytes for a sequence of `len` Python objects given its
/// first element (never multiplies a variable string length across `len`).
pub(super) fn sequence_min_bytes(len: usize, first: Option<&Bound<'_, PyAny>>) -> u128 {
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
fn cells_bytes<'py>(
    len: usize,
    first: Option<&Bound<'py, PyAny>>,
    text: Option<TextCells>,
) -> CellsPrice {
    let min = sequence_min_bytes(len, first);
    match text {
        Some(text) if text.priced() => CellsPrice {
            bytes: text.column_bytes(len).max(min),
            read: true,
        },
        Some(_) => CellsPrice {
            bytes: min,
            read: false,
        },
        None => CellsPrice {
            bytes: min,
            read: true,
        },
    }
}

/// The bytes a column built from the cells of the 1-D NumPy `object` array `array`
/// holds at most, its cells read in place — the one cell of a zero-stride array once,
/// counted `len` times ([`cells_bytes`]). Each cell is read by its index from the array
/// as it is then (a cell past a shorter array's end is not read).
pub(crate) fn object_array_bytes(
    array: &Bound<'_, PyUntypedArray>,
    mode: FloatNaNMode,
) -> PyResult<CellsPrice> {
    let len = array.len();
    let cells = array.cast::<PyArray1<Py<PyAny>>>()?;
    let py = array.py();
    let Some(first) = cells.get_owned([0]).map(|cell| cell.into_bound(py)) else {
        return Ok(cells_bytes(0, None, None));
    };
    let text = if len > 1 && array.strides()[0] == 0 {
        TextCells::read(std::iter::once(Ok(first.clone())), mode)?.map(|text| text.repeated(len))
    } else {
        TextCells::read(
            (0..len)
                .map_while(|i| cells.get_owned([i]))
                .map(|cell| Ok(cell.into_bound(py))),
            mode,
        )?
    };
    let mut price = cells_bytes(len, Some(&first), text);
    if text.is_none() {
        // Unknown cells may infer a fixed-width nullable column rather than text.
        price.bytes = price
            .bytes
            .max((len as u128).saturating_mul(8) + mask_bytes(len));
        price.read = false;
    }
    Ok(price)
}

/// The `object` values `v` holds in place (`.values`, as a pandas `object` Series or
/// Index does): a 1-D NumPy `object` array of its `len` rows; `None` otherwise.
pub(crate) fn object_values<'py>(
    v: &Bound<'py, PyAny>,
    len: usize,
) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
    Ok(v.getattr_opt("values")?
        .and_then(|values| values.cast_into::<PyUntypedArray>().ok())
        .filter(|values| {
            values.ndim() == 1
                && NumpyKind::of_dtype(&values.dtype()) == NumpyKind::Object
                && values.len() == len
        }))
}
