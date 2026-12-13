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

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyRange, PyTuple};
use volas_arrow::ArrowInput;
use volas_core::{Column, FloatNaNMode, TextCastPrice};

use crate::array_like::{Materializes, NumpyKind};
use crate::coerce::{
    column_rank_error, column_value_error, plain_ndarray_to_column, range_column, CoerceDepth,
    ValuesRoute,
};
use crate::convert::borrowed;
use crate::errors::pyerr;
use crate::frame_budget::HeldPeak;
use crate::masked_array::MaskedArrayPlan;
use crate::sequence::{
    admit_cells, declared_cells, declared_len, held_rows_with_layout, is_binary_scalar,
    is_sequence, CellLayout, SequenceSnapshot, LIST_SLOT,
};
use crate::series::PySeries;

mod budget;
use budget::sequence_min_bytes;
pub(crate) use budget::{
    check_column_dtype, check_index_dtype, check_planned, declared, fixed_bytes, mask_bytes,
    object_array_bytes, object_values, ColumnBudget, ColumnPlan, Layout, Planned, PlannedSource,
};

/// The cells of a planned sequence column: the caller's list (mutable: checked when it is
/// built), a tuple, or the list its items were read into once the frame was priced — a
/// sequence is read once, and its column is built from the items read.
pub(crate) enum SequenceCells<'py> {
    List(Bound<'py, PyList>),
    Tuple(Bound<'py, PyTuple>),
    Read(Bound<'py, PyList>),
}

impl<'py> SequenceCells<'py> {
    fn snapshot(&self) -> PyResult<SequenceSnapshot<'py>> {
        match self {
            Self::List(list) => SequenceSnapshot::from_list(list, "list"),
            Self::Read(list) => SequenceSnapshot::from_list(list, "sequence"),
            Self::Tuple(tuple) => SequenceSnapshot::from_tuple(tuple),
        }
    }

    /// The cells' classification ([`CellLayout`]): snapshotted before any item callback runs.
    fn layout(&self, mode: FloatNaNMode) -> PyResult<CellLayout<'py>> {
        let snap = self.snapshot()?;
        CellLayout::read_snapshot(&snap, mode)
    }

    /// The exact text a cast to `str` of the column `layout` builds from the cells writes.
    fn text_price(&self, layout: &CellLayout<'py>) -> PyResult<Option<TextCastPrice>> {
        let snap = self.snapshot()?;
        layout.text_price(snap.as_slice())
    }

    /// Build the column `layout` classified the cells to, from a fresh snapshot.
    fn build(&self, layout: &CellLayout<'py>, planned: Planned) -> PyResult<Column> {
        let snap = self.snapshot()?;
        layout.build_snapshot(&snap, planned)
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
    Arrow {
        input: ArrowInput,
        options: volas_arrow::ImportOptions,
        peak: u128,
        retained: u128,
        text: Option<TextCastPrice>,
    },
    ChunkedArrow {
        value: Bound<'py, PyAny>,
        arrow_type: Bound<'py, PyAny>,
        contract: PlannedSource<'py>,
    },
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
                ColumnBudget::owned(
                    rows,
                    0,
                    sequence_min_bytes(rows, None),
                    Materializes::Undecided,
                )
                .holding(slots)
            }
        }
    }

    /// Plan the input `v` directly into an [`Inspected`] (`Planned` or `Pending` for a
    /// declared-length sequence), refusing unplannable inputs before allocating.
    pub(crate) fn inspect_planned(
        v: &Bound<'py, PyAny>,
        mode: Option<FloatNaNMode>,
    ) -> PyResult<Self> {
        if let Some(s) = borrowed::<PySeries>(v)? {
            let col = s.inner.data().clone();
            let plan = if mode == Some(FloatNaNMode::AsNA) && col.valid_float_facts().has_nan {
                PyColumnPlan::RemaskSeries(col)
            } else {
                PyColumnPlan::Borrowed(col)
            };
            return Ok(Self::Planned(Box::new(plan)));
        }
        let native_mode = mode.unwrap_or(FloatNaNMode::Preserve);
        if let Ok(array) = v.cast::<PyUntypedArray>() {
            if array.ndim() != 1 {
                return Err(column_rank_error());
            }
            if !v.is_exact_instance_of::<PyUntypedArray>() {
                if let Some(plan) = MaskedArrayPlan::inspect(v, native_mode)? {
                    return Ok(Self::Planned(Box::new(PyColumnPlan::Masked(plan))));
                }
            }
            let len = array.len();
            let dtype = array.dtype();
            let kind = NumpyKind::of_dtype(&dtype);
            let itemsize = dtype.itemsize();
            let materializes = Materializes::numpy(kind, itemsize);
            materializes.refuse()?;
            let retained = materializes.retained_bytes((kind, itemsize), len);
            let (retained, list_slot, read) = match kind {
                NumpyKind::Object => {
                    let price = object_array_bytes(array, native_mode)?;
                    (price.bytes, true, price.read)
                }
                NumpyKind::FixedText => (retained, true, true),
                NumpyKind::VarText => (retained + mask_bytes(len), true, false),
                NumpyKind::Float => {
                    let mask = if native_mode == FloatNaNMode::AsNA {
                        mask_bytes(len)
                    } else {
                        0
                    };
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
            let list_bytes = if list_slot {
                (len as u128).saturating_mul(LIST_SLOT as u128)
            } else {
                0
            };
            let peak = retained.saturating_add(list_bytes);
            let budget = ColumnBudget::owned(len, peak, retained, materializes);
            let contract =
                PlannedSource::of_array("NumPy array", array, budget).with_mode(native_mode);
            let contract = if read {
                contract.with_text(retained)
            } else {
                contract
            };
            return Ok(Self::Planned(Box::new(PyColumnPlan::PlainNdarray {
                array: array.clone(),
                contract,
                list_slot,
            })));
        }
        if let Ok(list) = v.cast_exact::<PyList>() {
            return Ok(Self::Planned(Box::new(PyColumnPlan::sequence(
                SequenceCells::List(list.clone()),
                "Python list",
                0,
                native_mode,
            )?)));
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            return Ok(Self::Planned(Box::new(PyColumnPlan::sequence(
                SequenceCells::Tuple(tuple.clone()),
                "Python tuple",
                0,
                native_mode,
            )?)));
        }
        if v.is_instance_of::<PyRange>() {
            let len = declared_len(v)?.unwrap_or(0);
            return Ok(Self::Planned(Box::new(PyColumnPlan::Range {
                v: v.clone(),
                len,
            })));
        }
        if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v, mode)? {
            return Ok(Self::Planned(Box::new(PyColumnPlan::Pandas(Box::new(
                plan,
            )))));
        }
        if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
            let input = crate::arrow::arrow_input(&method)?;
            let options = volas_arrow::ImportOptions {
                copy: true,
                max_bytes: None,
                nan_to_na: native_mode,
            };
            let (peak, retained) = input
                .import_bytes(options)
                .map_err(pyerr)?;
            return Ok(Self::Planned(Box::new(PyColumnPlan::Arrow {
                input,
                options,
                peak,
                retained,
                text: None,
            })));
        }
        if crate::arrow::chunked_array_module(v)?.is_some() {
            let arrow_type = v.getattr("type")?;
            let budget = crate::arrow::owned_column_budget(v, native_mode)?;
            let contract = PlannedSource::new("chunked Arrow array", Layout::Any, budget)
                .typed(v)
                .with_mode(native_mode);
            return Ok(Self::Planned(Box::new(PyColumnPlan::ChunkedArrow {
                value: v.clone(),
                arrow_type,
                contract,
            })));
        }
        let rank = crate::array_like::rank(v)?;
        if rank.is_some_and(|rank| rank != 1) {
            return Err(column_rank_error());
        }
        let Some(len) = declared_cells(v)? else {
            return Err(unplannable(v)?);
        };
        if let Some((kind, itemsize)) = array_like_layout(v)? {
            let (route, materializes) = ValuesRoute::of(v, rank)?;
            let mut text = None;
            let (peak, retained) = if kind == NumpyKind::Object {
                let slots = (len as u128).saturating_mul(LIST_SLOT as u128);
                let price = object_values(v, len)?
                    .map(|values| object_array_bytes(&values, native_mode))
                    .transpose()?;
                let retained = price.map_or(slots, |price| price.bytes.max(slots));
                if price.is_some_and(|price| price.read) {
                    text = Some(retained);
                }
                (retained.saturating_add(slots), retained)
            } else {
                let priced = if materializes.dtype().is_some() {
                    materializes
                } else {
                    Materializes::numpy(kind, itemsize)
                };
                let mask = match route {
                    Some(ValuesRoute::Datetime | ValuesRoute::Items(_) | ValuesRoute::Listed) => {
                        mask_bytes(len)
                    }
                    Some(ValuesRoute::Objects | ValuesRoute::Unsigned) | None => 0,
                };
                let retained = priced
                    .retained_bytes((kind, itemsize), len)
                    .saturating_add(mask);
                let scratch = if matches!(route, Some(ValuesRoute::Items(_) | ValuesRoute::Listed))
                {
                    (len as u128).saturating_mul(LIST_SLOT as u128)
                } else {
                    0
                };
                (retained + scratch, retained)
            };
            let budget = ColumnBudget::owned(len, peak, retained, materializes);
            let contract = PlannedSource::new("array-like", Layout::Exact(kind, itemsize), budget)
                .typed(v)
                .with_mode(native_mode);
            let contract = match text {
                Some(text) => contract.with_text(text),
                None => contract,
            };
            return Ok(Self::Planned(Box::new(PyColumnPlan::ArrayLike {
                v: v.clone(),
                route,
                contract,
            })));
        }
        if is_sequence(v)? {
            return Ok(Self::Pending(v.clone(), len, native_mode));
        }
        Err(unplannable(v)?)
    }

    /// The input's plan: a pending sequence read, once, into the list of cells and
    /// classified in the same single pass into its [`CellLayout`].
    pub(crate) fn read(self, peak: impl FnOnce() -> HeldPeak) -> PyResult<PyColumnPlan<'py>> {
        match self {
            Self::Planned(plan) => Ok(*plan),
            Self::Pending(v, rows, mode) => {
                let peak = peak();
                let (list, layout, held) =
                    held_rows_with_layout(&v, rows, "sequence", mode, |held, payload| {
                        peak.hold(held, payload)
                    })?;
                Ok(PyColumnPlan::from_sequence_layout(
                    SequenceCells::Read(list),
                    layout,
                    "sequence",
                    held,
                    mode,
                ))
            }
        }
    }
}

impl<'py> PyColumnPlan<'py> {
    /// A sequence plan of `cells` (`source` names them in a refusal), each classified
    /// once: priced at the exact column they build, holding `held` bytes already read
    /// and the hold of their normalized cells until the column is built.
    fn sequence(cells: SequenceCells<'py>, source: &'static str, held: u128, mode: FloatNaNMode) -> PyResult<Self> {
        let layout = cells.layout(mode)?;
        Ok(Self::from_sequence_layout(cells, layout, source, held, mode))
    }

    fn from_sequence_layout(
        cells: SequenceCells<'py>,
        layout: CellLayout<'py>,
        source: &'static str,
        held: u128,
        mode: FloatNaNMode,
    ) -> Self {
        let rows = layout.rows();
        let retained = layout.column_bytes();
        // `SequenceCells::build` holds a row-sized `SequenceSnapshot` handle table
        // while materializing the output column; charge it in the sequential peak.
        let snapshot_bytes =
            (rows as u128).saturating_mul(std::mem::size_of::<Bound<'py, PyAny>>() as u128);
        let peak = retained.saturating_add(snapshot_bytes);
        let budget =
            ColumnBudget::owned(rows, peak, retained, Materializes::To(layout.dtype()))
                .holding(held.saturating_add(layout.held_bytes()));
        let contract = PlannedSource::new(source, Layout::Any, budget)
            .with_mode(mode)
            .with_text(retained);
        Self::Sequence {
            cells,
            layout,
            contract,
        }
    }
}

/// An array-like's declared element layout: its `dtype.kind` and `dtype.itemsize`
/// (`8` when it declares none).
fn array_like_layout(v: &Bound<'_, PyAny>) -> PyResult<Option<(NumpyKind, usize)>> {
    let Some(kind) = crate::array_like::dtype_kind(v)? else {
        return Ok(None);
    };
    let itemsize = v
        .getattr("dtype")?
        .getattr_opt("itemsize")?
        .and_then(|s| {
            s.cast::<pyo3::types::PyInt>()
                .ok()
                .and_then(crate::convert::try_py_int_i64)
        })
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(8);
    Ok(Some((kind, itemsize)))
}

impl<'py> PyColumnPlan<'py> {
    /// Plan the input `v` via [`Inspected::inspect_planned`].
    pub(crate) fn inspect(
        v: &Bound<'py, PyAny>,
        mode: Option<FloatNaNMode>,
    ) -> PyResult<Inspected<'py>> {
        Inspected::inspect_planned(v, mode)
    }

    /// This plan read as row labels: an untyped empty list, tuple, sequence or `range`
    /// labels no row as an empty integer index (the float64 an empty list reads as
    /// labels nothing); a dtype the input declares — float or bool, empty or not — is
    /// kept, and refused as labels by its dtype.
    pub(crate) fn into_labels(self) -> Self {
        let untyped_empty = match &self {
            Self::Range { len, .. } => *len == 0,
            Self::Sequence { contract, .. } => contract.rows() == 0,
            Self::Borrowed(_)
            | Self::RemaskSeries(_)
            | Self::Masked(_)
            | Self::Pandas(_)
            | Self::Arrow { .. }
            | Self::ChunkedArrow { .. }
            | Self::PlainNdarray { .. }
            | Self::ArrayLike { .. } => false,
        };
        if untyped_empty {
            Self::Borrowed(Column::i64(Vec::new()))
        } else {
            self
        }
    }

    /// Read the exact text a cast of the column to `str` writes from the values the plan
    /// reads in place — a NumPy array's, an Arrow array's validated values, the cells a
    /// sequence was read into — and price the cast at it. Values no plan reads in place
    /// keep the cast's upper bound.
    pub(crate) fn read_text_price(&mut self) -> PyResult<()> {
        match self {
            Self::PlainNdarray {
                array, contract, ..
            } => {
                if let Some(price) =
                    crate::numpy_input::numpy_text_price(array.as_any(), contract.mode())?
                {
                    contract.set_cast_text(price);
                }
            }
            Self::Arrow {
                input,
                options,
                text,
                ..
            } => {
                *text = input
                    .text_cast_price(options.nan_to_na)
                    .map_err(pyerr)?;
            }
            Self::Sequence {
                cells,
                layout,
                contract,
            } => {
                if let Some(price) = cells.text_price(layout)? {
                    contract.set_cast_text(price);
                }
            }
            Self::Pandas(plan) => plan.read_text_price()?,
            Self::Borrowed(_)
            | Self::RemaskSeries(_)
            | Self::Masked(_)
            | Self::Range { .. }
            | Self::ArrayLike { .. }
            | Self::ChunkedArrow { .. } => {}
        }
        Ok(())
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
    if declared_cells(v)?.is_none()
        && (crate::array_like::dtype_kind(v)?.is_some() || is_sequence(v)?)
    {
        return Ok(crate::errors::type_err(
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
                let bytes = fixed_bytes(col.dtype(), col.len(), true);
                ColumnBudget::owned(col.len(), bytes, bytes, Materializes::To(col.dtype()))
            }
            Self::Masked(plan) => plan.budget(),
            Self::Pandas(plan) => plan.budget(),
            Self::Arrow {
                input,
                peak,
                retained,
                text,
                ..
            } => ColumnBudget {
                text: *text,
                ..ColumnBudget::owned(input.rows(), *peak, *retained, Materializes::To(input.dtype()))
            },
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
            Self::PlainNdarray {
                list_slot,
                contract,
                ..
            } => {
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
            Self::Borrowed(_)
            | Self::RemaskSeries(_)
            | Self::Sequence { .. }
            | Self::Arrow { .. }
            | Self::ChunkedArrow { .. } => {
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
            Self::PlainNdarray {
                array, contract, ..
            } => contract.check_source_array(array),
            Self::ArrayLike { v, contract, .. } => {
                contract.check_type(v)?;
                contract.check_layout(array_like_layout(v)?)?;
                contract.check_rows(declared_cells(v)?.unwrap_or(0))
            }
            Self::Sequence {
                cells: SequenceCells::List(list),
                contract,
                ..
            } => contract.check_rows(list.len()),
            Self::ChunkedArrow {
                value,
                arrow_type,
                contract,
            } => {
                contract.check_type(value)?;
                if !value.getattr("type")?.eq(arrow_type)? {
                    return Err(contract.changed_dtype());
                }
                contract.check_rows(value.len()?)
            }
            Self::Sequence { .. }
            | Self::Borrowed(_)
            | Self::RemaskSeries(_)
            | Self::Arrow { .. }
            | Self::Range { .. } => Ok(()),
        }
    }

    fn materialize(
        self,
        mut budget: volas_core::MemoryBudget,
        column_name: Option<&str>,
    ) -> PyResult<Column> {
        match self {
            Self::Borrowed(col) => Ok(col),
            Self::RemaskSeries(col) => col
                .fill_nan_in_budget(volas_core::Replacement::Missing, &mut budget)
                .map_err(pyerr),
            Self::Masked(plan) => {
                plan.build(crate::coerce::CoerceDepth::ROOT, budget, column_name)
            }
            Self::Pandas(plan) => (*plan).materialize(budget, column_name),
            Self::Arrow { input, options, .. } => input
                .into_column_in_budget(options, &mut budget)
                .map_err(pyerr),
            Self::ChunkedArrow {
                value, contract, ..
            } => column_from_arrow_obj_in_budget(
                &value,
                volas_arrow::ImportOptions {
                    copy: true,
                    max_bytes: None,
                    nan_to_na: contract.mode(),
                },
                &mut budget,
            ),
            Self::PlainNdarray {
                array,
                contract,
                list_slot,
            } => {
                let slots = if list_slot {
                    (array.len() as u128).saturating_mul(LIST_SLOT as u128)
                } else {
                    0
                };
                let sub = budget
                    .workspace(contract.source())
                    .sub_budget(array.len(), slots)
                    .map_err(pyerr)?;
                let contract = contract.within(sub).with_column_name(column_name);
                plain_ndarray_to_column(&array, CoerceDepth::ROOT.descend()?, Some(&contract))
            }
            Self::ArrayLike { v, route, contract } => {
                let route = route.ok_or_else(column_value_error)?;
                let col_budget = contract.budget();
                let scratch = col_budget.peak.saturating_sub(col_budget.retained);
                let sub = budget
                    .workspace(contract.source())
                    .sub_budget(col_budget.rows, scratch)
                    .map_err(pyerr)?;
                route.read(
                    &v,
                    CoerceDepth::ROOT,
                    Some(&contract.within(sub).with_column_name(column_name)),
                )
            }
            Self::Sequence {
                cells,
                layout,
                contract,
            } => cells.build(
                &layout,
                Some(&contract.within(budget).with_column_name(column_name)),
            ),
            Self::Range { v, .. } => range_column(&v),
        }
    }
}

fn arrow_capsule_pointer(
    cap: &Bound<'_, pyo3::types::PyCapsule>,
    expected: &std::ffi::CStr,
) -> PyResult<*mut std::ffi::c_void> {
    use pyo3::types::PyCapsuleMethods;
    let error = match cap.pointer_checked(Some(expected)) {
        Ok(ptr) => return Ok(ptr.as_ptr()),
        Err(error) => error,
    };
    // SAFETY: the capsule lives throughout this check and string formatting. No
    // Python code runs while the name is borrowed, and this module requires the GIL.
    let actual = cap.name()?.map(|name| unsafe { name.as_cstr() });
    if actual == Some(expected) {
        return Err(error);
    }
    let expected = expected.to_string_lossy();
    Err(pyerr(volas_core::VolasError::Value(format!(
        "expected an Arrow '{expected}' capsule, got {actual:?}"
    ))))
}

/// Import an Arrow array or `pyarrow.ChunkedArray` against the caller's `MemoryBudget`,
/// preserving its true parent cap and source rather than passing `remaining()` via `max_bytes`.
pub(crate) fn column_from_arrow_obj_in_budget(
    obj: &Bound<'_, PyAny>,
    options: volas_arrow::ImportOptions,
    budget: &mut volas_core::MemoryBudget,
) -> PyResult<Column> {
    use pyo3::types::{PyCapsule, PyDict};

    const ARRAY_NAME: &std::ffi::CStr = c"arrow_array";
    const SCHEMA_NAME: &std::ffi::CStr = c"arrow_schema";
    const STREAM_NAME: &std::ffi::CStr = c"arrow_array_stream";

    if let Some(method) = obj.getattr_opt("__arrow_c_array__")? {
        let pair = method.call0()?;
        let (schema_cap, array_cap) =
            pair.extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()?;
        let schema_ptr = arrow_capsule_pointer(&schema_cap, SCHEMA_NAME)?;
        let array_ptr = arrow_capsule_pointer(&array_cap, ARRAY_NAME)?;
        // SAFETY: `schema_cap` and `array_cap` are valid named C-Data capsules alive
        // across this call while the GIL serializes capsule access; the importer moves
        // the array out and marks `array_cap` released before returning.
        let result = unsafe {
            volas_arrow::column_from_c_capsules_in_budget(array_ptr, schema_ptr, options, budget)
        };
        drop((schema_cap, array_cap));
        return result.map_err(pyerr);
    }
    if let Some(pa) = crate::arrow::chunked_array_module(obj)? {
        let fields = PyDict::new(obj.py());
        fields.set_item("values", obj)?;
        let table = pa.call_method1("table", (fields,))?;
        let method = table
            .getattr_opt("__arrow_c_stream__")?
            .ok_or_else(|| crate::errors::type_err("expected an object with __arrow_c_stream__"))?;
        let cap = method.call0()?.extract::<Bound<'_, PyCapsule>>()?;
        let ptr = arrow_capsule_pointer(&cap, STREAM_NAME)?;
        // SAFETY: a valid, named `arrow_array_stream` capsule alive across this call
        // while the GIL serializes capsule access; `take_c_stream` moves the struct
        // out and leaves an empty (released) struct in the capsule.
        let stream = unsafe { volas_arrow::take_c_stream(ptr) }.map_err(pyerr)?;
        drop(cap);
        // SAFETY: `stream` is now exclusively owned and `Send`; `cap` is already empty.
        return obj
            .py()
            .detach(move || unsafe {
                volas_arrow::column_from_c_stream_in_budget(stream, options, budget)
            })
            .map_err(pyerr);
    }
    Err(crate::errors::type_err(
        "expected an object with __arrow_c_array__ or a pyarrow.ChunkedArray",
    ))
}
