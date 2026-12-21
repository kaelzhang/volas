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
use volas_arrow::{ArrowInput, BudgetImportOptions};
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryReservation};
use volas_core::{Buffer, Column, ColumnView, FloatNaNMode, Validity};

use crate::array_like::{Materializes, NumpyKind};
use crate::coerce::{
    column_rank_error, column_value_error, plain_ndarray_to_column_in, range_column_in,
    CoerceDepth, ValuesRoute,
};
use crate::convert::borrowed;
use crate::errors::pyerr;
use crate::frame_budget::PeakEnvelope;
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
    TextCastPrice,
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
    fn snapshot(&self, budget: &MemoryBudget) -> PyResult<SequenceSnapshot<'py>> {
        match self {
            Self::List(list) => SequenceSnapshot::from_list_in(list, "list", budget),
            Self::Read(list) => SequenceSnapshot::from_list_in(list, "sequence", budget),
            Self::Tuple(tuple) => SequenceSnapshot::from_tuple_in(tuple, budget),
        }
    }

    fn snapshot_carved(&self, res: &mut MemoryReservation) -> PyResult<SequenceSnapshot<'py>> {
        match self {
            Self::List(list) => SequenceSnapshot::from_list_carved(list, "list", res),
            Self::Read(list) => SequenceSnapshot::from_list_carved(list, "sequence", res),
            Self::Tuple(tuple) => SequenceSnapshot::from_tuple_carved(tuple, res),
        }
    }

    /// The cells' classification ([`CellLayout`]): snapshotted before any item callback runs.
    fn layout(&self, mode: FloatNaNMode, budget: &MemoryBudget) -> PyResult<CellLayout<'py>> {
        let snap = self.snapshot(budget)?;
        CellLayout::read_snapshot_in(&snap, mode, budget)
    }

    /// Build the column `layout` classified the cells to, from a fresh snapshot funded on `res`.
    fn build_in(
        &self,
        layout: &CellLayout<'py>,
        planned: Planned,
        res: &mut MemoryReservation,
    ) -> PyResult<Column> {
        let snap = self.snapshot_carved(res)?;
        let col = layout.build_snapshot_in(&snap, planned, res)?;
        drop(snap);
        Ok(col)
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
    Arrow {
        py: Python<'py>,
        input: ArrowInput,
        options: BudgetImportOptions,
        peak: u128,
        retained: u128,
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
    /// once ([`CellLayout`]): the exact column they build, and the continuous live
    /// reservation covering the cells read into `cells` until the column is built.
    /// Field order is load-bearing (AR7 §5.2): `cells` & `layout` drop before `held_res`.
    Sequence {
        cells: SequenceCells<'py>,
        layout: CellLayout<'py>,
        contract: PlannedSource<'py>,
        held_res: MemoryReservation,
    },
}

/// An input inspected while its frame is planned: its plan, or a sequence of declared
/// rows — no list, tuple, array or pandas object — read only once every input of the
/// frame was priced ([`FrameBudget::plan_in`]).
///
/// [`FrameBudget::plan_in`]: crate::frame_budget::FrameBudget::plan_in
pub(crate) enum Inspected<'py> {
    Planned(Box<PyColumnPlan<'py>>),
    /// A sequence and the rows it declared: the rows its contract holds it to.
    Pending(Bound<'py, PyAny>, usize, FloatNaNMode),
}

impl<'py> Inspected<'py> {
    /// Live bytes already held on `budget` by this inspected input.
    pub(crate) fn live_reserved_bytes(&self, budget: &MemoryBudget) -> u64 {
        match self {
            Self::Planned(plan) => plan.live_reserved_bytes(budget),
            Self::Pending(..) => 0,
        }
    }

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
    pub(crate) fn inspect(
        v: &Bound<'py, PyAny>,
        mode: Option<FloatNaNMode>,
        budget: &MemoryBudget,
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
                budget,
            )?)));
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            return Ok(Self::Planned(Box::new(PyColumnPlan::sequence(
                SequenceCells::Tuple(tuple.clone()),
                "Python tuple",
                0,
                native_mode,
                budget,
            )?)));
        }
        if v.is_instance_of::<PyRange>() {
            let len = declared_len(v)?.unwrap_or(0);
            return Ok(Self::Planned(Box::new(PyColumnPlan::Range {
                v: v.clone(),
                len,
            })));
        }
        if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v, mode, budget)? {
            return Ok(Self::Planned(Box::new(PyColumnPlan::Pandas(Box::new(
                plan,
            )))));
        }
        if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
            let input = crate::arrow::arrow_input_in(&method, budget)?;
            let options = BudgetImportOptions {
                copy: true,
                nan_to_na: native_mode,
            };
            let (peak, retained) = input.planned_bytes(options).map_err(pyerr)?;
            return Ok(Self::Planned(Box::new(PyColumnPlan::Arrow {
                py: v.py(),
                input,
                options,
                peak,
                retained,
            })));
        }
        if crate::arrow::chunked_array_module(v)?.is_some() {
            let arrow_type = v.getattr("type")?;
            let rows = v.len()?;
            let dtype = crate::arrow::arrow_materializes(&arrow_type)?;
            let price = ColumnBudget::owned(rows, 0, 0, dtype);
            let contract = PlannedSource::new("chunked Arrow array", Layout::Any, price)
                .typed(v)
                .with_mode(native_mode);
            return Ok(Self::Planned(Box::new(PyColumnPlan::ChunkedArrow {
                value: v.clone(),
                arrow_type,
                contract,
            })));
        }
        let rank = crate::array_detect::rank(v)?;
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
    /// classified in the same single pass into its [`CellLayout`], growing `envelope`
    /// continuously and carving the held-cell reservation straight into the plan.
    pub(crate) fn read(
        self,
        peak: impl FnOnce() -> PeakEnvelope,
        envelope: &mut MemoryReservation,
        already_carved: u128,
        budget: &MemoryBudget,
        role: &'static str,
    ) -> PyResult<PyColumnPlan<'py>> {
        match self {
            Self::Planned(plan) => Ok(*plan),
            Self::Pending(v, rows, mode) => {
                let peak = peak();
                let (list, layout, held) = held_rows_with_layout(
                    &v,
                    rows,
                    "sequence",
                    mode,
                    envelope,
                    budget,
                    |res, held, payload| {
                        peak.grow_reservation(res, held, payload, already_carved, role)
                    },
                )?;
                let carve = held
                    .min(u128::from(envelope.logical_bytes()))
                    .min(u64::MAX as u128) as u64;
                let held_res = envelope.carve_retained(carve, role).map_err(pyerr)?;
                Ok(PyColumnPlan::from_sequence_layout(
                    SequenceCells::Read(list),
                    layout,
                    "sequence",
                    held,
                    mode,
                    held_res,
                ))
            }
        }
    }
}

impl<'py> PyColumnPlan<'py> {
    /// A sequence plan of `cells` (`source` names them in a refusal), each classified
    /// once: priced at the exact column they build, holding `held` bytes already read
    /// and the hold of their normalized cells until the column is built.
    fn sequence(
        cells: SequenceCells<'py>,
        source: &'static str,
        held: u128,
        mode: FloatNaNMode,
        budget: &MemoryBudget,
    ) -> PyResult<Self> {
        let layout = cells.layout(mode, budget)?;
        Ok(Self::from_sequence_layout(
            cells,
            layout,
            source,
            held,
            mode,
            MemoryReservation::empty(),
        ))
    }

    fn from_sequence_layout(
        cells: SequenceCells<'py>,
        layout: CellLayout<'py>,
        source: &'static str,
        held: u128,
        mode: FloatNaNMode,
        held_res: MemoryReservation,
    ) -> Self {
        let rows = layout.rows();
        let retained = layout.column_bytes();
        // `SequenceCells::build_in` holds a row-sized `SequenceSnapshot` handle table
        // while materializing the output column; charge it in the sequential peak.
        let snapshot_bytes =
            (rows as u128).saturating_mul(std::mem::size_of::<Bound<'py, PyAny>>() as u128);
        let peak = retained.saturating_add(snapshot_bytes);
        let budget = ColumnBudget::owned(rows, peak, retained, Materializes::To(layout.dtype()))
            .holding(held.saturating_add(layout.held_bytes()));
        let contract = PlannedSource::new(source, Layout::Any, budget)
            .with_mode(mode)
            .with_text(retained);
        Self::Sequence {
            cells,
            layout,
            contract,
            held_res,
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

    pub(crate) fn read_text_price(&mut self) -> PyResult<()> {
        if let Self::PlainNdarray {
            array, contract, ..
        } = self
        {
            if let Some(price) =
                crate::numpy_input::numpy_text_price(array.as_any(), contract.mode())?
            {
                contract.set_cast_text(price);
            }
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
    if crate::array_detect::rank(v)?.is_some_and(|rank| rank != 1) {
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

/// Remask present NaNs in a float column as missing directly on `res`, carving
/// both values and validity holds together so no rounding slack is trapped.
fn remask_float_nans_funded(col: &Column, res: &mut MemoryReservation) -> PyResult<Column> {
    let n = col.len();
    let words_len = if n == 0 { 0 } else { n.div_ceil(64) };
    let mut words = try_alloc_exact_vec::<u64>(words_len, res, "validity words").map_err(pyerr)?;
    words.resize(words_len, 0);
    let words_bytes = (words.capacity() as u128).saturating_mul(8);
    let build = || -> PyResult<Column> {
        match col.view() {
            ColumnView::F64(vals, val) => {
                let mut out = try_alloc_exact_vec::<f64>(n, res, "column values").map_err(pyerr)?;
                for (i, &x) in vals.iter().enumerate() {
                    if val.is_valid(i) && !x.is_nan() {
                        words[i / 64] |= 1u64 << (i % 64);
                        out.push(x);
                    } else {
                        out.push(0.0);
                    }
                }
                let out_bytes = (out.capacity() as u128).saturating_mul(8);
                let out_res = res
                    .carve_retained(out_bytes.min(u64::MAX as u128) as u64, "column values")
                    .map_err(pyerr)?;
                let words_res = res
                    .carve_retained(words_bytes.min(u64::MAX as u128) as u64, "validity words")
                    .map_err(pyerr)?;
                let buf = Buffer::try_from_vec_with_reservation_no_nan(out, out_res).map_err(pyerr)?;
                let validity = Validity::from_words_funded(words, n, words_res).map_err(pyerr)?;
                Column::from_f64_buffer(buf, validity).map_err(pyerr)
            }
            ColumnView::F32(vals, val) => {
                let mut out = try_alloc_exact_vec::<f32>(n, res, "column values").map_err(pyerr)?;
                for (i, &x) in vals.iter().enumerate() {
                    if val.is_valid(i) && !x.is_nan() {
                        words[i / 64] |= 1u64 << (i % 64);
                        out.push(x);
                    } else {
                        out.push(0.0);
                    }
                }
                let out_bytes = (out.capacity() as u128).saturating_mul(4);
                let out_res = res
                    .carve_retained(out_bytes.min(u64::MAX as u128) as u64, "column values")
                    .map_err(pyerr)?;
                let words_res = res
                    .carve_retained(words_bytes.min(u64::MAX as u128) as u64, "validity words")
                    .map_err(pyerr)?;
                let buf = Buffer::try_from_vec_with_reservation_no_nan(out, out_res).map_err(pyerr)?;
                let validity = Validity::from_words_funded(words, n, words_res).map_err(pyerr)?;
                Column::from_f32_buffer(buf, validity).map_err(pyerr)
            }
            _ => {
                drop(words);
                res.shrink(words_bytes.min(u64::MAX as u128) as u64);
                Ok(col.clone())
            }
        }
    };
    build()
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
                ..
            } => ColumnBudget::owned(
                input.rows(),
                *peak,
                *retained,
                Materializes::To(input.schema().dtype()),
            ),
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

    fn live_reserved_bytes(&self, budget: &MemoryBudget) -> u64 {
        match self {
            Self::Sequence {
                layout, held_res, ..
            } => {
                let from_plan = if held_res.ledger_id() == Some(budget.ledger_id()) {
                    held_res.held_bytes()
                } else {
                    0
                };
                from_plan.saturating_add(layout.live_reserved_bytes(budget))
            }
            _ => 0,
        }
    }

    fn unpriced(&self) -> bool {
        match self {
            Self::Masked(plan) => plan.unpriced(),
            Self::Pandas(plan) => plan.unpriced(),
            Self::ChunkedArrow { .. } => true,
            Self::PlainNdarray { contract, .. } | Self::ArrayLike { contract, .. } => {
                contract.is_unpriced()
            }
            Self::Borrowed(_)
            | Self::RemaskSeries(_)
            | Self::Arrow { .. }
            | Self::Range { .. }
            | Self::Sequence { .. } => false,
        }
    }

    fn admit_single(&self) -> PyResult<()> {
        let host = MemoryBudget::tracked();
        match self {
            Self::Masked(plan) => plan.admit_single(),
            Self::Pandas(plan) => plan.admit_single(),
            Self::Range { len, .. } => admit_cells(Some(*len), 8, "int64 values", &host).map(drop),
            Self::PlainNdarray {
                list_slot,
                contract,
                ..
            } => {
                let budget = contract.budget();
                if *list_slot {
                    let _ = admit_cells(Some(budget.rows), LIST_SLOT, "NumPy values", &host)?;
                }
                crate::frame_budget::reserve_in_budget(
                    &host,
                    budget.rows,
                    budget.peak,
                    "NumPy values",
                )
                .map(drop)
            }
            Self::ArrayLike { contract, .. } => {
                let budget = contract.budget();
                if budget.peak >= (budget.rows as u128).saturating_mul(8) {
                    let _ = admit_cells(Some(budget.rows), 8, "NumPy values", &host)?;
                }
                crate::frame_budget::reserve_in_budget(
                    &host,
                    budget.rows,
                    budget.peak,
                    "NumPy values",
                )
                .map(drop)
            }
            Self::Borrowed(_)
            | Self::RemaskSeries(_)
            | Self::Sequence { .. }
            | Self::Arrow { .. }
            | Self::ChunkedArrow { .. } => {
                let b = self.budget();
                crate::frame_budget::reserve_in_budget(&host, b.rows, b.peak, "column values")
                    .map(drop)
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
                ..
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
        budget: &mut MemoryBudget,
        column_name: Option<&str>,
    ) -> PyResult<Column> {
        let mut envelope = budget.try_reserve(0, "column values").map_err(pyerr)?;
        self.materialize_in_envelope(&mut envelope, budget, column_name)
    }

    fn materialize_in_envelope(
        self,
        envelope: &mut MemoryReservation,
        budget: &mut MemoryBudget,
        column_name: Option<&str>,
    ) -> PyResult<Column> {
        match self {
            Self::Borrowed(col) => Ok(col),
            Self::RemaskSeries(col) => remask_float_nans_funded(&col, envelope),
            Self::Masked(plan) => plan.build(CoerceDepth::ROOT, budget, column_name),
            Self::Pandas(plan) => (*plan).materialize_in_envelope(envelope, budget, column_name),
            Self::Arrow {
                py, input, options, ..
            } => {
                let mut import = volas_arrow::ArrowColumnImport::new_in(options, budget);
                import.push(input).map_err(pyerr)?;
                let column = py.detach(|| import.finish_funded(budget)).map_err(pyerr)?;
                Ok(column)
            }
            Self::ChunkedArrow {
                value, contract, ..
            } => {
                let options = BudgetImportOptions {
                    copy: true,
                    nan_to_na: contract.mode(),
                };
                crate::arrow::column_from_arrow_obj_in_budget(&value, options, budget)
            }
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
                if slots > 0 {
                    envelope.try_grow(slots, contract.source()).map_err(pyerr)?;
                }
                let contract = contract.within(budget).with_column_name(column_name);
                let result = plain_ndarray_to_column_in(
                    &array,
                    CoerceDepth::ROOT.descend()?,
                    Some(&contract),
                    envelope,
                );
                if slots > 0 {
                    envelope.shrink(slots.min(u64::MAX as u128) as u64);
                }
                result
            }
            Self::ArrayLike { v, route, contract } => {
                let route = route.ok_or_else(column_value_error)?;
                let col_budget = contract.budget();
                let scratch = col_budget.peak.saturating_sub(col_budget.retained);
                if scratch > 0 {
                    envelope
                        .try_grow(scratch, contract.source())
                        .map_err(pyerr)?;
                }
                let contract = contract.within(budget).with_column_name(column_name);
                let result = route.read_in(&v, CoerceDepth::ROOT, Some(&contract), envelope);
                if scratch > 0 {
                    envelope.shrink(scratch.min(u64::MAX as u128) as u64);
                }
                result
            }
            Self::Sequence {
                cells,
                layout,
                contract,
                mut held_res,
            } => {
                let contract = contract.within(budget).with_column_name(column_name);
                // AR7 §6.2: carry the continuous `held_res` directly from normalization
                // through column construction when on the serving ledger; otherwise use `envelope`.
                let same_ledger = held_res.ledger_id() == Some(budget.ledger_id());
                let result = if same_ledger {
                    cells.build_in(&layout, Some(&contract), &mut held_res)
                } else {
                    cells.build_in(&layout, Some(&contract), envelope)
                };
                // Drop `cells` & `layout` strictly BEFORE `held_res` refunds.
                drop(cells);
                drop(layout);
                drop(held_res);
                result
            }
            Self::Range { v, .. } => range_column_in(&v, envelope, budget),
        }
    }
}
