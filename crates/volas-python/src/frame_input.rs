//! Unified single-plan host-memory admission for Python and pandas frame inputs.
//!
//! Frame construction from Python mappings (`DataFrame(dict)`), pandas frames
//! (`DataFrame.from_pandas`), and datetime conversion (`to_datetime`) inspects every
//! column and optional index into a concrete plan once, admits the exact sequential peak
//! (including temporary expansions, index construction, and any requested `dtype=` cast)
//! before allocating, and then materializes directly from that same plan.

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyRange, PyString, PyTuple};
use volas_core::{Column, DType};

use crate::coerce::{
    column_rank_error, ndarray_method, normalize_list_cell, pyany_to_column, pyany_to_column_planned, CoerceDepth,
};
use crate::masked_array::MaskedArrayPlan;
use crate::sequence::{
    admit_cells, declared_cells, declared_len, inspect_str_iter_bytes, is_sequence,
    str_column_bytes, LIST_SLOT,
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
    pub(crate) const ZERO: Self =
        Self { rows: 0, peak: 0, retained: 0, dtype: None, borrowed: false };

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

/// The extent a plan priced its source at: the rows it charged and, for a source whose
/// element layout set each row's bytes (a NumPy array read in place, an array-like's
/// declared dtype), that layout as NumPy `(kind, itemsize)`.
///
/// Python code runs between planning an input and reading it (another input's
/// `__len__`, a conversion method), and a NumPy array's shape and dtype, a list's
/// length and a pandas object's backing array are all mutable in it. A source is
/// therefore checked against its extent after the last Python call and right before
/// volas allocates from it: what is read is what was admitted.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Extent {
    rows: usize,
    layout: Option<(u8, usize)>,
}

impl Extent {
    pub(crate) fn new(rows: usize, layout: Option<(u8, usize)>) -> Self {
        Self { rows, layout }
    }

    /// An extent of `rows` rows, whatever their element layout.
    pub(crate) fn rows(rows: usize) -> Self {
        Self { rows, layout: None }
    }

    /// The extent of a 1-D NumPy `array` read in place: its length and element layout.
    pub(crate) fn of_array(array: &Bound<'_, PyUntypedArray>) -> Self {
        let dtype = array.dtype();
        Self { rows: array.len(), layout: Some((dtype.kind(), dtype.itemsize())) }
    }

    pub(crate) fn row_count(self) -> usize {
        self.rows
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
        self.check(source, Self { rows, layout: self.layout })
    }

    /// Refuse `rows` cells a `planned` source's conversion handed back when it was
    /// admitted at another count; nothing to check without a plan.
    pub(crate) fn check_planned(planned: Planned, rows: usize) -> PyResult<()> {
        planned.map_or(Ok(()), |(source, extent)| extent.check_rows(source, rows))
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

/// A planned source converted by a shared conversion: its name in a refusal and the
/// extent it was admitted at (`None` for an unplanned input).
pub(crate) type Planned<'a> = Option<(&'a str, Extent)>;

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

/// Retained byte footprint of a typed 1-D array with NumPy dtype `(kind, itemsize)`.
pub(crate) fn numpy_kind_bytes(kind: u8, itemsize: usize, len: usize) -> u128 {
    let n = len as u128;
    match kind {
        b'c' | b'm' | b'S' | b'V' => 0,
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

/// Exact budget for a `PyList` / `PyTuple`, summing aliased string bytes when the
/// elements are `str` / `None` and falling back to [`sequence_min_bytes`] otherwise.
fn sequence_budget<'py>(
    len: usize,
    first: Option<Bound<'py, PyAny>>,
    items: impl Iterator<Item = Bound<'py, PyAny>>,
) -> PyResult<ColumnBudget> {
    let (bytes, dtype) = if first.as_ref().is_some_and(|x| x.is_none() || x.is_instance_of::<PyString>()) {
        match inspect_str_iter_bytes(len, items)? {
            Some(str_bytes) => (str_bytes, Some(DType::Utf8)),
            None => (sequence_min_bytes(len, first.as_ref()), None),
        }
    } else {
        (sequence_min_bytes(len, first.as_ref()), None)
    };
    Ok(ColumnBudget::owned(len, bytes, bytes, dtype))
}

/// Inspect an exact 1-D NumPy object array's first element via NumPy's own C `ndarray.item`.
pub(crate) fn object_array_min_bytes(array: &Bound<'_, PyUntypedArray>, len: usize) -> PyResult<u128> {
    if len == 0 || !array.as_any().is_exact_instance_of::<PyUntypedArray>() {
        return Ok(len as u128);
    }
    let idx = 0usize.into_pyobject(array.py())?.into_any();
    let first = ndarray_method(array.as_any(), "item", &[idx], None)?;
    if len > 1 && array.strides()[0] == 0 {
        let cell = normalize_list_cell(&first)?.unwrap_or(first);
        if let Ok(s) = cell.cast::<PyString>() {
            let data_bytes = (s.to_str()?.len() as u128).saturating_mul(len as u128);
            return Ok(str_column_bytes(len, data_bytes, false));
        }
        return Ok(sequence_min_bytes(len, Some(&cell)));
    }
    Ok(sequence_min_bytes(len, Some(&first)))
}

/// Planned Python column or index input for `DataFrame(dict)` and `to_datetime`.
pub(crate) enum PyColumnPlan<'py> {
    Borrowed(Column),
    Masked(MaskedArrayPlan<'py>),
    Pandas(crate::pandas::PandasColumnPlan<'py>),
    Arrow { method: Bound<'py, PyAny>, rows: usize },
    Range {
        v: Bound<'py, PyAny>,
        len: usize,
    },
    PlainNdarray {
        array: Bound<'py, PyUntypedArray>,
        extent: Extent,
        list_slot: bool,
        budget: ColumnBudget,
    },
    ArrayLike {
        v: Bound<'py, PyAny>,
        extent: Extent,
        budget: ColumnBudget,
    },
    /// A list, tuple or other 1-D sequence of declared length.
    Sequence {
        v: Bound<'py, PyAny>,
        source: &'static str,
        budget: ColumnBudget,
    },
    /// An input whose extent is not priced: converted (or refused) as it is.
    Generic {
        v: Bound<'py, PyAny>,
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
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Some(s) = borrowed::<PySeries>(v)? {
            return Ok(Self::Borrowed(s.inner.data().clone()));
        }
        if let Ok(array) = v.cast::<PyUntypedArray>() {
            if array.ndim() != 1 {
                return Ok(Self::Generic { v: v.clone() });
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
            let (retained, list_slot) = if kind == b'O' {
                (object_array_min_bytes(array, len)?, true)
            } else {
                let is_listed = matches!(kind, b'U' | b'T') || (kind == b'f' && itemsize != 4 && itemsize != 8);
                (numpy_kind_bytes(kind, itemsize, len), is_listed)
            };
            let list_bytes = if list_slot { (len as u128).saturating_mul(LIST_SLOT as u128) } else { 0 };
            let peak = retained.saturating_add(list_bytes);
            let budget = ColumnBudget::owned(len, peak, retained, numpy_kind_dtype(kind, itemsize));
            let extent = Extent::of_array(array);
            return Ok(Self::PlainNdarray { array: array.clone(), extent, list_slot, budget });
        }
        if let Ok(list) = v.cast_exact::<PyList>() {
            let budget = sequence_budget(list.len(), list.get_item(0).ok(), list.iter())?;
            return Ok(Self::Sequence { v: v.clone(), source: "Python list", budget });
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            let budget = sequence_budget(tuple.len(), tuple.get_item(0).ok(), tuple.iter())?;
            return Ok(Self::Sequence { v: v.clone(), source: "Python tuple", budget });
        }
        if v.is_instance_of::<PyRange>() {
            let len = declared_len(v)?.unwrap_or(0);
            return Ok(Self::Range { v: v.clone(), len });
        }
        if let Some(method) = v.getattr_opt("__arrow_c_array__")? {
            return Ok(Self::Arrow { method, rows: declared_cells(v)?.unwrap_or(0) });
        }
        if let Some(plan) = crate::pandas::PandasColumnPlan::for_array_like(v)? {
            return Ok(Self::Pandas(plan));
        }
        if let Some(len) = declared_cells(v)? {
            if let Some((kind, itemsize)) = array_like_layout(v)? {
                let retained = if kind == b'O' {
                    (len as u128).saturating_mul(LIST_SLOT as u128)
                } else {
                    numpy_kind_bytes(kind, itemsize, len)
                };
                let budget = ColumnBudget::owned(len, retained, retained, numpy_kind_dtype(kind, itemsize));
                let extent = Extent::new(len, Some((kind, itemsize)));
                return Ok(Self::ArrayLike { v: v.clone(), extent, budget });
            }
            if is_sequence(v)? {
                let bytes = len as u128;
                let budget = ColumnBudget::owned(len, bytes, bytes, None);
                return Ok(Self::Sequence { v: v.clone(), source: "sequence", budget });
            }
        }
        Ok(Self::Generic { v: v.clone() })
    }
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
            Self::Arrow { rows, .. } => ColumnBudget { rows: *rows, ..ColumnBudget::ZERO },
            Self::Range { len, .. } => {
                let bytes = (*len as u128).saturating_mul(8);
                ColumnBudget::owned(*len, bytes, bytes, Some(DType::I64))
            }
            Self::PlainNdarray { budget, .. }
            | Self::ArrayLike { budget, .. }
            | Self::Sequence { budget, .. } => *budget,
            Self::Generic { .. } => ColumnBudget::ZERO,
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
            Self::Borrowed(_) | Self::Sequence { .. } | Self::Generic { .. } | Self::Arrow { .. } => {
                let b = self.budget();
                volas_core::admit_bytes(b.rows, b.peak, "column values").map_err(pyerr)
            }
        }
    }

    /// A volas `Series`, a `range` and a tuple cannot change; an Arrow import is bounded
    /// by the bytes still available ([`ColumnPlan::materialize`]'s `max_bytes`).
    fn check_source(&self) -> PyResult<()> {
        match self {
            Self::Masked(plan) => plan.check_source(),
            Self::Pandas(plan) => plan.check_source(),
            Self::PlainNdarray { array, extent, .. } => extent.check_array("NumPy array", array),
            Self::ArrayLike { v, extent, .. } => {
                let now = Extent::new(declared_cells(v)?.unwrap_or(0), array_like_layout(v)?);
                extent.check("array-like", now)
            }
            Self::Sequence { v, source, budget } => {
                Extent::rows(budget.rows).check_rows(source, declared_cells(v)?.unwrap_or(0))
            }
            Self::Borrowed(_) | Self::Arrow { .. } | Self::Range { .. } | Self::Generic { .. } => Ok(()),
        }
    }

    fn materialize(self, max_bytes: u64) -> PyResult<Column> {
        match self {
            Self::Borrowed(col) => Ok(col),
            Self::Masked(plan) => plan.build(CoerceDepth::ROOT),
            Self::Pandas(plan) => plan.materialize(max_bytes),
            Self::Arrow { method, .. } => crate::arrow::column_from_arrow_method(
                &method, volas_arrow::ImportOptions { copy: true, max_bytes: Some(max_bytes) },
            ),
            Self::PlainNdarray { array, .. } => pyany_to_column(array.as_any()),
            Self::ArrayLike { v, extent, .. } => pyany_to_column_planned(&v, Some(("array-like", extent))),
            Self::Sequence { v, source, budget } => {
                pyany_to_column_planned(&v, Some((source, Extent::rows(budget.rows))))
            }
            Self::Range { v, .. } | Self::Generic { v } => pyany_to_column(&v),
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
