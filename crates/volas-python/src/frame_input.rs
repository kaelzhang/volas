//! Unified single-plan host-memory admission for Python and pandas frame inputs.
//!
//! Frame construction from Python mappings (`DataFrame(dict)`), pandas frames
//! (`DataFrame.from_pandas`), and datetime conversion (`to_datetime`) inspects every
//! column and optional index into a concrete plan once, admits the exact sequential peak
//! (including temporary expansions, index construction, and any requested `dtype=` cast)
//! before allocating, and then materializes directly from that same plan.

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyRange, PyString, PyTuple};
use volas_core::{Column, DType};

use crate::coerce::{ndarray_method, normalize_list_cell, pyany_to_column, CastTarget, CoerceDepth};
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

    /// Refuse an index input whose known dtype can label no row ([`DType::check_label`]),
    /// before a value of it is read.
    pub(crate) fn check_label(self) -> PyResult<()> {
        self.dtype.map_or(Ok(()), |dtype| dtype.check_label().map_err(pyerr))
    }

    pub(crate) fn index_widening_bytes(self) -> u128 {
        if self.dtype == Some(DType::I32) { (self.rows as u128).saturating_mul(8) } else { 0 }
    }
}

/// One planned column / index input: inspected once, admitted before any allocation, and
/// materialized from the exact same plan (no second estimate).
pub(crate) trait ColumnPlan: Sized {
    fn budget(&self) -> ColumnBudget;

    /// Zero-allocation single-input admission preserving the input owner's exact
    /// `MemoryError` count and role wording.
    fn admit_single(&self) -> PyResult<()>;

    /// Materialize the column following the exact plan inspected at construction.
    fn build(self, max_bytes: u64) -> PyResult<Column>;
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
        v: Bound<'py, PyAny>,
        len: usize,
        list_slot: bool,
        budget: ColumnBudget,
    },
    ArrayLike {
        v: Bound<'py, PyAny>,
        len: usize,
        budget: ColumnBudget,
    },
    Generic {
        v: Bound<'py, PyAny>,
        budget: ColumnBudget,
    },
}

impl<'py> PyColumnPlan<'py> {
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Some(s) = borrowed::<PySeries>(v)? {
            return Ok(Self::Borrowed(s.inner.data().clone()));
        }
        if let Ok(array) = v.cast::<PyUntypedArray>() {
            if array.ndim() != 1 {
                return Ok(Self::Generic { v: v.clone(), budget: ColumnBudget::ZERO });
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
            return Ok(Self::PlainNdarray { v: v.clone(), len, list_slot, budget });
        }
        if let Ok(list) = v.cast_exact::<PyList>() {
            let budget = sequence_budget(list.len(), list.get_item(0).ok(), list.iter())?;
            return Ok(Self::Generic { v: v.clone(), budget });
        }
        if let Ok(tuple) = v.cast_exact::<PyTuple>() {
            let budget = sequence_budget(tuple.len(), tuple.get_item(0).ok(), tuple.iter())?;
            return Ok(Self::Generic { v: v.clone(), budget });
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
            if let Some(kind) = crate::array_like::dtype_kind(v)? {
                let itemsize = v
                    .getattr("dtype")?
                    .getattr_opt("itemsize")?
                    .and_then(|s| s.extract::<usize>().ok())
                    .unwrap_or(8);
                let retained = if kind == b'O' {
                    (len as u128).saturating_mul(LIST_SLOT as u128)
                } else {
                    numpy_kind_bytes(kind, itemsize, len)
                };
                let budget = ColumnBudget::owned(len, retained, retained, numpy_kind_dtype(kind, itemsize));
                return Ok(Self::ArrayLike { v: v.clone(), len, budget });
            }
            if is_sequence(v)? {
                let bytes = len as u128;
                return Ok(Self::Generic { v: v.clone(), budget: ColumnBudget::owned(len, bytes, bytes, None) });
            }
        }
        Ok(Self::Generic { v: v.clone(), budget: ColumnBudget::ZERO })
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
            | Self::Generic { budget, .. } => *budget,
        }
    }

    fn admit_single(&self) -> PyResult<()> {
        match self {
            Self::Masked(plan) => plan.admit_single(),
            Self::Pandas(plan) => plan.admit_single(),
            Self::Range { len, .. } => admit_cells(Some(*len), 8, "int64 values"),
            Self::PlainNdarray { len, list_slot, budget, .. } => {
                if *list_slot {
                    admit_cells(Some(*len), LIST_SLOT, "NumPy values")?;
                }
                volas_core::admit_bytes(*len, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::ArrayLike { len, budget, .. } => {
                if budget.peak >= (*len as u128).saturating_mul(8) {
                    admit_cells(Some(*len), 8, "NumPy values")?;
                }
                volas_core::admit_bytes(*len, budget.peak, "NumPy values").map_err(pyerr)
            }
            Self::Borrowed(_) | Self::Generic { .. } | Self::Arrow { .. } => {
                let b = self.budget();
                volas_core::admit_bytes(b.rows, b.peak, "column values").map_err(pyerr)
            }
        }
    }

    fn build(self, max_bytes: u64) -> PyResult<Column> {
        match self {
            Self::Borrowed(col) => Ok(col),
            Self::Masked(plan) => plan.build(CoerceDepth::ROOT),
            Self::Pandas(plan) => plan.build(max_bytes),
            Self::Arrow { method, .. } => crate::arrow::column_from_arrow_method(
                &method, volas_arrow::ImportOptions { copy: true, max_bytes: Some(max_bytes) },
            ),
            Self::Range { v, .. }
            | Self::PlainNdarray { v, .. }
            | Self::ArrayLike { v, .. }
            | Self::Generic { v, .. } => pyany_to_column(&v),
        }
    }
}

/// Two-phase cumulative admission and materialization across all planned columns, an
/// optional planned index (`extra`), and an optional target `dtype=` cast — after the
/// refusals the known dtypes decide ([`ColumnBudget::check_label`], [`CastTarget::check`]):
/// - Phase 1 admits any single over-host input via its own zero-allocation `admit_single`,
///   then computes and admits the exact sequential peak across building each column,
///   building `extra`, and casting to `cast_target` before column 0 allocates.
/// - Phase 2 materializes each column from its plan, tracking exact cumulative `used`
///   bytes (returned for downstream index materialization and dtype casting).
pub(crate) fn materialize_plans<P: ColumnPlan, E: ColumnPlan>(
    plans: Vec<P>,
    extra: Option<&E>,
    cast_target: Option<CastTarget>,
) -> PyResult<(Vec<Column>, u128)> {
    // Refusals the dtypes alone decide come before any admission or value: an index
    // dtype that labels no row, a column dtype the cast does not take.
    if let Some(item) = extra {
        item.budget().check_label()?;
    }
    if let Some(target) = cast_target {
        for plan in &plans {
            plan.budget().dtype.map_or(Ok(()), |dtype| target.check(dtype))?;
        }
    }
    let cast_target = cast_target.map(CastTarget::target_dtype);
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
