//! Direct admission and strided reading for NumPy `MaskedArray` and pandas `BaseMaskedArray`.
//!
//! Native fixed-width layouts (`f64`, `f32`, `f16`, signed/unsigned integers, `bool`,
//! `datetime64`) are read directly at byte strides in Rust with masked positions written
//! as a cleared validity bit. Fallback dtypes read individual present cells only.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use volas_core::{datetime, Buffer, Column, DType, FloatNaNMode, MemoryBudget, Validity};

use crate::array_like::NumpyKind;
use crate::coerce::{
    base_ndarray, column_rank_error, int64_overflow, ndarray_method, numpy_ma, numpy_time_dtype,
    CoerceDepth,
};
use crate::frame_input::{mask_bytes, object_array_bytes, ColumnBudget, Layout, PlannedSource};
use crate::materializes::Materializes;
use crate::numpy_input::numpy_bools;
use crate::pyerr;
use crate::sequence::LIST_SLOT;

/// Element layout of a 1-D masked array, classified once during inspection and consumed
/// identically by admission and materialization; what it materializes to is
/// [`Materializes::numpy`]'s, as for an unmasked array of its dtype.
#[derive(Clone, Copy)]
pub(crate) enum MaskedLayout {
    Direct(DirectLayout),
    Cells,
}

/// How [`MaskedPair::read`] reads a fixed-width element at byte strides: its width and
/// signedness only. The column it builds is of the dtype [`Materializes::numpy`] gives
/// the values' dtype; no second mapping of layouts to dtypes exists.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirectLayout {
    Float64,
    Float32,
    Float16,
    Int64,
    Int32,
    Int16,
    Int8,
    UInt64,
    UInt32,
    UInt16,
    UInt8,
    Bool,
    Datetime,
}

impl MaskedLayout {
    /// The layout of masked values of NumPy dtype `dtype`; an element kind volas has no
    /// dtype for is refused as an unmasked array of it is ([`Materializes::numpy`]),
    /// before the mask is read.
    pub(crate) fn from_dtype(dtype: &Bound<'_, PyArrayDescr>) -> PyResult<Self> {
        let (kind, itemsize) = (NumpyKind::of_dtype(dtype), dtype.itemsize());
        Materializes::numpy(kind, itemsize).refuse()?;
        let direct = match (kind, itemsize) {
            (NumpyKind::Float, 8) => DirectLayout::Float64,
            (NumpyKind::Float, 4) => DirectLayout::Float32,
            (NumpyKind::Float, 2) => DirectLayout::Float16,
            (NumpyKind::Signed, 8) => DirectLayout::Int64,
            (NumpyKind::Signed, 4) => DirectLayout::Int32,
            (NumpyKind::Signed, 2) => DirectLayout::Int16,
            (NumpyKind::Signed, 1) => DirectLayout::Int8,
            (NumpyKind::Unsigned, 8) => DirectLayout::UInt64,
            (NumpyKind::Unsigned, 4) => DirectLayout::UInt32,
            (NumpyKind::Unsigned, 2) => DirectLayout::UInt16,
            (NumpyKind::Unsigned, 1) => DirectLayout::UInt8,
            (NumpyKind::Bool, 1) => DirectLayout::Bool,
            (NumpyKind::Instant, 8) => DirectLayout::Datetime,
            // any other width of a fixed kind (a longdouble, a wide bool), text,
            // objects and unknown kinds are read through NumPy; the refused kinds
            // never reach here
            (
                NumpyKind::Float
                | NumpyKind::Signed
                | NumpyKind::Unsigned
                | NumpyKind::Bool
                | NumpyKind::Instant
                | NumpyKind::FixedText
                | NumpyKind::VarText
                | NumpyKind::Object
                | NumpyKind::Other
                | NumpyKind::Complex
                | NumpyKind::Duration
                | NumpyKind::Bytes
                | NumpyKind::Void,
                _,
            ) => return Ok(Self::Cells),
        };
        Ok(Self::Direct(direct))
    }

    /// Bytes retained by the materialized volas [`Column`] of `len` cells of NumPy
    /// dtype `(kind, itemsize)` ([`Materializes::numpy`]): a fixed-width Unicode
    /// array's text at most its item size a cell; values whose dtype their cells decide
    /// at a lower bound of a word each.
    pub(crate) fn retained_bytes(self, (kind, itemsize): (NumpyKind, usize), len: usize) -> u128 {
        let valid = mask_bytes(len);
        match Materializes::numpy(kind, itemsize) {
            Materializes::To(DType::Utf8) => {
                Materializes::To(DType::Utf8).retained_bytes((kind, itemsize), len).saturating_add(valid)
            }
            Materializes::To(dtype) => crate::pandas_buffers::fixed_bytes(dtype, len, true),
            Materializes::Undecided | Materializes::Refused(_) => (len as u128).saturating_mul(8).saturating_add(valid),
        }
    }

    /// Peak simultaneous bytes held during materialization of `len` cells of NumPy
    /// dtype `layout`. `mask_alloc` is `true` for NumPy `MaskedArray` (`getmaskarray`
    /// may allocate a 1-byte/cell bool array) and `false` for pandas `BaseMaskedArray`
    /// (whose `_data` and `_mask` already exist).
    pub(crate) fn peak_bytes(self, layout: (NumpyKind, usize), len: usize, mask_alloc: bool) -> u128 {
        let n = len as u128;
        let mask = if mask_alloc { n } else { 0 };
        let retained = self.retained_bytes(layout, len);
        match self {
            Self::Cells => {
                // getmaskarray, Rust flags and held Python scalar references.
                mask.saturating_add(n.saturating_mul(1 + LIST_SLOT as u128)).saturating_add(retained)
            }
            Self::Direct(_) => mask.saturating_add(retained),
        }
    }
}

/// What a NumPy `MaskedArray` is called in a refusal.
pub(crate) const NUMPY_MASKED: &str = "NumPy masked array";
/// What a pandas `BaseMaskedArray` is called in a refusal.
pub(crate) const PANDAS_MASKED: &str = "pandas masked array";

/// Planned 1-D NumPy `MaskedArray` input, shared by `coerce` and `frame_input`.
pub(crate) struct MaskedArrayPlan<'py> {
    v: Bound<'py, PyUntypedArray>,
    ma: Bound<'py, PyModule>,
    /// The array's type (the route reads a masked array), length, layout and price.
    contract: PlannedSource<'py>,
    layout: MaskedLayout,
}

impl<'py> MaskedArrayPlan<'py> {
    /// Price object text only when NumPy's mask proves every cell is visible.
    pub(crate) fn inspect(v: &Bound<'py, PyAny>, mode: FloatNaNMode) -> PyResult<Option<Self>> {
        let Some(ma) = numpy_ma(v)? else { return Ok(None) };
        let array = v.cast::<PyUntypedArray>()?;
        if array.ndim() != 1 {
            return Err(column_rank_error());
        }
        let dtype = array.dtype();
        let layout = MaskedLayout::from_dtype(&dtype)?;
        let numpy_layout = (NumpyKind::of_dtype(&dtype), dtype.itemsize());
        let rows = array.len();
        let base = layout.retained_bytes(numpy_layout, rows);
        let peak = layout.peak_bytes(numpy_layout, rows, true);
        let text = if numpy_layout.0 == NumpyKind::Object
            && array.get_type().is(&ma.getattr("MaskedArray")?)
            && array.getattr("_mask")?.is(&ma.getattr("nomask")?)
        {
            volas_core::admit_bytes(rows, peak, "NumPy values").map_err(pyerr)?;
            let data = base_ndarray(v)?.cast_into::<PyUntypedArray>()?;
            let price = object_array_bytes(&data, mode)?;
            price.read.then(|| price.bytes.saturating_add(mask_bytes(rows)))
        } else {
            None
        };
        let retained = text.unwrap_or(base).max(base);
        let materializes = Materializes::numpy(numpy_layout.0, numpy_layout.1);
        let budget = ColumnBudget::owned(rows, peak - base + retained, retained, materializes);
        let contract = PlannedSource::of_array(NUMPY_MASKED, array, budget).with_mode(mode);
        let contract = match text {
            Some(bytes) => contract.with_text(bytes),
            None => contract,
        };
        Ok(Some(Self { v: array.clone(), ma, contract, layout }))
    }

    /// Refuse the array once it is no longer the masked array of the planned type, 1-D
    /// length and layout.
    pub(crate) fn check_source(&self) -> PyResult<()> {
        self.contract.check_source_array(&self.v)
    }

    pub(crate) fn budget(&self) -> ColumnBudget {
        self.contract.budget()
    }

    pub(crate) fn admit_single(&self) -> PyResult<()> {
        let budget = self.budget();
        if budget.peak > 0 {
            volas_core::admit_bytes(budget.rows, budget.peak, "NumPy values").map_err(pyerr)?;
        }
        Ok(())
    }

    /// Build the column at the planned extent: checked before NumPy expands the mask,
    /// and again on the values the column is read from; a string column within the
    /// bytes it was priced at, or else the `max_bytes` the frame's budget leaves it.
    pub(crate) fn build(self, depth: CoerceDepth, max_bytes: u64) -> PyResult<Column> {
        self.admit_single()?;
        self.check_source()?;
        let budget = self.budget();
        MemoryBudget::with_cap(Some(max_bytes)).check_transient(budget.rows, budget.peak, NUMPY_MASKED).map_err(pyerr)?;
        match self.layout {
            MaskedLayout::Cells => {
                depth.descend()?;
                self.build_cells(max_bytes)
            }
            MaskedLayout::Direct(_) => {
                let mask = self
                    .ma
                    .call_method1("getmaskarray", (&self.v,))?
                    .cast_into::<PyUntypedArray>()
                    .map_err(|_| PyTypeError::new_err(MASK_NOT_BOOL))?;
                let data = base_ndarray(self.v.as_any())?.cast_into::<PyUntypedArray>()?;
                let available = max_bytes.saturating_sub(self.contract.rows() as u64);
                MaskedPair::admit(NUMPY_MASKED, data, mask, &self.contract)?.read(self.contract.mode(), available)
            }
        }
    }

    fn build_cells(self, max_bytes: u64) -> PyResult<Column> {
        let rows = self.contract.rows();
        let budget = MemoryBudget::with_cap(Some(max_bytes));
        let mask = self.ma.call_method1("getmaskarray", (&self.v,))?;
        let missing = numpy_bools(&mask)?.ok_or_else(|| PyTypeError::new_err(MASK_NOT_BOOL))?;
        Column::check_missing_mask(rows, &missing).map_err(pyerr)?;
        let data = base_ndarray(self.v.as_any())?.cast_into::<PyUntypedArray>()?;
        self.contract.check_array(&data)?;
        let dtype = data.dtype();
        let na = dtype.getattr_opt("na_object")?;
        let mut cells = volas_core::reserve_rows(rows, "unmasked NumPy values").map_err(pyerr)?;
        let py = self.v.py();
        let mut held = (rows as u128).saturating_mul(2 + LIST_SLOT as u128);
        for (row, masked) in missing.into_iter().enumerate() {
            let cell = if masked {
                py.None().into_bound(py)
            } else {
                let value = ndarray_method(data.as_any(), "__getitem__", &[row.into_pyobject(py)?.into_any()], None)?;
                if na.as_ref().is_some_and(|na| value.is(na)) { py.None().into_bound(py) } else { value }
            };
            let cell = crate::cell_scalar::held_cell(cell, |bytes, payload| {
                held = held.saturating_add(bytes).saturating_add(payload);
                budget.check_transient(rows, held.saturating_add(self.contract.budget().retained), NUMPY_MASKED).map_err(pyerr)
            })?;
            cells.push(cell);
        }
        let planned = self.contract.within(budget.limit().saturating_sub(held) as u64);
        let read = || cells.iter().cloned();
        match planned.budget().dtype() {
            Some(dtype) => crate::sequence::declared_column(read, rows, dtype, Some(&planned)),
            None => crate::sequence::CellLayout::read(read(), rows, planned.mode())?.build(read, Some(&planned)),
        }
    }

}

const MASK_NOT_BOOL: &str = "a masked array's mask must be a 1-D bool array";

/// A `(values, missing)` NumPy array pair admitted for a direct read: both 1-D, of one
/// length, the missing flags `bool`, the values of a [`DirectLayout`]. Shared by NumPy
/// `MaskedArray` and pandas `BaseMaskedArray` (whose `_data` / `_mask` are plain,
/// writable attributes), so no element is read before every check has passed.
pub(crate) struct MaskedPair<'py> {
    data: Bound<'py, PyUntypedArray>,
    mask: Bound<'py, PyUntypedArray>,
    layout: DirectLayout,
    /// What the values materialize to ([`Materializes::numpy`] of their dtype).
    dtype: DType,
    /// The values' rows and element layout as admitted.
    contract: PlannedSource<'py>,
}

impl<'py> MaskedPair<'py> {
    /// Admit `data` and `mask` of the masked array `source` names in a refusal, whose
    /// owner priced them by the `planned` contract — the rows and value layout, which
    /// must still hold (a `ValueError` otherwise) — before [`MaskedPair::admit_declared`].
    pub(crate) fn admit(
        source: &'static str,
        data: Bound<'py, PyUntypedArray>,
        mask: Bound<'py, PyUntypedArray>,
        planned: &PlannedSource<'_>,
    ) -> PyResult<Self> {
        planned.check_array(&data)?;
        Self::admit_declared(source, data, mask, Some(planned.rows()))
    }

    /// Admit `data` and `mask` of the masked array `source` names in a refusal, which
    /// the owner's `declared` rows (when it declares a count) must match: a `TypeError`
    /// for a rank, mask dtype or value layout volas does not read directly, a
    /// `ValueError` for a length mismatch.
    pub(crate) fn admit_declared(
        source: &'static str,
        data: Bound<'py, PyUntypedArray>,
        mask: Bound<'py, PyUntypedArray>,
        declared: Option<usize>,
    ) -> PyResult<Self> {
        let layout = checked_layout(source, &data, &mask, declared)?;
        let values = data.dtype();
        let materializes = Materializes::numpy(NumpyKind::of_dtype(&values), values.itemsize());
        let dtype = materializes.dtype().ok_or_else(|| direct_layout_error(source, &values))?;
        let budget = ColumnBudget::owned(data.len(), 0, 0, materializes);
        let contract = PlannedSource::new(source, Layout::of(&values), budget);
        Ok(Self { data, mask, layout, dtype, contract })
    }

    pub(crate) fn len(&self) -> usize {
        self.contract.rows()
    }

    /// Refuse a checked pair whose private buffers disagree with the source's length.
    pub(crate) fn check_declared_rows(&self, rows: usize) -> PyResult<()> {
        check_declared_rows(self.contract.source(), self.len(), rows)
    }

    /// The dtype the pair's values materialize to ([`Materializes::numpy`] of their dtype).
    pub(crate) fn output_dtype(&self) -> DType {
        self.dtype
    }

    /// Read the pair into a volas [`Column`] at byte strides, without `data.copy()` or a
    /// `Vec<bool>` mask buffer. Python code may have run since admission, and a NumPy
    /// array's shape, dtype and buffer are mutable (`resize`, `dtype` assignment): the
    /// pair is checked again against what was admitted, after the last Python call and
    /// right before its buffers are read.
    pub(crate) fn read(&self, mode: FloatNaNMode, max_bytes: u64) -> PyResult<Column> {
        let unit = match self.layout {
            DirectLayout::Datetime => Some(numpy_time_dtype(&self.data.dtype().into_any())?),
            _ => None,
        };
        self.check()?;
        // SAFETY: `check` just verified that `data` and `mask` are live 1-D NumPy ndarrays
        // of `self.len()` elements of `self.layout` (the layout the admitted extent's
        // dtype maps to) and of 1-byte bools, and nothing below runs Python or mutates
        // either buffer while their elements are read.
        unsafe { read_direct(&self.data, &self.mask, self.layout, unit, self.dtype, mode, max_bytes) }
    }

    /// Refuse the pair once its values are no longer 1-D of the admitted length and
    /// layout, or its mask no longer 1-D bools of that length.
    pub(crate) fn check(&self) -> PyResult<()> {
        self.contract.check_array(&self.data)?;
        checked_layout(self.contract.source(), &self.data, &self.mask, Some(self.len())).map(drop)
    }
}

/// The layout of `data` when `(data, mask)` of the masked array `source` names can be
/// read directly as `declared` rows.
fn checked_layout(
    source: &str,
    data: &Bound<'_, PyUntypedArray>,
    mask: &Bound<'_, PyUntypedArray>,
    declared: Option<usize>,
) -> PyResult<DirectLayout> {
    if data.ndim() != 1 {
        return Err(column_rank_error());
    }
    let dtype = data.dtype();
    let layout = match MaskedLayout::from_dtype(&dtype)? {
        MaskedLayout::Direct(layout) => layout,
        MaskedLayout::Cells => return Err(direct_layout_error(source, &dtype)),
    };
    if mask.ndim() != 1 || NumpyKind::of_dtype(&mask.dtype()) != NumpyKind::Bool || mask.dtype().itemsize() != 1 {
        return Err(PyTypeError::new_err(MASK_NOT_BOOL));
    }
    let len = data.len();
    if mask.len() != len {
        return Err(PyValueError::new_err(format!(
            "missing mask has {} entries but the column has {len}",
            mask.len()
        )));
    }
    if let Some(rows) = declared {
        check_declared_rows(source, len, rows)?;
    }
    for array in [data, mask] {
        let last = isize::try_from(len.saturating_sub(1)).ok();
        if last.and_then(|last| last.checked_mul(array.strides()[0])).is_none() {
            return Err(PyValueError::new_err(format!("{source} stride exceeds the addressable range")));
        }
    }
    Ok(layout)
}

fn check_declared_rows(source: &str, len: usize, rows: usize) -> PyResult<()> {
    if len == rows {
        return Ok(());
    }
    Err(PyValueError::new_err(format!("{source} has {len} values but declares {rows} rows")))
}

/// The refusal of masked values of `dtype` that are not read directly at byte strides.
fn direct_layout_error(source: &str, dtype: &Bound<'_, PyArrayDescr>) -> PyErr {
    let name = dtype.str().map_or_else(|_| "an unknown dtype".to_owned(), |name| name.to_string());
    PyTypeError::new_err(format!("{source} values must have a fixed-width numeric, bool or datetime64 dtype, not {name}"))
}

/// The strided read behind [`MaskedPair::read`]; `unit` is a datetime layout's
/// `numpy.datetime_data`.
///
/// # Safety
/// `data` and `mask` are 1-D NumPy ndarrays of one length, `data` of `layout` and `mask`
/// of 1-byte bools, and no Python code runs while this function reads them.
unsafe fn read_direct(
    data: &Bound<'_, PyUntypedArray>,
    mask: &Bound<'_, PyUntypedArray>,
    layout: DirectLayout,
    unit: Option<(String, i64)>,
    dtype: DType,
    mode: FloatNaNMode,
    max_bytes: u64,
) -> PyResult<Column> {
    let len = data.len();
    let d_ptr = unsafe { (*data.as_array_ptr()).fields.data.cast::<u8>() };
    let d_stride = data.strides()[0];
    let m_ptr = unsafe { (*mask.as_array_ptr()).fields.data.cast::<u8>() };
    let m_stride = mask.strides()[0];
    let swapped = crate::numpy_input::is_other_byte_order(&data.dtype());
    let is_masked = |i: usize| -> bool {
        // SAFETY: `i < len`, and `m_ptr` + `i * m_stride` is a readable bool byte.
        unsafe { *m_ptr.offset(i as isize * m_stride) != 0 }
    };
    let budget = MemoryBudget::with_cap(Some(max_bytes));
    let bytes = |nullable| crate::pandas_buffers::fixed_bytes(dtype, len, nullable);
    budget.check_transient(len, bytes(false), "column values").map_err(pyerr)?;
    let instant = |i| read_u64(d_ptr, i, d_stride, swapped) as i64;
    let present = (0..len).map(|i| {
        if is_masked(i) {
            return false;
        }
        if matches!(layout, DirectLayout::Datetime) {
            return instant(i) != datetime::NAT;
        }
        if mode == FloatNaNMode::Preserve {
            return true;
        }
        match layout {
            DirectLayout::Float64 => !mode.is_na(f64::from_bits(read_u64(d_ptr, i, d_stride, swapped))),
            DirectLayout::Float32 => !mode.is_na(f32::from_bits(read_u32(d_ptr, i, d_stride, swapped))),
            DirectLayout::Float16 => !mode.is_na(f16_bits_to_f64(read_u16(d_ptr, i, d_stride, swapped))),
            _ => true,
        }
    });
    let validity = if present.clone().any(|valid| !valid) {
        budget.check_transient(len, bytes(true), "column values").map_err(pyerr)?;
        Validity::from_valid_iter(len, present).map_err(pyerr)?
    } else {
        Validity::dense()
    };
    let reserve = |n: usize| -> PyResult<Vec<i64>> {
        volas_core::reserve_rows(n, "NumPy values").map_err(pyerr)
    };

    match layout {
        DirectLayout::Float64 => {
            let mut out = volas_core::reserve_rows::<f64>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                out.push(if validity.is_valid(i) { f64::from_bits(read_u64(d_ptr, i, d_stride, swapped)) } else { 0.0 });
            }
            Column::f64_with(out, validity).map_err(pyerr)
        }
        DirectLayout::Float32 => {
            let mut out = volas_core::reserve_rows::<f32>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                out.push(if validity.is_valid(i) { f32::from_bits(read_u32(d_ptr, i, d_stride, swapped)) } else { 0.0 });
            }
            Column::f32_with(out, validity).map_err(pyerr)
        }
        DirectLayout::Float16 => {
            let mut out = volas_core::reserve_rows::<f64>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                out.push(if validity.is_valid(i) { f16_bits_to_f64(read_u16(d_ptr, i, d_stride, swapped)) } else { 0.0 });
            }
            Column::f64_with(out, validity).map_err(pyerr)
        }
        DirectLayout::Int64 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { read_u64(d_ptr, i, d_stride, swapped) as i64 });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Int32 => {
            let mut out = volas_core::reserve_rows::<i32>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { read_u32(d_ptr, i, d_stride, swapped) as i32 });
            }
            Column::from_i32_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Int16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u16(d_ptr, i, d_stride, swapped) as i16) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Int8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 byte (`i8`).
                out.push(if is_masked(i) { 0 } else { i64::from(unsafe { *d_ptr.offset(i as isize * d_stride) as i8 }) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt64 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                if is_masked(i) {
                    out.push(0);
                } else {
                    let v = read_u64(d_ptr, i, d_stride, swapped);
                    out.push(i64::try_from(v).map_err(|_| int64_overflow())?);
                }
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt32 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u32(d_ptr, i, d_stride, swapped)) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u16(d_ptr, i, d_stride, swapped)) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 byte (`u8`).
                out.push(if is_masked(i) { 0 } else { i64::from(unsafe { *d_ptr.offset(i as isize * d_stride) }) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Bool => {
            let mut out = volas_core::reserve_rows::<bool>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 raw bool byte (`!= 0` reads odd bytes safely).
                out.push(!is_masked(i) && unsafe { *d_ptr.offset(i as isize * d_stride) != 0 });
            }
            Column::from_bool_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Datetime => {
            let (unit, count) = unit.expect("a datetime layout is read with its unit");
            let native_ns = unit == "ns" && count == 1;
            let mut out = reserve(len)?;
            for i in 0..len {
                if !validity.is_valid(i) {
                    out.push(0);
                } else {
                    let raw = instant(i);
                    let ns = if native_ns { raw } else { datetime::datetime64_to_ns(raw, &unit, count).map_err(pyerr)? };
                    out.push(ns);
                }
            }
            Column::datetime_with(out, validity).map_err(pyerr)
        }
    }
}

#[inline]
fn read_u16(ptr: *const u8, i: usize, stride: isize, swapped: bool) -> u16 {
    let raw = unsafe { ptr.offset(i as isize * stride).cast::<u16>().read_unaligned() };
    if swapped { raw.swap_bytes() } else { raw }
}

#[inline]
fn read_u32(ptr: *const u8, i: usize, stride: isize, swapped: bool) -> u32 {
    let raw = unsafe { ptr.offset(i as isize * stride).cast::<u32>().read_unaligned() };
    if swapped { raw.swap_bytes() } else { raw }
}

#[inline]
fn read_u64(ptr: *const u8, i: usize, stride: isize, swapped: bool) -> u64 {
    let raw = unsafe { ptr.offset(i as isize * stride).cast::<u64>().read_unaligned() };
    if swapped { raw.swap_bytes() } else { raw }
}

/// Exact IEEE-754 binary16 → binary64 conversion (preserves signed zero, subnormals,
/// infinities, and quiet NaNs without going through Python scalars).
#[inline]
fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = u64::from(bits & 0x8000) << 48;
    let exp = u64::from((bits >> 10) & 0x1f);
    let frac = u64::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            return f64::from_bits(sign);
        }
        let shift = u64::from((frac as u16).leading_zeros() - 5);
        let e = 1023 - 14 - shift;
        let m = (frac << shift) & 0x03ff;
        f64::from_bits(sign | (e << 52) | (m << 42))
    } else if exp == 31 {
        let f64_frac = if frac == 0 { 0 } else { (frac << 42) | (1u64 << 51) };
        f64::from_bits(sign | (0x7ffu64 << 52) | f64_frac)
    } else {
        f64::from_bits(sign | ((exp + 1023 - 15) << 52) | (frac << 42))
    }
}
