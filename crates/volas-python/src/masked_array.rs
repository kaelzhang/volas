//! Direct admission and strided reading for NumPy `MaskedArray` and pandas `BaseMaskedArray`.
//!
//! Native fixed-width layouts (`f64`, `f32`, `f16`, signed/unsigned integers, `bool`,
//! `datetime64`) are read directly at byte strides in Rust with masked positions written
//! as `NaN` / `NaT` / zero + validity bit — eliminating `data.copy()` and the second
//! buffer copy in `with_missing_mask`. Fallback dtypes (`object`, text, `longdouble`,
//! structured) charge their full temporary copy + conversion peak before allocating.

use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use volas_core::{datetime, Buffer, Column, DType, Validity};

use crate::array_like::NumpyKind;
use crate::coerce::{
    base_ndarray, column_rank_error, int64_overflow, ndarray_method, numpy_ma, numpy_time_dtype,
    plain_ndarray_to_column, CoerceDepth,
};
use crate::frame_input::{object_array_bytes, ColumnBudget, Layout, PlannedSource};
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
    Fallback { itemsize: usize },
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

/// The bytes a masked column of `len` cells of `dtype` retains: its values, and a
/// validity bitmap for a dtype without an in-band missing value.
fn masked_column_bytes(dtype: DType, len: usize) -> u128 {
    let n = len as u128;
    let valid = len.div_ceil(8) as u128;
    match dtype {
        DType::F64 | DType::Datetime => n.saturating_mul(8),
        DType::F32 => n.saturating_mul(4),
        DType::I64 => n.saturating_mul(8).saturating_add(valid),
        DType::I32 => n.saturating_mul(4).saturating_add(valid),
        DType::Bool => n.saturating_add(valid),
        DType::Utf8 => n.saturating_add(1).saturating_mul(8).saturating_add(valid),
    }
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
            ) => return Ok(Self::Fallback { itemsize }),
        };
        Ok(Self::Direct(direct))
    }

    /// Bytes retained by the materialized volas [`Column`] of `len` cells of NumPy
    /// dtype `(kind, itemsize)` ([`Materializes::numpy`]): a fixed-width Unicode
    /// array's text at most its item size a cell; values whose dtype their cells decide
    /// at a lower bound of a word each.
    pub(crate) fn retained_bytes(self, (kind, itemsize): (NumpyKind, usize), len: usize) -> u128 {
        let valid = len.div_ceil(8) as u128;
        match Materializes::numpy(kind, itemsize) {
            Materializes::To(DType::Utf8) => {
                Materializes::To(DType::Utf8).retained_bytes((kind, itemsize), len).saturating_add(valid)
            }
            Materializes::To(dtype) => masked_column_bytes(dtype, len),
            Materializes::Undecided | Materializes::Refused(_) => (len as u128).saturating_mul(8),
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
            Self::Fallback { itemsize, .. } => {
                // getmaskarray (n) + missing Vec<bool> (n) + data.copy() (itemsize*n)
                // + tolist()/listed() (LIST_SLOT*n) + output column (retained).
                let copy_and_list = n.saturating_mul(
                    1u128
                        .saturating_add(itemsize as u128)
                        .saturating_add(LIST_SLOT as u128),
                );
                mask.saturating_add(copy_and_list).saturating_add(retained)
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
    /// Plan a NumPy masked array: an `object` array's cells (masked ones too) are read in
    /// place and the column priced at their text when they build a string column; a
    /// `<U` array's item size bounds its text.
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        let Some(ma) = numpy_ma(v)? else { return Ok(None) };
        let array = v.cast::<PyUntypedArray>()?;
        let dtype = array.dtype();
        let layout = MaskedLayout::from_dtype(&dtype)?;
        let numpy_layout = (NumpyKind::of_dtype(&dtype), dtype.itemsize());
        let rows = array.len();
        let layout_bytes = layout.retained_bytes(numpy_layout, rows);
        // the column is priced at its layout's bytes, or the text its cells hold
        let text = match numpy_layout.0 {
            // a masked cell is built missing: the column then has a validity bitmap
            NumpyKind::Object => {
                let validity = (rows.div_ceil(64) as u128) * 8;
                let price = object_array_bytes(array)?;
                price.read.then(|| price.bytes.saturating_add(validity).max(layout_bytes))
            }
            // fixed-width text: its item size bounds a cell's text
            NumpyKind::FixedText => Some(layout_bytes),
            // a `StringDType` array's text is priced as it is read; fixed-width values
            // are priced by their layout
            NumpyKind::VarText
            | NumpyKind::Bool
            | NumpyKind::Signed
            | NumpyKind::Unsigned
            | NumpyKind::Float
            | NumpyKind::Complex
            | NumpyKind::Instant
            | NumpyKind::Duration
            | NumpyKind::Bytes
            | NumpyKind::Void
            | NumpyKind::Other => None,
        };
        let retained = text.unwrap_or(layout_bytes);
        // the peak building it holds, its priced bytes among them
        let peak = layout.peak_bytes(numpy_layout, rows, true).saturating_add(retained - layout_bytes);
        let materializes = Materializes::numpy(numpy_layout.0, numpy_layout.1);
        let budget = ColumnBudget::owned(rows, peak, retained, materializes);
        let contract = PlannedSource::of_array(NUMPY_MASKED, array, budget);
        let contract = match text {
            Some(text) => contract.with_text(text),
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
        match self.layout {
            MaskedLayout::Fallback { .. } => self.build_fallback(depth, max_bytes),
            MaskedLayout::Direct(_) => {
                let mask = self
                    .ma
                    .call_method1("getmaskarray", (&self.v,))?
                    .cast_into::<PyUntypedArray>()
                    .map_err(|_| PyTypeError::new_err(MASK_NOT_BOOL))?;
                let data = base_ndarray(self.v.as_any())?.cast_into::<PyUntypedArray>()?;
                MaskedPair::admit(NUMPY_MASKED, data, mask, &self.contract)?.read()
            }
        }
    }

    fn build_fallback(self, depth: CoerceDepth, max_bytes: u64) -> PyResult<Column> {
        let py = self.v.py();
        let mask = self.ma.call_method1("getmaskarray", (&self.v,))?;
        let missing = numpy_bools(&mask)?
            .ok_or_else(|| PyTypeError::new_err(MASK_NOT_BOOL))?;
        Column::check_missing_mask(self.contract.rows(), &missing).map_err(pyerr)?;
        let mut data = base_ndarray(self.v.as_any())?;
        self.contract.check_array(data.cast()?)?;
        if missing.contains(&true) {
            data = ndarray_method(&data, "copy", &[], None)?;
            let dtype = data.cast::<PyUntypedArray>()?.dtype();
            let hole = if NumpyKind::of_dtype(&dtype) == NumpyKind::Object {
                py.None().into_bound(py)
            } else {
                py.import("numpy")?.call_method1("zeros", ((), dtype))?
            };
            data.set_item(&mask, hole)?;
        }
        let planned = self.contract.within(max_bytes);
        let col = plain_ndarray_to_column(data.cast::<PyUntypedArray>()?, depth.descend()?, Some(&planned))?;
        drop(data);
        col.with_missing_mask(&missing).map_err(pyerr)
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
    pub(crate) fn read(&self) -> PyResult<Column> {
        let unit = match self.layout {
            DirectLayout::Datetime => Some(numpy_time_dtype(&self.data.dtype().into_any())?),
            _ => None,
        };
        self.check()?;
        // SAFETY: `check` just verified that `data` and `mask` are live 1-D NumPy ndarrays
        // of `self.len()` elements of `self.layout` (the layout the admitted extent's
        // dtype maps to) and of 1-byte bools, and nothing below runs Python or mutates
        // either buffer while their elements are read.
        unsafe { read_direct(&self.data, &self.mask, self.layout, unit) }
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
        MaskedLayout::Fallback { .. } => return Err(direct_layout_error(source, &dtype)),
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
    let validity = || -> PyResult<Validity> {
        Validity::from_valid_iter(len, (0..len).map(|i| !is_masked(i))).map_err(pyerr)
    };
    let reserve = |n: usize| -> PyResult<Vec<i64>> {
        volas_core::reserve_rows(n, "NumPy values").map_err(pyerr)
    };

    match layout {
        DirectLayout::Float64 => {
            let mut out = volas_core::reserve_rows::<f64>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                if is_masked(i) {
                    out.push(f64::NAN);
                } else {
                    let bits = read_u64(d_ptr, i, d_stride, swapped);
                    out.push(f64::from_bits(bits));
                }
            }
            Ok(Column::f64(out))
        }
        DirectLayout::Float32 => {
            let mut out = volas_core::reserve_rows::<f32>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                if is_masked(i) {
                    out.push(f32::NAN);
                } else {
                    let bits = read_u32(d_ptr, i, d_stride, swapped);
                    out.push(f32::from_bits(bits));
                }
            }
            Ok(Column::f32(out))
        }
        DirectLayout::Float16 => {
            let mut out = volas_core::reserve_rows::<f64>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                if is_masked(i) {
                    out.push(f64::NAN);
                } else {
                    let bits = read_u16(d_ptr, i, d_stride, swapped);
                    out.push(f16_bits_to_f64(bits));
                }
            }
            Ok(Column::f64(out))
        }
        DirectLayout::Int64 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { read_u64(d_ptr, i, d_stride, swapped) as i64 });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::Int32 => {
            let mut out = volas_core::reserve_rows::<i32>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { read_u32(d_ptr, i, d_stride, swapped) as i32 });
            }
            Column::from_i32_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::Int16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u16(d_ptr, i, d_stride, swapped) as i16) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::Int8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 byte (`i8`).
                out.push(if is_masked(i) { 0 } else { i64::from(unsafe { *d_ptr.offset(i as isize * d_stride) as i8 }) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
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
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::UInt32 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u32(d_ptr, i, d_stride, swapped)) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::UInt16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u16(d_ptr, i, d_stride, swapped)) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::UInt8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 byte (`u8`).
                out.push(if is_masked(i) { 0 } else { i64::from(unsafe { *d_ptr.offset(i as isize * d_stride) }) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::Bool => {
            let mut out = volas_core::reserve_rows::<bool>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 raw bool byte (`!= 0` reads odd bytes safely).
                out.push(!is_masked(i) && unsafe { *d_ptr.offset(i as isize * d_stride) != 0 });
            }
            Column::from_bool_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        DirectLayout::Datetime => {
            let (unit, count) = unit.expect("a datetime layout is read with its unit");
            let native_ns = unit == "ns" && count == 1;
            let mut out = reserve(len)?;
            for i in 0..len {
                if is_masked(i) {
                    out.push(datetime::NAT);
                } else {
                    let raw = read_u64(d_ptr, i, d_stride, swapped) as i64;
                    let ns = if raw == datetime::NAT || native_ns {
                        raw
                    } else {
                        datetime::datetime64_to_ns(raw, &unit, count).map_err(pyerr)?
                    };
                    out.push(ns);
                }
            }
            Ok(Column::datetime(out))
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
