//! Direct admission and strided reading for NumPy `MaskedArray` and pandas `BaseMaskedArray`.
//!
//! Native fixed-width layouts (`f64`, `f32`, `f16`, signed/unsigned integers, `bool`,
//! `datetime64`) are read directly at byte strides in Rust with masked positions written
//! as `NaN` / `NaT` / zero + validity bit — eliminating `data.copy()` and the second
//! buffer copy in `with_missing_mask`. Fallback dtypes (`object`, text, `longdouble`,
//! structured) charge their full temporary copy + conversion peak before allocating.

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use volas_core::{datetime, Buffer, Column, DType, Validity};

use crate::coerce::{
    base_ndarray, binary_numpy_dtype_error, column_rank_error, int64_overflow, ndarray_method, no_complex_dtype,
    no_timedelta_dtype, numpy_bools, numpy_ma, numpy_time_dtype, plain_ndarray_to_column, CoerceDepth,
};
use crate::frame_input::{object_array_bytes, ColumnBudget, Extent, PlannedSource};
use crate::pyerr;
use crate::sequence::LIST_SLOT;

/// Element layout of a 1-D masked array, classified once during inspection and consumed
/// identically by admission and materialization.
#[derive(Clone, Copy)]
pub(crate) enum MaskedLayout {
    Direct(DirectLayout),
    Fallback { itemsize: usize, is_text: bool },
}

/// A fixed-width element layout [`MaskedPair::read`] reads directly at byte strides.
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

impl DirectLayout {
    fn output_dtype(self) -> DType {
        match self {
            Self::Float64 | Self::Float16 => DType::F64,
            Self::Float32 => DType::F32,
            Self::Int32 => DType::I32,
            Self::Int64
            | Self::Int16
            | Self::Int8
            | Self::UInt64
            | Self::UInt32
            | Self::UInt16
            | Self::UInt8 => DType::I64,
            Self::Bool => DType::Bool,
            Self::Datetime => DType::Datetime,
        }
    }

    fn retained_bytes(self, len: usize) -> u128 {
        let n = len as u128;
        let valid = len.div_ceil(8) as u128;
        match self {
            Self::Float64 | Self::Float16 | Self::Datetime => n.saturating_mul(8),
            Self::Float32 => n.saturating_mul(4),
            Self::Int64
            | Self::Int16
            | Self::Int8
            | Self::UInt64
            | Self::UInt32
            | Self::UInt16
            | Self::UInt8 => n.saturating_mul(8).saturating_add(valid),
            Self::Int32 => n.saturating_mul(4).saturating_add(valid),
            Self::Bool => n.saturating_add(valid),
        }
    }
}

impl MaskedLayout {
    /// The layout of values of NumPy dtype `(kind, itemsize)`; an element kind volas
    /// has no dtype for is refused.
    pub(crate) fn from_dtype(kind: u8, itemsize: usize) -> PyResult<Self> {
        let direct = match (kind, itemsize) {
            (b'f', 8) => DirectLayout::Float64,
            (b'f', 4) => DirectLayout::Float32,
            (b'f', 2) => DirectLayout::Float16,
            (b'i', 8) => DirectLayout::Int64,
            (b'i', 4) => DirectLayout::Int32,
            (b'i', 2) => DirectLayout::Int16,
            (b'i', 1) => DirectLayout::Int8,
            (b'u', 8) => DirectLayout::UInt64,
            (b'u', 4) => DirectLayout::UInt32,
            (b'u', 2) => DirectLayout::UInt16,
            (b'u', 1) => DirectLayout::UInt8,
            (b'b', 1) => DirectLayout::Bool,
            (b'M', 8) => DirectLayout::Datetime,
            (b'c' | b'm' | b'S' | b'V', _) => return Err(unsupported_kind_error(kind)),
            _ => return Ok(Self::Fallback { itemsize, is_text: matches!(kind, b'U' | b'T') }),
        };
        Ok(Self::Direct(direct))
    }

    pub(crate) fn output_dtype(self) -> Option<DType> {
        match self {
            Self::Direct(direct) => Some(direct.output_dtype()),
            Self::Fallback { is_text: true, .. } => Some(DType::Utf8),
            Self::Fallback { is_text: false, .. } => None,
        }
    }

    /// Bytes retained by the materialized volas [`Column`].
    pub(crate) fn retained_bytes(self, len: usize) -> u128 {
        let n = len as u128;
        let valid = len.div_ceil(8) as u128;
        match self {
            Self::Direct(direct) => direct.retained_bytes(len),
            Self::Fallback { itemsize, is_text: true } => n
                .saturating_add(1)
                .saturating_mul(8)
                .saturating_add(n.saturating_mul(itemsize as u128))
                .saturating_add(valid),
            Self::Fallback { is_text: false, .. } => n.saturating_mul(8),
        }
    }

    /// Peak simultaneous bytes held during materialization. `mask_alloc` is `true` for
    /// NumPy `MaskedArray` (`getmaskarray` may allocate a 1-byte/cell bool array) and
    /// `false` for pandas `BaseMaskedArray` (whose `_data` and `_mask` already exist).
    pub(crate) fn peak_bytes(self, len: usize, mask_alloc: bool) -> u128 {
        let n = len as u128;
        let mask = if mask_alloc { n } else { 0 };
        let retained = self.retained_bytes(len);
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
            _ => mask.saturating_add(retained),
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
    extent: Extent,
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
        let layout = MaskedLayout::from_dtype(dtype.kind(), dtype.itemsize())?;
        let mut extent = Extent::of_array(array);
        let retained = layout.retained_bytes(extent.row_count());
        match dtype.kind() {
            // a masked cell is built missing: the column then has a validity bitmap
            b'O' => {
                let validity = (extent.row_count().div_ceil(64) as u128) * 8;
                let price = object_array_bytes(array)?;
                if price.read {
                    extent = extent.with_text(price.bytes.saturating_add(validity).max(retained));
                }
            }
            b'U' => extent = extent.with_text(retained),
            _ => {}
        }
        Ok(Some(Self { v: array.clone(), ma, extent, layout }))
    }

    /// The bytes the column is priced at: its layout's, or the text its cells hold.
    fn retained(&self) -> u128 {
        let layout = self.layout.retained_bytes(self.extent.row_count());
        self.extent.text().map_or(layout, |text| text.max(layout))
    }

    /// The peak bytes building the column holds, its priced bytes among them.
    fn peak(&self) -> u128 {
        let layout = self.layout.retained_bytes(self.extent.row_count());
        self.layout.peak_bytes(self.extent.row_count(), true).saturating_add(self.retained() - layout)
    }

    /// Refuse the array once it is no longer 1-D of the planned length and layout.
    pub(crate) fn check_source(&self) -> PyResult<()> {
        self.extent.check_array(NUMPY_MASKED, &self.v)
    }

    pub(crate) fn budget(&self) -> ColumnBudget {
        ColumnBudget {
            rows: self.extent.row_count(),
            peak: self.peak(),
            retained: self.retained(),
            dtype: self.layout.output_dtype(),
            borrowed: false,
        }
    }

    pub(crate) fn admit_single(&self) -> PyResult<()> {
        let peak = self.peak();
        if peak > 0 {
            volas_core::admit_bytes(self.extent.row_count(), peak, "NumPy values").map_err(pyerr)?;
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
                MaskedPair::admit(NUMPY_MASKED, data, mask, self.extent)?.read()
            }
        }
    }

    fn build_fallback(self, depth: CoerceDepth, max_bytes: u64) -> PyResult<Column> {
        let py = self.v.py();
        let mask = self.ma.call_method1("getmaskarray", (&self.v,))?;
        let missing = numpy_bools(&mask)?
            .ok_or_else(|| PyTypeError::new_err(MASK_NOT_BOOL))?;
        Column::check_missing_mask(self.extent.row_count(), &missing).map_err(pyerr)?;
        let mut data = base_ndarray(self.v.as_any())?;
        self.extent.check_array(NUMPY_MASKED, data.cast()?)?;
        if missing.contains(&true) {
            data = ndarray_method(&data, "copy", &[], None)?;
            let dtype = data.cast::<PyUntypedArray>()?.dtype();
            let hole = match dtype.kind() {
                b'O' => py.None().into_bound(py),
                _ => py.import("numpy")?.call_method1("zeros", ((), dtype))?,
            };
            data.set_item(&mask, hole)?;
        }
        let planned = Some(PlannedSource::new(NUMPY_MASKED, self.extent, max_bytes));
        let col = plain_ndarray_to_column(data.cast::<PyUntypedArray>()?, depth.descend()?, planned)?;
        drop(data);
        col.with_missing_mask(&missing).map_err(pyerr)
    }
}

const MASK_NOT_BOOL: &str = "a masked array's mask must be a 1-D bool array";

/// The refusal for a masked array whose element kind volas has no dtype for.
fn unsupported_kind_error(kind: u8) -> PyErr {
    match kind {
        b'c' => no_complex_dtype(),
        b'm' => no_timedelta_dtype(),
        _ => binary_numpy_dtype_error("masked "),
    }
}

/// A `(values, missing)` NumPy array pair admitted for a direct read: both 1-D, of one
/// length, the missing flags `bool`, the values of a [`DirectLayout`]. Shared by NumPy
/// `MaskedArray` and pandas `BaseMaskedArray` (whose `_data` / `_mask` are plain,
/// writable attributes), so no element is read before every check has passed.
pub(crate) struct MaskedPair<'py> {
    source: &'static str,
    data: Bound<'py, PyUntypedArray>,
    mask: Bound<'py, PyUntypedArray>,
    layout: DirectLayout,
    extent: Extent,
}

impl<'py> MaskedPair<'py> {
    /// Admit `data` and `mask` of the masked array `source` names in a refusal, whose
    /// owner priced them at the `planned` extent — the rows and value layout, which
    /// must still hold (a `ValueError` otherwise) — before [`MaskedPair::admit_declared`].
    pub(crate) fn admit(
        source: &'static str,
        data: Bound<'py, PyUntypedArray>,
        mask: Bound<'py, PyUntypedArray>,
        planned: Extent,
    ) -> PyResult<Self> {
        planned.check_array(source, &data)?;
        Self::admit_declared(source, data, mask, Some(planned.row_count()))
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
        let extent = Extent::of_array(&data);
        Ok(Self { source, data, mask, layout, extent })
    }

    pub(crate) fn len(&self) -> usize {
        self.extent.row_count()
    }

    pub(crate) fn output_dtype(&self) -> DType {
        self.layout.output_dtype()
    }

    /// Bytes retained by the materialized volas [`Column`].
    pub(crate) fn retained_bytes(&self) -> u128 {
        self.layout.retained_bytes(self.len())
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
        self.extent.check_array(self.source, &self.data)?;
        checked_layout(self.source, &self.data, &self.mask, Some(self.len())).map(drop)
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
    let layout = match MaskedLayout::from_dtype(dtype.kind(), dtype.itemsize())? {
        MaskedLayout::Direct(layout) => layout,
        MaskedLayout::Fallback { .. } => {
            return Err(PyTypeError::new_err(format!(
                "{source} values must have a fixed-width numeric, bool or datetime64 dtype, not {}",
                dtype.str()?
            )));
        }
    };
    if mask.ndim() != 1 || mask.dtype().kind() != b'b' || mask.dtype().itemsize() != 1 {
        return Err(PyTypeError::new_err(MASK_NOT_BOOL));
    }
    let len = data.len();
    if mask.len() != len {
        return Err(PyValueError::new_err(format!(
            "missing mask has {} entries but the column has {len}",
            mask.len()
        )));
    }
    if let Some(rows) = declared.filter(|&rows| rows != len) {
        return Err(PyValueError::new_err(format!("{source} has {len} values but declares {rows} rows")));
    }
    Ok(layout)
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
    let other_order = if cfg!(target_endian = "little") { b'>' } else { b'<' };
    let swapped = data.dtype().byteorder() == other_order;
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
