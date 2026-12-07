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
    base_ndarray, binary_numpy_dtype_error, int64_overflow, ndarray_method, no_complex_dtype, no_timedelta_dtype,
    numpy_bools, numpy_ma, numpy_time_dtype, plain_ndarray_to_column, CoerceDepth,
};
use crate::frame_input::ColumnBudget;
use crate::pyerr;
use crate::sequence::LIST_SLOT;

/// Element layout of a 1-D masked array, classified once during inspection and consumed
/// identically by admission and materialization.
#[derive(Clone, Copy)]
pub(crate) enum MaskedLayout {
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
    Unsupported(NumpyKind),
    Fallback { itemsize: usize, is_text: bool },
}

impl MaskedLayout {
    pub(crate) fn from_dtype(dtype: &Bound<'_, PyArrayDescr>) -> Self {
        let itemsize = dtype.itemsize();
        match (NumpyKind::of_dtype(dtype), itemsize) {
            (NumpyKind::Float, 8) => Self::Float64,
            (NumpyKind::Float, 4) => Self::Float32,
            (NumpyKind::Float, 2) => Self::Float16,
            (NumpyKind::Signed, 8) => Self::Int64,
            (NumpyKind::Signed, 4) => Self::Int32,
            (NumpyKind::Signed, 2) => Self::Int16,
            (NumpyKind::Signed, 1) => Self::Int8,
            (NumpyKind::Unsigned, 8) => Self::UInt64,
            (NumpyKind::Unsigned, 4) => Self::UInt32,
            (NumpyKind::Unsigned, 2) => Self::UInt16,
            (NumpyKind::Unsigned, 1) => Self::UInt8,
            (NumpyKind::Bool, 1) => Self::Bool,
            (NumpyKind::Instant, 8) => Self::Datetime,
            (kind @ (NumpyKind::Complex | NumpyKind::Duration | NumpyKind::Binary), _) => Self::Unsupported(kind),
            (kind, _) => Self::Fallback { itemsize, is_text: kind == NumpyKind::Text },
        }
    }

    pub(crate) fn output_dtype(self) -> Option<DType> {
        match self {
            Self::Float64 | Self::Float16 => Some(DType::F64),
            Self::Float32 => Some(DType::F32),
            Self::Int32 => Some(DType::I32),
            Self::Int64
            | Self::Int16
            | Self::Int8
            | Self::UInt64
            | Self::UInt32
            | Self::UInt16
            | Self::UInt8 => Some(DType::I64),
            Self::Bool => Some(DType::Bool),
            Self::Datetime => Some(DType::Datetime),
            Self::Fallback { is_text: true, .. } => Some(DType::Utf8),
            Self::Unsupported(_) | Self::Fallback { is_text: false, .. } => None,
        }
    }

    /// Bytes retained by the materialized volas [`Column`].
    pub(crate) fn retained_bytes(self, len: usize) -> u128 {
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
            Self::Unsupported(_) => 0,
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
            Self::Unsupported(_) => 0,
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

/// Planned 1-D NumPy `MaskedArray` input, shared by `coerce` and `frame_input`.
pub(crate) struct MaskedArrayPlan<'py> {
    v: Bound<'py, PyAny>,
    ma: Bound<'py, PyModule>,
    len: usize,
    layout: MaskedLayout,
}

impl<'py> MaskedArrayPlan<'py> {
    pub(crate) fn inspect(v: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        let Some(ma) = numpy_ma(v)? else { return Ok(None) };
        let array = v.cast::<PyUntypedArray>()?;
        let layout = MaskedLayout::from_dtype(&array.dtype());
        Ok(Some(Self { v: v.clone(), ma, len: array.len(), layout }))
    }

    pub(crate) fn budget(&self) -> ColumnBudget {
        ColumnBudget {
            rows: self.len,
            peak: self.layout.peak_bytes(self.len, true),
            retained: self.layout.retained_bytes(self.len),
            dtype: self.layout.output_dtype(),
            borrowed: false,
        }
    }

    pub(crate) fn admit_single(&self) -> PyResult<()> {
        let peak = self.layout.peak_bytes(self.len, true);
        if peak > 0 {
            volas_core::admit_bytes(self.len, peak, "NumPy values").map_err(pyerr)?;
        }
        Ok(())
    }

    pub(crate) fn build(self, depth: CoerceDepth) -> PyResult<Column> {
        self.admit_single()?;
        match self.layout {
            MaskedLayout::Unsupported(NumpyKind::Complex) => Err(no_complex_dtype()),
            MaskedLayout::Unsupported(NumpyKind::Duration) => Err(no_timedelta_dtype()),
            MaskedLayout::Unsupported(_) => Err(binary_numpy_dtype_error("masked ")),
            MaskedLayout::Fallback { .. } => self.build_fallback(depth),
            layout => {
                let mask_any = self.ma.call_method1("getmaskarray", (&self.v,))?;
                let mask = mask_any
                    .cast::<PyUntypedArray>()
                    .map_err(|_| PyTypeError::new_err("a masked array's mask must be a 1-D bool array"))?;
                let data_any = base_ndarray(&self.v)?;
                let data = data_any.cast::<PyUntypedArray>()?;
                read_masked_arrays(data, mask, layout)
            }
        }
    }

    fn build_fallback(self, depth: CoerceDepth) -> PyResult<Column> {
        let py = self.v.py();
        let mask = self.ma.call_method1("getmaskarray", (&self.v,))?;
        let missing = numpy_bools(&mask)?
            .ok_or_else(|| PyTypeError::new_err("a masked array's mask must be a 1-D bool array"))?;
        Column::check_missing_mask(self.len, &missing).map_err(pyerr)?;
        let mut data = base_ndarray(&self.v)?;
        if missing.contains(&true) {
            data = ndarray_method(&data, "copy", &[], None)?;
            let dtype = data.cast::<PyUntypedArray>()?.dtype();
            let hole = match NumpyKind::of_dtype(&dtype) {
                NumpyKind::Object => py.None().into_bound(py),
                _ => py.import("numpy")?.call_method1("zeros", ((), dtype))?,
            };
            data.set_item(&mask, hole)?;
        }
        let col = plain_ndarray_to_column(data.cast::<PyUntypedArray>()?, depth.descend()?)?;
        drop(data);
        col.with_missing_mask(&missing).map_err(pyerr)
    }
}

/// Directly read a native fixed-width 1-D `(data, mask)` NumPy array pair into a volas
/// [`Column`] at byte strides, without `data.copy()` or a `Vec<bool>` mask buffer.
/// Shared by NumPy `MaskedArray` and pandas `BaseMaskedArray`.
pub(crate) fn read_masked_arrays(
    data: &Bound<'_, PyUntypedArray>,
    mask: &Bound<'_, PyUntypedArray>,
    layout: MaskedLayout,
) -> PyResult<Column> {
    if mask.ndim() != 1 || NumpyKind::of_dtype(&mask.dtype()) != NumpyKind::Bool || mask.dtype().itemsize() != 1 {
        return Err(PyTypeError::new_err("a masked array's mask must be a 1-D bool array"));
    }
    let len = data.len();
    if mask.len() != len {
        return Err(PyValueError::new_err(format!(
            "missing mask has {} entries but the column has {len}",
            mask.len()
        )));
    }
    // SAFETY: both `data` and `mask` are live 1-D NumPy ndarrays of length `len`, and
    // nothing runs Python or mutates either buffer while their elements are read.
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
        MaskedLayout::Float64 => {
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
        MaskedLayout::Float32 => {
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
        MaskedLayout::Float16 => {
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
        MaskedLayout::Int64 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { read_u64(d_ptr, i, d_stride, swapped) as i64 });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::Int32 => {
            let mut out = volas_core::reserve_rows::<i32>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { read_u32(d_ptr, i, d_stride, swapped) as i32 });
            }
            Column::from_i32_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::Int16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u16(d_ptr, i, d_stride, swapped) as i16) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::Int8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 byte (`i8`).
                out.push(if is_masked(i) { 0 } else { i64::from(unsafe { *d_ptr.offset(i as isize * d_stride) as i8 }) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::UInt64 => {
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
        MaskedLayout::UInt32 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u32(d_ptr, i, d_stride, swapped)) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::UInt16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) { 0 } else { i64::from(read_u16(d_ptr, i, d_stride, swapped)) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::UInt8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 byte (`u8`).
                out.push(if is_masked(i) { 0 } else { i64::from(unsafe { *d_ptr.offset(i as isize * d_stride) }) });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::Bool => {
            let mut out = volas_core::reserve_rows::<bool>(len, "NumPy values").map_err(pyerr)?;
            for i in 0..len {
                // SAFETY: `i < len`, element is 1 raw bool byte (`!= 0` reads odd bytes safely).
                out.push(!is_masked(i) && unsafe { *d_ptr.offset(i as isize * d_stride) != 0 });
            }
            Column::from_bool_buffer(Buffer::from_vec(out), validity()?).map_err(pyerr)
        }
        MaskedLayout::Datetime => {
            let (unit, count) = numpy_time_dtype(&data.dtype().into_any())?;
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
        MaskedLayout::Unsupported(_) | MaskedLayout::Fallback { .. } => {
            unreachable!("read_masked_arrays only handles direct fixed-width layouts") // LCOV_EXCL_LINE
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
