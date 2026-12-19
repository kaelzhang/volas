use super::*;

/// The strided read behind [`MaskedPair::read`]; `unit` is a datetime layout's
/// `numpy.datetime_data`.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_direct(
    source: &str,
    data: &Bound<'_, PyUntypedArray>,
    mask: &Bound<'_, PyUntypedArray>,
    layout: DirectLayout,
    unit: Option<(String, i64)>,
    dtype: DType,
    mode: FloatNaNMode,
    budget: &MemoryBudget,
) -> PyResult<Column> {
    let d_reader = DirectReader::open(data, layout, source)?;
    let m_reader = NumpyInput::<u8>::from_untyped(mask, source)?;
    let len = d_reader.len();
    if m_reader.len() != len {
        return Err(crate::errors::val_err(format!(
            "missing mask has {} entries but the column has {len}",
            m_reader.len()
        )));
    }
    let is_masked = |i: usize| -> bool { m_reader.get(i) != 0 };
    let bytes = |nullable| fixed_bytes(dtype, len, nullable);
    let mut _guard = crate::frame_budget::reserve_shared(budget, len, bytes(false), "column values")?;
    let instant = |i| d_reader.read_u64(i) as i64;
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
            DirectLayout::Float64 => !mode.is_na(f64::from_bits(d_reader.read_u64(i))),
            DirectLayout::Float32 => !mode.is_na(f32::from_bits(d_reader.read_u32(i))),
            DirectLayout::Float16 => {
                !mode.is_na(volas_core::numeric::f16_bits_to_f64(d_reader.read_u16(i)))
            }
            _ => true,
        }
    });
    let validity = if present.clone().any(|valid| !valid) {
        drop(_guard);
        _guard = crate::frame_budget::reserve_shared(budget, len, bytes(true), "column values")?;
        Validity::from_valid_iter(len, present).map_err(pyerr)?
    } else {
        Validity::dense()
    };
    fn reserve_vec<T>(n: usize) -> PyResult<Vec<T>> {
        let mut out = Vec::new();
        crate::errors::reserve_exact_vec(&mut out, n, "NumPy values")?;
        Ok(out)
    }
    let reserve = reserve_vec::<i64>;

    match layout {
        DirectLayout::Float64 => {
            let mut out = reserve_vec::<f64>(len)?;
            for i in 0..len {
                out.push(if validity.is_valid(i) {
                    f64::from_bits(d_reader.read_u64(i))
                } else {
                    0.0
                });
            }
            Column::f64_with(out, validity).map_err(pyerr)
        }
        DirectLayout::Float32 => {
            let mut out = reserve_vec::<f32>(len)?;
            for i in 0..len {
                out.push(if validity.is_valid(i) {
                    f32::from_bits(d_reader.read_u32(i))
                } else {
                    0.0
                });
            }
            Column::f32_with(out, validity).map_err(pyerr)
        }
        DirectLayout::Float16 => {
            let mut out = reserve_vec::<f64>(len)?;
            for i in 0..len {
                out.push(if validity.is_valid(i) {
                    volas_core::numeric::f16_bits_to_f64(d_reader.read_u16(i))
                } else {
                    0.0
                });
            }
            Column::f64_with(out, validity).map_err(pyerr)
        }
        DirectLayout::Int64 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    d_reader.read_u64(i) as i64
                });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Int32 => {
            let mut out = reserve_vec::<i32>(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    d_reader.read_u32(i) as i32
                });
            }
            Column::from_i32_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Int16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u16(i) as i16)
                });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Int8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u8(i) as i8)
                });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt64 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                if is_masked(i) {
                    out.push(0);
                } else {
                    let v = d_reader.read_u64(i);
                    out.push(i64::try_from(v).map_err(|_| int64_overflow())?);
                }
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt32 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u32(i))
                });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt16 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u16(i))
                });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::UInt8 => {
            let mut out = reserve(len)?;
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u8(i))
                });
            }
            Column::from_i64_buffer(Buffer::from_vec(out), validity).map_err(pyerr)
        }
        DirectLayout::Bool => {
            let mut out = reserve_vec::<bool>(len)?;
            for i in 0..len {
                out.push(!is_masked(i) && d_reader.read_u8(i) != 0);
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
                    let ns = if native_ns {
                        raw
                    } else {
                        datetime::datetime64_to_ns(raw, &unit, count).map_err(pyerr)?
                    };
                    out.push(ns);
                }
            }
            Column::datetime_with(out, validity).map_err(pyerr)
        }
    }
}
