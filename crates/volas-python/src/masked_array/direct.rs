use super::*;

fn shrink_back(res: &mut MemoryReservation, before_logical: u64) {
    let cur = res.logical_bytes();
    if cur > before_logical {
        res.shrink(cur - before_logical);
    }
}

fn finish_vec_carved<T: volas_core::Element>(
    out: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> PyResult<Buffer<T>> {
    let bytes = (out.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, role)
        .map_err(pyerr)?;
    Buffer::try_from_vec_with_reservation(out, carved).map_err(pyerr)
}

fn finish_validity_words(
    words: Option<Vec<u64>>,
    rows: usize,
    res: &mut MemoryReservation,
) -> PyResult<Validity> {
    let Some(words) = words else {
        return Ok(Validity::dense());
    };
    let bytes = (words.capacity() as u128).saturating_mul(8);
    let carved = res
        .carve_retained(bytes.min(u64::MAX as u128) as u64, "validity words")
        .map_err(pyerr)?;
    Validity::from_words_funded(words, rows, carved).map_err(pyerr)
}

/// The strided read behind [`MaskedPair::read`]; `unit` is a datetime layout's
/// `numpy.datetime_data`. Allocates both value and validity buffers on `res` before
/// carving either hold so no rounding slack is trapped on an early buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_direct(
    source: &str,
    data: &Bound<'_, PyUntypedArray>,
    mask: &Bound<'_, PyUntypedArray>,
    layout: DirectLayout,
    unit: Option<(String, i64)>,
    _dtype: DType,
    mode: FloatNaNMode,
    res: &mut MemoryReservation,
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
    let instant = |i| d_reader.read_u64(i) as i64;
    let is_present = |i: usize| -> bool {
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
    };
    let has_missing = (0..len).any(|i| !is_present(i));
    let before = res.logical_bytes();
    let mut words = if has_missing && len > 0 {
        let wc = len.div_ceil(64);
        let mut w = try_alloc_exact_vec::<u64>(wc, res, "validity words").map_err(pyerr)?;
        w.resize(wc, 0);
        for i in 0..len {
            if is_present(i) {
                w[i / 64] |= 1u64 << (i % 64);
            }
        }
        Some(w)
    } else {
        None
    };

    macro_rules! alloc_out {
        ($ty:ty) => {
            match try_alloc_exact_vec::<$ty>(len, res, "column values") {
                Ok(v) => v,
                Err(err) => {
                    drop(words);
                    shrink_back(res, before);
                    return Err(pyerr(err));
                }
            }
        };
    }

    let valid_at = |words: &Option<Vec<u64>>, i: usize| -> bool {
        match words {
            Some(w) => (w[i / 64] & (1u64 << (i % 64))) != 0,
            None => true,
        }
    };

    match layout {
        DirectLayout::Float64 => {
            let mut out = alloc_out!(f64);
            for i in 0..len {
                out.push(if valid_at(&words, i) {
                    f64::from_bits(d_reader.read_u64(i))
                } else {
                    0.0
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_f64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Float32 => {
            let mut out = alloc_out!(f32);
            for i in 0..len {
                out.push(if valid_at(&words, i) {
                    f32::from_bits(d_reader.read_u32(i))
                } else {
                    0.0
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_f32_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Float16 => {
            let mut out = alloc_out!(f64);
            for i in 0..len {
                out.push(if valid_at(&words, i) {
                    volas_core::numeric::f16_bits_to_f64(d_reader.read_u16(i))
                } else {
                    0.0
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_f64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Int64 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    d_reader.read_u64(i) as i64
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Int32 => {
            let mut out = alloc_out!(i32);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    d_reader.read_u32(i) as i32
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i32_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Int16 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u16(i) as i16)
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Int8 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u8(i) as i8)
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::UInt64 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                if is_masked(i) {
                    out.push(0);
                } else {
                    let v = d_reader.read_u64(i);
                    match i64::try_from(v) {
                        Ok(x) => out.push(x),
                        Err(_) => {
                            drop(out);
                            drop(words);
                            shrink_back(res, before);
                            return Err(int64_overflow());
                        }
                    }
                }
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::UInt32 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u32(i))
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::UInt16 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u16(i))
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::UInt8 => {
            let mut out = alloc_out!(i64);
            for i in 0..len {
                out.push(if is_masked(i) {
                    0
                } else {
                    i64::from(d_reader.read_u8(i))
                });
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_i64_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Bool => {
            let mut out = alloc_out!(bool);
            for i in 0..len {
                out.push(!is_masked(i) && d_reader.read_u8(i) != 0);
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_bool_buffer(buf, validity).map_err(pyerr)
        }
        DirectLayout::Datetime => {
            let (unit, count) = unit.expect("a datetime layout is read with its unit");
            let native_ns = unit == "ns" && count == 1;
            let mut out = alloc_out!(i64);
            for i in 0..len {
                if !valid_at(&words, i) {
                    out.push(0);
                } else {
                    let raw = instant(i);
                    let ns = if native_ns {
                        raw
                    } else {
                        match datetime::datetime64_to_ns(raw, &unit, count) {
                            Ok(v) => v,
                            Err(err) => {
                                drop(out);
                                drop(words);
                                shrink_back(res, before);
                                return Err(pyerr(err));
                            }
                        }
                    };
                    out.push(ns);
                }
            }
            let validity = finish_validity_words(words.take(), len, res)?;
            let buf = finish_vec_carved(out, res, "column values")?;
            Column::from_datetime_buffer(buf, validity).map_err(pyerr)
        }
    }
}
