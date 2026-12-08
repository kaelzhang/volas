//! Exact single-allocation multi-segment lossless joins for lead history and
//! `Column::join_lossless`.

use std::ops::Range;

use crate::materialization::{AdmittedPlan, BufferKind, PlanSlot, ValiditySpec};

use super::*;

/// One contiguous segment contributing rows to a lossless columnar join.
#[derive(Clone)]
pub(crate) enum ColumnSegment<'a> {
    /// Rows `range` from an existing column.
    Slice(&'a Column, Range<usize>),
    /// `len` all-missing rows (no source column held for this range).
    Missing(usize),
}

impl ColumnSegment<'_> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            ColumnSegment::Slice(_, r) => r.end - r.start,
            ColumnSegment::Missing(n) => *n,
        }
    }
}

/// Planned dtype and exact buffer specification for joining a sequence of segments.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JoinSegmentPlan {
    pub(crate) dtype: DType,
    pub(crate) total_len: usize,
    pub(crate) has_nulls: bool,
    pub(crate) str_payload: u128,
}

impl JoinSegmentPlan {
    /// Exact [`BufferKind`] for materializing this joined column in one exact allocation.
    #[inline]
    pub(crate) fn buffer_kind(&self) -> BufferKind {
        let validity = if self.has_nulls {
            ValiditySpec::Bitmap { rows: self.total_len }
        } else {
            ValiditySpec::None
        };
        if self.dtype == DType::Utf8 {
            BufferKind::StrColumn {
                rows: self.total_len,
                spare_rows: 0,
                payload_bytes: self.str_payload,
                spare_bytes: 0,
                validity,
            }
        } else {
            BufferKind::FixedColumn {
                dtype: self.dtype,
                rows: self.total_len,
                spare: 0,
                validity,
            }
        }
    }
}

impl Column {
    /// Validate lossless common dtype (and exact `I64 -> F64` representability)
    /// across `segments` and return their exact single-allocation buffer plan.
    pub(crate) fn plan_join_segments(
        segments: &[ColumnSegment<'_>],
        fallback_dtype: DType,
    ) -> Result<JoinSegmentPlan> {
        let mut common: Option<DType> = None;
        let mut total_len = 0usize;
        for seg in segments {
            total_len = total_len.saturating_add(seg.len());
            if let ColumnSegment::Slice(col, _) = seg {
                common = Some(match common {
                    None => col.dtype(),
                    Some(prev) => Column::history_join_dtype(prev, col.dtype())?,
                });
            }
        }
        let dtype = common.unwrap_or(fallback_dtype);
        if dtype == DType::F64 {
            for seg in segments {
                if let ColumnSegment::Slice(col, r) = seg {
                    if let Some(value) = col.inexact_i64_for_float(r.start, r.end) {
                        return Err(VolasError::DType(format!(
                            "{value} is not exactly representable as F64"
                        )));
                    }
                }
            }
        }
        let mut has_nulls = false;
        let mut str_payload = 0u128;
        for seg in segments {
            match seg {
                ColumnSegment::Missing(n) => {
                    if *n > 0 {
                        has_nulls = true;
                    }
                }
                ColumnSegment::Slice(col, r) => {
                    if !r.is_empty() && col.has_missing() {
                        has_nulls = true;
                    }
                    if let ColumnData::Str(buf, valid) = &col.data {
                        let bytes = if valid.has_nulls() {
                            r.clone().filter(|&i| valid.is_valid_in_bounds(i)).map(|i| buf.get(i).len() as u128).sum()
                        } else {
                            buf.slice_payload_bytes(r.start, r.end)
                        };
                        str_payload = str_payload.saturating_add(bytes);
                    }
                }
            }
        }
        Ok(JoinSegmentPlan {
            dtype,
            total_len,
            has_nulls: has_nulls && total_len > 0,
            str_payload,
        })
    }

    /// Materialize `segments` into one exact-capacity column redeemed from `admitted`.
    pub(crate) fn join_segments_admitted(
        segments: &[ColumnSegment<'_>],
        plan: JoinSegmentPlan,
        admitted: &mut AdmittedPlan,
        slot: PlanSlot,
    ) -> Result<Column> {
        let n = plan.total_len;
        let build_validity = |admitted: &mut AdmittedPlan| -> Result<Validity> {
            if !plan.has_nulls {
                return Ok(Validity::dense());
            }
            admitted.alloc_validity_from_iter(
                slot,
                n,
                segments.iter().flat_map(|seg| match seg {
                    ColumnSegment::Missing(k) => either_iter(0..*k, false, None),
                    ColumnSegment::Slice(col, r) => either_iter(r.clone(), true, Some(*col)),
                }),
            )
        };
        let all_clean = matches!(plan.dtype, DType::F64 | DType::F32)
            && segments.iter().all(|seg| match seg {
                ColumnSegment::Missing(_) => false,
                ColumnSegment::Slice(col, r) => {
                    r.is_empty()
                        || col.known_has_nan() == Some(false)
                        || (!col.dtype().is_float() && !col.has_missing())
                }
            });
        Ok(match plan.dtype {
            DType::F64 => {
                let mut out = admitted.alloc_vec::<f64>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, 0.0),
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::F64(b, _) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            ColumnData::F32(b, v) => {
                                out.extend(r.clone().map(|i| if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 }));
                            }
                            ColumnData::I64(b, v) => {
                                for i in r.clone() {
                                    out.push(if v.is_valid_in_bounds(i) { b[i] as f64 } else { 0.0 });
                                }
                            }
                            ColumnData::I32(b, v) => {
                                for i in r.clone() {
                                    out.push(if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 });
                                }
                            }
                            ColumnData::Bool(b, v) => {
                                for i in r.clone() {
                                    out.push(if v.is_valid_in_bounds(i) {
                                        if b[i] { 1.0 } else { 0.0 }
                                    } else {
                                        0.0
                                    });
                                }
                            }
                            _ => unreachable!("checked common F64 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                if all_clean {
                    Column { data: ColumnData::F64(Buffer::from_vec_no_nan(out), build_validity(admitted)?) }
                } else {
                    Column::f64_with(out, build_validity(admitted)?)?
                }
            }
            DType::F32 => {
                let mut out = admitted.alloc_vec::<f32>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, 0.0),
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::F32(b, _) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            _ => unreachable!("checked common F32 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                if all_clean {
                    Column { data: ColumnData::F32(Buffer::from_vec_no_nan(out), build_validity(admitted)?) }
                } else {
                    Column::f32_with(out, build_validity(admitted)?)?
                }
            }
            DType::I64 => {
                let mut out = admitted.alloc_vec::<i64>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, 0),
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::I64(b, _) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            ColumnData::I32(b, _) => {
                                out.extend(b.as_slice()[r.clone()].iter().map(|&x| i64::from(x)));
                            }
                            ColumnData::Bool(b, _) => {
                                out.extend(b.as_slice()[r.clone()].iter().map(|&x| i64::from(x)));
                            }
                            _ => unreachable!("checked common I64 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                let valid = build_validity(admitted)?;
                Column::i64_masked(out, valid)
            }
            DType::I32 => {
                let mut out = admitted.alloc_vec::<i32>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, 0),
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::I32(b, _) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            ColumnData::Bool(b, _) => {
                                out.extend(b.as_slice()[r.clone()].iter().map(|&x| i32::from(x)));
                            }
                            _ => unreachable!("checked common I32 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                let valid = build_validity(admitted)?;
                Column::i32_masked(out, valid)
            }
            DType::Bool => {
                let mut out = admitted.alloc_vec::<bool>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, false),
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::Bool(b, _) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            _ => unreachable!("checked common Bool dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                let valid = build_validity(admitted)?;
                Column::bool_masked(out, valid)
            }
            DType::Datetime => {
                let mut out = admitted.alloc_vec::<i64>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, 0),
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::Datetime(b, _) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            _ => unreachable!("checked common Datetime dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                Column::datetime_with(out, build_validity(admitted)?)?
            }
            DType::Utf8 => {
                let payload = usize::try_from(plan.str_payload)
                    .map_err(|_| crate::materialization::reservation_error(n, "string bytes"))?;
                let mut builder = admitted.alloc_str_builder(slot, n, 0, payload, 0)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                builder.push("");
                            }
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnData::Str(b, valid) => {
                                for i in r.clone() {
                                    builder.push(if valid.is_valid_in_bounds(i) { b.get(i) } else { "" });
                                }
                            }
                            _ => unreachable!("checked common Utf8 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                let valid = build_validity(admitted)?;
                Column {
                    data: ColumnData::Str(builder.finish(), valid),
                }
            }
        })
    }
}

fn either_iter<'a>(
    range: Range<usize>,
    default_valid: bool,
    col: Option<&'a Column>,
) -> impl Iterator<Item = bool> + 'a {
    range.map(move |i| match col {
        Some(c) => c.is_valid_in_bounds(i),
        None => default_valid,
    })
}
