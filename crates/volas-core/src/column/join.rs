//! Exact single-allocation multi-segment lossless joins for lead history and
//! `Column::join_lossless`.

use std::ops::Range;

use crate::materialization::{AllocSink, MemoryBudget};

/// Materialize `segments` into one funded column on `sink`.
#[doc(hidden)]
pub fn join_segments_in(
    segments: &[ColumnSegment<'_>],
    sink: &mut AllocSink<'_, '_>,
) -> Result<Column> {
    Column::join_segments_with_dtype_in(segments, DType::F64, sink)
}

use super::*;

/// One contiguous segment contributing rows to a lossless columnar join.
#[doc(hidden)]
#[derive(Clone)]
pub enum ColumnSegment<'a> {
    /// Rows `range` from an existing column.
    Slice(&'a Column, Range<usize>),
    /// `len` all-missing rows (no source column held for this range).
    Missing(usize),
}

impl ColumnSegment<'_> {
    #[inline]
    #[doc(hidden)]
    pub fn len(&self) -> usize {
        match self {
            ColumnSegment::Slice(_, r) => r.end.saturating_sub(r.start),
            ColumnSegment::Missing(n) => *n,
        }
    }

    #[inline]
    #[doc(hidden)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Planned dtype and exact buffer specification for joining a sequence of segments.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct JoinSegmentPlan {
    pub dtype: DType,
    pub total_len: usize,
    pub has_nulls: bool,
    pub str_payload: u128,
}

impl Column {
    /// Validate lossless common dtype (and exact `I64 -> F64` representability)
    /// across `segments` and return their exact single-allocation buffer plan.
    #[doc(hidden)]
    pub fn plan_join_segments(
        segments: &[ColumnSegment<'_>],
        fallback_dtype: DType,
    ) -> Result<JoinSegmentPlan> {
        let mut common: Option<DType> = None;
        let mut total_len = 0usize;
        for seg in segments {
            let seg_len = match seg {
                ColumnSegment::Slice(col, r) => {
                    let len = crate::bounds::check_range(r.start, r.end, col.len(), "join segment range")?;
                    common = Some(match common {
                        None => col.dtype(),
                        Some(prev) => Column::history_join_dtype(prev, col.dtype())?,
                    });
                    len
                }
                ColumnSegment::Missing(n) => *n,
            };
            total_len = total_len
                .checked_add(seg_len)
                .ok_or_else(|| crate::materialization::capacity_overflow("joined column length"))?;
        }
        let dtype = common.unwrap_or(fallback_dtype);
        if dtype == DType::F64 {
            for seg in segments {
                if let ColumnSegment::Slice(col, r) = seg {
                    if let Some(value) = col.inexact_i64_for_float(r.start, r.end) {
                        return Err(crate::numeric::err_precision_loss(&value, crate::numeric::ExactTarget::F64));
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
                    if let ColumnValues::Str(buf) = &col.data {
                        let valid = &col.validity;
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

    /// Materialize `segments` into one funded column on `sink`.
    #[doc(hidden)]
    pub fn join_segments_in(
        segments: &[ColumnSegment<'_>],
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        Self::join_segments_with_dtype_in(segments, DType::F64, sink)
    }

    /// Materialize `segments` into one funded column on `budget`.
    #[doc(hidden)]
    pub fn join_segments_in_budget(
        segments: &[ColumnSegment<'_>],
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        Self::join_segments_with_dtype_in_budget(segments, DType::F64, budget)
    }

    fn join_segments_with_dtype_in_budget(
        segments: &[ColumnSegment<'_>],
        fallback_dtype: DType,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let mut scope = budget.scope();
        let mut sink = scope.sink("joined column bytes");
        let out = Self::join_segments_with_dtype_in(segments, fallback_dtype, &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    pub(crate) fn join_segments_with_dtype_in(
        segments: &[ColumnSegment<'_>],
        fallback_dtype: DType,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Column> {
        let plan = Self::plan_join_segments(segments, fallback_dtype)?;
        let n = plan.total_len;
        let build_validity = |sink: &mut AllocSink<'_, '_>| -> Result<Validity> {
            if !plan.has_nulls {
                return Ok(Validity::dense());
            }
            let mut words_sink = sink.with_role("validity words");
            let count = crate::validity::words_for(n);
            let mut words = words_sink.vec(count)?;
            for _ in 0..count {
                words.try_push(0u64, &mut words_sink)?;
            }
            let mut row = 0usize;
            for seg in segments {
                match seg {
                    ColumnSegment::Missing(k) => row += *k,
                    ColumnSegment::Slice(col, r) => {
                        for i in r.clone() {
                            if col.is_valid_in_bounds(i) {
                                words.as_mut_slice()[row / 64] |= 1u64 << (row % 64);
                            }
                            row += 1;
                        }
                    }
                }
            }
            let v = Validity::from_admitted_words(words, n, &mut words_sink)?;
            drop(words_sink);
            Ok(v)
        };
        let all_clean = matches!(plan.dtype, DType::F64 | DType::F32)
            && segments.iter().all(|seg| match seg {
                ColumnSegment::Missing(_) => false,
                ColumnSegment::Slice(col, r) => {
                    r.is_empty()
                        || (!col.has_missing() && col.known_has_nan() == Some(false))
                        || (!col.dtype().is_float() && !col.has_missing())
                }
            });
        Ok(match plan.dtype {
            DType::F64 => {
                let mut out = sink.vec::<f64>(n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                out.try_push(0.0, sink)?;
                            }
                        }
                        ColumnSegment::Slice(col, r) => {
                            let v = &col.validity;
                            match &col.data {
                                ColumnValues::F64(b) => out.try_extend_from_slice(&b.as_slice()[r.clone()], sink)?,
                                ColumnValues::F32(b) => {
                                    for i in r.clone() {
                                        out.try_push(if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 }, sink)?;
                                    }
                                }
                                ColumnValues::I64(b) => {
                                    for i in r.clone() {
                                        out.try_push(if v.is_valid_in_bounds(i) { b[i] as f64 } else { 0.0 }, sink)?;
                                    }
                                }
                                ColumnValues::I32(b) => {
                                    for i in r.clone() {
                                        out.try_push(if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 }, sink)?;
                                    }
                                }
                                ColumnValues::Bool(b) => {
                                    for i in r.clone() {
                                        let val = if v.is_valid_in_bounds(i) && b[i] { 1.0 } else { 0.0 };
                                        out.try_push(val, sink)?;
                                    }
                                }
                                _ => unreachable!("checked common F64 dtype"), // LCOV_EXCL_LINE
                            }
                        }
                    }
                }
                let buf = if all_clean {
                    Buffer::from_admitted_no_nan(out, sink)?
                } else {
                    Buffer::from_admitted(out, sink)?
                };
                Column { data: ColumnValues::F64(buf), validity: build_validity(sink)? }
            }
            DType::F32 => {
                let mut out = sink.vec::<f32>(n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                out.try_push(0.0, sink)?;
                            }
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnValues::F32(b) => out.try_extend_from_slice(&b.as_slice()[r.clone()], sink)?,
                            _ => unreachable!("checked common F32 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                let buf = if all_clean {
                    Buffer::from_admitted_no_nan(out, sink)?
                } else {
                    Buffer::from_admitted(out, sink)?
                };
                Column { data: ColumnValues::F32(buf), validity: build_validity(sink)? }
            }
            DType::I64 => {
                let mut out = sink.vec::<i64>(n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                out.try_push(0, sink)?;
                            }
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnValues::I64(b) => out.try_extend_from_slice(&b.as_slice()[r.clone()], sink)?,
                            ColumnValues::I32(b) => {
                                for &x in &b.as_slice()[r.clone()] {
                                    out.try_push(i64::from(x), sink)?;
                                }
                            }
                            ColumnValues::Bool(b) => {
                                for &x in &b.as_slice()[r.clone()] {
                                    out.try_push(i64::from(x), sink)?;
                                }
                            }
                            _ => unreachable!("checked common I64 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                Column { data: ColumnValues::I64(Buffer::from_admitted(out, sink)?), validity: build_validity(sink)? }
            }
            DType::I32 => {
                let mut out = sink.vec::<i32>(n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                out.try_push(0, sink)?;
                            }
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnValues::I32(b) => out.try_extend_from_slice(&b.as_slice()[r.clone()], sink)?,
                            ColumnValues::Bool(b) => {
                                for &x in &b.as_slice()[r.clone()] {
                                    out.try_push(i32::from(x), sink)?;
                                }
                            }
                            _ => unreachable!("checked common I32 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                Column { data: ColumnValues::I32(Buffer::from_admitted(out, sink)?), validity: build_validity(sink)? }
            }
            DType::Bool => {
                let mut out = sink.vec::<bool>(n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                out.try_push(false, sink)?;
                            }
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnValues::Bool(b) => out.try_extend_from_slice(&b.as_slice()[r.clone()], sink)?,
                            _ => unreachable!("checked common Bool dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                Column { data: ColumnValues::Bool(Buffer::from_admitted(out, sink)?), validity: build_validity(sink)? }
            }
            DType::Datetime => {
                let mut out = sink.vec::<i64>(n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            for _ in 0..*k {
                                out.try_push(0, sink)?;
                            }
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnValues::Datetime(b) => out.try_extend_from_slice(&b.as_slice()[r.clone()], sink)?,
                            _ => unreachable!("checked common Datetime dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                Column { data: ColumnValues::Datetime(Buffer::from_admitted(out, sink)?), validity: build_validity(sink)? }
            }
            DType::Utf8 => {
                let payload = usize::try_from(plan.str_payload)
                    .map_err(|_| crate::materialization::capacity_overflow("string bytes"))?;
                let offsets_len = n
                    .checked_add(1)
                    .ok_or_else(|| crate::materialization::capacity_overflow("string offsets"))?;
                let mut off_sink = sink.with_role("string offsets");
                let mut offsets = off_sink.vec::<i64>(offsets_len)?;
                offsets.try_push(0, &mut off_sink)?;
                drop(off_sink);
                let mut data_sink = sink.with_role("string bytes");
                let mut data = data_sink.vec::<u8>(payload)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => {
                            let cur = data.len() as i64;
                            let mut off_sink = data_sink.with_role("string offsets");
                            for _ in 0..*k {
                                offsets.try_push(cur, &mut off_sink)?;
                            }
                            drop(off_sink);
                        }
                        ColumnSegment::Slice(col, r) => match &col.data {
                            ColumnValues::Str(b) => {
                                let valid = &col.validity;
                                for i in r.clone() {
                                    if valid.is_valid_in_bounds(i) {
                                        data.try_extend_from_slice(b.get(i).as_bytes(), &mut data_sink)?;
                                    }
                                    let offset = i64::try_from(data.len())
                                        .map_err(|_| crate::materialization::capacity_overflow("string offsets"))?;
                                    let mut off_sink = data_sink.with_role("string offsets");
                                    offsets.try_push(offset, &mut off_sink)?;
                                    drop(off_sink);
                                }
                            }
                            _ => unreachable!("checked common Utf8 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                drop(data_sink);
                let valid = build_validity(sink)?;
                Column {
                    data: ColumnValues::Str(StrBuffer::from_admitted_parts_in(offsets, data, sink)?),
                    validity: valid,
                }
            }
        })
    }
}

impl Column {
    /// Place missing rows before this column under the caller's memory budget.
    #[doc(hidden)]
    pub fn prepend_missing_in_budget(
        &self,
        rows: usize,
        _resident: u128,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        let _ = rows.checked_add(self.len()).ok_or_else(|| {
            crate::materialization::capacity_overflow("padded column bytes")
        })?;
        let segments = [
            ColumnSegment::Missing(rows),
            ColumnSegment::Slice(self, 0..self.len()),
        ];
        let mut scope = budget.scope();
        self.admit_storage_in(&mut scope)?;
        let mut sink = scope.sink("padded column bytes");
        let out = Self::join_segments_with_dtype_in(&segments, self.dtype(), &mut sink)?;
        drop(sink);
        scope.commit();
        Ok(out)
    }

    /// Materialize the join within the sink of the replay that needs it.
    #[doc(hidden)]
    pub fn join_lossless_in(
        self,
        tail: &Column,
        sink: &mut AllocSink<'_, '_>,
        _live_bytes: u128,
    ) -> Result<Column> {
        let segments = [
            ColumnSegment::Slice(&self, 0..self.len()),
            ColumnSegment::Slice(tail, 0..tail.len()),
        ];
        Self::join_segments_with_dtype_in(&segments, self.dtype(), sink)
    }

    /// Validate a history join without copying or converting either side.
    #[doc(hidden)]
    pub fn check_join_lossless(&self, tail: &Column) -> Result<()> {
        if self.join_dtype(tail)? != DType::F64 {
            return Ok(());
        }
        match self
            .inexact_i64_for_float(0, self.len())
            .or_else(|| tail.inexact_i64_for_float(0, tail.len()))
        {
            Some(value) => Err(crate::numeric::err_precision_loss(
                &value,
                crate::numeric::ExactTarget::F64,
            )),
            None => Ok(()),
        }
    }

    /// The lossless common dtype of two historical segments of one column, if any.
    #[doc(hidden)]
    pub fn history_join_dtype(a: DType, b: DType) -> Result<DType> {
        if a == b {
            return Ok(a);
        }
        let numeric = |dtype: DType| dtype.is_numeric() || dtype == DType::Bool;
        if !numeric(a) || !numeric(b) {
            return Err(VolasError::DType(format!(
                "{a} and {b} values have no common dtype"
            )));
        }
        Ok(binary_supertype(a, b))
    }

    fn join_dtype(&self, tail: &Column) -> Result<DType> {
        Self::history_join_dtype(self.dtype(), tail.dtype())
    }

    #[doc(hidden)]
    pub fn inexact_i64_for_float(&self, from: usize, end: usize) -> Option<i64> {
        let ColumnValues::I64(values) = &self.data else {
            return None;
        };
        let valid = &self.validity;
        (from..end).find_map(|row| {
            let value = values[row];
            (valid.is_valid(row) && i64_to_f64_exact(value).is_none()).then_some(value)
        })
    }
}

#[cfg(test)]
mod tests_join_nan {
    use super::*;
    use crate::MemoryBudget;

    #[test]
    fn join_segments_does_not_mark_no_nan_when_missing_float_slots_hold_raw_nan() {
        let valid = Validity::from_valid_iter(2, [true, false]).unwrap();

        let col_f64 = Column::f64_with(vec![1.0, f64::NAN], valid.clone()).unwrap();
        assert!(!col_f64.has_nan());
        assert_eq!(col_f64.known_has_nan(), Some(false));
        let segs_f64 = [ColumnSegment::Slice(&col_f64, 0..2)];
        let mut budget = MemoryBudget::unbounded();
        let joined_f64 = Column::join_segments_in_budget(&segs_f64, &mut budget).unwrap();
        match &joined_f64.data {
            ColumnValues::F64(buf) => {
                assert!(buf.as_slice()[1].is_nan());
                assert_ne!(
                    buf.known_has_nan(),
                    Some(false),
                    "buffer containing raw NaN in missing slot must not be marked NO_NAN"
                );
                assert!(buf.has_nan());
            }
            _ => panic!("expected F64"),
        }

        let col_f32 = Column::f32_with(vec![1.0_f32, f32::NAN], valid).unwrap();
        assert!(!col_f32.has_nan());
        assert_eq!(col_f32.known_has_nan(), Some(false));
        let segs_f32 = [ColumnSegment::Slice(&col_f32, 0..2)];
        let joined_f32 = Column::join_segments_in_budget(&segs_f32, &mut budget).unwrap();
        match &joined_f32.data {
            ColumnValues::F32(buf) => {
                assert!(buf.as_slice()[1].is_nan());
                assert_ne!(
                    buf.known_has_nan(),
                    Some(false),
                    "f32 buffer containing raw NaN in missing slot must not be marked NO_NAN"
                );
                assert!(buf.has_nan());
            }
            _ => panic!("expected F32"),
        }
    }
}
