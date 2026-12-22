//! Lossless multi-segment columnar join planning for lead history and
//! `Column::join_segments_funded`.

use std::ops::Range;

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

#[inline]
fn checked_array_bytes<T>(cap: usize, role: &'static str) -> Result<u128> {
    std::alloc::Layout::array::<T>(cap)
        .map(|l| l.size() as u128)
        .map_err(|_| crate::budget::capacity_overflow(role))
}

impl JoinSegmentPlan {
    /// Exact data-buffer payload byte demand (values, or `i64` offsets + UTF-8 bytes)
    /// excluding optional packed validity words.
    #[doc(hidden)]
    pub fn payload_bytes(&self) -> Result<u128> {
        const ROLE: &str = "joined column bytes";
        match self.dtype {
            DType::Utf8 => {
                let off_len = self
                    .total_len
                    .checked_add(1)
                    .ok_or_else(|| crate::budget::capacity_overflow("string offsets"))?;
                let offsets = checked_array_bytes::<i64>(off_len, "string offsets")?;
                offsets
                    .checked_add(self.str_payload)
                    .ok_or_else(|| crate::budget::capacity_overflow(ROLE))
            }
            other => {
                let elem = super::capacity::fixed_elem_bytes(other) as u128;
                let bytes = (self.total_len as u128)
                    .checked_mul(elem)
                    .ok_or_else(|| crate::budget::capacity_overflow(ROLE))?;
                if bytes > isize::MAX as u128 {
                    return Err(crate::budget::capacity_overflow(ROLE));
                }
                Ok(bytes)
            }
        }
    }

    /// Exact storage byte demand including packed `u64` validity words when nullable.
    #[doc(hidden)]
    pub fn storage_bytes(&self) -> Result<u128> {
        let payload = self.payload_bytes()?;
        let validity = if self.has_nulls {
            checked_array_bytes::<u64>(
                crate::validity::words_for(self.total_len),
                "validity words",
            )?
        } else {
            0
        };
        payload
            .checked_add(validity)
            .ok_or_else(|| crate::budget::capacity_overflow("joined column bytes"))
    }
}

impl Column {
    /// Exact storage byte demand (payload + packed `u64` validity words when nullable)
    /// for joining `segments` into one column.
    #[doc(hidden)]
    pub fn join_segments_bytes(
        segments: &[ColumnSegment<'_>],
        fallback_dtype: DType,
    ) -> Result<u128> {
        Self::plan_join_segments(segments, fallback_dtype)?.storage_bytes()
    }

    /// Exact data-buffer payload byte demand (excluding optional packed validity words)
    /// for joining `segments` into one column.
    #[doc(hidden)]
    pub fn join_segments_payload_bytes(
        segments: &[ColumnSegment<'_>],
        fallback_dtype: DType,
    ) -> Result<u128> {
        Self::plan_join_segments(segments, fallback_dtype)?.payload_bytes()
    }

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
                .ok_or_else(|| crate::budget::capacity_overflow("joined column length"))?;
        }
        let dtype = common.unwrap_or(fallback_dtype);
        if dtype == DType::F64 {
            for seg in segments {
                if let ColumnSegment::Slice(col, r) = seg {
                    if let Some(value) = col.inexact_i64_for_float(r.start, r.end) {
                        return Err(crate::numeric::err_precision_loss(
                            &value,
                            crate::numeric::ExactTarget::F64,
                        ));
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
                            r.clone()
                                .filter(|&i| valid.is_valid_in_bounds(i))
                                .map(|i| buf.get(i).len() as u128)
                                .sum()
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

    /// Validate a history join without copying or converting either side.
    #[cfg(test)]
    pub(crate) fn check_join_lossless(&self, tail: &Column) -> Result<()> {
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

    #[cfg(test)]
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
        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "join").unwrap();
        let joined_f64 = Column::join_segments_funded(&[(&col_f64, 0, 2)], 0, &mut res).unwrap();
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
        let joined_f32 = Column::join_segments_funded(&[(&col_f32, 0, 2)], 0, &mut res).unwrap();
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

    #[test]
    fn join_segments_bytes_charges_exact_u64_validity_words_and_i64_utf8_offsets() {
        // 1-row nullable fixed columns must charge a full 8-byte u64 validity word
        // (not 1.div_ceil(8) == 1 byte).
        assert_eq!(
            Column::join_segments_payload_bytes(&[ColumnSegment::Missing(1)], DType::F64).unwrap(),
            8
        );
        assert_eq!(
            Column::join_segments_bytes(&[ColumnSegment::Missing(1)], DType::F64).unwrap(),
            16
        );
        assert_eq!(
            Column::join_segments_bytes(&[ColumnSegment::Missing(1)], DType::Bool).unwrap(),
            1 + 8
        );
        assert_eq!(
            Column::join_segments_bytes(&[ColumnSegment::Missing(65)], DType::Bool).unwrap(),
            65 + 16
        );

        // Utf8 must charge (len + 1) * size_of::<i64>() offsets + payload (+ 8-byte u64 validity word when nullable).
        let dense_str = Column::str(vec!["ab".into()]);
        assert_eq!(
            Column::join_segments_payload_bytes(
                &[ColumnSegment::Slice(&dense_str, 0..1)],
                DType::Utf8,
            )
            .unwrap(),
            2 * std::mem::size_of::<i64>() as u128 + 2
        );
        assert_eq!(
            Column::join_segments_bytes(
                &[ColumnSegment::Slice(&dense_str, 0..1)],
                DType::Utf8,
            )
            .unwrap(),
            2 * std::mem::size_of::<i64>() as u128 + 2
        );

        let mixed = [
            ColumnSegment::Slice(&dense_str, 0..1),
            ColumnSegment::Missing(1),
        ];
        let expected_payload = 3 * std::mem::size_of::<i64>() as u128 + 2;
        assert_eq!(
            Column::join_segments_payload_bytes(&mixed, DType::Utf8).unwrap(),
            expected_payload
        );
        assert_eq!(
            Column::join_segments_bytes(&mixed, DType::Utf8).unwrap(),
            expected_payload + std::mem::size_of::<u64>() as u128
        );
    }
}
