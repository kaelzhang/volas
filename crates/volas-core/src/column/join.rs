//! Exact single-allocation multi-segment lossless joins for lead history and
//! `Column::join_lossless`.

use std::ops::Range;

use crate::materialization::{AdmittedPlan, BufferKind, PlanSlot, ValiditySpec};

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
            ColumnSegment::Slice(_, r) => r.end - r.start,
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

impl JoinSegmentPlan {
    /// Exact [`BufferKind`] for materializing this joined column in one exact allocation.
    #[inline]
    #[doc(hidden)]
    pub fn buffer_kind(&self) -> BufferKind {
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
    #[doc(hidden)]
    pub fn plan_join_segments(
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

    /// Materialize `segments` into one exact-capacity column redeemed from `admitted`.
    #[doc(hidden)]
    pub fn join_segments_admitted(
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
                        || (!col.has_missing() && col.known_has_nan() == Some(false))
                        || (!col.dtype().is_float() && !col.has_missing())
                }
            });
        Ok(match plan.dtype {
            DType::F64 => {
                let mut out = admitted.alloc_vec::<f64>(slot, n)?;
                for seg in segments {
                    match seg {
                        ColumnSegment::Missing(k) => out.resize(out.len() + *k, 0.0),
                        ColumnSegment::Slice(col, r) => {
                            let v = &col.validity;
                            match &col.data {
                                ColumnValues::F64(b) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                                ColumnValues::F32(b) => {
                                    out.extend(r.clone().map(|i| if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 }));
                                }
                                ColumnValues::I64(b) => {
                                    for i in r.clone() {
                                        out.push(if v.is_valid_in_bounds(i) { b[i] as f64 } else { 0.0 });
                                    }
                                }
                                ColumnValues::I32(b) => {
                                    for i in r.clone() {
                                        out.push(if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 });
                                    }
                                }
                                ColumnValues::Bool(b) => {
                                    for i in r.clone() {
                                        out.push(if v.is_valid_in_bounds(i) {
                                            if b[i] { 1.0 } else { 0.0 }
                                        } else {
                                            0.0
                                        });
                                    }
                                }
                                _ => unreachable!("checked common F64 dtype"), // LCOV_EXCL_LINE
                            }
                        }
                    }
                }
                if all_clean {
                    Column { data: ColumnValues::F64(Buffer::from_vec_no_nan(out)), validity: build_validity(admitted)? }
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
                            ColumnValues::F32(b) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            _ => unreachable!("checked common F32 dtype"), // LCOV_EXCL_LINE
                        },
                    }
                }
                if all_clean {
                    Column { data: ColumnValues::F32(Buffer::from_vec_no_nan(out)), validity: build_validity(admitted)? }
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
                            ColumnValues::I64(b) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            ColumnValues::I32(b) => {
                                out.extend(b.as_slice()[r.clone()].iter().map(|&x| i64::from(x)));
                            }
                            ColumnValues::Bool(b) => {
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
                            ColumnValues::I32(b) => out.extend_from_slice(&b.as_slice()[r.clone()]),
                            ColumnValues::Bool(b) => {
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
                            ColumnValues::Bool(b) => out.extend_from_slice(&b.as_slice()[r.clone()]),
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
                            ColumnValues::Datetime(b) => out.extend_from_slice(&b.as_slice()[r.clone()]),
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
                            ColumnValues::Str(b) => {
                                let valid = &col.validity;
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
                    data: ColumnValues::Str(builder.finish()),
                    validity: valid,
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

impl Column {
    /// Join historical rows with their continuation in a lossless common dtype,
    /// allocating exact 1x capacity in one pass.
    pub fn join_lossless(self, tail: &Column) -> Result<Column> {
        self.join_lossless_planned(tail, None, 0)
    }

    /// Place missing rows before this column, accounting for storage held by the caller.
    #[doc(hidden)]
    pub fn prepend_missing(&self, rows: usize, resident: u128) -> Result<Column> {
        self.prepend_missing_in_budget(rows, resident, &mut crate::MemoryBudget::host_default())
    }

    /// Place missing rows before this column under the caller's memory budget.
    #[doc(hidden)]
    pub fn prepend_missing_in_budget(
        &self,
        rows: usize,
        resident: u128,
        budget: &mut crate::MemoryBudget,
    ) -> Result<Column> {
        let total = rows.checked_add(self.len()).ok_or_else(|| {
            crate::materialization::reservation_error(rows, "padded column bytes")
        })?;
        let segments = [
            ColumnSegment::Missing(rows),
            ColumnSegment::Slice(self, 0..self.len()),
        ];
        let join_plan = Column::plan_join_segments(&segments, self.dtype())?;
        let (plan, slot) = crate::MaterializationPlan::single(
            "padded column bytes",
            total,
            join_plan.buffer_kind(),
        );
        let mut scope = budget.scope();
        scope.charge_persistent(
            total,
            self.storage_bytes().saturating_add(resident),
            "padded column bytes",
        )?;
        let mut admitted = plan.admit(&mut scope)?;
        let out = Column::join_segments_admitted(&segments, join_plan, &mut admitted, slot)?;
        admitted.finish();
        scope.commit_net(total, out.allocated_bytes(), "padded column bytes")?;
        Ok(out)
    }

    /// Materialize the join within the workspace of the replay that needs it.
    pub fn join_lossless_in(
        self,
        tail: &Column,
        workspace: crate::materialization::AdmittedWorkspace,
        live_bytes: u128,
    ) -> Result<Column> {
        self.join_lossless_planned(tail, Some(workspace), live_bytes)
    }

    fn join_lossless_planned(
        self,
        tail: &Column,
        workspace: Option<crate::materialization::AdmittedWorkspace>,
        live_bytes: u128,
    ) -> Result<Column> {
        let segments = [
            ColumnSegment::Slice(&self, 0..self.len()),
            ColumnSegment::Slice(tail, 0..tail.len()),
        ];
        let join_plan = Column::plan_join_segments(&segments, self.dtype())?;
        let (plan, slot) = crate::MaterializationPlan::single(
            "joined column bytes",
            join_plan.total_len,
            join_plan.buffer_kind(),
        );
        let mut host_budget = crate::MemoryBudget::host_default();
        let mut host_scope = host_budget.scope();
        let mut admitted = match workspace {
            Some(workspace) => plan.admit_in_workspace(workspace, live_bytes)?,
            None => plan.admit(&mut host_scope)?,
        };
        let out = Column::join_segments_admitted(&segments, join_plan, &mut admitted, slot)?;
        admitted.finish();
        host_scope.commit();
        Ok(out)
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
    use crate::{MaterializationPlan, MemoryBudget};

    #[test]
    fn join_segments_does_not_mark_no_nan_when_missing_float_slots_hold_raw_nan() {
        let valid = Validity::from_valid_iter(2, [true, false]).unwrap();

        let col_f64 = Column::f64_with(vec![1.0, f64::NAN], valid.clone()).unwrap();
        assert!(!col_f64.has_nan());
        assert_eq!(col_f64.known_has_nan(), Some(false));
        let segs_f64 = [ColumnSegment::Slice(&col_f64, 0..2)];
        let plan = Column::plan_join_segments(&segs_f64, DType::F64).unwrap();
        let (mat, slot) = MaterializationPlan::single("join f64", 2, plan.buffer_kind());
        let mut budget = MemoryBudget::host_default();
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope).unwrap();
        let joined_f64 =
            Column::join_segments_admitted(&segs_f64, plan, &mut admitted, slot).unwrap();
        admitted.finish();
        scope.commit();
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
        let plan = Column::plan_join_segments(&segs_f32, DType::F32).unwrap();
        let (mat, slot) = MaterializationPlan::single("join f32", 2, plan.buffer_kind());
        let mut scope = budget.scope();
        let mut admitted = mat.admit(&mut scope).unwrap();
        let joined_f32 =
            Column::join_segments_admitted(&segs_f32, plan, &mut admitted, slot).unwrap();
        admitted.finish();
        scope.commit();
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
