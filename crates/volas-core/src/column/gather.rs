//! `Column` slice, compaction-preparation, and gather operations redeemed from
//! [`crate::AdmittedPlan`] slots.

use super::*;

impl Column {
    /// A contiguous `[start, end)` slice (a fresh buffer, admitting and reserving fallibly).
    pub fn slice(&self, start: usize, end: usize) -> Result<Column> {
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "column slice bytes",
            end - start,
            self.slice_buffer_kind(start, end, 0),
        );
        let mut admitted = plan.admit(&mut budget)?;
        let out = self.slice_admitted(start, end, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }

    pub(crate) fn slice_admitted(
        &self,
        start: usize,
        end: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        self.slice_with_spare_admitted(start, end, 0, admitted, slot)
    }

    /// Live retention keeps float columns independently writable, with room for
    /// the next append cycle. Other dtypes already have ordinary owned slices.
    pub(crate) fn slice_with_spare_admitted(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        Ok(match self {
            Column { data: ColumnData::F64(v) } => {
                Column { data: ColumnData::F64(v.try_slice_with_spare(start, end, spare, admitted, slot)?) }
            }
            Column { data: ColumnData::F32(v) } => {
                Column { data: ColumnData::F32(v.try_slice_with_spare(start, end, spare, admitted, slot)?) }
            }
            Column { data: ColumnData::Bool(v, val) } => Column {
                data: ColumnData::Bool(
                    v.try_slice_with_spare(start, end, 0, admitted, slot)?,
                    val.slice_admitted(start, end, admitted, slot)?,
                ),
            },
            Column { data: ColumnData::I64(v, val) } => Column {
                data: ColumnData::I64(
                    v.try_slice_with_spare(start, end, 0, admitted, slot)?,
                    val.slice_admitted(start, end, admitted, slot)?,
                ),
            },
            Column { data: ColumnData::I32(v, val) } => Column {
                data: ColumnData::I32(
                    v.try_slice_with_spare(start, end, 0, admitted, slot)?,
                    val.slice_admitted(start, end, admitted, slot)?,
                ),
            },
            Column { data: ColumnData::Str(v, val) } => Column {
                data: ColumnData::Str(
                    v.slice_admitted(start, end, admitted, slot)?,
                    val.slice_admitted(start, end, admitted, slot)?,
                ),
            },
            Column { data: ColumnData::Datetime(v) } => {
                Column { data: ColumnData::Datetime(v.try_slice_with_spare(start, end, 0, admitted, slot)?) }
            }
        })
    }

    /// Prepare the fallible half of compacting `[start, end)` with `spare` live float
    /// capacity: `Ok(None)` when the column can shift in place without allocating
    /// (committed by [`compact_in_place`](Self::compact_in_place)), or `Ok(Some(col))`
    /// holding a freshly allocated replacement redeemed from `admitted`. Never mutates `self`.
    pub(crate) fn prepare_compact_admitted(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Option<Column>> {
        if self.can_compact_in_place(start, end, spare) {
            Ok(None)
        } else {
            self.slice_with_spare_admitted(start, end, spare, admitted, slot).map(Some)
        }
    }

    /// Commit the allocation-free in-place half of compaction for a column where
    /// [`prepare_compact_admitted`](Self::prepare_compact_admitted) returned `Ok(None)`.
    pub(crate) fn compact_in_place(&mut self, start: usize, end: usize) {
        match self {
            Column { data: ColumnData::F64(v) } => v.compact_in_place(start, end),
            Column { data: ColumnData::F32(v) } => v.compact_in_place(start, end),
            _ => unreachable!("only float columns compact in place"), // LCOV_EXCL_LINE
        }
    }

    /// Gather the given positions into a new column (fancy indexing).
    pub fn take(&self, idx: &[usize]) -> Result<Column> {
        if let Column { data: ColumnData::Str(v, val) } = self {
            if !idx.is_empty() {
                let count = idx.len();
                let size: u128 = idx.iter().map(|&i| v.get(i).len() as u128).sum();
                let data_len = usize::try_from(size)
                    .map_err(|_| crate::materialization::reservation_error(count, "string bytes"))?;
                let kind = crate::BufferKind::StrColumn {
                    rows: count,
                    spare_rows: 1,
                    payload_bytes: size,
                    spare_bytes: 8,
                    validity: if val.has_nulls() {
                        crate::ValiditySpec::Bitmap { rows: count }
                    } else {
                        crate::ValiditySpec::None
                    },
                };
                let mut budget = crate::MemoryBudget::host_default();
                let (plan, slot) = crate::MaterializationPlan::single("column values", count, kind);
                let mut admitted = plan.admit(&mut budget)?;
                let mut builder = admitted.alloc_str_builder(slot, count, 1, data_len, 8)?;
                for &i in idx {
                    builder.push(v.get(i));
                }
                let valid = val.take_indices_admitted(idx.iter().copied(), &mut admitted, slot)?;
                admitted.finish();
                return Ok(Column { data: ColumnData::Str(builder.finish(), valid) });
            }
        }
        self.take_with_spare(idx, 0, 0)
    }

    /// Gather into the final buffers with room for rows the builder will append.
    pub(super) fn take_with_spare(&self, idx: &[usize], spare: usize, bytes: usize) -> Result<Column> {
        self.gather(idx.iter().copied(), spare, bytes)
    }

    pub(crate) fn gather(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        bytes: usize,
    ) -> Result<Column> {
        let mut budget = crate::MemoryBudget::host_default();
        let kind = self.gather_buffer_kind(rows.clone(), spare, bytes)?;
        let (plan, slot) = crate::MaterializationPlan::single("column values", rows.len(), kind);
        let mut admitted = plan.admit(&mut budget)?;
        let out = self.gather_admitted(rows, spare, bytes, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }

    #[doc(hidden)]
    pub fn gather_admitted(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        spare: usize,
        bytes: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> Result<Column> {
        let count = rows.len();
        Ok(match self {
            Column { data: ColumnData::F64(v) } => {
                let cap = super::fold::reserved_capacity::<f64>(count, spare);
                let mut out = admitted.alloc_vec::<f64>(slot, cap)?;
                out.extend(rows.map(|i| v[i]));
                Column::f64(out)
            }
            Column { data: ColumnData::F32(v) } => {
                let cap = super::fold::reserved_capacity::<f32>(count, spare);
                let mut out = admitted.alloc_vec::<f32>(slot, cap)?;
                out.extend(rows.map(|i| v[i]));
                Column::f32(out)
            }
            Column { data: ColumnData::Bool(v, val) } => {
                let cap = super::fold::reserved_capacity::<bool>(count, spare);
                let mut out = admitted.alloc_vec::<bool>(slot, cap)?;
                out.extend(rows.clone().map(|i| v[i]));
                let valid = val.take_indices_admitted(rows, admitted, slot)?;
                Column::bool_masked(out, valid)
            }
            Column { data: ColumnData::I64(v, val) } => {
                let cap = super::fold::reserved_capacity::<i64>(count, spare);
                let mut out = admitted.alloc_vec::<i64>(slot, cap)?;
                out.extend(rows.clone().map(|i| v[i]));
                let valid = val.take_indices_admitted(rows, admitted, slot)?;
                Column::i64_masked(out, valid)
            }
            Column { data: ColumnData::I32(v, val) } => {
                let cap = super::fold::reserved_capacity::<i32>(count, spare);
                let mut out = admitted.alloc_vec::<i32>(slot, cap)?;
                out.extend(rows.clone().map(|i| v[i]));
                let valid = val.take_indices_admitted(rows, admitted, slot)?;
                Column::i32_masked(out, valid)
            }
            // Gather straight into one contiguous `StrBuffer` (no intermediate
            // `Vec<String>`, so no per-cell allocation), redeemed from `admitted`.
            Column { data: ColumnData::Str(v, val) } => {
                let size: u128 = rows.clone().map(|i| v.get(i).len() as u128).sum();
                let (row_cap, data_cap) = str_gather_capacities(count, size, spare, bytes)?;
                let data_len = usize::try_from(size)
                    .map_err(|_| crate::materialization::reservation_error(count, "string bytes"))?;
                let spare_bytes = usize::try_from(data_cap.saturating_sub(size))
                    .map_err(|_| crate::materialization::reservation_error(count, "string bytes"))?;
                let mut builder = admitted.alloc_str_builder(
                    slot,
                    count,
                    row_cap.saturating_sub(count),
                    data_len,
                    spare_bytes,
                )?;
                for i in rows.clone() {
                    builder.push(v.get(i));
                }
                let valid = val.take_indices_admitted(rows, admitted, slot)?;
                Column { data: ColumnData::Str(builder.finish(), valid) }
            }
            Column { data: ColumnData::Datetime(v) } => {
                let cap = super::fold::reserved_capacity::<i64>(count, spare);
                let mut out = admitted.alloc_vec::<i64>(slot, cap)?;
                out.extend(rows.map(|i| v[i]));
                Column::datetime(out)
            }
        })
    }

    /// Gather optional string positions with spare capacity: `Some(i)` copies `src.get(i)`,
    /// `None` writes an empty placeholder `""` so missing cells never copy or leak payloads.
    pub(crate) fn str_gather_optional(
        src: &crate::StrBuffer,
        positions: &[Option<usize>],
        valid: Validity,
        data_size: u128,
        spare: usize,
        bytes: usize,
        first_append_headroom: bool,
    ) -> Result<Column> {
        let (row_cap, data_cap) = if first_append_headroom && spare == 0 && bytes == 0 && !positions.is_empty() {
            (
                positions
                    .len()
                    .checked_add(1)
                    .ok_or_else(|| crate::materialization::reservation_error(positions.len(), "string offsets"))?,
                data_size.saturating_add(8),
            )
        } else {
            str_gather_capacities(positions.len(), data_size, spare, bytes)?
        };
        let mut builder = crate::strbuf::StrBufferBuilder::try_with_total(row_cap, data_cap)?;
        for &pos in positions {
            builder.push(pos.map_or("", |i| src.get(i)));
        }
        Ok(Column { data: ColumnData::Str(builder.finish(), valid) })
    }

    /// Gather optional positions into a new column of the SAME dtype: `Some(i)`
    /// reads row `i`, `None` is a missing cell (dtype-preserving NA — int/bool/str
    /// grow a validity hole, float `NaN`, datetime `NaT`). Backs the window
    /// `first` / `last` aggregations.
    pub fn take_optional(&self, idx: &[Option<usize>]) -> Result<Column> {
        let len = idx.len();
        let has_missing_pos = idx.iter().any(Option::is_none);
        let nullable = matches!(self.dtype(), DType::Bool | DType::I64 | DType::I32 | DType::Utf8);
        let has_validity = nullable && len > 0 && (has_missing_pos || self.has_missing());
        let validity_spec = if has_validity {
            crate::ValiditySpec::Bitmap { rows: len }
        } else {
            crate::ValiditySpec::None
        };
        let str_payload = match &self.data {
            ColumnData::Str(v, _) => idx
                .iter()
                .map(|p| p.map_or(0u128, |i| v.get(i).len() as u128))
                .sum(),
            _ => 0,
        };
        let kind = if self.dtype() == DType::Utf8 {
            crate::BufferKind::StrColumn {
                rows: len,
                spare_rows: 0,
                payload_bytes: str_payload,
                spare_bytes: 0,
                validity: validity_spec,
            }
        } else {
            crate::BufferKind::FixedColumn {
                dtype: self.dtype(),
                rows: len,
                spare: 0,
                validity: validity_spec,
            }
        };
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single("column values", len, kind);
        let mut admitted = plan.admit(&mut budget)?;
        let out = match self {
            Column { data: ColumnData::F64(v) } => {
                let mut out = admitted.alloc_vec::<f64>(slot, len)?;
                out.extend(idx.iter().map(|p| p.map_or(f64::NAN, |i| v[i])));
                Column::f64(out)
            }
            Column { data: ColumnData::F32(v) } => {
                let mut out = admitted.alloc_vec::<f32>(slot, len)?;
                out.extend(idx.iter().map(|p| p.map_or(f32::NAN, |i| v[i])));
                Column::f32(out)
            }
            Column { data: ColumnData::Bool(v, _) } => {
                let mut out = admitted.alloc_vec::<bool>(slot, len)?;
                out.extend(idx.iter().map(|p| p.is_some_and(|i| v[i])));
                let valid = if has_validity {
                    admitted.alloc_validity_from_iter(
                        slot,
                        len,
                        idx.iter().map(|p| p.is_some_and(|i| self.is_valid(i))),
                    )?
                } else {
                    Validity::dense()
                };
                Column::bool_masked(out, valid)
            }
            Column { data: ColumnData::I64(v, _) } => {
                let mut out = admitted.alloc_vec::<i64>(slot, len)?;
                out.extend(idx.iter().map(|p| p.map_or(0, |i| v[i])));
                let valid = if has_validity {
                    admitted.alloc_validity_from_iter(
                        slot,
                        len,
                        idx.iter().map(|p| p.is_some_and(|i| self.is_valid(i))),
                    )?
                } else {
                    Validity::dense()
                };
                Column::i64_masked(out, valid)
            }
            Column { data: ColumnData::I32(v, _) } => {
                let mut out = admitted.alloc_vec::<i32>(slot, len)?;
                out.extend(idx.iter().map(|p| p.map_or(0, |i| v[i])));
                let valid = if has_validity {
                    admitted.alloc_validity_from_iter(
                        slot,
                        len,
                        idx.iter().map(|p| p.is_some_and(|i| self.is_valid(i))),
                    )?
                } else {
                    Validity::dense()
                };
                Column::i32_masked(out, valid)
            }
            Column { data: ColumnData::Str(v, _) } => {
                let payload = usize::try_from(str_payload)
                    .map_err(|_| crate::materialization::reservation_error(len, "string bytes"))?;
                let mut builder = admitted.alloc_str_builder(slot, len, 0, payload, 0)?;
                for p in idx {
                    builder.push(p.map_or("", |i| v.get(i)));
                }
                let valid = if has_validity {
                    admitted.alloc_validity_from_iter(
                        slot,
                        len,
                        idx.iter().map(|p| p.is_some_and(|i| self.is_valid(i))),
                    )?
                } else {
                    Validity::dense()
                };
                Column { data: ColumnData::Str(builder.finish(), valid) }
            }
            Column { data: ColumnData::Datetime(v) } => {
                let mut out = admitted.alloc_vec::<i64>(slot, len)?;
                out.extend(idx.iter().map(|p| p.map_or(i64::MIN, |i| v[i])));
                Column::datetime(out)
            }
        };
        admitted.finish();
        Ok(out)
    }
}

/// Single owner of the `(row_cap, data_cap)` reservation plan shared by string
/// gather, endpoint reduction, and pre-allocation byte admission.
pub(crate) fn str_gather_capacities(
    rows_len: usize,
    size: u128,
    spare: usize,
    bytes: usize,
) -> Result<(usize, u128)> {
    if spare == 0 && bytes == 0 {
        return Ok((rows_len, size));
    }
    let extra = bytes as u128;
    let capacity = if spare == 0 {
        size.saturating_add(extra)
    } else {
        size.saturating_mul(2).max(size.saturating_add(extra))
    };
    let capacity = if capacity == 0 || spare == 0 { capacity } else { capacity.max(8) };
    let row_capacity = rows_len
        .checked_add(spare)
        .and_then(|n| n.checked_add(usize::from(spare != 0)))
        .ok_or_else(|| crate::materialization::reservation_error(rows_len, "string offsets"))?;
    Ok((row_capacity, capacity))
}

/// Exact reserved byte footprint of a string gather planned by [`str_gather_capacities`].
pub(crate) fn str_gather_reserved_bytes(
    rows_len: usize,
    size: u128,
    spare: usize,
    bytes: usize,
    has_nulls: bool,
) -> u128 {
    let Ok((row_cap, data_cap)) = str_gather_capacities(rows_len, size, spare, bytes) else {
        return u128::MAX;
    };
    let offsets = (row_cap as u128)
        .saturating_add(1)
        .saturating_mul(std::mem::size_of::<i64>() as u128);
    let valid = if has_nulls {
        crate::ValiditySpec::Bitmap { rows: rows_len }.bytes()
    } else {
        0
    };
    offsets.saturating_add(data_cap).saturating_add(valid)
}
