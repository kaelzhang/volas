//! AR7 quantized-reservation ownership, leases, keepalives, slicing,
//! gathering, joining, and construction kernels on [`Column`].

use crate::budget::{
    capacity_overflow, try_alloc_exact_vec, FundedStrBuilder, FundedValidityBuilder, KeepAlive,
    LeaseBag, MemoryBudget, MemoryHold, MemoryReservation, OwnerDescriptor,
};
use crate::buffer::{Buffer, Element};
use crate::dtype::DType;
use crate::error::{Result, VolasError};
use crate::numeric::ExactTarget;
use crate::strbuf::StrBuffer;
use crate::validity::Validity;

use super::{Column, ColumnValues};

pub(super) fn finish_vec_buffer<T: Element>(
    vec: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Buffer<T>> {
    let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    let carved = match res.carve_retained(bytes.min(u64::MAX as u128) as u64, role) {
        Ok(c) => c,
        Err(err) => {
            drop(vec);
            res.shrink(bytes.min(u64::MAX as u128) as u64);
            return Err(err);
        }
    };
    Buffer::try_from_vec_with_reservation(vec, carved)
}

pub(super) fn finish_vec_buffer_no_nan<T: Element>(
    vec: Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Buffer<T>> {
    let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    let carved = match res.carve_retained(bytes.min(u64::MAX as u128) as u64, role) {
        Ok(c) => c,
        Err(err) => {
            drop(vec);
            res.shrink(bytes.min(u64::MAX as u128) as u64);
            return Err(err);
        }
    };
    Buffer::try_from_vec_with_reservation_no_nan(vec, carved)
}

pub(super) fn finish_str_vecs(
    offsets: Vec<i64>,
    data: Vec<u8>,
    res: &mut MemoryReservation,
    off_role: &'static str,
    data_role: &'static str,
) -> Result<StrBuffer> {
    let off_bytes = (offsets.capacity() as u128).saturating_mul(8);
    let data_bytes = data.capacity() as u128;
    let off_u64 = off_bytes.min(u64::MAX as u128) as u64;
    let data_u64 = data_bytes.min(u64::MAX as u128) as u64;
    let off_res = match res.carve_retained(off_u64, off_role) {
        Ok(r) => r,
        Err(err) => {
            drop(offsets);
            drop(data);
            res.shrink(off_u64);
            res.shrink(data_u64);
            return Err(err);
        }
    };
    let data_res = match res.carve_retained(data_u64, data_role) {
        Ok(r) => r,
        Err(err) => {
            drop(offsets);
            drop(off_res);
            drop(data);
            res.shrink(data_u64);
            return Err(err);
        }
    };
    StrBuffer::try_from_vecs_with_reservations(offsets, off_res, data, data_res)
}

#[inline]
pub(super) fn drop_and_shrink_vec<T>(vec: Vec<T>, res: &mut MemoryReservation) {
    let bytes = (vec.capacity() as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    drop(vec);
    res.shrink(bytes.min(u64::MAX as u128) as u64);
}

fn push_owner_desc(out: &mut Vec<OwnerDescriptor>, desc: Option<OwnerDescriptor>) -> Result<()> {
    if let Some(d) = desc {
        out.try_reserve(1)
            .map_err(|_| VolasError::allocator_failure(1, "column owner descriptors"))?;
        out.push(d);
    }
    Ok(())
}

impl Column {
    // ── Ownership, leases, and keepalives ────────────────────────────────────

    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.collect_data_owners(out)?;
        self.validity.collect_owners(out)
    }

    pub(crate) fn collect_data_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        match &self.data {
            ColumnValues::F64(b) => push_owner_desc(out, b.owner_descriptor())?,
            ColumnValues::F32(b) => push_owner_desc(out, b.owner_descriptor())?,
            ColumnValues::Bool(b) => push_owner_desc(out, b.owner_descriptor())?,
            ColumnValues::I64(b) | ColumnValues::Datetime(b) => {
                push_owner_desc(out, b.owner_descriptor())?;
            }
            ColumnValues::I32(b) => push_owner_desc(out, b.owner_descriptor())?,
            ColumnValues::Str(sb) => sb.collect_owners(out)?,
        }
        Ok(())
    }

    pub(crate) fn validity_will_collapse_after_growth(
        &self,
        height: usize,
        replaces: bool,
        last_valid: bool,
        appended_has_nulls: bool,
    ) -> bool {
        self.validity
            .will_collapse_after_growth(height, replaces, last_valid, appended_has_nulls)
    }

    pub(crate) fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        if leases.is_empty() {
            return Ok(());
        }
        match &mut self.data {
            ColumnValues::F64(b) => b.attach_leases(leases)?,
            ColumnValues::F32(b) => b.attach_leases(leases)?,
            ColumnValues::Bool(b) => b.attach_leases(leases)?,
            ColumnValues::I64(b) | ColumnValues::Datetime(b) => b.attach_leases(leases)?,
            ColumnValues::I32(b) => b.attach_leases(leases)?,
            ColumnValues::Str(sb) => sb.attach_leases(leases)?,
        }
        self.validity.attach_leases(leases)
    }

    #[doc(hidden)]
    #[inline]
    pub fn is_admitted_on(&self, serving: &MemoryBudget) -> bool {
        let data_ok = match &self.data {
            ColumnValues::F64(b) => b.is_admitted_on(serving),
            ColumnValues::F32(b) => b.is_admitted_on(serving),
            ColumnValues::Bool(b) => b.is_admitted_on(serving),
            ColumnValues::I64(b) | ColumnValues::Datetime(b) => b.is_admitted_on(serving),
            ColumnValues::I32(b) => b.is_admitted_on(serving),
            ColumnValues::Str(sb) => sb.is_admitted_on(serving),
        };
        data_ok && self.validity.is_admitted_on(serving)
    }

    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &MemoryBudget, role: &'static str) -> Result<()> {
        if self.is_admitted_on(serving) {
            return Ok(());
        }
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.attach_leases(&bag)
    }

    pub(crate) fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        match &mut self.data {
            ColumnValues::F64(b) => b.replace_leases_for_ledger(ledger_id, replacement.clone())?,
            ColumnValues::F32(b) => b.replace_leases_for_ledger(ledger_id, replacement.clone())?,
            ColumnValues::Bool(b) => b.replace_leases_for_ledger(ledger_id, replacement.clone())?,
            ColumnValues::I64(b) | ColumnValues::Datetime(b) => {
                b.replace_leases_for_ledger(ledger_id, replacement.clone())?;
            }
            ColumnValues::I32(b) => b.replace_leases_for_ledger(ledger_id, replacement.clone())?,
            ColumnValues::Str(sb) => {
                sb.replace_leases_for_ledger(ledger_id, replacement.clone())?;
            }
        }
        self.validity
            .replace_leases_for_ledger(ledger_id, replacement)
    }

    #[doc(hidden)]
    pub fn try_keepalive(&self) -> Result<KeepAlive> {
        let data_ka = match &self.data {
            ColumnValues::F64(b) => b.try_keepalive()?,
            ColumnValues::F32(b) => b.try_keepalive()?,
            ColumnValues::Bool(b) => b.try_keepalive()?,
            ColumnValues::I64(b) | ColumnValues::Datetime(b) => b.try_keepalive()?,
            ColumnValues::I32(b) => b.try_keepalive()?,
            ColumnValues::Str(sb) => sb.try_keepalive()?,
        };
        let val_ka = self.validity.try_keepalive()?;
        if data_ka.is_empty() {
            return Ok(val_ka);
        }
        if val_ka.is_empty() {
            return Ok(data_ka);
        }
        KeepAlive::try_new(
            (data_ka, val_ka),
            MemoryHold::empty(),
            LeaseBag::empty(),
            "column export keepalive",
        )
    }

    // ── Slicing, gathering, joining, construction ────────────────────────────

    /// Exact O(1) data-buffer floor bytes for slicing `[start, end)` with `spare`
    /// float capacity (excludes optional packed validity so it never over-refuses).
    pub(crate) fn slice_data_floor_bytes(
        &self,
        start: usize,
        end: usize,
        spare: usize,
    ) -> Result<u128> {
        self.slice_payload_bytes(start, end, spare)
    }

    /// Exact UTF-8 payload bytes needed to gather `positions` from a `Str` column
    /// (returns `Ok(0)` for non-`Str` columns). Caller must validate `positions`.
    pub(crate) fn gather_str_payload_bytes(&self, positions: &[usize]) -> Result<usize> {
        let ColumnValues::Str(v) = &self.data else {
            return Ok(0);
        };
        let val = &self.validity;
        let mut payload = 0usize;
        for &i in positions {
            if val.is_valid_in_bounds(i) {
                payload = payload
                    .checked_add(v.get(i).len())
                    .ok_or_else(|| capacity_overflow("string bytes"))?;
            }
        }
        Ok(payload)
    }

    #[doc(hidden)]
    pub fn slice_funded(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        self.slice_on_res(start, end, spare, res, "column slice")
    }

    pub(crate) fn slice_on_res(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Column> {
        let count = crate::bounds::check_range(start, end, self.len(), "column slice")?;
        let data = match &self.data {
            ColumnValues::F64(v) => {
                ColumnValues::F64(v.try_copy_range_funded(start, count, spare, res, role)?)
            }
            ColumnValues::F32(v) => {
                ColumnValues::F32(v.try_copy_range_funded(start, count, spare, res, role)?)
            }
            ColumnValues::Bool(v) => {
                ColumnValues::Bool(v.try_copy_range_funded(start, count, 0, res, role)?)
            }
            ColumnValues::I64(v) => {
                ColumnValues::I64(v.try_copy_range_funded(start, count, 0, res, role)?)
            }
            ColumnValues::I32(v) => {
                ColumnValues::I32(v.try_copy_range_funded(start, count, 0, res, role)?)
            }
            ColumnValues::Datetime(v) => {
                ColumnValues::Datetime(v.try_copy_range_funded(start, count, 0, res, role)?)
            }
            ColumnValues::Str(v) => {
                let sb = if role == "column slice" {
                    v.try_slice_funded(start, end, 0, 0, res)?
                } else {
                    v.try_slice_funded_with_roles(start, end, 0, 0, res, role, role)?
                };
                ColumnValues::Str(sb)
            }
        };
        let validity = self.validity.try_slice_funded(start, end, res)?;
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        let mut res = budget.try_reserve(0, "column slice")?;
        self.slice_funded(start, end, 0, &mut res)
    }

    #[doc(hidden)]
    pub fn gather_funded(
        &self,
        positions: &[usize],
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        self.gather_funded_with_str_payload(positions, None, res)
    }

    pub(crate) fn gather_funded_with_str_payload(
        &self,
        positions: &[usize],
        precomputed_payload: Option<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        self.gather_funded_with_spare(positions, precomputed_payload, 0, 0, res)
    }

    /// Gather rows at already-validated in-bounds `positions` without re-running
    /// `bounds::check_positions`. Caller must guarantee every `pos < self.len()`.
    pub(crate) fn gather_validated_funded(
        &self,
        positions: &[usize],
        precomputed_payload: Option<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        self.gather_validated_with_spare(positions, precomputed_payload, 0, 0, res)
    }

    pub(crate) fn gather_funded_with_spare(
        &self,
        positions: &[usize],
        precomputed_payload: Option<usize>,
        spare_rows: usize,
        spare_bytes: usize,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        crate::bounds::check_positions(positions.iter().copied(), self.len(), "column gather position")?;
        self.gather_validated_with_spare(positions, precomputed_payload, spare_rows, spare_bytes, res)
    }

    fn gather_validated_with_spare(
        &self,
        positions: &[usize],
        precomputed_payload: Option<usize>,
        spare_rows: usize,
        spare_bytes: usize,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        debug_assert!(positions.iter().all(|&i| i < self.len()));
        let count = positions.len();
        let val = &self.validity;
        let dense = !val.has_nulls();
        macro_rules! gather_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let src = $v.as_slice();
                let mut out = try_alloc_exact_vec::<$ty>(count, res, "column values")?;
                if count > 0 {
                    let dst = &mut out.spare_capacity_mut()[..count];
                    if dense {
                        for (slot, &i) in dst.iter_mut().zip(positions) {
                            // SAFETY: caller validated every `i < self.len() == src.len()`.
                            slot.write(unsafe { *src.get_unchecked(i) });
                        }
                    } else {
                        for (slot, &i) in dst.iter_mut().zip(positions) {
                            // SAFETY: caller validated every `i < self.len() == src.len()`.
                            let cell = if val.is_valid_in_bounds(i) {
                                unsafe { *src.get_unchecked(i) }
                            } else {
                                Default::default()
                            };
                            slot.write(cell);
                        }
                    }
                    // SAFETY: every element in `dst[..count]` was initialized above.
                    unsafe { out.set_len(count) };
                }
                ColumnValues::$variant(finish_vec_buffer(out, res, "column values")?)
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(v) => gather_fixed!(v, f64, F64),
            ColumnValues::F32(v) => gather_fixed!(v, f32, F32),
            ColumnValues::Bool(v) => gather_fixed!(v, bool, Bool),
            ColumnValues::I64(v) => gather_fixed!(v, i64, I64),
            ColumnValues::I32(v) => gather_fixed!(v, i32, I32),
            ColumnValues::Datetime(v) => gather_fixed!(v, i64, Datetime),
            ColumnValues::Str(v) => {
                let payload = match precomputed_payload {
                    Some(p) => p,
                    None => self.gather_str_payload_bytes(positions)?,
                };
                let rows_cap = count
                    .checked_add(spare_rows)
                    .ok_or_else(|| capacity_overflow("string offsets"))?;
                let bytes_cap = payload
                    .checked_add(spare_bytes)
                    .ok_or_else(|| capacity_overflow("string bytes"))?;
                let mut builder = FundedStrBuilder::try_with_capacity(rows_cap, bytes_cap, res)?;
                for &i in positions {
                    builder.try_push(if val.is_valid_in_bounds(i) { v.get(i) } else { "" })?;
                }
                ColumnValues::Str(builder.finish()?)
            }
        };
        let validity = self.validity.try_gather_funded(positions, res)?;
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn optional_gather_funded(
        &self,
        positions: &[Option<usize>],
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        crate::bounds::check_optional_positions(
            positions.iter().copied(),
            self.len(),
            "column gather position",
        )?;
        let count = positions.len();
        let val = &self.validity;
        macro_rules! gather_opt {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(count, res, "selected column bytes")?;
                for &pos in positions {
                    let cell = pos
                        .filter(|&i| val.is_valid_in_bounds(i))
                        .map_or_else(Default::default, |i| $v[i]);
                    out.push(cell);
                }
                ColumnValues::$variant(finish_vec_buffer(out, res, "selected column bytes")?)
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(v) => gather_opt!(v, f64, F64),
            ColumnValues::F32(v) => gather_opt!(v, f32, F32),
            ColumnValues::Bool(v) => gather_opt!(v, bool, Bool),
            ColumnValues::I64(v) => gather_opt!(v, i64, I64),
            ColumnValues::I32(v) => gather_opt!(v, i32, I32),
            ColumnValues::Datetime(v) => gather_opt!(v, i64, Datetime),
            ColumnValues::Str(v) => {
                let mut payload = 0usize;
                for &pos in positions {
                    if let Some(i) = pos.filter(|&i| val.is_valid_in_bounds(i)) {
                        payload = payload
                            .checked_add(v.get(i).len())
                            .ok_or_else(|| capacity_overflow("selected string bytes"))?;
                    }
                }
                let mut builder = FundedStrBuilder::try_with_capacity(count, payload, res)?;
                for &pos in positions {
                    let text = pos
                        .filter(|&i| val.is_valid_in_bounds(i))
                        .map_or("", |i| v.get(i));
                    builder.try_push(text)?;
                }
                ColumnValues::Str(builder.finish()?)
            }
        };
        let validity = Validity::try_from_flags_funded(
            positions.iter().map(|&p| p.is_some_and(|i| val.is_valid_in_bounds(i))),
            res,
        )?;
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn join_segments_funded(
        segments: &[(&Column, usize, usize)],
        spare: usize,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        let mut common: Option<DType> = None;
        let mut total_len = 0usize;
        let mut has_nulls = false;
        for &(col, start, end) in segments {
            let seg_len = crate::bounds::check_range(start, end, col.len(), "join segment range")?;
            common = Some(match common {
                None => col.dtype(),
                Some(prev) => Column::history_join_dtype(prev, col.dtype())?,
            });
            total_len = total_len
                .checked_add(seg_len)
                .ok_or_else(|| capacity_overflow("joined column length"))?;
            if seg_len > 0 && col.has_missing() {
                has_nulls = true;
            }
        }
        let dtype = common.unwrap_or(DType::F64);
        let cap = total_len
            .checked_add(spare)
            .ok_or_else(|| capacity_overflow("joined column length"))?;
        if dtype == DType::F64 {
            for &(col, start, end) in segments {
                if let Some(value) = col.inexact_i64_for_float(start, end) {
                    return Err(crate::numeric::err_precision_loss(&value, ExactTarget::F64));
                }
            }
        }
        let all_clean = matches!(dtype, DType::F64 | DType::F32)
            && segments.iter().all(|&(col, start, end)| {
                start == end
                    || (!col.has_missing() && col.known_has_nan() == Some(false))
                    || (!col.dtype().is_float() && !col.has_missing())
            });
        let data = match dtype {
            DType::F64 => {
                let mut out = try_alloc_exact_vec::<f64>(cap, res, "joined column bytes")?;
                for &(col, start, end) in segments {
                    let v = &col.validity;
                    match &col.data {
                        ColumnValues::F64(b) => out.extend_from_slice(&b.as_slice()[start..end]),
                        ColumnValues::F32(b) => {
                            for i in start..end {
                                out.push(if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 });
                            }
                        }
                        ColumnValues::I64(b) => {
                            for i in start..end {
                                out.push(if v.is_valid_in_bounds(i) { b[i] as f64 } else { 0.0 });
                            }
                        }
                        ColumnValues::I32(b) => {
                            for i in start..end {
                                out.push(if v.is_valid_in_bounds(i) { f64::from(b[i]) } else { 0.0 });
                            }
                        }
                        ColumnValues::Bool(b) => {
                            for i in start..end {
                                out.push(if v.is_valid_in_bounds(i) && b[i] { 1.0 } else { 0.0 });
                            }
                        }
                        _ => unreachable!("checked common F64 dtype"),
                    }
                }
                let buf = if all_clean {
                    finish_vec_buffer_no_nan(out, res, "joined column bytes")?
                } else {
                    finish_vec_buffer(out, res, "joined column bytes")?
                };
                ColumnValues::F64(buf)
            }
            DType::F32 => {
                let mut out = try_alloc_exact_vec::<f32>(cap, res, "joined column bytes")?;
                for &(col, start, end) in segments {
                    let ColumnValues::F32(b) = &col.data else {
                        unreachable!("checked common F32 dtype");
                    };
                    out.extend_from_slice(&b.as_slice()[start..end]);
                }
                let buf = if all_clean {
                    finish_vec_buffer_no_nan(out, res, "joined column bytes")?
                } else {
                    finish_vec_buffer(out, res, "joined column bytes")?
                };
                ColumnValues::F32(buf)
            }
            DType::I64 => {
                let mut out = try_alloc_exact_vec::<i64>(cap, res, "joined column bytes")?;
                for &(col, start, end) in segments {
                    match &col.data {
                        ColumnValues::I64(b) => out.extend_from_slice(&b.as_slice()[start..end]),
                        ColumnValues::I32(b) => out.extend(b.as_slice()[start..end].iter().map(|&x| i64::from(x))),
                        ColumnValues::Bool(b) => out.extend(b.as_slice()[start..end].iter().map(|&x| i64::from(x))),
                        _ => unreachable!("checked common I64 dtype"),
                    }
                }
                ColumnValues::I64(finish_vec_buffer(out, res, "joined column bytes")?)
            }
            DType::I32 => {
                let mut out = try_alloc_exact_vec::<i32>(cap, res, "joined column bytes")?;
                for &(col, start, end) in segments {
                    match &col.data {
                        ColumnValues::I32(b) => out.extend_from_slice(&b.as_slice()[start..end]),
                        ColumnValues::Bool(b) => out.extend(b.as_slice()[start..end].iter().map(|&x| i32::from(x))),
                        _ => unreachable!("checked common I32 dtype"),
                    }
                }
                ColumnValues::I32(finish_vec_buffer(out, res, "joined column bytes")?)
            }
            DType::Bool => {
                let mut out = try_alloc_exact_vec::<bool>(cap, res, "joined column bytes")?;
                for &(col, start, end) in segments {
                    let ColumnValues::Bool(b) = &col.data else {
                        unreachable!("checked common Bool dtype");
                    };
                    out.extend_from_slice(&b.as_slice()[start..end]);
                }
                ColumnValues::Bool(finish_vec_buffer(out, res, "joined column bytes")?)
            }
            DType::Datetime => {
                let mut out = try_alloc_exact_vec::<i64>(cap, res, "joined column bytes")?;
                for &(col, start, end) in segments {
                    let ColumnValues::Datetime(b) = &col.data else {
                        unreachable!("checked common Datetime dtype");
                    };
                    out.extend_from_slice(&b.as_slice()[start..end]);
                }
                ColumnValues::Datetime(finish_vec_buffer(out, res, "joined column bytes")?)
            }
            DType::Utf8 => {
                let mut payload = 0usize;
                for &(col, start, end) in segments {
                    let ColumnValues::Str(b) = &col.data else {
                        unreachable!("checked common Utf8 dtype");
                    };
                    for i in start..end {
                        if col.is_valid_in_bounds(i) {
                            payload = payload
                                .checked_add(b.get(i).len())
                                .ok_or_else(|| capacity_overflow("string bytes"))?;
                        }
                    }
                }
                let off_cap = cap
                    .checked_add(1)
                    .ok_or_else(|| capacity_overflow("string offsets"))?;
                let mut offsets = try_alloc_exact_vec::<i64>(off_cap, res, "string offsets")?;
                offsets.push(0);
                let mut data = match try_alloc_exact_vec::<u8>(payload, res, "string bytes") {
                    Ok(v) => v,
                    Err(err) => {
                        drop_and_shrink_vec(offsets, res);
                        return Err(err);
                    }
                };
                for &(col, start, end) in segments {
                    let ColumnValues::Str(b) = &col.data else {
                        unreachable!("checked common Utf8 dtype");
                    };
                    for i in start..end {
                        if col.is_valid_in_bounds(i) {
                            data.extend_from_slice(b.get(i).as_bytes());
                        }
                        let off = i64::try_from(data.len())
                            .map_err(|_| capacity_overflow("string offsets"))?;
                        offsets.push(off);
                    }
                }
                ColumnValues::Str(finish_str_vecs(offsets, data, res, "string offsets", "string bytes")?)
            }
        };
        let validity = if !has_nulls || total_len == 0 {
            Validity::dense()
        } else {
            let mut vb = FundedValidityBuilder::new(total_len, res);
            for &(col, start, end) in segments {
                for i in start..end {
                    vb.push(col.is_valid_in_bounds(i))?;
                }
            }
            vb.finish()?
        };
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn prepend_missing_funded(&self, missing: usize, budget: &MemoryBudget) -> Result<Column> {
        let total = missing
            .checked_add(self.len())
            .ok_or_else(|| capacity_overflow("padded column bytes"))?;
        let mut res = budget.try_reserve(0, "padded column bytes")?;
        macro_rules! prepend_fixed {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(total, &mut res, "padded column bytes")?;
                out.resize(missing, Default::default());
                out.extend_from_slice($v.as_slice());
                ColumnValues::$variant(finish_vec_buffer(out, &mut res, "padded column bytes")?)
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(v) => prepend_fixed!(v, f64, F64),
            ColumnValues::F32(v) => prepend_fixed!(v, f32, F32),
            ColumnValues::Bool(v) => prepend_fixed!(v, bool, Bool),
            ColumnValues::I64(v) => prepend_fixed!(v, i64, I64),
            ColumnValues::I32(v) => prepend_fixed!(v, i32, I32),
            ColumnValues::Datetime(v) => prepend_fixed!(v, i64, Datetime),
            ColumnValues::Str(v) => {
                let mut payload = 0usize;
                for i in 0..self.len() {
                    if self.is_valid_in_bounds(i) {
                        payload = payload
                            .checked_add(v.get(i).len())
                            .ok_or_else(|| capacity_overflow("string bytes"))?;
                    }
                }
                let mut builder = FundedStrBuilder::try_with_capacity(total, payload, &mut res)?;
                builder.try_push_empty(missing)?;
                for i in 0..self.len() {
                    builder.try_push(if self.is_valid_in_bounds(i) { v.get(i) } else { "" })?;
                }
                ColumnValues::Str(builder.finish()?)
            }
        };
        let validity = if !self.has_missing() {
            Validity::missing_prefix(total, missing)
        } else {
            let mut vb = FundedValidityBuilder::new(total, &mut res);
            for _ in 0..missing {
                vb.push(false)?;
            }
            for i in 0..self.len() {
                vb.push(self.is_valid_in_bounds(i))?;
            }
            vb.finish()?
        };
        Ok(Column { data, validity })
    }

    #[doc(hidden)]
    pub fn repeat_first_funded(
        &self,
        count: usize,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        crate::admit_rows(count)?;
        if self.is_empty() {
            return Err(VolasError::Index("cannot repeat a cell from an empty column".into()));
        }
        if !self.is_valid(0) {
            return Column::na_of_funded(self.dtype(), count, res);
        }
        macro_rules! repeat_buf {
            ($v:expr, $ty:ty, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(count, res, "broadcast values")?;
                out.resize(count, $v[0]);
                ColumnValues::$variant(finish_vec_buffer(out, res, "broadcast values")?)
            }};
        }
        let data = match &self.data {
            ColumnValues::F64(v) => repeat_buf!(v, f64, F64),
            ColumnValues::F32(v) => repeat_buf!(v, f32, F32),
            ColumnValues::I64(v) => repeat_buf!(v, i64, I64),
            ColumnValues::I32(v) => repeat_buf!(v, i32, I32),
            ColumnValues::Bool(v) => repeat_buf!(v, bool, Bool),
            ColumnValues::Datetime(v) => {
                let mut out = try_alloc_exact_vec::<i64>(count, res, "broadcast values")?;
                out.resize(count, v[0]);
                let buf = finish_vec_buffer(out, res, "broadcast values")?;
                return Column::from_datetime_buffer(buf, Validity::dense());
            }
            ColumnValues::Str(v) => {
                let cell = v.get(0);
                let payload = cell
                    .len()
                    .checked_mul(count)
                    .ok_or_else(|| capacity_overflow("string bytes"))?;
                let mut builder = FundedStrBuilder::try_with_capacity(count, payload, res)?;
                for _ in 0..count {
                    builder.try_push(cell)?;
                }
                ColumnValues::Str(builder.finish()?)
            }
        };
        Ok(Column { data, validity: Validity::dense() })
    }

    #[doc(hidden)]
    pub fn str_from_options_funded<'a>(
        iter: impl ExactSizeIterator<Item = Option<&'a str>> + Clone,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        let count = iter.len();
        let mut payload = 0usize;
        for s in iter.clone().flatten() {
            payload = payload
                .checked_add(s.len())
                .ok_or_else(|| capacity_overflow("string bytes"))?;
        }
        let mut builder = FundedStrBuilder::try_with_capacity(count, payload, res)?;
        for item in iter.clone() {
            builder.try_push(item.unwrap_or(""))?;
        }
        let strbuf = builder.finish()?;
        let validity = Validity::try_from_flags_funded(iter.map(|item| item.is_some()), res)?;
        Ok(Column { data: ColumnValues::Str(strbuf), validity })
    }

    #[doc(hidden)]
    pub fn na_of_funded(
        dtype: DType,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Column> {
        macro_rules! na_fixed {
            ($ty:ty, $val:expr, $variant:ident) => {{
                let mut out = try_alloc_exact_vec::<$ty>(len, res, "missing column values")?;
                out.resize(len, $val);
                ColumnValues::$variant(finish_vec_buffer(out, res, "missing column values")?)
            }};
        }
        let data = match dtype {
            DType::F64 => na_fixed!(f64, 0.0, F64),
            DType::F32 => na_fixed!(f32, 0.0, F32),
            DType::I64 => na_fixed!(i64, 0, I64),
            DType::I32 => na_fixed!(i32, 0, I32),
            DType::Bool => na_fixed!(bool, false, Bool),
            DType::Datetime => na_fixed!(i64, 0, Datetime),
            DType::Utf8 => ColumnValues::Str(StrBuffer::try_empty_cells_funded(len, res)?),
        };
        Ok(Column { data, validity: Validity::missing_prefix(len, len) })
    }
}
