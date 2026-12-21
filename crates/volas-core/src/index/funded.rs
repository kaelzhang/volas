//! AR7 quantized-reservation index construction, validation, selection,
//! localization, and cross-ledger ownership hooks.

use std::sync::Arc;

use crate::budget::{
    try_alloc_exact_string, try_alloc_exact_vec, HeldString, LeaseBag, MemoryBudget,
    MemoryReservation, OwnerDescriptor, ReservationHashSet, TrackedHandle,
};
use crate::buffer::Buffer;
use crate::column::Column;
use crate::datetime::NAT;
use crate::dtype::DType;
use crate::strbuf::FundedStrBuilder;
use crate::tz::Tz;
use crate::{Result, VolasError};

use super::storage::{
    datetime_order_error, duplicate_label_error, require_no_missing_labels, validate_range,
};
use super::{Index, IndexKind, IndexName, LabelOrder, LabelRun};

fn order_of_unique_labels<R: LabelRun + ?Sized>(labels: &R) -> LabelOrder {
    if labels.strictly(true) {
        LabelOrder {
            increasing: true,
            decreasing: labels.count() <= 1,
        }
    } else if labels.strictly(false) {
        LabelOrder {
            increasing: labels.count() <= 1,
            decreasing: true,
        }
    } else {
        LabelOrder::NONE
    }
}

fn require_unique_labels_funded<R: LabelRun + ?Sized>(
    labels: &R,
    kind: &str,
    budget: &MemoryBudget,
) -> Result<LabelOrder> {
    if labels.strictly(true) {
        return Ok(LabelOrder {
            increasing: true,
            decreasing: labels.count() <= 1,
        });
    }
    if labels.strictly(false) {
        return Ok(LabelOrder {
            increasing: labels.count() <= 1,
            decreasing: true,
        });
    }
    let total = labels.count();
    let mut seen = ReservationHashSet::<&R::Label>::try_with_capacity(
        0,
        budget,
        "index label uniqueness table",
    )?;
    for i in 0..total {
        let label = labels.at(i);
        if !seen.try_insert(label)? {
            return Err(duplicate_label_error(kind));
        }
    }
    Ok(LabelOrder::NONE)
}

fn validate_datetime_slice_funded(labels: &[i64], budget: &MemoryBudget) -> Result<LabelOrder> {
    if labels.first() == Some(&NAT) || labels.windows(2).any(|w| w[1] == NAT || w[0] >= w[1]) {
        if labels.contains(&NAT) {
            return Err(VolasError::Value(
                "a DatetimeIndex must be without NaT; drop or fill the missing index timestamps first".into(),
            ));
        }
        require_unique_labels_funded(labels, "datetime", budget)?;
        return Err(datetime_order_error());
    }
    Ok(LabelOrder::ascending(labels.len()))
}

fn validate_kind_funded(kind: &IndexKind, budget: &MemoryBudget) -> Result<LabelOrder> {
    match kind {
        IndexKind::Datetime(labels, _) => validate_datetime_slice_funded(labels.as_slice(), budget),
        IndexKind::Int64(labels) => require_unique_labels_funded(labels.as_slice(), "int64", budget),
        IndexKind::IntRange(labels) => Ok(labels.order()),
        IndexKind::Str(labels) => require_unique_labels_funded(&labels.cells(), "str", budget),
        IndexKind::Range { start, len } => {
            validate_range(*start, *len)?;
            Ok(LabelOrder::ascending(*len))
        }
    }
}

fn fund_index_name(name: Option<&str>, res: &mut MemoryReservation) -> Result<Option<IndexName>> {
    let Some(text) = name else {
        return Ok(None);
    };
    let mut s = try_alloc_exact_string(text.len(), res, "index name")?;
    s.push_str(text);
    let cap = s.capacity() as u64;
    let carved = res.carve_retained(cap, "index name")?;
    let handle = TrackedHandle::try_new(s, carved, cap, "index name")?;
    Ok(Some(IndexName::Held(handle)))
}

fn clone_index_name_funded(
    name: Option<&IndexName>,
    res: &mut MemoryReservation,
) -> Result<Option<IndexName>> {
    match name {
        None => Ok(None),
        Some(IndexName::Held(h)) => Ok(Some(IndexName::Held(h.clone()))),
        Some(other) => fund_index_name(Some(other.as_str()), res),
    }
}

impl Index {
    /// Validate `kind` and construct an [`Index`] against an AR7 `budget`.
    /// Any existing backing storage in `kind` is admitted onto `budget`.
    #[doc(hidden)]
    pub fn new_funded(
        name: Option<String>,
        kind: IndexKind,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let order = validate_kind_funded(&kind, budget)?;
        let mut res = budget.try_reserve(0, "index name")?;
        let held_name = fund_index_name(name.as_deref(), &mut res)?;
        let mut idx = Self {
            name: held_name,
            kind,
            order,
        };
        idx.admit_on(budget, "index labels")?;
        Ok(idx)
    }

    /// Construct an [`Index`] transferring ownership of a [`HeldString`] name
    /// (zero extra copy or double charge; AR7 §6.3).
    #[doc(hidden)]
    pub fn with_held_name(mut self, name: Option<HeldString>) -> Result<Self> {
        self.name = match name {
            None => None,
            Some(held) => {
                let (s, hold) = held.into_parts();
                let cap = s.capacity() as u64;
                // Wrap into `TrackedHandle` via `RefHandle` preserving `MemoryHold`
                // directly without dropping `s` before `hold`.
                let res_dummy = hold;
                let inner = crate::budget::RefHandle::try_new(s, (res_dummy, cap), "index name")?;
                Some(IndexName::Held(TrackedHandle::from_raw(inner)))
            }
        };
        Ok(self)
    }

    /// Validate an `i64` slice as unique labels against `budget`.
    #[doc(hidden)]
    pub fn validate_i64_slice_funded(labels: &[i64], budget: &MemoryBudget) -> Result<()> {
        require_unique_labels_funded(labels, "int64", budget)?;
        Ok(())
    }

    /// Validate a string slice as unique labels against `budget`.
    #[doc(hidden)]
    pub fn validate_str_slice_funded(labels: &[&str], budget: &MemoryBudget) -> Result<()> {
        require_unique_labels_funded(labels, "str", budget)?;
        Ok(())
    }

    /// Validate a datetime slice as strictly increasing & non-NaT against `budget`.
    #[doc(hidden)]
    pub fn validate_datetime_slice_funded(labels: &[i64], budget: &MemoryBudget) -> Result<()> {
        validate_datetime_slice_funded(labels, budget)?;
        Ok(())
    }

    /// Build a validated [`Index`] from a [`Column`] against an AR7 `budget`.
    #[doc(hidden)]
    pub fn from_column_tz_funded(col: &Column, tz: Tz, budget: &MemoryBudget) -> Result<Self> {
        col.dtype().check_label()?;
        let kind_name = match col.dtype() {
            DType::Datetime => "datetime",
            DType::I64 => "int64",
            DType::I32 => "int32",
            DType::Utf8 => "str",
            _ => unreachable!("refused by DType::check_label"),
        };
        require_no_missing_labels(col, kind_name)?;
        let mut res = budget.try_reserve(0, "integer index labels")?;
        let kind = col.to_index_kind_funded(tz, budget, &mut res)?;
        let order = validate_kind_funded(&kind, budget)?;
        Ok(Self {
            name: None,
            kind,
            order,
        })
    }

    /// Materialize integer/datetime/range labels into an exact-capacity `Vec<i64>`
    /// funded on `res`.
    #[doc(hidden)]
    pub fn to_i64_labels_funded(
        &self,
        res: &mut MemoryReservation,
    ) -> Result<Vec<i64>> {
        let len = self.len();
        let mut out = try_alloc_exact_vec::<i64>(len, res, "index labels")?;
        match &self.kind {
            IndexKind::Range { start, len } => {
                for i in 0..*len {
                    out.push(*start + i as i64);
                }
            }
            IndexKind::IntRange(labels) => {
                for i in 0..labels.len() {
                    out.push(labels.at(i));
                }
            }
            IndexKind::Int64(values) | IndexKind::Datetime(values, _) => {
                out.extend_from_slice(values.as_slice());
            }
            IndexKind::Str(_) => {
                return Err(VolasError::DType(
                    "string index cannot be materialized as int64 labels".into(),
                ));
            }
        }
        Ok(out)
    }

    /// Bytes required to clone this index's name onto a reservation (`0` when absent or `Held`).
    #[inline]
    pub(crate) fn name_clone_bytes(&self) -> u128 {
        match &self.name {
            None | Some(IndexName::Held(_)) => 0,
            Some(other) => other.as_str().len() as u128,
        }
    }

    /// Exact O(1) data floor for slicing `[start, end)` of this index.
    #[inline]
    pub(crate) fn slice_data_floor_bytes(&self, start: usize, end: usize) -> u128 {
        let len = end.saturating_sub(start);
        let labels = match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => 0,
            IndexKind::Int64(_) | IndexKind::Datetime(_, _) => (len as u128).saturating_mul(8),
            IndexKind::Str(values) => values.slice_bytes(start, end),
        };
        labels.saturating_add(self.name_clone_bytes())
    }

    /// O(1) metadata floor for gathering `count` rows from this index (Str offsets only).
    #[inline]
    pub(crate) fn take_meta_floor_bytes(&self, count: usize) -> u128 {
        let labels = match &self.kind {
            IndexKind::Range { .. }
            | IndexKind::IntRange(_)
            | IndexKind::Int64(_)
            | IndexKind::Datetime(_, _) => (count as u128).saturating_mul(8),
            IndexKind::Str(_) => ((count as u128).saturating_add(1)).saturating_mul(8),
        };
        labels.saturating_add(self.name_clone_bytes())
    }

    /// Exact UTF-8 payload bytes needed to gather `positions` from a `Str` index.
    pub(crate) fn take_str_payload_bytes(&self, positions: &[usize]) -> Result<usize> {
        match &self.kind {
            IndexKind::Str(values) => {
                let mut total = 0usize;
                for &p in positions {
                    total = total
                        .checked_add(values.get(p).len())
                        .ok_or_else(|| crate::budget::capacity_overflow("string bytes"))?;
                }
                Ok(total)
            }
            _ => Ok(0),
        }
    }

    /// Slice `[start, end)` of this index onto `budget`.
    #[doc(hidden)]
    pub fn slice_funded(&self, start: usize, end: usize, budget: &MemoryBudget) -> Result<Self> {
        let mut res = budget.try_reserve(0, "index slice")?;
        self.slice_on_res(start, end, &mut res)
    }

    /// Slice `[start, end)` of this index onto an existing `res`.
    pub(crate) fn slice_on_res(
        &self,
        start: usize,
        end: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        self.slice_on_res_with_role(start, end, res, "index slice")
    }

    /// Slice `[start, end)` of this index onto an existing `res` using `role`
    /// for allocator and reservation error reporting.
    pub(crate) fn slice_on_res_with_role(
        &self,
        start: usize,
        end: usize,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<Self> {
        let len = end.saturating_sub(start);
        let name = clone_index_name_funded(self.name.as_ref(), res)?;
        let kind = match &self.kind {
            IndexKind::Range { start: s, .. } => IndexKind::Range {
                start: *s + start as i64,
                len,
            },
            IndexKind::IntRange(labels) => IndexKind::IntRange(labels.slice(start, end)),
            IndexKind::Int64(values) => {
                let buf = values.try_copy_range_funded(start, len, 0, res, role)?;
                IndexKind::Int64(buf)
            }
            IndexKind::Datetime(values, tz) => {
                let buf = values.try_copy_range_funded(start, len, 0, res, role)?;
                IndexKind::Datetime(buf, tz.clone())
            }
            IndexKind::Str(values) => {
                let sb = if role == "index slice" {
                    values.try_slice_funded(start, end, 0, 0, res)?
                } else {
                    values.try_slice_funded_with_roles(start, end, 0, 0, res, role, role)?
                };
                IndexKind::Str(sb)
            }
        };
        let order = if len <= 1 {
            LabelOrder::EMPTY
        } else {
            self.order
        };
        Ok(Self { name, kind, order })
    }

    /// Gather `positions` from this index onto `budget`.
    #[doc(hidden)]
    pub fn take_funded(&self, positions: &[usize], budget: &MemoryBudget) -> Result<Self> {
        let mut res = budget.try_reserve(0, "index take")?;
        let (name, kind) = self.take_parts_on_res(positions, None, &mut res)?;
        let order = validate_kind_funded(&kind, budget)?;
        Ok(Self { name, kind, order })
    }

    /// Gather already-validated unique `positions` onto an existing `res`
    /// (skips redundant hash-set uniqueness check since `positions` are unique
    /// and `self` already holds unique labels).
    pub(crate) fn take_on_res_validated(
        &self,
        positions: &[usize],
        precomputed_str_payload: Option<usize>,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let (name, kind) = self.take_parts_on_res(positions, precomputed_str_payload, res)?;
        let order = match &kind {
            IndexKind::Datetime(labels, _) => LabelOrder::ascending(labels.len()),
            IndexKind::Int64(labels) => order_of_unique_labels(labels.as_slice()),
            IndexKind::Str(labels) => order_of_unique_labels(&labels.cells()),
            IndexKind::IntRange(labels) => labels.order(),
            IndexKind::Range { len, .. } => LabelOrder::ascending(*len),
        };
        Ok(Self { name, kind, order })
    }

    fn take_parts_on_res(
        &self,
        positions: &[usize],
        precomputed_str_payload: Option<usize>,
        res: &mut MemoryReservation,
    ) -> Result<(Option<IndexName>, IndexKind)> {
        let len = positions.len();
        let name = clone_index_name_funded(self.name.as_ref(), res)?;
        let kind = match &self.kind {
            IndexKind::Range { start, .. } => {
                let mut out = try_alloc_exact_vec::<i64>(len, res, "index labels")?;
                for &p in positions {
                    out.push(*start + p as i64);
                }
                let bytes = (out.capacity() as u128).saturating_mul(8);
                let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, "index labels")?;
                IndexKind::Int64(Buffer::try_from_vec_with_reservation(out, carved)?)
            }
            IndexKind::IntRange(labels) => {
                let mut out = try_alloc_exact_vec::<i64>(len, res, "index labels")?;
                for &p in positions {
                    out.push(labels.at(p));
                }
                let bytes = (out.capacity() as u128).saturating_mul(8);
                let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, "index labels")?;
                IndexKind::Int64(Buffer::try_from_vec_with_reservation(out, carved)?)
            }
            IndexKind::Int64(values) => {
                let src = values.as_slice();
                let mut out = try_alloc_exact_vec::<i64>(len, res, "index labels")?;
                for &p in positions {
                    out.push(src[p]);
                }
                let bytes = (out.capacity() as u128).saturating_mul(8);
                let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, "index labels")?;
                IndexKind::Int64(Buffer::try_from_vec_with_reservation(out, carved)?)
            }
            IndexKind::Datetime(values, tz) => {
                let src = values.as_slice();
                let mut out = try_alloc_exact_vec::<i64>(len, res, "index labels")?;
                for &p in positions {
                    out.push(src[p]);
                }
                let bytes = (out.capacity() as u128).saturating_mul(8);
                let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, "index labels")?;
                IndexKind::Datetime(Buffer::try_from_vec_with_reservation(out, carved)?, tz.clone())
            }
            IndexKind::Str(values) => {
                let total_bytes = match precomputed_str_payload {
                    Some(p) => p,
                    None => self.take_str_payload_bytes(positions)?,
                };
                let mut builder = FundedStrBuilder::try_with_capacity(len, total_bytes, res)?;
                for &p in positions {
                    builder.try_push(values.get(p))?;
                }
                IndexKind::Str(builder.finish()?)
            }
        };
        Ok((name, kind))
    }

    /// Localize a `DatetimeIndex` onto an AR7 `budget`.
    #[doc(hidden)]
    pub fn tz_localize_funded(&self, tz: Option<Tz>, budget: &MemoryBudget) -> Result<Self> {
        let (values, cur) = match &self.kind {
            IndexKind::Datetime(v, cur) => (v, cur),
            _ => return Err(VolasError::DType("tz_localize requires a DatetimeIndex".into())),
        };
        let target = match tz {
            Some(_) if cur.is_aware() => {
                return Err(VolasError::DType(format!(
                    "index is already tz-aware ({}); use tz_convert",
                    cur.name()
                )));
            }
            Some(target) => target,
            None if !cur.is_aware() => {
                let mut out = self.clone();
                out.admit_on(budget, "tz_localize index")?;
                return Ok(out);
            }
            None => Tz::Naive,
        };
        let mut res = budget.try_reserve(
            (values.len() as u128).saturating_mul(8),
            "tz_localize index",
        )?;
        let shifted = target.localize_values_funded(values.as_slice(), cur, &mut res)?;
        let bytes = (shifted.capacity() as u128).saturating_mul(8);
        let carved = res.carve_retained(bytes.min(u64::MAX as u128) as u64, "tz_localize index")?;
        let buffer = Buffer::try_from_vec_with_reservation(shifted, carved)?;
        let kind = IndexKind::Datetime(buffer, target);
        let order = validate_kind_funded(&kind, budget)?;
        let name = clone_index_name_funded(self.name.as_ref(), &mut res)?;
        Ok(Self { name, kind, order })
    }

    /// Sort-order permutation of labels funded on `res`.
    #[doc(hidden)]
    pub fn argsort_funded(
        &self,
        ascending: bool,
        res: &mut MemoryReservation,
    ) -> Result<Vec<usize>> {
        let len = self.len();
        let mut order = try_alloc_exact_vec::<usize>(len, res, "index argsort")?;
        if ascending && self.order.increasing {
            order.extend(0..len);
            return Ok(order);
        }
        if !ascending && self.order.decreasing {
            order.extend(0..len);
            return Ok(order);
        }
        if (ascending && self.order.decreasing) || (!ascending && self.order.increasing) {
            order.extend((0..len).rev());
            return Ok(order);
        }
        order.extend(0..len);
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {}
            IndexKind::Int64(v) | IndexKind::Datetime(v, _) => {
                let s = v.as_slice();
                if ascending {
                    order.sort_by_key(|&i| s[i]);
                } else {
                    order.sort_by(|&a, &b| s[b].cmp(&s[a]));
                }
            }
            IndexKind::Str(v) => {
                if ascending {
                    order.sort_by(|&a, &b| v.get(a).cmp(v.get(b)));
                } else {
                    order.sort_by(|&a, &b| v.get(b).cmp(v.get(a)));
                }
            }
        }
        Ok(order)
    }

    /// Collect AR7 owner descriptors for label storage, held name, and named TZ rules.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(IndexName::Held(h)) = &self.name {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "index owner descriptors"))?;
            out.push(h.descriptor());
        }
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {}
            IndexKind::Int64(values) => {
                if let Some(d) = values.owner_descriptor() {
                    out.try_reserve(1)
                        .map_err(|_| VolasError::allocator_failure(1, "index owner descriptors"))?;
                    out.push(d);
                }
            }
            IndexKind::Datetime(values, tz) => {
                if let Some(d) = values.owner_descriptor() {
                    out.try_reserve(1)
                        .map_err(|_| VolasError::allocator_failure(1, "index owner descriptors"))?;
                    out.push(d);
                }
                if let Tz::Named(rules) = tz {
                    let bytes = rules.storage_bytes().min(u64::MAX as u128) as u64;
                    if bytes > 0 {
                        out.try_reserve(1).map_err(|_| {
                            VolasError::allocator_failure(1, "index owner descriptors")
                        })?;
                        out.push(OwnerDescriptor {
                            owner_id: Arc::as_ptr(rules).addr(),
                            ledger_id: None,
                            chargeable_bytes: bytes,
                            excluded: false,
                        });
                    }
                }
            }
            IndexKind::Str(values) => {
                values.collect_owners(out)?;
            }
        }
        Ok(())
    }

    /// Visit each chargeable backing `owner_id` owned by this index (label
    /// buffers, held name, and named TZ rules) without heap allocation.
    pub(crate) fn for_each_owner_id(&self, mut f: impl FnMut(usize) -> Result<()>) -> Result<()> {
        if let Some(IndexName::Held(h)) = &self.name {
            f(h.owner_id())?;
        }
        match &self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => {}
            IndexKind::Int64(values) => {
                if let Some(d) = values.owner_descriptor() {
                    if !d.excluded && d.chargeable_bytes > 0 {
                        f(d.owner_id)?;
                    }
                }
            }
            IndexKind::Datetime(values, tz) => {
                if let Some(d) = values.owner_descriptor() {
                    if !d.excluded && d.chargeable_bytes > 0 {
                        f(d.owner_id)?;
                    }
                }
                if let Tz::Named(rules) = tz {
                    if rules.storage_bytes() > 0 {
                        f(Arc::as_ptr(rules).addr())?;
                    }
                }
            }
            IndexKind::Str(values) => {
                let (offsets, data) = values.buffers();
                if let Some(d) = offsets.owner_descriptor() {
                    if !d.excluded && d.chargeable_bytes > 0 {
                        f(d.owner_id)?;
                    }
                }
                if let Some(d) = data.owner_descriptor() {
                    if !d.excluded && d.chargeable_bytes > 0 {
                        f(d.owner_id)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Attach serving leases onto this index's backing buffers (per-owner).
    #[doc(hidden)]
    pub fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        match &mut self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => Ok(()),
            IndexKind::Int64(values) | IndexKind::Datetime(values, _) => {
                values.attach_leases(leases)
            }
            IndexKind::Str(values) => values.attach_leases(leases),
        }
    }

    /// Replace serving leases on `ledger_id` for this index's backing buffers (per-owner).
    #[doc(hidden)]
    pub fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        match &mut self.kind {
            IndexKind::Range { .. } | IndexKind::IntRange(_) => Ok(()),
            IndexKind::Int64(values) | IndexKind::Datetime(values, _) => {
                values.replace_leases_for_ledger(ledger_id, replacement)
            }
            IndexKind::Str(values) => values.replace_leases_for_ledger(ledger_id, replacement),
        }
    }

    /// Admit this index's backing owners onto `serving`.
    #[doc(hidden)]
    pub fn admit_on(&mut self, serving: &MemoryBudget, role: &'static str) -> Result<()> {
        let mut owners = Vec::new();
        self.collect_owners(&mut owners)?;
        let bag = LeaseBag::admit_owners(owners, serving, role)?;
        self.attach_leases(&bag)
    }
}
