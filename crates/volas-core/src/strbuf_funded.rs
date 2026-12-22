//! AR7 quantized-reservation UTF-8 column builders and ownership hooks for [`StrBuffer`].

use crate::budget::{
    try_alloc_exact_vec, try_extend_exact_vec, try_push_exact_vec, KeepAlive, LeaseBag,
    MemoryBudget, MemoryHold, MemoryReservation, OwnerDescriptor,
};
use crate::buffer::Buffer;
use crate::budget::capacity_overflow;
use crate::{Result, VolasError};

use super::StrBuffer;

/// Exact-capacity incremental UTF-8 builder funded on a [`MemoryReservation`].
#[doc(hidden)]
pub struct FundedStrBuilder<'r> {
    offsets: Vec<i64>,
    data: Vec<u8>,
    res: &'r mut MemoryReservation,
}

impl<'r> FundedStrBuilder<'r> {
    /// Allocate exact-capacity offset (`rows_hint + 1`) and UTF-8 data buffers
    /// on `res`, charging before allocating.
    pub fn try_with_capacity(
        rows_hint: usize,
        data_bytes_hint: usize,
        res: &'r mut MemoryReservation,
    ) -> Result<Self> {
        let off_cap = rows_hint
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let mut offsets = try_alloc_exact_vec::<i64>(off_cap, res, "string offsets")?;
        offsets.push(0);
        let data = match try_alloc_exact_vec::<u8>(data_bytes_hint, res, "string bytes") {
            Ok(data) => data,
            Err(err) => {
                let off_bytes = (offsets.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<i64>() as u128)
                    .min(u64::MAX as u128) as u64;
                drop(offsets);
                res.shrink(off_bytes);
                return Err(err);
            }
        };
        Ok(Self { offsets, data, res })
    }

    /// Push one UTF-8 cell, growing exact capacities on `res` before reallocating.
    #[inline]
    pub fn try_push(&mut self, cell: &str) -> Result<()> {
        let prev_data_len = self.data.len();
        if !cell.is_empty() {
            try_extend_exact_vec(&mut self.data, cell.as_bytes(), self.res, "string bytes")?;
        }
        let end = match i64::try_from(self.data.len()) {
            Ok(end) => end,
            Err(_) => {
                self.data.truncate(prev_data_len);
                return Err(capacity_overflow("string offsets"));
            }
        };
        if let Err(err) = try_push_exact_vec(&mut self.offsets, end, self.res, "string offsets") {
            self.data.truncate(prev_data_len);
            return Err(err);
        }
        Ok(())
    }

    /// Push `count` empty string cells (used for NA/padding).
    pub fn try_push_empty(&mut self, count: usize) -> Result<()> {
        let end = i64::try_from(self.data.len())
            .map_err(|_| capacity_overflow("string offsets"))?;
        for _ in 0..count {
            try_push_exact_vec(&mut self.offsets, end, self.res, "string offsets")?;
        }
        Ok(())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Publish into a [`StrBuffer`], carving exact retained holds for `offsets`
    /// and `data` from `self.res` without releasing credit while storage is live.
    pub fn finish(mut self) -> Result<StrBuffer> {
        let offsets = std::mem::take(&mut self.offsets);
        let data = std::mem::take(&mut self.data);
        let off_bytes = (offsets.capacity() as u128)
            .saturating_mul(std::mem::size_of::<i64>() as u128)
            .min(u64::MAX as u128) as u64;
        let data_bytes = (data.capacity() as u128).min(u64::MAX as u128) as u64;
        let off_res = match self.res.carve_retained(off_bytes, "string offsets") {
            Ok(r) => r,
            Err(err) => {
                drop(offsets);
                drop(data);
                self.res.shrink(off_bytes.saturating_add(data_bytes));
                return Err(err);
            }
        };
        let data_res = match self.res.carve_retained(data_bytes, "string bytes") {
            Ok(r) => r,
            Err(err) => {
                drop(offsets);
                drop(off_res);
                drop(data);
                self.res.shrink(data_bytes);
                return Err(err);
            }
        };
        StrBuffer::try_from_vecs_with_reservations(offsets, off_res, data, data_res)
    }
}

impl Drop for FundedStrBuilder<'_> {
    fn drop(&mut self) {
        let offsets = std::mem::take(&mut self.offsets);
        let data = std::mem::take(&mut self.data);
        let off_bytes = (offsets.capacity() as u128)
            .saturating_mul(std::mem::size_of::<i64>() as u128);
        let data_bytes = data.capacity() as u128;
        let total = off_bytes.saturating_add(data_bytes).min(u64::MAX as u128) as u64;
        drop(offsets);
        drop(data);
        if total > 0 {
            self.res.shrink(total);
        }
    }
}

impl StrBuffer {
    /// Atomically publish `(offsets, data)` vectors with their backing
    /// reservations into a [`StrBuffer`] (AR7 §5.1).
    #[doc(hidden)]
    pub fn try_from_vecs_with_reservations(
        offsets: Vec<i64>,
        off_res: MemoryReservation,
        data: Vec<u8>,
        data_res: MemoryReservation,
    ) -> Result<Self> {
        let offsets = match Buffer::try_from_vec_with_reservation(offsets, off_res) {
            Ok(b) => b,
            Err(err) => {
                drop(data);
                drop(data_res);
                return Err(err);
            }
        };
        let data = Buffer::try_from_vec_with_reservation(data, data_res)?;
        Ok(Self { offsets, data })
    }

    /// Build `count` empty string cells with zero UTF-8 payload bytes on `res`.
    #[doc(hidden)]
    pub fn try_empty_cells_funded(
        count: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let off_len = count
            .checked_add(1)
            .ok_or_else(|| capacity_overflow("string offsets"))?;
        let mut offsets = try_alloc_exact_vec::<i64>(off_len, res, "string offsets")?;
        offsets.resize(off_len, 0);
        let off_bytes = (offsets.capacity() as u128).saturating_mul(std::mem::size_of::<i64>() as u128);
        let off_res = res.carve_retained(off_bytes.min(u64::MAX as u128) as u64, "string offsets")?;
        let offsets = Buffer::try_from_vec_with_reservation(offsets, off_res)?;
        Ok(Self {
            offsets,
            data: Buffer::empty(),
        })
    }

    /// Copy `[start, end)` into a fresh owned [`StrBuffer`] with optional
    /// trailing row/byte spare capacity funded on `res`.
    pub(crate) fn try_slice_funded(
        &self,
        start: usize,
        end: usize,
        spare_rows: usize,
        spare_bytes: usize,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        self.try_slice_funded_with_roles(
            start,
            end,
            spare_rows,
            spare_bytes,
            res,
            "string offsets",
            "string bytes",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_slice_funded_with_roles(
        &self,
        start: usize,
        end: usize,
        spare_rows: usize,
        spare_bytes: usize,
        res: &mut MemoryReservation,
        off_role: &'static str,
        data_role: &'static str,
    ) -> Result<Self> {
        let rows = end.saturating_sub(start);
        let base = self.offsets[start];
        let tail = self.offsets[end];
        let start_u = usize::try_from(base).map_err(|_| capacity_overflow(data_role))?;
        let end_u = usize::try_from(tail).map_err(|_| capacity_overflow(data_role))?;
        let payload = usize::try_from(tail - base)
            .map_err(|_| capacity_overflow(data_role))?;
        let off_cap = rows
            .checked_add(1)
            .and_then(|n| n.checked_add(spare_rows))
            .ok_or_else(|| capacity_overflow(off_role))?;
        let data_cap = payload
            .checked_add(spare_bytes)
            .ok_or_else(|| capacity_overflow(data_role))?;
        let mut offsets = try_alloc_exact_vec::<i64>(off_cap, res, off_role)?;
        let mut data = match try_alloc_exact_vec::<u8>(data_cap, res, data_role) {
            Ok(data) => data,
            Err(err) => {
                let off_bytes = (offsets.capacity() as u128)
                    .saturating_mul(std::mem::size_of::<i64>() as u128)
                    .min(u64::MAX as u128) as u64;
                drop(offsets);
                res.shrink(off_bytes);
                return Err(err);
            }
        };
        data.extend_from_slice(&self.data.as_slice()[start_u..end_u]);
        for &off in &self.offsets.as_slice()[start..=end] {
            offsets.push(off - base);
        }
        let off_bytes = (offsets.capacity() as u128).saturating_mul(std::mem::size_of::<i64>() as u128);
        let data_bytes = data.capacity() as u128;
        let off_res = res.carve_retained(off_bytes.min(u64::MAX as u128) as u64, off_role)?;
        let data_res = res.carve_retained(data_bytes.min(u64::MAX as u128) as u64, data_role)?;
        Self::try_from_vecs_with_reservations(offsets, off_res, data, data_res)
    }

    /// Prepare in-place geometric capacity for appending `rows` strings totaling
    /// `bytes` net UTF-8 bytes (or replacing the last row) funded on `res`.
    pub(crate) fn prepare_growth(
        &mut self,
        rows: usize,
        bytes: usize,
        replaces: bool,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        self.prepare_growth_with_role(rows, bytes, replaces, res, "column growth")
    }

    pub(crate) fn prepare_growth_with_role(
        &mut self,
        rows: usize,
        bytes: usize,
        replaces: bool,
        res: &mut MemoryReservation,
        role: &'static str,
    ) -> Result<()> {
        let cells = self.len();
        let last = if replaces && cells > 0 { cells - 1 } else { cells };
        self.offsets
            .try_reserve_from_funded_with_role(last + 1, rows, res, role)?;
        if self.releases_empty_payload(rows, bytes, replaces) {
            self.data = Buffer::empty();
            return Ok(());
        }
        let start = self
            .offsets
            .get(last)
            .map_or(self.data.len(), |&offset| offset as usize);
        self.data
            .try_reserve_from_funded_with_role(start, bytes, res, role)
    }

    /// Collect AR7 owner descriptors for `offsets` and `data`.
    #[doc(hidden)]
    pub fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        for desc in [self.offsets.owner_descriptor(), self.data.owner_descriptor()]
            .into_iter()
            .flatten()
        {
            out.try_reserve(1)
                .map_err(|_| VolasError::allocator_failure(1, "string owner descriptors"))?;
            out.push(desc);
        }
        Ok(())
    }

    /// Attach serving leases onto both `offsets` and `data` buffers (per-owner).
    pub(crate) fn attach_leases(&mut self, leases: &LeaseBag) -> Result<()> {
        self.offsets.attach_leases(leases)?;
        self.data.attach_leases(leases)
    }

    /// Replace serving leases on `ledger_id` for both `offsets` and `data` buffers (per-owner).
    pub(crate) fn replace_leases_for_ledger(
        &mut self,
        ledger_id: usize,
        replacement: LeaseBag,
    ) -> Result<()> {
        self.offsets
            .replace_leases_for_ledger(ledger_id, replacement.clone())?;
        self.data.replace_leases_for_ledger(ledger_id, replacement)
    }

    /// Returns `true` if both backing buffers are already admitted onto `serving`
    /// without performing any heap allocations.
    #[inline]
    pub(crate) fn is_admitted_on(&self, serving: &MemoryBudget) -> bool {
        self.offsets.is_admitted_on(serving) && self.data.is_admitted_on(serving)
    }

    /// Admit both backing buffers onto `serving`.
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

    /// Fallibly create an export [`KeepAlive`] retaining both `offsets` and `data`.
    #[doc(hidden)]
    pub fn try_keepalive(&self) -> Result<KeepAlive> {
        let off_ka = self.offsets.try_keepalive()?;
        let data_ka = self.data.try_keepalive()?;
        if off_ka.is_empty() && data_ka.is_empty() {
            return Ok(KeepAlive::empty());
        }
        KeepAlive::try_new(
            (off_ka, data_ka),
            MemoryHold::empty(),
            LeaseBag::empty(),
            "string export keepalive",
        )
    }
}
