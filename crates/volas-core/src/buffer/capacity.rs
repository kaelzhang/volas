use super::*;

#[derive(Clone, Copy)]
enum BufferGrowth {
    Reset,
    Grow(usize),
    Copy(usize),
}

impl BufferGrowth {
    fn bytes<T>(self) -> u128 {
        let capacity = match self {
            Self::Reset => 0,
            Self::Grow(capacity) | Self::Copy(capacity) => capacity,
        };
        capacity as u128 * std::mem::size_of::<T>() as u128
    }
}

impl<T: Element + Clone> Buffer<T> {
    /// Prepare capacity for `additional` appended rows without changing values or
    /// remembered input facts: nothing to do when this view sits at the end of its
    /// allocation with room — other views of shorter length do not matter — else it
    /// grows in place (sole owner) or moves onto a copy with spare.
    #[cfg(test)]
    #[inline]
    pub(crate) fn try_reserve(&mut self, additional: usize) -> crate::Result<()> {
        self.try_reserve_from(self.len(), additional)
    }

    /// [`try_reserve`](Self::try_reserve), and prepare rows `[from, len)` for an
    /// in-place write as well: when another view can read them this view moves onto
    /// its copy here, so the write after an admitted reservation never allocates.
    #[inline]
    pub(crate) fn try_reserve_from(&mut self, from: usize, additional: usize) -> crate::Result<()> {
        if self.is_reserved_from(from, additional) { return Ok(()); }
        self.reserve_slow(additional)
    }

    /// Whether [`try_reserve_from`](Self::try_reserve_from) has nothing to do: this
    /// view holds the spare for `additional` rows at the end of its allocation and no
    /// other view or export can read rows `[from, len)` — the state every appended
    /// bar after the first leaves behind.
    #[inline]
    pub(crate) fn is_reserved_from(&self, from: usize, additional: usize) -> bool {
        self.has_tail(additional) && self.exclusive_from(from)
    }

    /// Reserve via an [`crate::AdmittedPlan`] slot, auditing exact growth bytes in debug builds.
    #[inline]
    pub(crate) fn try_reserve_from_admitted(
        &mut self,
        from: usize,
        additional: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> crate::Result<()> {
        if self.is_reserved_from(from, additional) {
            return Ok(());
        }
        let growth = self.plan_growth(additional)?;
        admitted.claim_external(slot, growth.bytes::<T>());
        self.reserve_growth(growth)
    }

    /// The rows `[start, end)` as a fresh owned buffer. A slice of a buffer known to
    /// hold no NaN holds none either.
    pub fn slice(&self, start: usize, end: usize) -> crate::Result<Buffer<T>> {
        let count = end - start;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "buffer slice values",
            count,
            crate::BufferKind::RawWords {
                count,
                elem_bytes: std::mem::size_of::<T>(),
            },
        );
        let mut admitted = plan.admit(&mut budget)?;
        let out = self.try_slice_with_spare(start, end, 0, &mut admitted, slot)?;
        admitted.finish();
        Ok(out)
    }

    /// Copy `[start, end)` into its own mutable owner with room for `spare` future
    /// appends, redeeming capacity from `admitted` under `slot`.
    pub(crate) fn try_slice_with_spare(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> crate::Result<Buffer<T>> {
        let source = &self.as_slice()[start..end];
        let total = source
            .len()
            .checked_add(spare)
            .ok_or_else(|| crate::materialization::reservation_error(source.len(), "buffer slice values"))?;
        let nan = if self.nan_state() == NO_NAN {
            NO_NAN
        } else {
            UNKNOWN
        };
        let mut values = admitted.alloc_vec::<T>(slot, total)?;
        values.extend_from_slice(source);
        let out = Buffer::from_vec(values);
        out.set_nan_state(nan);
        out.set_input_state(self.subrange_input_state());
        Ok(out)
    }

    pub(crate) fn try_live_slice(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        admitted: &mut crate::AdmittedPlan,
        slot: crate::PlanSlot,
    ) -> crate::Result<Self> {
        let source = &self.as_slice()[start..end];
        let capacity = source.len().saturating_add(spare);
        if capacity > shared::INLINE_CAPACITY {
            return self.try_slice_with_spare(start, end, spare, admitted, slot);
        }
        admitted.claim_external(slot, Self::live_slice_bytes(capacity));
        let owner = SharedAllocation::from_short_slice(source, capacity);
        let nan = if self.nan_state() == NO_NAN { NO_NAN } else { UNKNOWN };
        let ptr = owner.header().expect("short buffer has an owner").ptr();
        let result = Self::with(ptr, source.len(), Owner::Shared(owner), nan);
        result.set_input_state(self.subrange_input_state());
        Ok(result)
    }

    pub(crate) fn live_slice_bytes(capacity: usize) -> u128 {
        if capacity <= shared::INLINE_CAPACITY {
            SharedAllocation::<T>::SHORT_BYTES as u128
        } else {
            capacity as u128 * size_of::<T>() as u128
        }
    }

    /// Whether compacting `[start, end)` with `spare` can shift values in place without
    /// allocating or pinning oversized capacity.
    #[inline]
    pub(crate) fn can_compact_in_place(&self, start: usize, end: usize, spare: usize) -> bool {
        (end - start)
            .checked_add(spare)
            .is_some_and(|target| self.is_sole_owner() && self.capacity() == target)
    }

    /// Shift `[start, end)` to the front of a uniquely owned buffer whose capacity
    /// already equals `(end - start) + spare`. Infallible and allocation-free.
    pub(crate) fn compact_in_place(&mut self, start: usize, end: usize)
    where
        T: Copy,
    {
        let nan = self.nan_state();
        let input = self.subrange_input_state();
        let compacted = self.with_sole_vec(|values| {
            values.copy_within(start..end, 0);
            values.truncate(end - start);
        });
        debug_assert!(compacted.is_some(), "compact_in_place requires a sole owner");
        self.forget_valid_float_facts();
        self.set_nan_state(if nan == NO_NAN { NO_NAN } else { UNKNOWN });
        self.set_input_state(input);
    }

    /// Bytes [`try_reserve_from`](Self::try_reserve_from) will require for its new
    /// backing capacity (`0` when this view already owns the tail and range).
    pub(crate) fn growth_bytes(&self, from: usize, additional: usize) -> crate::Result<u128> {
        if self.is_reserved_from(from, additional) {
            return Ok(0);
        }
        Ok(self.plan_growth(additional)?.bytes::<T>())
    }

    /// Bytes a reservation would require after cloning this view. The clone
    /// publishes every visible row, even if this view is currently the sole owner.
    pub(crate) fn growth_bytes_after_clone(&self, from: usize, additional: usize) -> crate::Result<u128> {
        if from >= self.len && self.has_tail(additional) {
            return Ok(0);
        }
        Ok(self.plan_growth_for_owner(additional, false)?.bytes::<T>())
    }

    fn plan_growth(&self, additional: usize) -> crate::Result<BufferGrowth> {
        self.plan_growth_for_owner(additional, self.is_sole_owner())
    }

    fn plan_growth_for_owner(&self, additional: usize, sole_owner: bool) -> crate::Result<BufferGrowth> {
        let needed = self
            .len
            .checked_add(additional)
            .ok_or_else(crate::column::capacity::capacity_error)?;
        // Preserve the spare of the amortized Vec growth policy while making the
        // requested allocation size explicit, including its initial capacity.
        let grow = |capacity, needed| {
            let initial = if std::mem::size_of::<T>() == 1 { 8 } else { 4 };
            crate::materialization::growth_capacity(capacity, needed).max(initial)
        };
        Ok(if sole_owner {
            let capacity = self.capacity();
            if capacity >= needed {
                BufferGrowth::Reset
            } else {
                BufferGrowth::Grow(grow(capacity, needed))
            }
        } else {
            BufferGrowth::Copy(if needed == 0 { 0 } else { grow(self.len, needed) })
        })
    }

    #[cold]
    #[inline(never)]
    pub(super) fn reserve_slow(&mut self, additional: usize) -> crate::Result<()> {
        let growth = self.plan_growth(additional)?;
        let mut budget = crate::MemoryBudget::host_default();
        let (plan, slot) = crate::MaterializationPlan::single(
            "column growth",
            self.len + additional,
            crate::BufferKind::Overhead { bytes: growth.bytes::<T>() },
        );
        let mut admitted = plan.admit(&mut budget)?;
        admitted.claim_external(slot, growth.bytes::<T>());
        self.reserve_growth(growth)?;
        admitted.finish();
        Ok(())
    }

    fn reserve_growth(&mut self, growth: BufferGrowth) -> crate::Result<()> {
        use crate::column::capacity::allocation_error;

        match growth {
            BufferGrowth::Reset => {
                self.with_sole_vec(|_| ()).expect("reset requires the sole buffer owner");
            }
            BufferGrowth::Grow(capacity) => {
                self.with_sole_vec(|values| values.try_reserve_exact(capacity - values.len()))
                    .expect("in-place growth requires the sole buffer owner")
                    .map_err(allocation_error)?;
            }
            BufferGrowth::Copy(capacity) => {
                let mut values = Vec::new();
                values.try_reserve_exact(capacity).map_err(allocation_error)?;
                values.extend_from_slice(self.as_slice());
                self.replace_storage(values);
            }
        }
        Ok(())
    }
}
