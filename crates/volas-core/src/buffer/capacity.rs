use super::*;

pub(crate) fn try_alloc_host_vec<T>(capacity: usize, role: &str) -> crate::Result<Vec<T>> {
    let bytes = std::alloc::Layout::array::<T>(capacity)
        .map_err(|_| crate::materialization::capacity_overflow(role))?
        .size() as u128;
    let host = crate::host_memory();
    if bytes > u128::from(host) {
        return Err(crate::VolasError::memory_failure(
            format!(
                "cannot reserve {capacity} {role}: {bytes} bytes exceed the host's physical memory of {host} bytes"
            ),
            false,
            u128::from(host),
            bytes,
        ));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| crate::materialization::reservation_error(capacity, role))?;
    Ok(values)
}

#[derive(Clone, Copy)]
enum BufferGrowth {
    Reset,
    Grow(usize),
    Copy(usize),
}

impl BufferGrowth {
    fn payload_bytes<T: Element>(self) -> crate::Result<u128> {
        let capacity = match self {
            Self::Reset => 0,
            Self::Grow(capacity) | Self::Copy(capacity) => capacity,
        };
        Ok((capacity as u128).saturating_mul(std::mem::size_of::<T>() as u128))
    }

    fn bytes<T: Element>(self) -> crate::Result<u128> {
        let capacity = match self {
            Self::Reset => 0,
            Self::Grow(capacity) | Self::Copy(capacity) => capacity,
        };
        use crate::materialization::AllocLayout as _;
        match crate::materialization::BufferLayout::<T>::new(capacity).exact_bytes() {
            Ok(bytes) => Ok(bytes),
            Err(crate::VolasError::Overflow(_)) if capacity <= crate::bounds::MAX_ROWS + 1 => {
                Ok((capacity as u128)
                    .saturating_mul(std::mem::size_of::<T>() as u128)
                    .saturating_add(Buffer::<T>::VEC_OWNER_BYTES as u128))
            }
            Err(err) => Err(err),
        }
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
        if self.is_reserved_from(from, additional) {
            return Ok(());
        }
        let capacity = match self.plan_growth(additional)? {
            BufferGrowth::Reset => {
                self.with_sole_vec(|_| ()).expect("reset requires the sole buffer owner");
                return Ok(());
            }
            BufferGrowth::Grow(capacity) | BufferGrowth::Copy(capacity) => capacity,
        };
        let mut values = try_alloc_host_vec::<T>(capacity, "column growth")?;
        values.extend_from_slice(self.as_slice());
        let output = Buffer::from_vec(values);
        output.facts.update(u64::MAX, self.facts.load());
        if output.nan_state() == IMMUTABLE_UNKNOWN { output.set_nan_state(UNKNOWN); }
        if output.input_state() & !TESTED_FLOOR == IMMUTABLE_UNKNOWN { output.set_input_state(UNKNOWN); }
        *self = output;
        Ok(())
    }

    /// Whether [`try_reserve_from`](Self::try_reserve_from) has nothing to do: this
    /// view holds the spare for `additional` rows and the write can reuse its
    /// allocation. The write can reclaim a published prefix after its last reader
    /// drops. The mutable write path acquires the sole allocation before touching it.
    #[inline]
    pub(crate) fn is_reserved_from(&self, from: usize, additional: usize) -> bool {
        self.has_tail(additional) && (self.is_exclusive_from(from) || self.is_sole_owner())
    }

    pub(crate) fn try_reserve_from_in(
        &mut self, from: usize, additional: usize, sink: &mut crate::materialization::AllocSink<'_, '_>,
    ) -> crate::Result<()> {
        if self.is_reserved_from(from, additional) {
            return Ok(());
        }
        let capacity = match self.plan_growth(additional)? {
            BufferGrowth::Reset => {
                self.with_sole_vec(|_| ()).expect("reset requires the sole buffer owner");
                return Ok(());
            }
            BufferGrowth::Grow(capacity) | BufferGrowth::Copy(capacity) => capacity,
        };
        let mut growth_sink = sink.with_role("column growth");
        let mut values = growth_sink.vec(capacity)?;
        values.try_extend_from_slice(self.as_slice(), &mut growth_sink)?;
        let output = growth_sink.buffer(values)?;
        drop(growth_sink);
        output.facts.update(u64::MAX, self.facts.load());
        if output.nan_state() == IMMUTABLE_UNKNOWN { output.set_nan_state(UNKNOWN); }
        if output.input_state() & !TESTED_FLOOR == IMMUTABLE_UNKNOWN { output.set_input_state(UNKNOWN); }
        *self = output;
        Ok(())
    }

    pub(crate) fn try_reserve_from_funded(
        &mut self,
        from: usize,
        additional: usize,
        res: &mut crate::budget::MemoryReservation,
    ) -> crate::Result<()> {
        if self.is_reserved_from(from, additional) {
            return Ok(());
        }
        let capacity = match self.plan_growth(additional)? {
            BufferGrowth::Reset => {
                self.with_sole_vec(|_| ()).expect("reset requires the sole buffer owner");
                return Ok(());
            }
            BufferGrowth::Grow(capacity) | BufferGrowth::Copy(capacity) => capacity,
        };
        let mut values = crate::budget::try_alloc_exact_vec::<T>(capacity, res, "column growth")?;
        values.extend_from_slice(self.as_slice());
        let bytes = (values.capacity() as u128)
            .saturating_mul(std::mem::size_of::<T>() as u128)
            .min(u64::MAX as u128) as u64;
        let carved = res.carve_retained(bytes, "column growth")?;
        let output = Buffer::try_from_vec_with_reservation(values, carved)?;
        output.facts.update(u64::MAX, self.facts.load());
        if output.nan_state() == IMMUTABLE_UNKNOWN {
            output.set_nan_state(UNKNOWN);
        }
        if output.input_state() & !TESTED_FLOOR == IMMUTABLE_UNKNOWN {
            output.set_input_state(UNKNOWN);
        }
        *self = output;
        Ok(())
    }

    /// The rows `[start, end)` as a fresh owned buffer. A slice of a buffer known to
    /// hold no NaN holds none either.
    #[doc(hidden)]
    pub fn slice(&self, start: usize, end: usize) -> crate::Result<Buffer<T>> {
        let _ = crate::bounds::check_range(start, end, self.len(), "buffer slice")?;
        let source = &self.as_slice()[start..end];
        let nan = if self.nan_state() == NO_NAN {
            NO_NAN
        } else {
            UNKNOWN
        };
        let mut values = try_alloc_host_vec::<T>(source.len(), "buffer slice values")?;
        values.extend_from_slice(source);
        let out = Buffer::from_vec(values);
        out.set_nan_state(nan);
        out.set_input_state(self.subrange_input_state());
        Ok(out)
    }

    /// Copy `[start, end)` into its own mutable owner with room for `spare` future
    /// appends, funded from `sink` and preserving NaN/input facts.
    pub(crate) fn try_slice_with_spare_in(
        &self,
        start: usize,
        end: usize,
        spare: usize,
        sink: &mut crate::materialization::AllocSink<'_, '_>,
    ) -> crate::Result<Buffer<T>> {
        let source = &self.as_slice()[start..end];
        let total = source
            .len()
            .checked_add(spare)
            .ok_or_else(|| crate::materialization::capacity_overflow("buffer slice values"))?;
        let nan = if self.nan_state() == NO_NAN {
            NO_NAN
        } else {
            UNKNOWN
        };
        let mut values = sink.vec::<T>(total)?;
        values.try_extend_from_slice(source, sink)?;
        let out = sink.buffer(values)?;
        out.set_nan_state(nan);
        out.set_input_state(self.subrange_input_state());
        Ok(out)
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
        debug_assert!(
            compacted.is_some(),
            "compact_in_place requires a sole owner"
        );
        self.forget_valid_float_facts();
        self.set_nan_state(if nan == NO_NAN { NO_NAN } else { UNKNOWN });
        self.set_input_state(input);
    }

    /// Bytes [`try_reserve_from`](Self::try_reserve_from) will require for its new
    /// backing capacity (`0` when this view already owns the tail and range).
    pub(crate) fn growth_bytes(&self, from: usize, additional: usize) -> crate::Result<u128> {
        Ok(self.growth_replacement_bytes(from, additional, false)?.unwrap_or(0))
    }

    /// Bytes a reservation would require after cloning this view. The clone
    /// publishes every visible row, even if this view is currently the sole owner.
    pub(crate) fn growth_bytes_after_clone(&self, from: usize, additional: usize) -> crate::Result<u128> {
        Ok(self.growth_replacement_bytes(from, additional, true)?.unwrap_or(0))
    }

    /// Payload-only growth bytes after cloning (omits AR6 header bookkeeping for AR7 M20).
    pub(crate) fn growth_payload_bytes_after_clone(
        &self,
        from: usize,
        additional: usize,
    ) -> crate::Result<u128> {
        let reserved = from >= self.len && self.is_exclusive_from(from) && self.has_tail(additional);
        if reserved {
            return Ok(0);
        }
        let growth = self.plan_growth_for_owner(additional, false)?;
        match growth {
            BufferGrowth::Reset => Ok(0),
            growth => growth.payload_bytes::<T>(),
        }
    }

    /// New backing capacity, including a copy that releases the old allocation
    /// without allocating replacement storage.
    pub(crate) fn growth_replacement_bytes(
        &self, from: usize, additional: usize, cloned: bool,
    ) -> crate::Result<Option<u128>> {
        let reserved = if cloned {
            from >= self.len && self.is_exclusive_from(from) && self.has_tail(additional)
        } else {
            self.is_reserved_from(from, additional)
        };
        if reserved {
            return Ok(None);
        }
        let growth = self.plan_growth_for_owner(additional, !cloned && self.is_sole_owner())?;
        Ok(match growth {
            BufferGrowth::Reset => None,
            growth => Some(growth.bytes::<T>()?),
        })
    }

    fn plan_growth(&self, additional: usize) -> crate::Result<BufferGrowth> {
        self.plan_growth_for_owner(additional, self.is_sole_owner())
    }

    fn plan_growth_for_owner(&self, additional: usize, sole_owner: bool) -> crate::Result<BufferGrowth> {
        let needed = self
            .len
            .checked_add(additional)
            .ok_or_else(|| crate::materialization::capacity_overflow("column growth"))?;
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
                let capacity = grow(capacity, needed);
                if self.owner.allocation().is_some_and(|owner| owner.values_owner.is_tracked()) {
                    BufferGrowth::Copy(capacity)
                } else {
                    BufferGrowth::Grow(capacity)
                }
            }
        } else {
            BufferGrowth::Copy(if additional == 0 { needed } else { grow(self.len, needed) })
        })
    }

    #[cold]
    #[inline(never)]
    pub(super) fn reserve_slow(&mut self, additional: usize) -> crate::Result<()> {
        self.try_reserve_from(self.len(), additional)
    }
}
