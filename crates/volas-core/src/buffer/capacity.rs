use super::*;

impl<T: Element + Clone> Buffer<T> {
    /// Prepare capacity for `additional` appended rows without changing values or
    /// remembered input facts: nothing to do when this view sits at the end of its
    /// allocation with room — other views of shorter length do not matter — else it
    /// grows in place (sole owner) or moves onto a copy with spare.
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

    /// Bytes [`try_reserve_from`](Self::try_reserve_from) will require for its new
    /// backing capacity (`0` when this view already owns the tail and range).
    pub(crate) fn growth_bytes(&self, from: usize, additional: usize) -> crate::Result<u128> {
        if self.is_reserved_from(from, additional) {
            return Ok(0);
        }
        let needed = self
            .len
            .checked_add(additional)
            .ok_or_else(crate::column::capacity::capacity_error)?;
        let cap = match self.sole_capacity() {
            Some(cap) if cap >= needed => return Ok(0),
            Some(cap) => crate::capacity::growth_capacity(cap, needed),
            None => crate::capacity::growth_capacity(self.len, needed),
        };
        Ok((cap as u128).saturating_mul(std::mem::size_of::<T>() as u128))
    }
}
