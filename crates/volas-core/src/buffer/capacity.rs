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
        if self.has_tail(additional) && self.exclusive_from(from) { return Ok(()); }
        self.reserve_slow(additional)
    }
}
