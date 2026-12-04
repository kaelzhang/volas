//! The growable allocation behind volas-owned buffers, and the one rule for
//! writing through a view of it.
//!
//! Every view cloned from a buffer shares its allocation and keeps its own length,
//! so a view is a snapshot of the rows it was created with. Two facts kept in the
//! allocation decide which bytes a view may write without copying:
//!
//! * `tail` — the length at which the unwritten end of the allocation starts.
//!   Every view (and export) holds at most `tail` rows, so nothing can read the
//!   bytes past it. A view appends in place only after moving `tail` from its own
//!   length to its new length in one atomic compare-exchange: of the views that sit
//!   at the end, exactly one wins the bytes it is about to write, and every other
//!   view — shorter, or the loser of the exchange — grows into a copy instead.
//! * `published` — the largest length a second reader (a clone or an export) was
//!   ever created with. At most one view is longer than `published`: views grow
//!   only by winning `tail`, and a clone publishes its source's length before it
//!   exists. That view alone can read the rows from `published` on, so it rewrites
//!   them in place; a write below `published` copies first, unless the view has
//!   become the only owner of the allocation (then nothing is published any more).
//!
//! Hence no byte is written while a view other than the writer can read it, and a
//! byte a view can read is written only through `&mut` of that view. `published`
//! grows only when the one view above it is cloned or exported through `&self`,
//! which a later `&mut` of that view is ordered after; `tail` is contended only
//! between views of equal length, which the compare-exchange settles. A run of
//! appends ([`Appender`]) wins the whole unwritten end at once by moving `tail` to
//! the capacity — no view is that long while there is room — and gives the unused
//! part back by moving `tail` to its own length, which no other view exceeds.
//!
//! Every other growable storage a snapshot can hold is built on these views, so
//! this is the one rule for all of them: index labels (integer, datetime, and the
//! offsets and bytes of string labels, as of string columns) and the full words of
//! a null mask (`validity.rs`, whose last, partly filled word each view keeps by
//! value — the one word a snapshot and the next append share).

use super::*;
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicUsize;

/// A heap block of `cap` values of `T` taken from a `Vec`, shared by views.
pub(super) struct Allocation<T> {
    ptr: NonNull<T>,
    cap: usize,
    /// Where the unwritten end starts: no view or export holds more rows.
    tail: AtomicUsize,
    /// The largest length a clone or an export was created with.
    published: AtomicUsize,
}

// SAFETY: the block is plain `T` values; views read disjointly from the one writer
// of any byte (module docs), and the two facts are atomics.
unsafe impl<T: Send + Sync> Send for Allocation<T> {}
unsafe impl<T: Send + Sync> Sync for Allocation<T> {}

impl<T> Allocation<T> {
    /// Take over `values`' heap block; its `len` rows are the first view's.
    pub(super) fn new(values: Vec<T>) -> Self {
        let mut values = ManuallyDrop::new(values);
        Allocation {
            // SAFETY: a `Vec`'s pointer is never null.
            ptr: unsafe { NonNull::new_unchecked(values.as_mut_ptr()) },
            cap: values.capacity(),
            tail: AtomicUsize::new(values.len()),
            published: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(super) fn ptr(&self) -> NonNull<T> {
        self.ptr
    }

    /// Record that a second reader of the first `len` rows is about to exist.
    #[inline]
    pub(super) fn publish(&self, len: usize) {
        self.published.fetch_max(len, Ordering::Relaxed);
    }
}

impl<T> Drop for Allocation<T> {
    fn drop(&mut self) {
        // SAFETY: `ptr` / `cap` came from a `Vec<T>`; elements are `Copy` data
        // (`Element`), so none needs dropping and length 0 frees the block.
        drop(unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), 0, self.cap) });
    }
}

/// A run of appends to one buffer that holds the unwritten end of its allocation
/// (see [`Buffer::appender`]); dropping it gives the unused part back.
pub(crate) struct Appender<'a, T: Element> {
    buffer: &'a mut Buffer<T>,
    /// The length the buffer may grow to in place: past `buffer.len` only while
    /// this run holds the allocation's `tail` at its capacity.
    end: usize,
}

impl<T: Element> Appender<'_, T> {
    /// The buffer's length so far.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.buffer.len
    }

    /// The last row (the buffer is not empty).
    #[inline]
    pub(crate) fn last(&self) -> T {
        self.buffer.as_slice()[self.buffer.len - 1]
    }

    /// End the hold and keep the first `len` rows, as [`Buffer::truncate`].
    #[cold]
    #[inline(never)]
    pub(crate) fn truncate(&mut self, len: usize) {
        self.release();
        self.buffer.truncate(len);
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, other: &[T]) {
        let k = other.len();
        if self.end - self.buffer.len < k {
            self.grow(k);
        }
        // SAFETY: this run won `[len, end)` of the block for its view alone and
        // `len + k <= end`; `other` cannot overlap bytes no reference can reach.
        unsafe { std::ptr::copy_nonoverlapping(other.as_ptr(), self.buffer.ptr.as_ptr().add(self.buffer.len), k) };
        self.buffer.len += k;
    }

    /// Give the held end back, then take room for `k` more rows on an allocation
    /// this view alone can append to, and hold its end.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, k: usize) {
        self.release();
        if let Err(error) = self.buffer.reserve_slow(k) {
            panic!("{error}");
        }
        self.end = self.buffer.hold_tail();
        assert!(self.end - self.buffer.len >= k, "a reserved view owns the end of its allocation");
    }

    /// End the hold: every other view is no longer than this one was when the hold
    /// began, so the unwritten end starts at this view's length again.
    fn release(&mut self) {
        if let (true, Owner::Shared(alloc)) = (self.end > self.buffer.len, &self.buffer.owner) {
            alloc.tail.store(self.buffer.len, Ordering::Release);
        }
        self.end = self.buffer.len;
    }
}

impl<T: Element> Drop for Appender<'_, T> {
    fn drop(&mut self) {
        self.release();
    }
}

#[cold]
#[inline(never)]
fn out_of_bounds(row: usize, len: usize) -> ! {
    panic!("row {row} is out of bounds for a buffer of {len} rows")
}

impl<T: Element> Buffer<T> {
    /// The rows this view's allocation can hold (its own rows for a foreign range).
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        match &self.owner {
            Owner::Shared(alloc) => alloc.cap,
            Owner::Foreign(_) => self.len,
        }
    }

    /// Whether this view is the sole owner of its growable allocation (no clone or export).
    #[inline]
    pub(crate) fn is_sole_owner(&self) -> bool {
        matches!(
            &self.owner,
            Owner::Shared(shared)
                if Arc::strong_count(shared) == 1 && Arc::weak_count(shared) == 0
        )
    }

    /// Whether this view sits at the end of its allocation with room for
    /// `additional` rows, so they would be appended in place.
    #[inline]
    pub(super) fn has_tail(&self, additional: usize) -> bool {
        match &self.owner {
            Owner::Shared(alloc) => {
                alloc.cap - self.len >= additional && alloc.tail.load(Ordering::Relaxed) == self.len
            }
            Owner::Foreign(_) => false,
        }
    }

    /// Whether no other view or export can read rows `[from, len)` of this view.
    #[inline]
    pub(super) fn exclusive_from(&self, from: usize) -> bool {
        match &self.owner {
            Owner::Shared(alloc) => from >= alloc.published.load(Ordering::Relaxed),
            Owner::Foreign(_) => false,
        }
    }

    /// Win the `k` bytes past this view for writing, if it sits at the end of its
    /// allocation with room for them.
    #[inline]
    fn claim(&self, k: usize) -> bool {
        match &self.owner {
            Owner::Shared(alloc) => {
                alloc.cap - self.len >= k
                    && alloc.tail.compare_exchange(self.len, self.len + k, Ordering::AcqRel, Ordering::Relaxed).is_ok()
            }
            Owner::Foreign(_) => false,
        }
    }

    /// Run `f` on the allocation as a `Vec` of this view's rows when this view is
    /// its only owner (no other view, no export), then adopt what `f` leaves.
    pub(super) fn with_sole_vec<R>(&mut self, f: impl FnOnce(&mut Vec<T>) -> R) -> Option<R> {
        let Owner::Shared(shared) = &mut self.owner else { return None };
        let alloc = Arc::get_mut(shared)?;
        // SAFETY: `ptr` / `cap` came from a `Vec<T>` whose first `len` rows are
        // initialized, and this view is the allocation's only owner.
        let mut values = unsafe { Vec::from_raw_parts(alloc.ptr.as_ptr(), self.len, alloc.cap) };
        // The `Vec` owns the block while `f` runs: leave an empty allocation behind,
        // so an unwind out of `f` frees the block once and this view stays valid.
        *alloc.tail.get_mut() = 0;
        alloc.cap = 0;
        alloc.ptr = NonNull::dangling();
        self.ptr = NonNull::dangling();
        self.len = 0;
        let out = f(&mut values);
        let mut values = ManuallyDrop::new(values);
        // SAFETY: a `Vec`'s pointer is never null.
        alloc.ptr = unsafe { NonNull::new_unchecked(values.as_mut_ptr()) };
        alloc.cap = values.capacity();
        *alloc.tail.get_mut() = values.len();
        *alloc.published.get_mut() = 0;
        self.ptr = alloc.ptr;
        self.len = values.len();
        Some(out)
    }

    /// Move this view onto a fresh allocation of its own, keeping its facts.
    pub(super) fn replace_storage(&mut self, values: Vec<T>) {
        let len = values.len();
        let alloc = Allocation::new(values);
        self.ptr = alloc.ptr();
        self.len = len;
        self.owner = Owner::Shared(Arc::new(alloc));
        if self.nan_state() == IMMUTABLE_UNKNOWN { self.set_nan_state(UNKNOWN); }
        if self.input.get() == IMMUTABLE_UNKNOWN { self.input.set(UNKNOWN); }
    }

    /// Capacity of this view's allocation when it is the sole owner (`None` if
    /// shared with another view/export or backed by foreign storage).
    #[inline]
    pub(super) fn sole_capacity(&self) -> Option<usize> {
        match &self.owner {
            Owner::Shared(alloc) if Arc::strong_count(alloc) == 1 => Some(alloc.cap),
            _ => None,
        }
    }

    /// Give this view room for `additional` more rows at the end of an allocation
    /// no other view can append to or read: in place when it is the only owner, else
    /// in a copy with the spare a grown `Vec` would keep. Values and facts are unchanged.
    #[cold]
    #[inline(never)]
    pub(super) fn reserve_slow(&mut self, additional: usize) -> crate::Result<()> {
        let len = self.len;
        let needed = len.checked_add(additional).ok_or_else(crate::column::capacity::capacity_error)?;
        if let Some(reserved) = self.with_sole_vec(|values| {
            let cap = values.capacity();
            if cap < needed {
                crate::admit_storage::<T>(crate::capacity::growth_capacity(cap, needed), "column growth")?;
            }
            values.try_reserve(additional).map_err(crate::column::capacity::allocation_error)
        }) {
            return reserved;
        }
        let target = crate::capacity::growth_capacity(len, needed);
        crate::admit_storage::<T>(target, "column growth")?;
        let mut values = Vec::new();
        values.try_reserve(target).map_err(crate::column::capacity::allocation_error)?;
        values.extend_from_slice(self.as_slice());
        self.replace_storage(values);
        Ok(())
    }

    /// The write position for `k` more rows, won for this view alone.
    #[inline]
    fn spare(&mut self, k: usize) -> *mut T {
        if !self.claim(k) {
            self.claim_slow(k);
        }
        // SAFETY: `len <= cap`, so the offset stays inside the block (or one past).
        unsafe { self.ptr.as_ptr().add(self.len) }
    }

    #[cold]
    #[inline(never)]
    fn claim_slow(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        if let Err(error) = self.try_claim_slow(k) {
            panic!("{error}");
        }
    }

    #[cold]
    #[inline(never)]
    fn try_claim_slow(&mut self, k: usize) -> crate::Result<()> {
        self.reserve_slow(k)?;
        assert!(self.claim(k), "a reserved view owns the end of its allocation");
        Ok(())
    }

    /// Append without touching the facts (the tracked float writes keep them).
    #[inline]
    pub(super) fn push_slice(&mut self, other: &[T]) {
        let k = other.len();
        let at = self.spare(k);
        // SAFETY: `spare` won `[len, len + k)` inside the block for this view: no
        // other view or export can read those bytes, and `other` cannot overlap them.
        unsafe { std::ptr::copy_nonoverlapping(other.as_ptr(), at, k) };
        self.len += k;
    }

    /// Append `k` copies of `value` without touching the facts.
    #[inline]
    pub(super) fn push_repeated(&mut self, value: T, k: usize) {
        let at = self.spare(k);
        for i in 0..k {
            // SAFETY: as in `push_slice`.
            unsafe { at.add(i).write(value) };
        }
        self.len += k;
    }

    /// Rows `[from, len)` for writing, facts untouched: in place when no other view
    /// can read them, else after moving this view onto its own copy.
    #[inline]
    pub(super) fn writable(&mut self, from: usize) -> &mut [T] {
        if from > self.len {
            out_of_bounds(from, self.len);
        }
        if !self.exclusive_from(from) {
            self.unshare();
        }
        // SAFETY: `from <= len`; the rows from `from` on are initialized and no
        // other view or export can read them (module docs), and `&mut self` rules
        // out this view's own readers.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(from), self.len - from) }
    }

    /// Overwrite row `i` — in place when no other view can read it, else
    /// copy-on-write. The NaN fact is forgotten. One bounds check, one write.
    #[inline]
    pub fn put(&mut self, i: usize, value: T) {
        self.set_nan_state(UNKNOWN);
        self.input.set(UNKNOWN);
        if i >= self.len {
            out_of_bounds(i, self.len);
        }
        if !self.exclusive_from(i) {
            self.unshare();
        }
        // SAFETY: `i < len`; as in `writable`.
        unsafe { self.ptr.as_ptr().add(i).write(value) };
    }

    /// Make every row of this view its own: nothing is published once it is the
    /// allocation's only owner; otherwise it moves onto a copy.
    #[cold]
    #[inline(never)]
    fn unshare(&mut self) {
        if self.with_sole_vec(|_| ()).is_none() {
            let values = self.as_slice().to_vec();
            self.replace_storage(values);
        }
    }

    /// Mutable access to rows `[from, len)` — in place when no other view can read
    /// them (always so for rows appended since the last clone or export), else
    /// copy-on-write. The values may change, so the NaN fact is forgotten.
    #[inline]
    pub fn tail_mut(&mut self, from: usize) -> &mut [T] {
        self.set_nan_state(UNKNOWN);
        self.input.set(UNKNOWN);
        self.writable(from)
    }

    /// Overwrite the value at each of `positions` with `value(k)` for the `k`-th of
    /// them (a later repeat of a position wins), as [`tail_mut`](Self::tail_mut)
    /// from the lowest of them.
    pub fn write_at(&mut self, positions: &[usize], value: impl Fn(usize) -> T) {
        let from = positions.iter().copied().min().unwrap_or(self.len);
        let rows = self.tail_mut(from);
        for (k, &p) in positions.iter().enumerate() {
            rows[p - from] = value(k);
        }
    }

    /// Append `other`'s values — in place when this view sits at the end of its
    /// allocation with room, else into a copy. The NaN fact is forgotten.
    #[inline]
    pub fn extend_from_slice(&mut self, other: &[T]) {
        self.set_nan_state(UNKNOWN);
        self.input.set(UNKNOWN);
        self.push_slice(other);
    }

    /// Append `len` copies of `value`, as [`extend_from_slice`](Self::extend_from_slice).
    #[inline]
    pub fn extend_repeated(&mut self, value: T, len: usize) {
        self.set_nan_state(UNKNOWN);
        self.input.set(UNKNOWN);
        self.push_repeated(value, len);
    }

    /// Append `count` generated values into claimed tail storage. After
    /// [`try_reserve`](Self::try_reserve), `spare` wins the tail without allocating.
    #[inline]
    pub(crate) fn extend_generated(&mut self, count: usize, value: impl Fn(usize) -> T) {
        if count == 0 { return; }
        self.set_nan_state(UNKNOWN);
        self.input.set(UNKNOWN);
        let at = self.spare(count);
        for i in 0..count {
            // SAFETY: `spare` won `[len, len + count)` for this view.
            unsafe { at.add(i).write(value(i)) };
        }
        self.len += count;
    }

    /// Append each of `values` in turn, as [`extend_from_slice`](Self::extend_from_slice).
    pub fn extend(&mut self, values: impl IntoIterator<Item = T>) {
        let mut end = self.appender();
        for value in values {
            end.extend_from_slice(&[value]);
        }
    }

    /// Hold the whole unwritten end of this view's allocation for a run of appends,
    /// so each of them is a plain write. The NaN fact is forgotten.
    pub(crate) fn appender(&mut self) -> Appender<'_, T> {
        self.set_nan_state(UNKNOWN);
        self.input.set(UNKNOWN);
        let end = self.hold_tail();
        Appender { buffer: self, end }
    }

    /// Win every byte past this view, when it sits at the end of its allocation:
    /// the length it may then grow to (its own length when it won nothing).
    fn hold_tail(&self) -> usize {
        match &self.owner {
            Owner::Shared(alloc)
                if alloc.tail.compare_exchange(self.len, alloc.cap, Ordering::AcqRel, Ordering::Relaxed).is_ok() => alloc.cap,
            _ => self.len,
        }
    }

    /// Keep the first `len` rows (no-op when the view is not longer). The dropped
    /// rows stay untouched for any other view that holds them; when no other view
    /// can, the end of the allocation moves back with this view. A known NaN may
    /// have been dropped, so only its absence stays known.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        if let Owner::Shared(alloc) = &self.owner {
            // This view is longer than `len >= published`, so it is the one view
            // above `published`: every other view holds at most `len` rows.
            if len >= alloc.published.load(Ordering::Relaxed) {
                let _ = alloc.tail.compare_exchange(self.len, len, Ordering::AcqRel, Ordering::Relaxed);
            }
        }
        self.len = len;
        if self.nan_state() == SOME_NAN { self.set_nan_state(UNKNOWN); }
        if self.input.get() == InputFact::NonFinite as u8 { self.input.set(UNKNOWN); }
    }
}
