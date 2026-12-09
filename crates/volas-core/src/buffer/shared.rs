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
use std::{cell::UnsafeCell, mem::{ManuallyDrop, MaybeUninit}};
use std::sync::atomic::{AtomicPtr, AtomicUsize};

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

/// Keep the ownership header and a short, writable slice in one allocation.
/// The same tail and publication rules apply as for a Vec-owned slice.
pub(super) const INLINE_CAPACITY: usize = 32;

struct InlineAllocation<T> {
    header: ManuallyDrop<Allocation<T>>,
    values: UnsafeCell<[MaybeUninit<T>; INLINE_CAPACITY]>,
}

// SAFETY: only Buffer's allocation protocol accesses the UnsafeCell storage.
unsafe impl<T: Send + Sync> Send for InlineAllocation<T> {}
unsafe impl<T: Send + Sync> Sync for InlineAllocation<T> {}

impl<T> InlineAllocation<T> {
    fn from_slice(source: &[T], capacity: usize) -> *mut Self
    where T: Copy {
        debug_assert!(source.len() <= capacity && capacity <= INLINE_CAPACITY);
        let mut values = [MaybeUninit::uninit(); INLINE_CAPACITY];
        // SAFETY: `source.len() <= capacity <= INLINE_CAPACITY` and `T: Copy`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.as_ptr(),
                values.as_mut_ptr().cast::<T>(),
                source.len(),
            );
        }
        let shared = Arc::new(Self {
            header: ManuallyDrop::new(Allocation {
                ptr: NonNull::dangling(),
                cap: capacity,
                tail: AtomicUsize::new(source.len()),
                published: AtomicUsize::new(0),
            }),
            values: UnsafeCell::new(values),
        });
        let raw = Arc::into_raw(shared).cast_mut();
        // SAFETY: `raw` is the sole unshared `Arc` allocation. Deriving `values`
        // directly from `raw` via raw-pointer projection avoids creating an
        // `&mut InlineAllocation<T>` whose Stacked Borrows tag would be popped
        // by later header accesses.
        unsafe {
            let values_ptr = UnsafeCell::raw_get(std::ptr::addr_of!((*raw).values)).cast::<T>();
            let header_ptr = std::ptr::addr_of_mut!((*raw).header).cast::<Allocation<T>>();
            std::ptr::addr_of_mut!((*header_ptr).ptr).write(NonNull::new_unchecked(values_ptr));
        }
        raw
    }
}

/// An Arc reference, an empty handle, or the capacity of a unique Vec.
/// For the unique Vec the parent Buffer holds its pointer and length. Sharing
/// atomically transfers its ownership into an Arc without moving the values.
pub(super) struct SharedAllocation<T>(AtomicPtr<Allocation<T>>);

impl<T: Element> Buffer<T> {
    pub(crate) const VEC_OWNER_BYTES: usize = SharedAllocation::<T>::VEC_OWNER_BYTES;
}

impl<T> SharedAllocation<T> {
    const INLINE: usize = 1;
    const EMPTY: usize = 2;
    const UNIQUE: usize = 3;
    const TAG_MASK: usize = 3;
    pub(super) const VEC_OWNER_BYTES: usize = size_of::<Allocation<T>>() + 2 * size_of::<usize>();
    pub(super) const SHORT_BYTES: usize =
        size_of::<InlineAllocation<T>>() + 2 * size_of::<usize>();

    pub(super) fn from_vec_owner(owner: Allocation<T>) -> Self {
        Self(AtomicPtr::new(Arc::into_raw(Arc::new(owner)).cast_mut()))
    }

    pub(super) fn from_short_slice(source: &[T], capacity: usize) -> Self
    where T: Copy {
        let raw = InlineAllocation::from_slice(source, capacity);
        let ptr = raw.cast::<Allocation<T>>();
        Self(AtomicPtr::new(ptr.map_addr(|addr| addr | Self::INLINE)))
    }

    pub(super) fn empty() -> Self {
        Self(AtomicPtr::new(std::ptr::without_provenance_mut(Self::EMPTY)))
    }

    fn tag(ptr: *mut Allocation<T>) -> usize {
        ptr.addr() & Self::TAG_MASK
    }

    fn inline_ptr(ptr: *mut Allocation<T>) -> *const InlineAllocation<T> {
        ptr.map_addr(|addr| addr & !Self::TAG_MASK).cast()
    }

    fn load(&self) -> *mut Allocation<T> {
        self.0.load(Ordering::Acquire)
    }

    pub(super) fn take_unique_vec(values: Vec<T>) -> (NonNull<T>, usize, Self) {
        let cap = values.capacity();
        assert!(cap <= usize::MAX >> 2, "unique buffer capacity must fit its handle");
        let mut values = ManuallyDrop::new(values);
        let ptr = NonNull::new(values.as_mut_ptr()).expect("Vec pointer");
        let owner = std::ptr::without_provenance_mut((cap << 2) | Self::UNIQUE);
        (ptr, values.len(), Self(AtomicPtr::new(owner)))
    }

    fn unique_capacity(&self) -> Option<usize> {
        let raw = self.load();
        (Self::tag(raw) == Self::UNIQUE).then_some(raw.addr() >> 2)
    }

    fn capacity(&self) -> Option<usize> {
        let raw = self.load();
        if Self::tag(raw) == Self::UNIQUE {
            Some(raw.addr() >> 2)
        } else {
            self.header_at(raw).map(|header| header.cap)
        }
    }

    fn take_unique_capacity(&mut self) -> Option<usize> {
        let raw = self.0.get_mut();
        if Self::tag(*raw) != Self::UNIQUE { return None; }
        let cap = raw.addr() >> 2;
        *raw = std::ptr::without_provenance_mut(Self::EMPTY);
        Some(cap)
    }

    fn header_at(&self, raw: *mut Allocation<T>) -> Option<&Allocation<T>> {
        // SAFETY: each nonempty handle owns its tagged Arc reference.
        unsafe {
            match Self::tag(raw) {
                Self::INLINE => {
                    let header: &ManuallyDrop<Allocation<T>> =
                        &*std::ptr::addr_of!((*Self::inline_ptr(raw)).header);
                    Some(&**header)
                }
                Self::EMPTY | Self::UNIQUE => None,
                _ => Some(&*raw),
            }
        }
    }

    pub(super) fn header(&self) -> Option<&Allocation<T>> {
        self.header_at(self.load())
    }

    /// Both readers may race to share a unique view. Only the winning Arc
    /// adopts the Vec; a losing header must release its Arc without freeing it.
    #[cold]
    fn promote(&self, raw: *mut Allocation<T>, ptr: NonNull<T>, len: usize) -> *mut Allocation<T> {
        let candidate = Arc::into_raw(Arc::new(Allocation {
            ptr,
            cap: raw.addr() >> 2,
            tail: AtomicUsize::new(len),
            published: AtomicUsize::new(len),
        })).cast_mut();
        match self.0.compare_exchange(raw, candidate, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => candidate,
            Err(winner) => {
                // SAFETY: the failed exchange kept the candidate private, with
                // its only Arc reference still held here.
                let mut unused = unsafe { Arc::from_raw(candidate) };
                let header = Arc::get_mut(&mut unused).expect("unpublished owner");
                header.ptr = NonNull::dangling();
                header.cap = 0;
                winner
            }
        }
    }

    pub(super) fn share(&self, ptr: NonNull<T>, len: usize) -> Self {
        let mut raw = self.load();
        if Self::tag(raw) == Self::UNIQUE {
            raw = self.promote(raw, ptr, len);
        }
        if let Some(header) = self.header_at(raw) {
            header.publish(len);
        }
        // SAFETY: the original handle owns a strong reference for both Arc tags.
        unsafe {
            match Self::tag(raw) {
                Self::INLINE => Arc::increment_strong_count(Self::inline_ptr(raw)),
                Self::EMPTY => (),
                _ => Arc::increment_strong_count(raw),
            }
        }
        Self(AtomicPtr::new(raw))
    }

    pub(super) fn keepalive(&self, ptr: NonNull<T>, len: usize) -> Arc<dyn Any + Send + Sync>
    where T: Send + Sync + 'static {
        // SAFETY: the clone transfers one strong reference to the returned Arc.
        let owned = ManuallyDrop::new(self.share(ptr, len));
        let raw = owned.load();
        unsafe {
            match Self::tag(raw) {
                Self::INLINE => Arc::from_raw(Self::inline_ptr(raw)),
                Self::EMPTY => Arc::new(()),
                _ => Arc::from_raw(raw),
            }
        }
    }

    fn vec_owner_mut(&mut self) -> Option<&mut Allocation<T>> {
        let raw = *self.0.get_mut();
        if Self::tag(raw) != 0 { return None; }
        // SAFETY: the temporary Arc borrows the handle's existing reference.
        // Only Arc::get_mut can grant exclusive mutable access to the allocation.
        let mut shared = ManuallyDrop::new(unsafe { Arc::from_raw(raw) });
        let unique = NonNull::from(Arc::get_mut(&mut shared)?);
        // SAFETY: the &mut handle ensures its sole Arc reference stays live
        // and unshared for the returned borrow.
        Some(unsafe { &mut *unique.as_ptr() })
    }

    fn is_sole_vec_owner(&self) -> bool {
        let raw = self.load();
        match Self::tag(raw) {
            Self::UNIQUE => return true,
            0 => (),
            _ => return false,
        }
        // SAFETY: the temporary Arc borrows the handle's existing reference.
        let shared = ManuallyDrop::new(unsafe { Arc::from_raw(raw) });
        Arc::strong_count(&shared) == 1 && Arc::weak_count(&shared) == 0
    }
}

impl<T> Drop for SharedAllocation<T> {
    fn drop(&mut self) {
        let raw = *self.0.get_mut();
        // SAFETY: release this handle's one strong reference.
        unsafe {
            match Self::tag(raw) {
                Self::INLINE => Arc::decrement_strong_count(Self::inline_ptr(raw)),
                Self::EMPTY => (),
                Self::UNIQUE => unreachable!("Buffer releases its unique Vec before its handle"),
                _ => Arc::decrement_strong_count(raw),
            }
        }
    }
}

impl<T> Owner<T> {
    fn allocation(&self) -> Option<&Allocation<T>> {
        match self {
            Owner::Shared(alloc) => alloc.header(),
            Owner::Foreign(_) => None,
        }
    }

    fn unique_capacity(&self) -> Option<usize> {
        match self {
            Owner::Shared(alloc) => alloc.unique_capacity(),
            Owner::Foreign(_) => None,
        }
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
        if let (true, Some(alloc)) = (self.end > self.buffer.len, self.buffer.owner.allocation()) {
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
            Owner::Shared(shared) => shared.capacity().unwrap_or(self.len),
            Owner::Foreign(_) => self.len,
        }
    }

    /// Whether this view is the sole owner of its growable allocation (no clone or export).
    #[inline]
    pub(crate) fn is_sole_owner(&self) -> bool {
        matches!(
            &self.owner,
            Owner::Shared(shared)
                if shared.is_sole_vec_owner()
        )
    }

    /// Whether this view sits at the end of its allocation with room for
    /// `additional` rows, so they would be appended in place.
    #[inline]
    pub(crate) fn has_tail(&self, additional: usize) -> bool {
        if let Some(cap) = self.owner.unique_capacity() {
            return cap - self.len >= additional;
        }
        self.owner.allocation().map_or(!self.is_borrowed() && additional == 0, |alloc| {
            alloc.cap - self.len >= additional && alloc.tail.load(Ordering::Relaxed) == self.len
        })
    }

    /// Whether no other view or export can read rows `[from, len)` of this view.
    #[inline]
    pub(super) fn exclusive_from(&self, from: usize) -> bool {
        self.owner.allocation().map_or(!self.is_borrowed(), |alloc| {
            from >= alloc.published.load(Ordering::Relaxed)
        })
    }

    /// Win the `k` bytes past this view for writing, if it sits at the end of its
    /// allocation with room for them.
    #[inline]
    fn claim(&mut self, k: usize) -> bool {
        if let Some(cap) = self.owner.unique_capacity() {
            return cap - self.len >= k;
        }
        self.owner.allocation().is_some_and(|alloc| {
            alloc.cap - self.len >= k
                && alloc.tail.compare_exchange(self.len, self.len + k, Ordering::AcqRel, Ordering::Relaxed).is_ok()
        })
    }

    /// Run `f` on the allocation as a `Vec` of this view's rows when this view is
    /// its only owner (no other view, no export), then adopt what `f` leaves.
    pub(super) fn with_sole_vec<R>(&mut self, f: impl FnOnce(&mut Vec<T>) -> R) -> Option<R> {
        let Owner::Shared(shared) = &mut self.owner else { return None };
        if let Some(cap) = shared.take_unique_capacity() {
            // SAFETY: the unique handle held the Vec capacity and no Arc
            // can be created while we hold &mut self.
            let mut values = unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), self.len, cap) };
            self.ptr = NonNull::dangling();
            self.len = 0;
            let out = f(&mut values);
            let (ptr, len, owner) = SharedAllocation::take_unique_vec(values);
            *shared = owner;
            self.ptr = ptr;
            self.len = len;
            return Some(out);
        }
        let alloc = shared.vec_owner_mut()?;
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
        self.release_unique_storage();
        self.ptr = alloc.ptr();
        self.len = len;
        self.owner = Owner::Shared(SharedAllocation::from_vec_owner(alloc));
        if self.nan_state() == IMMUTABLE_UNKNOWN { self.set_nan_state(UNKNOWN); }
        if self.input_state() == IMMUTABLE_UNKNOWN { self.set_input_state(UNKNOWN); }
    }

    pub(super) fn release_unique_storage(&mut self) {
        if let Owner::Shared(shared) = &mut self.owner {
            if let Some(cap) = shared.take_unique_capacity() {
                // SAFETY: taking the tag gives back the sole ownership of
                // the Vec stored in this Buffer.
                drop(unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), self.len, cap) });
            }
        }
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
        self.forget_valid_float_facts();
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
        self.forget_valid_float_facts();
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
        self.forget_valid_float_facts();
        self.set_nan_state(UNKNOWN);
        self.set_input_state(UNKNOWN);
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
        self.forget_valid_float_facts();
        self.set_nan_state(UNKNOWN);
        self.set_input_state(UNKNOWN);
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
        self.set_input_state(UNKNOWN);
        self.push_slice(other);
    }

    /// Append `len` copies of `value`, as [`extend_from_slice`](Self::extend_from_slice).
    #[inline]
    pub fn extend_repeated(&mut self, value: T, len: usize) {
        self.set_nan_state(UNKNOWN);
        self.set_input_state(UNKNOWN);
        self.push_repeated(value, len);
    }

    /// Append `count` generated values into claimed tail storage. After
    /// [`try_reserve`](Self::try_reserve), `spare` wins the tail without allocating.
    #[inline]
    pub(crate) fn extend_generated(&mut self, count: usize, value: impl Fn(usize) -> T) {
        if count == 0 { return; }
        self.forget_valid_float_facts();
        self.set_nan_state(UNKNOWN);
        self.set_input_state(UNKNOWN);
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
        self.forget_valid_float_facts();
        self.set_nan_state(UNKNOWN);
        self.set_input_state(UNKNOWN);
        let end = self.hold_tail();
        Appender { buffer: self, end }
    }

    /// Win every byte past this view, when it sits at the end of its allocation:
    /// the length it may then grow to (its own length when it won nothing).
    fn hold_tail(&mut self) -> usize {
        if let Some(cap) = self.owner.unique_capacity() {
            return cap;
        }
        match self.owner.allocation() {
            Some(alloc)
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
        if let Some(alloc) = self.owner.allocation() {
            // This view is longer than `len >= published`, so it is the one view
            // above `published`: every other view holds at most `len` rows.
            if len >= alloc.published.load(Ordering::Relaxed) {
                let _ = alloc.tail.compare_exchange(self.len, len, Ordering::AcqRel, Ordering::Relaxed);
            }
        }
        self.len = len;
        self.forget_valid_float_facts();
        if self.nan_state() == SOME_NAN { self.set_nan_state(UNKNOWN); }
        if self.input_state() == InputFact::NonFinite as u8 { self.set_input_state(UNKNOWN); }
    }
}
