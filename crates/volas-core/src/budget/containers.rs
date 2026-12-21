//! Exact-capacity linear container helpers and quantized reservation-backed
//! `hashbrown` allocator / maps / sets (AR7 §2.3).

use std::alloc::{alloc, dealloc, Layout};
use std::borrow::Borrow;
use std::collections::VecDeque;
use std::hash::Hash;
use std::mem::{size_of, ManuallyDrop};
use std::ptr::{self, NonNull};
use std::sync::{Mutex, PoisonError};

use allocator_api2::alloc::{AllocError, Allocator};
use hashbrown::Equivalent;

use super::capacity_overflow;
use super::refcount::StateShare;
use crate::seeded_hash::SeededHashBuilder;
use crate::{Result, VolasError};

use super::ledger::{MemoryBudget, MemoryHold, MemoryReservation};

/// Exact byte size of `cap` elements of `T`, saturating to `u64::MAX`.
#[doc(hidden)]
#[inline]
pub fn exact_array_bytes<T>(cap: usize) -> u64 {
    (cap as u128)
        .saturating_mul(std::mem::size_of::<T>() as u128)
        .min(u64::MAX as u128) as u64
}

/// Exact byte capacity of `vec`'s backing allocation (`vec.capacity() * size_of::<T>()`).
#[doc(hidden)]
#[inline]
pub fn vec_cap_bytes<T>(vec: &Vec<T>) -> u64 {
    exact_array_bytes::<T>(vec.capacity())
}

/// Allocate an exact-capacity `Vec<T>` whose `cap * size_of::<T>()` bytes are
/// already admitted on a live [`MemoryReservation`] (AR7 §2.3, §6.3).
#[doc(hidden)]
pub fn alloc_pre_funded_vec<T>(cap: usize, role: &'static str) -> Result<Vec<T>> {
    if cap == 0 || size_of::<T>() == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<T>(cap).map_err(|_| capacity_overflow(role))?;
    #[cfg(test)]
    if should_fail_alloc_vec() {
        return Err(VolasError::allocator_failure(cap, role));
    }
    // SAFETY: `layout.size() > 0` because `cap > 0` and `size_of::<T>() > 0`.
    let raw = unsafe { alloc(layout) }.cast::<T>();
    if raw.is_null() {
        return Err(VolasError::allocator_failure(cap, role));
    }
    // SAFETY: `raw` was allocated by the global allocator with `Layout::array::<T>(cap)`.
    Ok(unsafe { Vec::from_raw_parts(raw, 0, cap) })
}

/// Carve a retained [`MemoryHold`] matching `vec`'s backing capacity from `res`.
#[doc(hidden)]
#[inline]
pub fn carve_vec_hold<T>(
    vec: &Vec<T>,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<MemoryHold> {
    let bytes = exact_array_bytes::<T>(vec.capacity());
    if bytes == 0 {
        return Ok(MemoryHold::empty());
    }
    res.carve_retained(bytes, role)?.into_hold()
}

#[inline]
fn checked_array_bytes<T>(cap: usize, role: &str) -> Result<u128> {
    Layout::array::<T>(cap)
        .map(|l| l.size() as u128)
        .map_err(|_| capacity_overflow(role))
}

/// Admit `cap * size_of::<T>()` on `res` BEFORE allocating an exact-capacity
/// `Vec<T>` (`vec.capacity() == cap`). Zero bytes for `cap == 0` or ZSTs.
pub fn try_alloc_exact_vec<T>(
    cap: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<Vec<T>> {
    if cap == 0 || size_of::<T>() == 0 {
        return Ok(Vec::new());
    }
    let bytes = checked_array_bytes::<T>(cap, role)?;
    res.try_grow(bytes, role)?;
    match alloc_pre_funded_vec::<T>(cap, role) {
        Ok(vec) => Ok(vec),
        Err(err) => {
            res.shrink(bytes as u64);
            Err(err)
        }
    }
}

/// Grow `vec` to exact capacity `new_cap`, admitting the replacement buffer
/// while `vec` is still live (covering both old and new generations), then
/// freeing the old buffer strictly before shrinking `res` by its capacity.
pub fn try_grow_exact_vec<T>(
    vec: &mut Vec<T>,
    new_cap: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if new_cap <= vec.capacity() || size_of::<T>() == 0 {
        return Ok(());
    }
    let old_cap = vec.capacity();
    let old_bytes = checked_array_bytes::<T>(old_cap, role)?;
    let mut replacement = try_alloc_exact_vec::<T>(new_cap, res, role)?;
    let len = vec.len();
    if len > 0 {
        // SAFETY: `replacement` has capacity `new_cap >= len` and does not alias `vec`.
        unsafe {
            ptr::copy_nonoverlapping(vec.as_ptr(), replacement.as_mut_ptr(), len);
            replacement.set_len(len);
            vec.set_len(0);
        }
    }
    let old = std::mem::replace(vec, replacement);
    // Drop old storage strictly BEFORE refunding its bytes.
    drop(old);
    res.shrink(old_bytes as u64);
    Ok(())
}

/// Push `value` onto `vec`, growing geometrically with exact-capacity accounting.
pub fn try_push_exact_vec<T>(
    vec: &mut Vec<T>,
    value: T,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if vec.len() == vec.capacity() && size_of::<T>() > 0 {
        let needed = vec
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(role))?;
        let next_cap = needed.max(vec.capacity().saturating_mul(2)).max(4);
        try_grow_exact_vec(vec, next_cap, res, role)?;
    }
    vec.push(value);
    Ok(())
}

/// Extend `vec` from `slice`, growing once to exact capacity if needed.
pub fn try_extend_exact_vec<T: Copy>(
    vec: &mut Vec<T>,
    slice: &[T],
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    let needed = vec
        .len()
        .checked_add(slice.len())
        .ok_or_else(|| capacity_overflow(role))?;
    if needed > vec.capacity() && size_of::<T>() > 0 {
        let next_cap = needed.max(vec.capacity().saturating_mul(2));
        try_grow_exact_vec(vec, next_cap, res, role)?;
    }
    vec.extend_from_slice(slice);
    Ok(())
}

/// Admit `cap` bytes on `res` before allocating an exact-capacity `String`.
pub fn try_alloc_exact_string(
    cap: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<String> {
    let bytes = try_alloc_exact_vec::<u8>(cap, res, role)?;
    // SAFETY: empty vector is valid UTF-8.
    Ok(unsafe { String::from_utf8_unchecked(bytes) })
}

/// Grow `s` to exact capacity `new_cap`, covering both old and new buffers
/// simultaneously until the old buffer is dropped.
pub fn try_grow_exact_string(
    s: &mut String,
    new_cap: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if new_cap <= s.capacity() {
        return Ok(());
    }
    // SAFETY: `try_grow_exact_vec` preserves all UTF-8 bytes verbatim.
    let bytes = unsafe { s.as_mut_vec() };
    try_grow_exact_vec(bytes, new_cap, res, role)
}

/// Append `text` onto `s` using exact-capacity reservation growth.
pub fn try_push_str_exact(
    s: &mut String,
    text: &str,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    let needed = s
        .len()
        .checked_add(text.len())
        .ok_or_else(|| capacity_overflow(role))?;
    if needed > s.capacity() {
        let next_cap = needed.max(s.capacity().saturating_mul(2));
        try_grow_exact_string(s, next_cap, res, role)?;
    }
    s.push_str(text);
    Ok(())
}

/// Admit exact-capacity ring storage and construct a `VecDeque<T>`.
pub fn try_alloc_exact_deque<T>(
    cap: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<VecDeque<T>> {
    if cap == 0 || size_of::<T>() == 0 {
        return Ok(VecDeque::new());
    }
    let vec = try_alloc_exact_vec::<T>(cap, res, role)?;
    Ok(VecDeque::from(vec))
}

/// Grow `deque` to exact capacity `new_cap`, covering old and new storage
/// simultaneously until the old ring is dropped.
pub fn try_grow_exact_deque<T>(
    deque: &mut VecDeque<T>,
    new_cap: usize,
    res: &mut MemoryReservation,
    role: &'static str,
) -> Result<()> {
    if new_cap <= deque.capacity() || size_of::<T>() == 0 {
        return Ok(());
    }
    let old_cap = deque.capacity();
    let old_bytes = checked_array_bytes::<T>(old_cap, role)?;
    let mut vec = try_alloc_exact_vec::<T>(new_cap, res, role)?;
    for item in deque.drain(..) {
        vec.push(item);
    }
    let old = std::mem::replace(deque, VecDeque::from(vec));
    drop(old);
    res.shrink(old_bytes as u64);
    Ok(())
}

struct HashAllocState {
    res: MemoryReservation,
    role: &'static str,
    last_error: Option<VolasError>,
}

/// Minimal quantized-reservation-backed [`hashbrown::allocator::Allocator`] (AR7 §2.3).
///
/// `'static`, `Clone`, and self-owning so hash tables can live inside long-lived
/// structs (`ComputedMap`, `Lead`) and across sibling allocations without
/// mutably borrowing a caller's [`MemoryReservation`].
#[derive(Clone)]
pub struct ReservationHashAllocator {
    state: StateShare<Mutex<HashAllocState>>,
}

impl std::fmt::Debug for ReservationHashAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self
            .state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("ReservationHashAllocator")
            .field("role", &guard.role)
            .field("logical_bytes", &guard.res.logical_bytes())
            .field("held_bytes", &guard.res.held_bytes())
            .finish()
    }
}

impl ReservationHashAllocator {
    /// Create a hash allocator backed by a fresh 0-byte reservation on `budget`.
    pub fn try_new(budget: &MemoryBudget, role: &'static str) -> Result<Self> {
        let res = budget.try_reserve(0, role)?;
        Self::try_from_reservation(res, role)
    }

    /// Create a hash allocator owning `res` directly (carved from a parent envelope).
    pub fn try_from_reservation(res: MemoryReservation, role: &'static str) -> Result<Self> {
        let state = StateShare::try_new(
            Mutex::new(HashAllocState {
                res,
                role,
                last_error: None,
            }),
            role,
        )?;
        // Eagerly initialize std::sync::Mutex internals (macOS lazy box)
        // before any tracked `Allocator::allocate` call.
        drop(state.get().lock());
        Ok(Self { state })
    }

    #[inline]
    pub fn logical_bytes(&self) -> u64 {
        self.state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .res
            .logical_bytes()
    }

    #[inline]
    pub fn ledger_id(&self) -> Option<usize> {
        self.state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .res
            .ledger_id()
    }

    /// Extract the structured [`VolasError`] recorded by the last failed `allocate`.
    pub fn take_error(&self, count: usize, fallback_role: &'static str) -> VolasError {
        let mut guard = self
            .state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .last_error
            .take()
            .unwrap_or_else(|| VolasError::allocator_failure(count, fallback_role))
    }
}

// SAFETY: delegates directly to the global allocator with exact `Layout`
// matching, charging before `alloc` and freeing strictly before `shrink`.
unsafe impl Allocator for ReservationHashAllocator {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(NonNull::slice_from_raw_parts(NonNull::dangling(), 0));
        }
        let mut guard = self
            .state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let role = guard.role;
        if let Err(err) = guard.res.try_grow(layout.size() as u128, role) {
            guard.last_error = Some(err);
            return Err(AllocError);
        }
        // SAFETY: `layout.size() > 0`.
        let raw = unsafe { alloc(layout) };
        match NonNull::new(raw) {
            Some(ptr) => Ok(NonNull::slice_from_raw_parts(ptr, layout.size())),
            None => {
                guard.res.shrink(layout.size() as u64);
                guard.last_error = Some(VolasError::allocator_failure(1, role));
                Err(AllocError)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        // Destroy physical storage strictly BEFORE shrinking the reservation.
        // SAFETY: caller guarantees `ptr` was allocated with `layout`.
        unsafe { dealloc(ptr.as_ptr(), layout) };
        let mut guard = self
            .state
            .get()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.res.shrink(layout.size() as u64);
    }
}

/// `'static` reservation-backed hash map usable without depending on `hashbrown`
/// directly in downstream crates (Gap #4, #3).
pub struct ReservationHashMap<K, V> {
    // Field order is load-bearing: `inner` drops its table BEFORE `alloc` drops.
    inner: ManuallyDrop<hashbrown::HashMap<K, V, SeededHashBuilder, ReservationHashAllocator>>,
    alloc: ReservationHashAllocator,
    role: &'static str,
}

impl<K, V> Drop for ReservationHashMap<K, V> {
    fn drop(&mut self) {
        // SAFETY: dropped once here before `self.alloc`.
        unsafe { ManuallyDrop::drop(&mut self.inner) };
    }
}

impl<K: std::fmt::Debug, V: std::fmt::Debug> std::fmt::Debug for ReservationHashMap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl<K: Eq + Hash, V> ReservationHashMap<K, V> {
    pub fn try_with_capacity(
        capacity: usize,
        budget: &MemoryBudget,
        role: &'static str,
    ) -> Result<Self> {
        let alloc = ReservationHashAllocator::try_new(budget, role)?;
        Self::try_with_allocator(capacity, alloc, role)
    }

    pub fn try_with_allocator(
        capacity: usize,
        alloc: ReservationHashAllocator,
        role: &'static str,
    ) -> Result<Self> {
        let mut map =
            hashbrown::HashMap::with_hasher_in(SeededHashBuilder::default(), alloc.clone());
        if capacity > 0 {
            map.try_reserve(capacity)
                .map_err(|_| alloc.take_error(capacity, role))?;
        }
        Ok(Self {
            inner: ManuallyDrop::new(map),
            alloc,
            role,
        })
    }
}

impl<K, V> ReservationHashMap<K, V> {

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[inline]
    pub fn logical_bytes(&self) -> u64 {
        self.alloc.logical_bytes()
    }

    #[inline]
    pub fn iter(&self) -> hashbrown::hash_map::Iter<'_, K, V> {
        self.inner.iter()
    }

    #[inline]
    pub fn keys(&self) -> hashbrown::hash_map::Keys<'_, K, V> {
        self.inner.keys()
    }

    #[inline]
    pub fn values(&self) -> hashbrown::hash_map::Values<'_, K, V> {
        self.inner.values()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.inner.clear();
    }
}

impl<K: Eq + Hash, V> ReservationHashMap<K, V> {
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        self.inner
            .try_reserve(additional)
            .map_err(|_| self.alloc.take_error(additional, self.role))
    }

    pub fn try_insert(&mut self, key: K, value: V) -> Result<Option<V>> {
        if let Some(slot) = self.inner.get_mut(&key) {
            return Ok(Some(std::mem::replace(slot, value)));
        }
        self.try_reserve(1)?;
        Ok(self.inner.insert(key, value))
    }

    #[inline]
    pub fn get<Q: ?Sized + Hash + Equivalent<K>>(&self, key: &Q) -> Option<&V> {
        self.inner.get(key)
    }

    #[inline]
    pub fn get_mut<Q: ?Sized + Hash + Equivalent<K>>(&mut self, key: &Q) -> Option<&mut V> {
        self.inner.get_mut(key)
    }

    #[inline]
    pub fn contains_key<Q: ?Sized + Hash + Equivalent<K>>(&self, key: &Q) -> bool {
        self.inner.contains_key(key)
    }

    #[inline]
    pub fn remove<Q: ?Sized + Hash + Equivalent<K>>(&mut self, key: &Q) -> Option<V> {
        self.inner.remove(key)
    }
}

/// `'static` reservation-backed hash set usable without depending on `hashbrown`
/// directly in downstream crates.
pub struct ReservationHashSet<T> {
    inner: ManuallyDrop<hashbrown::HashSet<T, SeededHashBuilder, ReservationHashAllocator>>,
    alloc: ReservationHashAllocator,
    role: &'static str,
}

impl<T> Drop for ReservationHashSet<T> {
    fn drop(&mut self) {
        // SAFETY: dropped once here before `self.alloc`.
        unsafe { ManuallyDrop::drop(&mut self.inner) };
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for ReservationHashSet<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl<T: Eq + Hash> ReservationHashSet<T> {
    pub fn try_with_capacity(
        capacity: usize,
        budget: &MemoryBudget,
        role: &'static str,
    ) -> Result<Self> {
        let alloc = ReservationHashAllocator::try_new(budget, role)?;
        Self::try_with_allocator(capacity, alloc, role)
    }

    pub fn try_with_allocator(
        capacity: usize,
        alloc: ReservationHashAllocator,
        role: &'static str,
    ) -> Result<Self> {
        let mut set =
            hashbrown::HashSet::with_hasher_in(SeededHashBuilder::default(), alloc.clone());
        if capacity > 0 {
            set.try_reserve(capacity)
                .map_err(|_| alloc.take_error(capacity, role))?;
        }
        Ok(Self {
            inner: ManuallyDrop::new(set),
            alloc,
            role,
        })
    }
}

impl<T> ReservationHashSet<T> {

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[inline]
    pub fn logical_bytes(&self) -> u64 {
        self.alloc.logical_bytes()
    }

    #[inline]
    pub fn iter(&self) -> hashbrown::hash_set::Iter<'_, T> {
        self.inner.iter()
    }
}

impl<T: Eq + Hash> ReservationHashSet<T> {
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        self.inner
            .try_reserve(additional)
            .map_err(|_| self.alloc.take_error(additional, self.role))
    }

    pub fn try_insert(&mut self, value: T) -> Result<bool> {
        if self.inner.contains(&value) {
            return Ok(false);
        }
        self.try_reserve(1)?;
        Ok(self.inner.insert(value))
    }

    #[inline]
    pub fn remove<Q: ?Sized + Hash + Equivalent<T>>(&mut self, value: &Q) -> bool {
        self.inner.remove(value)
    }

    #[inline]
    pub fn contains<Q: ?Sized + Hash + Equivalent<T>>(&self, value: &Q) -> bool {
        self.inner.contains(value)
    }

    #[inline]
    pub fn get<Q: ?Sized + Hash + Equivalent<T>>(&self, value: &Q) -> Option<&T>
    where
        T: Borrow<Q>,
    {
        self.inner.get(value)
    }
}

#[cfg(test)]
std::thread_local! {
    static FAIL_ALLOC_VEC_COUNTDOWN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn should_fail_alloc_vec() -> bool {
    FAIL_ALLOC_VEC_COUNTDOWN.with(|cell| match cell.get() {
        Some(0) => {
            cell.set(None);
            true
        }
        Some(n) => {
            cell.set(Some(n - 1));
            false
        }
        None => false,
    })
}

#[cfg(test)]
pub(crate) struct FailAllocVecGuard;

#[cfg(test)]
impl Drop for FailAllocVecGuard {
    fn drop(&mut self) {
        FAIL_ALLOC_VEC_COUNTDOWN.with(|cell| cell.set(None));
    }
}

#[cfg(test)]
pub(crate) fn fail_next_alloc_vec(skip: usize) -> FailAllocVecGuard {
    FAIL_ALLOC_VEC_COUNTDOWN.with(|cell| cell.set(Some(skip)));
    FailAllocVecGuard
}
