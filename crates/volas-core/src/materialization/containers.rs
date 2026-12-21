//! Budget-admitted containers that consume reservations before allocating and
//! drop their backing storage before releasing their ledger debit.

use std::alloc::Layout;
use std::borrow::Borrow;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash};
use std::ptr::NonNull;

use allocator_api2::alloc::{AllocError, Allocator};

use crate::{Result, SeededHashBuilder, VolasError};

use super::alloc::AllocSink;
use super::state::{Capacity, StateShare};
use super::{
    capacity_overflow, growth_target, reservation_error, AllocationOwner, StateLock,
};

/// Budget-admitted UTF-8 string (drops the `String` before refunding its debit).
#[derive(Debug)]
pub struct AdmittedString {
    value: String,
    owner: AllocationOwner,
}

impl AdmittedString {
    #[inline]
    pub(super) fn from_parts(value: String, owner: AllocationOwner) -> Self {
        Self { value, owner }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        self.value.as_str()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.value.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.value.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.value.capacity()
    }

    pub fn try_reserve_exact(
        &mut self,
        additional: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<()> {
        let needed = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| capacity_overflow(sink.role()))?;
        if needed > self.capacity() {
            self.replace(needed, sink)?;
        }
        Ok(())
    }

    pub fn try_push_str(&mut self, s: &str, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        let needed = self
            .len()
            .checked_add(s.len())
            .ok_or_else(|| capacity_overflow(sink.role()))?;
        if needed > self.capacity() {
            let target = growth_target(self.capacity(), needed, 1, sink);
            self.replace(target, sink)?;
        }
        self.value.push_str(s);
        Ok(())
    }

    pub fn try_push(&mut self, ch: char, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        let mut buf = [0u8; 4];
        self.try_push_str(ch.encode_utf8(&mut buf), sink)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.value.clear();
    }

    #[inline]
    pub fn into_parts(self) -> (String, AllocationOwner) {
        (self.value, self.owner)
    }

    fn replace(&mut self, capacity: usize, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        let mut replacement = sink.string(capacity)?;
        replacement.value.push_str(&self.value);
        *self = replacement;
        Ok(())
    }
}

/// Budget-admitted double-ended queue.
#[derive(Debug)]
pub struct AdmittedDeque<T> {
    values: VecDeque<T>,
    _owner: AllocationOwner,
}

impl<T> AdmittedDeque<T> {
    #[inline]
    pub(super) fn from_parts(values: VecDeque<T>, owner: AllocationOwner) -> Self {
        Self {
            values,
            _owner: owner,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn front(&self) -> Option<&T> {
        self.values.front()
    }

    #[inline]
    pub fn back(&self) -> Option<&T> {
        self.values.back()
    }

    #[inline]
    pub fn pop_front(&mut self) -> Option<T> {
        self.values.pop_front()
    }

    #[inline]
    pub fn pop_back(&mut self) -> Option<T> {
        self.values.pop_back()
    }

    pub fn try_push_back(&mut self, value: T, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            let needed = self
                .values
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(sink.role()))?;
            let target = growth_target(self.values.capacity(), needed, size_of::<T>(), sink);
            self.replace(target, sink)?;
        }
        self.values.push_back(value);
        Ok(())
    }

    pub fn try_push_front(&mut self, value: T, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            let needed = self
                .values
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(sink.role()))?;
            let target = growth_target(self.values.capacity(), needed, size_of::<T>(), sink);
            self.replace(target, sink)?;
        }
        self.values.push_front(value);
        Ok(())
    }

    #[inline]
    pub fn iter(&self) -> std::collections::vec_deque::Iter<'_, T> {
        self.values.iter()
    }

    fn replace(&mut self, capacity: usize, sink: &mut AllocSink<'_, '_>) -> Result<()> {
        let mut replacement = sink.deque(capacity)?;
        replacement.values.extend(self.values.drain(..));
        *self = replacement;
        Ok(())
    }
}

struct LiveTableAlloc {
    addr: usize,
    /// `None` when the allocation is owned by a `FundedPlan` scratch debit
    /// (so `ScratchGuard::drop` returns it to `FundedPlan` instead of refunding `Capacity`).
    refund_ledger: Option<StateShare<Capacity>>,
}

struct BudgetAllocatorState {
    /// Up to two simultaneously live table allocations (old + new during rehash).
    live: [Option<LiveTableAlloc>; 2],
    /// Target ledger for the next allocation.
    next_ledger: StateShare<Capacity>,
    next_role: &'static str,
    /// Active only during a `FundedPlan` `try_reserve` call; bytes carved here
    /// are deducted from the caller's `ReservedCredit` immediately on return.
    pre_reserved_remaining: Option<(u128, bool)>,
    last_error: Option<VolasError>,
}

/// Custom `allocator-api2` allocator backing [`AdmittedHashMap`] and
/// [`AdmittedHashSet`]. Reserves `layout.size()` on `Capacity` (or carves from
/// an active pre-funded credit) *before* calling `std::alloc::alloc`, refunds
/// on allocation failure, and frees before refunding on `deallocate`.
pub(super) struct BudgetAllocator {
    state: StateLock<BudgetAllocatorState>,
}

impl std::fmt::Debug for BudgetAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BudgetAllocator")
    }
}

impl BudgetAllocator {
    fn from_sink(sink: &AllocSink<'_, '_>) -> (Self, Option<(u128, bool)>) {
        let role = sink.role();
        let initial = sink
            .funded_credit()
            .map(|(credit, scratch)| (credit.remaining(), scratch));
        let next_ledger = sink.capacity_share().clone();
        (
            Self {
                state: StateLock::new(BudgetAllocatorState {
                    live: [None, None],
                    next_ledger,
                    next_role: role,
                    pre_reserved_remaining: initial,
                    last_error: None,
                }),
            },
            initial,
        )
    }

    fn prepare_sink(&self, sink: &AllocSink<'_, '_>) -> Option<(u128, bool)> {
        let role = sink.role();
        let initial = sink
            .funded_credit()
            .map(|(credit, scratch)| (credit.remaining(), scratch));
        let next_ledger = sink.capacity_share().clone();
        let mut state = self.state.lock();
        state.next_ledger = next_ledger;
        state.next_role = role;
        state.pre_reserved_remaining = initial;
        state.last_error = None;
        initial
    }

    fn settle_sink(&self, sink: &AllocSink<'_, '_>, initial: Option<(u128, bool)>) {
        let final_state = self.state.lock().pre_reserved_remaining.take();
        if let (Some((before, scratch)), Some((after, _))) = (initial, final_state) {
            let consumed = before.saturating_sub(after);
            if consumed > 0 {
                if let Some((credit, _)) = sink.funded_credit() {
                    credit.deduct_pre_reserved(consumed, scratch);
                }
            }
        }
    }

    fn take_error(
        &self,
        err: hashbrown::TryReserveError,
        count: usize,
        role: &'static str,
    ) -> VolasError {
        if let Some(recorded) = self.state.lock().last_error.take() {
            return recorded;
        }
        match err {
            hashbrown::TryReserveError::CapacityOverflow => capacity_overflow(role),
            hashbrown::TryReserveError::AllocError { .. } => reservation_error(count, role),
        }
    }
}

// SAFETY: delegates to the global allocator (`std::alloc::alloc` / `dealloc`)
// with identical layouts and maintains exact per-allocation ledger accounting.
unsafe impl Allocator for BudgetAllocator {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(NonNull::slice_from_raw_parts(NonNull::dangling(), 0));
        }
        let bytes = layout.size() as u128;
        let (target_ledger, role, from_pre_reserved, scratch) = {
            let mut state = self.state.lock();
            let ledger = state.next_ledger.clone();
            let role = state.next_role;
            if let Some((rem, scratch)) = &mut state.pre_reserved_remaining {
                let scratch = *scratch;
                if bytes > *rem {
                    ledger.get().record_refusal();
                    state.last_error = Some(VolasError::PlanExhausted {
                        role,
                        count: 1,
                        requested_bytes: bytes,
                    });
                    return Err(AllocError);
                }
                *rem -= bytes;
                (ledger, role, true, scratch)
            } else {
                (ledger, role, false, false)
            }
        };

        if !from_pre_reserved {
            let ledger = target_ledger.get();
            let Ok(bytes_u64) = u64::try_from(bytes) else {
                ledger.record_refusal();
                self.state.lock().last_error =
                    Some(ledger.over_budget_error(1, role, ledger.used(), bytes));
                return Err(AllocError);
            };
            if let Err(used) = ledger.reserve(bytes_u64, bytes_u64) {
                self.state.lock().last_error =
                    Some(ledger.over_budget_error(1, role, used, bytes));
                return Err(AllocError);
            }
        }

        // SAFETY: `layout.size() > 0` checked above.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            if from_pre_reserved {
                let mut state = self.state.lock();
                if let Some((rem, _)) = &mut state.pre_reserved_remaining {
                    *rem = rem.saturating_add(bytes);
                }
                state.last_error = Some(reservation_error(1, role));
            } else {
                target_ledger.get().refund(layout.size() as u64);
                self.state.lock().last_error = Some(reservation_error(1, role));
            }
            return Err(AllocError);
        };

        let mut state = self.state.lock();
        let slot = state
            .live
            .iter_mut()
            .find(|slot| slot.is_none())
            .expect("hash table holds at most two live allocations during rehash");
        *slot = Some(LiveTableAlloc {
            addr: ptr.as_ptr() as usize,
            refund_ledger: if scratch { None } else { Some(target_ledger) },
        });

        Ok(NonNull::slice_from_raw_parts(ptr, layout.size()))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let addr = ptr.as_ptr() as usize;
        // Free physical storage before releasing its ledger debit.
        // SAFETY: caller guarantees `ptr` was allocated with `self` and `layout`.
        unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
        let removed = {
            let mut state = self.state.lock();
            state
                .live
                .iter_mut()
                .find(|slot| slot.as_ref().is_some_and(|entry| entry.addr == addr))
                .and_then(Option::take)
        };
        if let Some(LiveTableAlloc {
            refund_ledger: Some(capacity),
            ..
        }) = removed
        {
            capacity.get().refund(layout.size() as u64);
        }
    }
}

/// Budget-admitted hash map (defaults to [`SeededHashBuilder`]).
#[derive(Debug)]
pub struct AdmittedHashMap<K, V, S = SeededHashBuilder> {
    inner: hashbrown::HashMap<K, V, S, BudgetAllocator>,
}

impl<K: Eq + Hash, V, S: BuildHasher> AdmittedHashMap<K, V, S> {
    pub(super) fn try_with_capacity(
        capacity: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self>
    where
        S: Default,
    {
        let role = sink.role();
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(role));
        }
        let (alloc, initial) = BudgetAllocator::from_sink(sink);
        let mut inner = hashbrown::HashMap::with_hasher_in(S::default(), alloc);
        let res = if capacity > 0 {
            inner
                .try_reserve(capacity)
                .map_err(|err| inner.allocator().take_error(err, capacity, role))
        } else {
            Ok(())
        };
        inner.allocator().settle_sink(sink, initial);
        res?;
        Ok(Self { inner })
    }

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
    pub fn get<Q: ?Sized + Hash + Eq>(&self, k: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.inner.get(k)
    }

    #[inline]
    pub fn get_mut<Q: ?Sized + Hash + Eq>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        self.inner.get_mut(k)
    }

    #[inline]
    pub fn contains_key<Q: ?Sized + Hash + Eq>(&self, k: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.inner.contains_key(k)
    }

    pub fn try_insert(
        &mut self,
        k: K,
        v: V,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Option<V>> {
        if let Some(slot) = self.inner.get_mut(&k) {
            return Ok(Some(std::mem::replace(slot, v)));
        }
        let role = sink.role();
        let needed = self
            .inner
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(role))?;
        let initial = self.inner.allocator().prepare_sink(sink);
        let res = self
            .inner
            .try_reserve(1)
            .map_err(|err| self.inner.allocator().take_error(err, needed, role));
        self.inner.allocator().settle_sink(sink, initial);
        res?;
        Ok(self.inner.insert(k, v))
    }

    #[inline]
    pub fn remove<Q: ?Sized + Hash + Eq>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        self.inner.remove(k)
    }

    #[inline]
    pub fn iter(&self) -> hashbrown::hash_map::Iter<'_, K, V> {
        self.inner.iter()
    }

    #[inline]
    pub fn keys(&self) -> hashbrown::hash_map::Keys<'_, K, V> {
        self.inner.keys()
    }
}

impl<K, Q, V, S> std::ops::Index<&Q> for AdmittedHashMap<K, V, S>
where
    K: Eq + Hash + Borrow<Q>,
    Q: ?Sized + Eq + Hash,
    S: BuildHasher,
{
    type Output = V;

    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

/// Budget-admitted hash set (defaults to [`SeededHashBuilder`]).
#[derive(Debug)]
pub struct AdmittedHashSet<T, S = SeededHashBuilder> {
    inner: hashbrown::HashSet<T, S, BudgetAllocator>,
}

impl<T: Eq + Hash, S: BuildHasher> AdmittedHashSet<T, S> {
    pub(super) fn try_with_capacity(
        capacity: usize,
        sink: &mut AllocSink<'_, '_>,
    ) -> Result<Self>
    where
        S: Default,
    {
        let role = sink.role();
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(role));
        }
        let (alloc, initial) = BudgetAllocator::from_sink(sink);
        let mut inner = hashbrown::HashSet::with_hasher_in(S::default(), alloc);
        let res = if capacity > 0 {
            inner
                .try_reserve(capacity)
                .map_err(|err| inner.allocator().take_error(err, capacity, role))
        } else {
            Ok(())
        };
        inner.allocator().settle_sink(sink, initial);
        res?;
        Ok(Self { inner })
    }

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
    pub fn contains<Q: ?Sized + Hash + Eq>(&self, value: &Q) -> bool
    where
        T: Borrow<Q>,
    {
        self.inner.contains(value)
    }

    #[inline]
    pub fn get<Q: ?Sized + Hash + Eq>(&self, value: &Q) -> Option<&T>
    where
        T: Borrow<Q>,
    {
        self.inner.get(value)
    }

    #[inline]
    pub fn iter(&self) -> hashbrown::hash_set::Iter<'_, T> {
        self.inner.iter()
    }

    #[inline]
    pub fn remove<Q: ?Sized + Hash + Eq>(&mut self, value: &Q) -> bool
    where
        T: Borrow<Q>,
    {
        self.inner.remove(value)
    }

    pub fn try_insert(&mut self, value: T, sink: &mut AllocSink<'_, '_>) -> Result<bool> {
        if self.inner.contains(&value) {
            return Ok(false);
        }
        let role = sink.role();
        let needed = self
            .inner
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(role))?;
        let initial = self.inner.allocator().prepare_sink(sink);
        let res = self
            .inner
            .try_reserve(1)
            .map_err(|err| self.inner.allocator().take_error(err, needed, role));
        self.inner.allocator().settle_sink(sink, initial);
        res?;
        Ok(self.inner.insert(value))
    }
}

pub(super) fn deque_upper_capacity<T>(capacity: usize, role: &str) -> Result<usize> {
    if capacity == 0 || std::mem::size_of::<T>() == 0 {
        return Ok(0);
    }
    let min_cap = if std::mem::size_of::<T>() == 1 {
        8
    } else if std::mem::size_of::<T>() <= 1024 {
        4
    } else {
        1
    };
    capacity
        .max(min_cap)
        .checked_next_power_of_two()
        .ok_or_else(|| capacity_overflow(role))
}
