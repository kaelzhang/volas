//! Budget-admitted containers that consume reservations before allocating and
//! drop their backing storage before releasing their ledger debit.

use std::alloc::Layout;
use std::borrow::Borrow;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash};
use std::ptr::NonNull;

use allocator_api2::alloc::{AllocError, Allocator};

use crate::{Result, SeededHashBuilder, VolasError};

use super::alloc::WorkspaceLedger;
use super::budget::CapSource;
use super::{
    capacity_overflow, growth_target, reservation_error, AdmittedWorkspace, AllocationOwner,
    StateLock,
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

    pub fn try_reserve_exact(&mut self, additional: usize, ws: &AdmittedWorkspace) -> Result<()> {
        let needed = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| capacity_overflow(ws.role))?;
        if needed > self.capacity() {
            self.replace(needed, ws)?;
        }
        Ok(())
    }

    pub fn try_push_str(&mut self, s: &str, ws: &AdmittedWorkspace) -> Result<()> {
        let needed = self
            .len()
            .checked_add(s.len())
            .ok_or_else(|| capacity_overflow(ws.role))?;
        if needed > self.capacity() {
            let target = growth_target(self.capacity(), needed, 1, ws);
            self.replace(target, ws)?;
        }
        self.value.push_str(s);
        Ok(())
    }

    pub fn try_push(&mut self, ch: char, ws: &AdmittedWorkspace) -> Result<()> {
        let mut buf = [0u8; 4];
        self.try_push_str(ch.encode_utf8(&mut buf), ws)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.value.clear();
    }

    #[inline]
    pub fn into_parts(self) -> (String, AllocationOwner) {
        (self.value, self.owner)
    }

    fn replace(&mut self, capacity: usize, ws: &AdmittedWorkspace) -> Result<()> {
        let mut replacement = ws.string(capacity)?;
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

    pub fn try_push_back(&mut self, value: T, ws: &AdmittedWorkspace) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            let needed = self
                .values
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(ws.role))?;
            let target = growth_target(self.values.capacity(), needed, size_of::<T>(), ws);
            self.replace(target, ws)?;
        }
        self.values.push_back(value);
        Ok(())
    }

    pub fn try_push_front(&mut self, value: T, ws: &AdmittedWorkspace) -> Result<()> {
        if self.values.len() == self.values.capacity() {
            let needed = self
                .values
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(ws.role))?;
            let target = growth_target(self.values.capacity(), needed, size_of::<T>(), ws);
            self.replace(target, ws)?;
        }
        self.values.push_front(value);
        Ok(())
    }

    #[inline]
    pub fn iter(&self) -> std::collections::vec_deque::Iter<'_, T> {
        self.values.iter()
    }

    fn replace(&mut self, capacity: usize, ws: &AdmittedWorkspace) -> Result<()> {
        let mut replacement = ws.deque(capacity)?;
        replacement.values.extend(self.values.drain(..));
        *self = replacement;
        Ok(())
    }
}

struct BudgetAllocatorState {
    /// Up to two simultaneously live table allocations (old + new during rehash).
    live: [Option<(usize, WorkspaceLedger)>; 2],
    /// Target workspace ledger for the next allocation.
    next_ledger: WorkspaceLedger,
    next_cap_source: CapSource,
    next_role: &'static str,
    last_error: Option<VolasError>,
}

/// Custom `allocator-api2` allocator backing [`AdmittedHashMap`] and
/// [`AdmittedHashSet`]. Reserves `layout.size()` on `Capacity` *before*
/// calling `std::alloc::alloc`, refunds on allocation failure, and frees
/// before refunding on `deallocate`.
pub(super) struct BudgetAllocator {
    state: StateLock<BudgetAllocatorState>,
}

impl std::fmt::Debug for BudgetAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BudgetAllocator")
    }
}

impl BudgetAllocator {
    fn new(ws: &AdmittedWorkspace) -> Self {
        Self {
            state: StateLock::new(BudgetAllocatorState {
                live: [None, None],
                next_ledger: ws.ledger.clone(),
                next_cap_source: ws.cap_source(),
                next_role: ws.role,
                last_error: None,
            }),
        }
    }

    fn set_workspace(&self, ws: &AdmittedWorkspace) {
        let mut state = self.state.lock();
        state.next_ledger = ws.ledger.clone();
        state.next_cap_source = ws.cap_source();
        state.next_role = ws.role;
        state.last_error = None;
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
        let (target_ledger, cap_source, role) = {
            let state = self.state.lock();
            (
                state.next_ledger.clone(),
                state.next_cap_source,
                state.next_role,
            )
        };

        let bytes = layout.size() as u128;
        match &target_ledger {
            WorkspaceLedger::Shared(capacity) => {
                let ledger = capacity.get();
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
            WorkspaceLedger::Ephemeral { limit } => {
                if bytes > *limit {
                    self.state.lock().last_error = Some(cap_source.over_limit(1, role, bytes));
                    return Err(AllocError);
                }
            }
        }

        // SAFETY: `layout.size() > 0` checked above.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            if let WorkspaceLedger::Shared(capacity) = &target_ledger {
                capacity.get().refund(layout.size() as u64);
            }
            self.state.lock().last_error = Some(reservation_error(1, role));
            return Err(AllocError);
        };

        let mut state = self.state.lock();
        let slot = state
            .live
            .iter_mut()
            .find(|slot| slot.is_none())
            .expect("hash table holds at most two live allocations during rehash");
        *slot = Some((ptr.as_ptr() as usize, target_ledger));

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
                .find(|slot| slot.as_ref().is_some_and(|(a, _)| *a == addr))
                .and_then(Option::take)
        };
        if let Some((_, WorkspaceLedger::Shared(capacity))) = removed {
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

    pub fn try_insert(&mut self, k: K, v: V, ws: &AdmittedWorkspace) -> Result<Option<V>> {
        if let Some(slot) = self.inner.get_mut(&k) {
            return Ok(Some(std::mem::replace(slot, v)));
        }
        let needed = self
            .inner
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(ws.role))?;
        self.inner.allocator().set_workspace(ws);
        self.inner
            .try_reserve(1)
            .map_err(|err| self.inner.allocator().take_error(err, needed, ws.role))?;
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
}

/// Budget-admitted hash set (defaults to [`SeededHashBuilder`]).
#[derive(Debug)]
pub struct AdmittedHashSet<T, S = SeededHashBuilder> {
    inner: hashbrown::HashSet<T, S, BudgetAllocator>,
}

impl<T: Eq + Hash, S: BuildHasher> AdmittedHashSet<T, S> {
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
    pub fn remove<Q: ?Sized + Hash + Eq>(&mut self, value: &Q) -> bool
    where
        T: Borrow<Q>,
    {
        self.inner.remove(value)
    }

    pub fn try_insert(&mut self, value: T, ws: &AdmittedWorkspace) -> Result<bool> {
        if self.inner.contains(&value) {
            return Ok(false);
        }
        let needed = self
            .inner
            .len()
            .checked_add(1)
            .ok_or_else(|| capacity_overflow(ws.role))?;
        self.inner.allocator().set_workspace(ws);
        self.inner
            .try_reserve(1)
            .map_err(|err| self.inner.allocator().take_error(err, needed, ws.role))?;
        Ok(self.inner.insert(value))
    }
}

impl AdmittedWorkspace {
    /// Allocate a UTF-8 string with a checked exact capacity request.
    pub fn string(&self, capacity: usize) -> Result<AdmittedString> {
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let bytes = capacity as u128;
        let reservation = self.reserve(capacity, bytes)?;
        let mut value = String::new();
        value
            .try_reserve_exact(capacity)
            .map_err(|_| reservation_error(capacity, self.role))?;
        let actual = value.capacity() as u128;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedString { value, owner })
    }

    /// Allocate a double-ended queue with a checked capacity request.
    pub fn deque<T>(&self, capacity: usize) -> Result<AdmittedDeque<T>> {
        let upper_cap = deque_upper_capacity::<T>(capacity, self.role)?;
        let upper_bytes = Layout::array::<T>(upper_cap)
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        let reservation = self.reserve(capacity, upper_bytes)?;
        let mut values = VecDeque::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| reservation_error(capacity, self.role))?;
        let actual = Layout::array::<T>(values.capacity())
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedDeque {
            values,
            _owner: owner,
        })
    }

    /// Allocate a hash map backed by `hashbrown` + [`BudgetAllocator`].
    pub fn hash_map<K: Eq + Hash, V>(&self, capacity: usize) -> Result<AdmittedHashMap<K, V>> {
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let alloc = BudgetAllocator::new(self);
        let mut inner = hashbrown::HashMap::with_hasher_in(SeededHashBuilder::default(), alloc);
        if capacity > 0 {
            inner
                .try_reserve(capacity)
                .map_err(|err| inner.allocator().take_error(err, capacity, self.role))?;
        }
        Ok(AdmittedHashMap { inner })
    }

    /// Allocate a hash set backed by `hashbrown` + [`BudgetAllocator`].
    pub fn hash_set<T: Eq + Hash>(&self, capacity: usize) -> Result<AdmittedHashSet<T>> {
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let alloc = BudgetAllocator::new(self);
        let mut inner = hashbrown::HashSet::with_hasher_in(SeededHashBuilder::default(), alloc);
        if capacity > 0 {
            inner
                .try_reserve(capacity)
                .map_err(|err| inner.allocator().take_error(err, capacity, self.role))?;
        }
        Ok(AdmittedHashSet { inner })
    }

    /// Allocate a budget-admitted shared pointer.
    pub fn arc<T>(&self, value: T) -> Result<super::AdmittedArc<T>> {
        super::AdmittedArc::try_new(value, self)
    }
}

fn deque_upper_capacity<T>(capacity: usize, role: &str) -> Result<usize> {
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
