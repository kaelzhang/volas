//! Budget-admitted containers that consume reservations before allocating and
//! drop their backing storage before releasing their ledger debit.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash};

use crate::{Result, SeededHashBuilder};

use super::{
    capacity_overflow, hashmap_table_bytes, hashset_table_bytes, reservation_error,
    AdmittedWorkspace, AllocationOwner,
};

/// Budget-admitted UTF-8 string (drops the `String` before refunding its debit).
#[derive(Debug)]
pub struct AdmittedString {
    value: String,
    owner: AllocationOwner,
}

impl AdmittedString {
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
            let target = self.growth_target(needed, ws);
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

    fn growth_target(&self, needed: usize, ws: &AdmittedWorkspace) -> usize {
        let max = ws.capacity().min(isize::MAX as u128) as usize;
        needed.max(self.capacity().saturating_mul(2).min(max))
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
            let target = self.growth_target(needed, ws);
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
            let target = self.growth_target(needed, ws);
            self.replace(target, ws)?;
        }
        self.values.push_front(value);
        Ok(())
    }

    #[inline]
    pub fn iter(&self) -> std::collections::vec_deque::Iter<'_, T> {
        self.values.iter()
    }

    fn growth_target(&self, needed: usize, ws: &AdmittedWorkspace) -> usize {
        let width = size_of::<T>();
        if width == 0 {
            return needed;
        }
        let max = (ws.capacity().min(isize::MAX as u128) as usize) / width;
        needed.max(self.values.capacity().saturating_mul(2).min(max))
    }

    fn replace(&mut self, capacity: usize, ws: &AdmittedWorkspace) -> Result<()> {
        let mut replacement = ws.deque(capacity)?;
        replacement.values.extend(self.values.drain(..));
        *self = replacement;
        Ok(())
    }
}

/// Budget-admitted hash map (defaults to [`SeededHashBuilder`]).
#[derive(Debug)]
pub struct AdmittedHashMap<K, V, S = SeededHashBuilder> {
    inner: HashMap<K, V, S>,
    owner: AllocationOwner,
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
        if self.inner.len() == self.inner.capacity() {
            let needed = self
                .inner
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(ws.role))?;
            let new_bytes = hashmap_table_bytes::<K, V>(needed);
            let reservation = ws.reserve(needed, new_bytes)?;
            self.inner
                .try_reserve(1)
                .map_err(|_| reservation_error(needed, ws.role))?;
            let actual = hashmap_table_bytes::<K, V>(self.inner.capacity());
            debug_assert_eq!(actual, new_bytes);
            let new_owner = reservation.into_owner(actual)?;
            self.owner = new_owner;
        }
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
    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, K, V> {
        self.inner.iter()
    }
}

/// Budget-admitted hash set (defaults to [`SeededHashBuilder`]).
#[derive(Debug)]
pub struct AdmittedHashSet<T, S = SeededHashBuilder> {
    inner: HashSet<T, S>,
    owner: AllocationOwner,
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
    pub fn contains<Q: ?Sized + Hash + Eq>(&self, value: &Q) -> bool
    where
        T: Borrow<Q>,
    {
        self.inner.contains(value)
    }

    pub fn try_insert(&mut self, value: T, ws: &AdmittedWorkspace) -> Result<bool> {
        if self.inner.contains(&value) {
            return Ok(false);
        }
        if self.inner.len() == self.inner.capacity() {
            let needed = self
                .inner
                .len()
                .checked_add(1)
                .ok_or_else(|| capacity_overflow(ws.role))?;
            let new_bytes = hashset_table_bytes::<T>(needed);
            let reservation = ws.reserve(needed, new_bytes)?;
            self.inner
                .try_reserve(1)
                .map_err(|_| reservation_error(needed, ws.role))?;
            let actual = hashset_table_bytes::<T>(self.inner.capacity());
            debug_assert_eq!(actual, new_bytes);
            let new_owner = reservation.into_owner(actual)?;
            self.owner = new_owner;
        }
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
        let upper_bytes = std::alloc::Layout::array::<T>(upper_cap)
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        let reservation = self.reserve(capacity, upper_bytes)?;
        let mut values = VecDeque::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| reservation_error(capacity, self.role))?;
        let actual = std::alloc::Layout::array::<T>(values.capacity())
            .map_err(|_| capacity_overflow(self.role))?
            .size() as u128;
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedDeque { values, _owner: owner })
    }

    /// Allocate a hash map with a checked capacity request.
    pub fn hash_map<K: Eq + Hash, V>(&self, capacity: usize) -> Result<AdmittedHashMap<K, V>> {
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let bytes = hashmap_table_bytes::<K, V>(capacity);
        let reservation = self.reserve(capacity, bytes)?;
        let mut inner = HashMap::with_hasher(SeededHashBuilder::default());
        if capacity > 0 {
            inner
                .try_reserve(capacity)
                .map_err(|_| reservation_error(capacity, self.role))?;
        }
        let actual = hashmap_table_bytes::<K, V>(inner.capacity());
        debug_assert_eq!(actual, bytes);
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedHashMap { inner, owner })
    }

    /// Allocate a hash set with a checked capacity request.
    pub fn hash_set<T: Eq + Hash>(&self, capacity: usize) -> Result<AdmittedHashSet<T>> {
        if capacity > isize::MAX as usize {
            return Err(capacity_overflow(self.role));
        }
        let bytes = hashset_table_bytes::<T>(capacity);
        let reservation = self.reserve(capacity, bytes)?;
        let mut inner = HashSet::with_hasher(SeededHashBuilder::default());
        if capacity > 0 {
            inner
                .try_reserve(capacity)
                .map_err(|_| reservation_error(capacity, self.role))?;
        }
        let actual = hashset_table_bytes::<T>(inner.capacity());
        debug_assert_eq!(actual, bytes);
        let owner = reservation.into_owner(actual)?;
        Ok(AdmittedHashSet { inner, owner })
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
