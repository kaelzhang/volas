//! Retained anchor banks, their directories and publication transactions.

use std::sync::Mutex;

use volas_core::materialization::{
    state::share_bytes, AdmittedWorkspace, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot,
    SharingMode,
};

use super::{Checkpoint, CheckpointBank, CheckpointRef, Column, Result, StateShare, VolasError};

/// The spacing of a recursion's [`Anchors`]: one every this many rows.
pub const ANCHOR_SPACING: usize = 512;
/// Maximum checkpoints retained by one shared bank.
pub const ANCHOR_CHUNK_POINTS: usize = 128;
const ANCHOR_CHUNK_WORDS: usize = 2 * volas_compute::StateWordArena::WORDS;

/// Checkpoints of a recursion's history at regular rows (absolute rows `k ·
/// ANCHOR_SPACING - 1`), formed by the computation or the replay that passes them and kept
/// with the column.
#[derive(Debug, Default)]
pub struct Anchors {
    pub(super) held: std::sync::OnceLock<StateShare<Mutex<Publication>>>,
    pub(super) frozen: Option<AnchorSnapshot>,
    pub(in crate::live) forked_state: u8,
}

impl Anchors {
    pub(in crate::live) const FORKED_ANCHORS: u8 = 1 << 0;
    pub(in crate::live) const FORKED_ENDPOINTS: u8 = 1 << 1;
    pub(in crate::live) const FORKED_CHECKPOINTS: u8 = 1 << 2;
    pub(in crate::live) const FORKED_ALL: u8 =
        Self::FORKED_ANCHORS | Self::FORKED_ENDPOINTS | Self::FORKED_CHECKPOINTS;
}

/// Immutable batches have one shared bank, not one Arc handle per point. The
/// grid bound and chunk ends are published together under the store lock.
#[derive(Clone, Debug)]
pub(super) struct AnchorChunk {
    pub(super) points: StateShare<CheckpointBank>,
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Dense and sparse histories have the same chunk ownership. Only their row
/// lookup differs: a proved regular grid uses arithmetic; sparse rows use binary search.
#[derive(Clone, Debug, Default)]
pub(super) struct AnchorStore {
    grid: Option<usize>,
    pub(super) chunks: Vec<AnchorChunk>,
    len: usize,
    /// Points per full chunk; zero when the layout is not proved uniform.
    stride: u8,
}

impl AnchorStore {
    pub(super) fn index(&self) -> AnchorIndex<'_> { AnchorIndex { grid: self.grid, chunks: &self.chunks, len: self.len, stride: self.stride } }
    fn selected(&self, slot: usize) -> CheckpointRef { self.index().selected(slot) }
    fn position(&self, slot: usize) -> usize { self.index().position(slot) }
    fn before(&self, at: usize) -> usize { self.index().before(at) }

    /// Admit a directory header while the directory and its banks are resident.
    fn shared_owner(&self, budget: &mut MemoryBudget) -> Result<StateShare<Self>> {
        let (mut plan, existing, resident) = self.directory_plan("retained anchor directory", self.len, 0);
        let header = plan.push(
            BufferKind::Overhead { bytes: share_bytes::<Self>() as u128 },
            SharingMode::Owned,
            Lifetime::Persistent,
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(existing, resident);
        let owner = admitted.share(header, Self::default())?;
        admitted.finish(); scope.commit();
        Ok(owner)
    }

    fn copy_directory(&self, additional: usize, resident: u128, budget: &mut MemoryBudget) -> Result<Self> {
        let len = self.chunks.len();
        let count = if additional == 0 { len } else { self.grown_capacity(len.saturating_add(additional)) };
        let (mut plan, existing, resident) = self.directory_plan(
            "copied anchor directory", count, resident + share_bytes::<Self>() as u128,
        );
        let directory = plan.push(
            BufferKind::RawWords { count, elem_bytes: size_of::<AnchorChunk>() },
            SharingMode::Owned,
            Lifetime::Persistent,
        );
        let mut scope = budget.scope(); let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(existing, resident);
        let mut chunks = admitted.alloc_vec(directory, count)?;
        chunks.extend_from_slice(&self.chunks);
        admitted.finish(); scope.commit();
        Ok(Self { chunks, grid: self.grid, len: self.len, stride: self.stride })
    }

    fn directory_plan(&self, role: &'static str, count: usize, resident: u128) -> (MaterializationPlan, PlanSlot, u128) {
        let mut plan = MaterializationPlan::new(role, count);
        let resident = resident + self.index().retained_bytes()
            + (self.chunks.capacity() - self.chunks.len()) as u128 * size_of::<AnchorChunk>() as u128;
        let existing = plan.push(
            BufferKind::Overhead { bytes: resident },
            SharingMode::Owned,
            Lifetime::Transient { stage: 0 },
        );
        (plan, existing, resident)
    }

    fn append(&mut self, point: CheckpointRef, budget: &mut MemoryBudget) -> Result<()> {
        let first = point.position();
        let grid = if self.len == 0 {
            (first % ANCHOR_SPACING == ANCHOR_SPACING - 1).then_some(first)
        } else {
            self.grid.filter(|old| self.len.checked_mul(ANCHOR_SPACING).and_then(|d| old.checked_add(d)) == Some(first))
        };
        let base = self.chunks.len().checked_sub(2).map_or(0, |i| self.chunks[i].end);
        if let Some(last) = self.chunks.last_mut().filter(|last| last.start == 0) {
            if let Some(bank) = last.points.get_mut() {
                let physical = bank.slice().len();
                let weight = point.words();
                if physical == last.end - base && physical < ANCHOR_CHUNK_POINTS
                    && bank.words().saturating_add(weight) <= ANCHOR_CHUNK_WORDS
                {
                    let point = point.into_owned_in(budget)?;
                    if let CheckpointBank::One(_) = bank {
                        let words = bank.words();
                        let capacity = (ANCHOR_CHUNK_WORDS / words.max(1)).clamp(2, ANCHOR_CHUNK_POINTS);
                        let points = volas_core::reserve_rows(capacity, "anchor checkpoint bank")?;
                        let old = std::mem::replace(bank, CheckpointBank::Many { points, words });
                        if let (CheckpointBank::One(old), CheckpointBank::Many { points, .. }) = (old, &mut *bank) { points.push(old); }
                    }
                    let CheckpointBank::Many { points, words } = bank else {
                        unreachable!("the single-point bank was converted"); // LCOV_EXCL_LINE
                    };
                    if points.len() == points.capacity() {
                        volas_core::reserve_row_storage(points.len() + 1, "anchor checkpoint bank",
                            |_| points.try_reserve_exact(1))?;
                    }
                    *words = words.saturating_add(weight);
                    points.push(point);
                    if physical + 1 > self.stride as usize { self.stride = 0; }
                    self.grid = grid;
                    self.len += 1;
                    last.end = self.len;
                    return Ok(());
                }
            }
        }
        self.reserve_chunks(1, budget)?;
        if self.stride != 0 && !self.len.is_multiple_of(self.stride as usize) { self.stride = 0; }
        self.grid = grid;
        self.len += 1;
        self.chunks.push(AnchorChunk { points: point.points, start: point.slot, end: self.len });
        Ok(())
    }

    fn reserve_chunks(&mut self, additional: usize, budget: &mut MemoryBudget) -> Result<()> {
        let count = self.chunks.len().saturating_add(additional);
        if let Some(mut next) = self.prepare_chunks(count, 0, budget)? {
            next.append(&mut self.chunks);
            self.chunks = next;
        }
        Ok(())
    }

    fn prepare_chunks(&self, count: usize, resident: u128, budget: &mut MemoryBudget) -> Result<Option<Vec<AnchorChunk>>> {
        if count <= self.chunks.capacity() { return Ok(None); }
        let capacity = self.grown_capacity(count);
        let (mut plan, existing, resident) = self.directory_plan("anchor directory", count, resident);
        let next = plan.push(
            BufferKind::Overhead { bytes: capacity as u128 * size_of::<AnchorChunk>() as u128 },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let mut scope = budget.scope(); let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(existing, resident);
        let chunks = admitted.alloc_vec(next, capacity)?;
        admitted.finish(); scope.commit();
        Ok(Some(chunks))
    }

    fn grown_capacity(&self, count: usize) -> usize {
        count.max(self.chunks.capacity().saturating_mul(2))
    }

    #[cfg(test)]
    fn from_points(points: Vec<Checkpoint>, resident: u128) -> Result<Self> {
        Self::from_points_in(points, resident, false, &mut MemoryBudget::host_default())
    }

    fn from_points_in(points: Vec<Checkpoint>, resident: u128, staged: bool, budget: &mut MemoryBudget) -> Result<Self> {
        let grid = dense_grid(&points);
        let len = points.len();
        let counts = bank_sizes(&points);
        let (bank_count, bank_points) = counts.fold((0, 0), |(banks, entries), count| {
            (banks + 1, entries + if count == 1 { 0 } else { count })
        });
        let bytes = bank_count as u128 * (size_of::<AnchorChunk>() + share_bytes::<CheckpointBank>()) as u128
            + bank_points as u128 * size_of::<Checkpoint>() as u128;
        let resident = resident.saturating_add(points.capacity() as u128 * size_of::<Checkpoint>() as u128)
            .saturating_add(if staged { 0 } else { points_resident(points.iter()) });
        let workspace = anchor_workspace_in("anchor checkpoint banks", len, resident, bytes, budget)?;
        let mut chunks = workspace.alloc_vec(bank_count, 0)?;
        let mut live = chunks.capacity() as u128 * size_of::<AnchorChunk>() as u128;
        let mut source = points.into_iter();
        let mut end = 0;
        while !source.as_slice().is_empty() {
            let count = bank_sizes(source.as_slice()).next().expect("remaining bank");
            let bank = if count == 1 {
                CheckpointBank::One(source.next().expect("remaining point"))
            } else {
                let mut points = workspace.alloc_vec(count, live)?;
                points.extend(source.by_ref().take(count));
                let words = points.iter().map(Checkpoint::words).sum();
                live += points.capacity() as u128 * size_of::<Checkpoint>() as u128;
                CheckpointBank::Many { points, words }
            };
            end += count;
            live += share_bytes::<CheckpointBank>() as u128;
            workspace.check(count, live)?;
            chunks.push(AnchorChunk { points: StateShare::try_new(bank, None, "anchor checkpoint bank")?, start: 0, end });
        }
        let width = chunks.first().map_or(0, |chunk| chunk.end);
        let regular = chunks.iter().enumerate().all(|(i, chunk)| chunk.end == ((i + 1) * width).min(len));
        let stride = if regular { width as u8 } else { 0 };
        Ok(Self { grid, chunks, len, stride })
    }

    /// Re-index an overlapping sparse merge without copying checkpoints or words.
    fn from_handles(points: Vec<CheckpointRef>, workspace: &AdmittedWorkspace) -> Result<Self> {
        let chunks = workspace.alloc_vec(points.len(), points.capacity() as u128 * size_of::<CheckpointRef>() as u128)?;
        let mut store = Self { chunks, ..Self::default() };

        for point in points {
            let first = point.position();
            store.grid = if store.len == 0 {
                (first % ANCHOR_SPACING == ANCHOR_SPACING - 1).then_some(first)
            } else { store.grid.filter(|old| store.len.checked_mul(ANCHOR_SPACING).and_then(|d| old.checked_add(d)) == Some(first)) };
            let base = store.chunks.len().checked_sub(2).map_or(0, |i| store.chunks[i].end);
            if let Some(last) = store.chunks.last_mut() {
                if last.points.identity() == point.points.identity() && last.start + last.end - base == point.slot {
                    store.len += 1;
                    last.end = store.len;
                    continue;
                }
            }
            store.len += 1;
            store.chunks.push(AnchorChunk { points: point.points, start: point.slot, end: store.len });
        }
        Ok(store)
    }

    fn extend(&mut self, incoming: Self, budget: &mut MemoryBudget) -> Result<()> {
        self.extend_after(incoming, budget, false, 0, |_| Ok(()))
    }

    fn extend_after<T>(
        &mut self, mut incoming: Self, budget: &mut MemoryBudget, track_live: bool, detached: u128,
        commit: impl FnOnce(u128) -> Result<T>,
    ) -> Result<T> {
        let incoming_bytes = incoming.index().retained_bytes();
        if self.len == 0 {
            let result = commit(incoming_bytes + detached)?;
            *self = incoming;
            return Ok(result);
        }
        let count = self.chunks.len().saturating_add(incoming.chunks.len());
        let replacement = self.prepare_chunks(count, incoming_bytes + detached, budget)?;
        let replacement_bytes = replacement.as_ref().map_or(0, |next| {
            next.capacity() as u128 * size_of::<AnchorChunk>() as u128
        });
        let live = if track_live { self.index().retained_bytes() + incoming_bytes + detached + replacement_bytes } else { 0 };
        let result = commit(live)?;
        if let Some(mut next) = replacement {
            next.append(&mut self.chunks);
            self.chunks = next;
        }
        if self.stride != 0 && (!self.len.is_multiple_of(self.stride as usize)
            || incoming.stride != self.stride && !(incoming.chunks.len() == 1 && incoming.len <= self.stride as usize))
        { self.stride = 0; }
        self.grid = self.grid.filter(|first| self.len.checked_mul(ANCHOR_SPACING).and_then(|d| first.checked_add(d)).is_some_and(|next| incoming.grid == Some(next)));
        for chunk in &mut incoming.chunks { chunk.end += self.len; }
        self.len += incoming.len;
        self.chunks.append(&mut incoming.chunks);
        Ok(result)
    }
}

/// The mutable publication and its full-frame snapshots can own the same
/// directory. A writer detaches the directory only while a snapshot holds it.
#[derive(Debug)]
pub(super) enum Publication {
    Open(AnchorStore),
    Shared(StateShare<AnchorStore>),
}

impl Default for Publication {
    fn default() -> Self { Self::Open(AnchorStore::default()) }
}

impl Publication {
    pub(super) fn read(&self) -> &AnchorStore {
        match self {
            Self::Open(store) => store,
            Self::Shared(store) => store.get(),
        }
    }

    fn update<D, T>(
        &mut self, data: D, budget: &mut MemoryBudget, footprint: impl FnOnce(&D) -> (usize, u128),
        commit: impl FnOnce(&mut AnchorStore, D, u128, &mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::Open(store) => commit(store, data, 0, budget),
            Self::Shared(shared) => {
                if let Some(store) = shared.get_mut() {
                    return commit(store, data, 0, budget);
                }
                let (additional, resident) = footprint(&data);
                let mut replacement = shared.get().copy_directory(additional, resident, budget)?;
                let old_directory = shared.get().chunks.capacity() as u128 * size_of::<AnchorChunk>() as u128
                    + share_bytes::<AnchorStore>() as u128;
                let result = commit(&mut replacement, data, old_directory, budget)?;
                *self = Self::Open(replacement);
                Ok(result)
            }
        }
    }

    fn select(&mut self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<AnchorSnapshot> {
        let store = self.read();
        if start != 0 || end != store.len || store.chunks.len() == 1 {
            return store.index().range_slots(start, end, budget);
        }
        match self {
            Self::Open(store) => {
                let mut shared = store.shared_owner(budget)?;
                *shared.get_mut().expect("unpublished directory") = std::mem::take(store);
                *self = Self::Shared(shared.clone());
                Ok(AnchorSnapshot::Many(shared))
            }
            Self::Shared(store) => Ok(AnchorSnapshot::Many(store.clone())),
        }
    }
}

fn anchor_workspace_in(role: &'static str, count: usize, resident: u128, bytes: u128, budget: &mut MemoryBudget) -> Result<AdmittedWorkspace> {
    let mut layout = MaterializationPlan::new(role, count);
    let slot = layout.push_workspace(0, bytes.saturating_add(resident));
    let mut scope = budget.scope(); let mut admitted = layout.admit(&mut scope)?;
    let workspace = admitted.workspace(slot)?.with_resident(resident);
    admitted.finish(); scope.commit();
    Ok(workspace)
}

fn bank_sizes(mut points: &[Checkpoint]) -> impl Iterator<Item = usize> + '_ {
    std::iter::from_fn(move || {
        let (first, tail) = points.split_first()?;
        let mut words = first.words();
        let mut count = 1;
        for point in tail.iter().take(ANCHOR_CHUNK_POINTS - 1) {
            words = words.saturating_add(point.words());
            if words > ANCHOR_CHUNK_WORDS { break; }
            count += 1;
        }
        points = &points[count..];
        Some(count)
    })
}

pub(super) fn points_resident<'a>(points: impl Iterator<Item = &'a Checkpoint>) -> u128 {
    let mut prior = None;
    let mut proof_page = None;
    points.fold(0u128, |total, point| {
        let proof = point.binding.resident_bytes(&mut proof_page);
        let words = point.state.as_ref().map_or(0, |state| {
            let identity = state.identity();
            if prior.replace(identity) == Some(identity) { 0 } else { state.allocated_bytes() }
        });
        let raw = point.raw.capacity() as u128 * size_of::<(String, Column)>() as u128
            + point.raw.iter().map(|(name, column)| name.capacity() as u128 + column.allocated_bytes()).sum::<u128>();
        total.saturating_add(words).saturating_add(raw).saturating_add(proof)
    })
}

#[derive(Clone, Debug)]
pub(super) struct BankRange {
    pub(super) points: StateShare<CheckpointBank>,
    start: u8,
    len: u8,
}

impl BankRange {
    pub(super) fn points(&self) -> &[Checkpoint] {
        &self.points.get().slice()[self.start as usize..self.start as usize + self.len as usize]
    }
}

#[derive(Clone, Debug)]
pub(super) enum AnchorSnapshot {
    Dense(BankRange),
    Sparse(BankRange),
    Many(StateShare<AnchorStore>),
}

impl AnchorSnapshot {
    fn one(dense: bool, points: StateShare<CheckpointBank>, start: usize, len: usize) -> Self {
        debug_assert!(start + len <= ANCHOR_CHUNK_POINTS && len > 0);
        let range = BankRange { points, start: start as u8, len: len as u8 };
        if dense { Self::Dense(range) } else { Self::Sparse(range) }
    }

    fn from_store(mut store: AnchorStore, budget: &mut MemoryBudget) -> Result<Self> {
        if store.chunks.len() == 1 {
            let chunk = store.chunks.pop().expect("one chunk");
            Ok(Self::one(store.grid.is_some(), chunk.points, chunk.start, store.len))
        } else {
            let mut owner = store.shared_owner(budget)?;
            *owner.get_mut().expect("unpublished directory") = store;
            Ok(Self::Many(owner))
        }
    }

    fn len(&self) -> usize {
        match self { Self::Dense(r) | Self::Sparse(r) => r.len as usize, Self::Many(store) => store.get().len }
    }
    fn position(&self, slot: usize) -> usize {
        match self {
            Self::Dense(r) => r.points()[0].at + slot * ANCHOR_SPACING,
            Self::Sparse(r) => r.points()[slot].at,
            Self::Many(store) => store.get().position(slot),
        }
    }
    fn before(&self, at: usize) -> usize {
        match self {
            Self::Dense(r) => at.saturating_sub(r.points()[0].at).div_ceil(ANCHOR_SPACING).min(r.len as usize),
            Self::Sparse(r) => r.points().partition_point(|point| point.at < at),
            Self::Many(store) => store.get().before(at),
        }
    }
    fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        if let Self::Many(store) = self { return store.get().index().nearest(at); }
        let after = if at == usize::MAX { self.len() } else { self.before(at + 1) };
        let slot = after.checked_sub(1)?;
        let (Self::Dense(range) | Self::Sparse(range)) = self else { unreachable!() };
        Some(CheckpointRef { points: range.points.clone(), slot: range.start as usize + slot, cached_position: self.position(slot) })
    }
    fn bounded(&self, first: usize, upto: usize, budget: &mut MemoryBudget) -> Result<Option<Self>> {
        if let Self::Many(store) = self {
            let store = store.get();
            return if first <= store.position(0) && upto > store.position(store.len - 1) {
                Ok(Some(self.clone()))
            } else { store.index().range(first, upto, budget) };
        }
        let start = self.before(first);
        let end = self.before(upto).max(start);
        if start == end { return Ok(None); }
        let (Self::Dense(range) | Self::Sparse(range)) = self else { unreachable!() };
        let range = BankRange { points: range.points.clone(), start: (range.start as usize + start) as u8, len: (end - start) as u8 };
        Ok(Some(if matches!(self, Self::Dense(_)) { Self::Dense(range) } else { Self::Sparse(range) }))
    }
    fn into_store(self, budget: &mut MemoryBudget) -> Result<AnchorStore> {
        let dense = matches!(&self, Self::Dense(_));
        match self {
            Self::Many(store) => match store.try_unwrap() {
                Ok(store) => Ok(store),
                Err(store) => store.get().copy_directory(0, 0, budget),
            },
            Self::Dense(range) | Self::Sparse(range) => {
                let first = range.points()[0].at;
                let len = range.len as usize;
                let grid = dense.then_some(first);
                let mut chunks = volas_core::reserve_rows(1, "anchor directory")?;
                chunks.push(AnchorChunk { points: range.points, start: range.start as usize, end: len });
                Ok(AnchorStore { grid, len, stride: 0, chunks })
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AnchorIndex<'a> {
    grid: Option<usize>,
    chunks: &'a [AnchorChunk],
    len: usize,
    stride: u8,
}

#[cfg(test)]
thread_local! { static TAIL_INDEX_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

impl AnchorIndex<'_> {
    pub(super) fn retained_bytes(&self) -> u128 {
        self.chunks.len() as u128 * (size_of::<AnchorChunk>() + share_bytes::<CheckpointBank>()) as u128
            + points_resident(self.chunks.iter().flat_map(|chunk| chunk.points.get().slice().iter()))
    }

    fn locate(&self, slot: usize) -> (&AnchorChunk, usize) {
        if self.stride != 0 {
            let at = slot / self.stride as usize;
            let chunk = &self.chunks[at];
            return (chunk, chunk.start + slot - at * self.stride as usize);
        }
        #[cfg(test)]
        TAIL_INDEX_READS.with(|reads| reads.set(reads.get() + 1));
        let last = self.chunks.len() - 1;
        let base = last.checked_sub(1).map_or(0, |i| self.chunks[i].end);
        if slot >= base {
            let chunk = &self.chunks[last];
            return (chunk, chunk.start + slot - base);
        }
        let at = self.chunks.partition_point(|chunk| chunk.end <= slot);
        let base = at.checked_sub(1).map_or(0, |i| self.chunks[i].end);
        let chunk = &self.chunks[at];
        (chunk, chunk.start + slot - base)
    }

    #[inline]
    fn position(&self, slot: usize) -> usize {
        if let Some(first) = self.grid { return first + slot * ANCHOR_SPACING; }
        self.sparse_position(slot)
    }

    #[cold]
    #[inline(never)]
    fn sparse_position(&self, slot: usize) -> usize {
        let (chunk, slot) = self.locate(slot);
        chunk.points.get().point(slot).at
    }

    #[inline]
    fn selected(&self, slot: usize) -> CheckpointRef {
        let (chunk, local) = self.locate(slot);
        CheckpointRef { points: chunk.points.clone(), slot: local, cached_position: self.position(slot) }
    }

    fn before(&self, at: usize) -> usize {
        if let Some(first) = self.grid {
            return at.saturating_sub(first).div_ceil(ANCHOR_SPACING).min(self.len);
        }
        let (mut low, mut high) = (0, self.len);
        while low < high {
            let mid = low + (high - low) / 2;
            if self.position(mid) < at { low = mid + 1; } else { high = mid; }
        }
        low
    }

    fn range(&self, first: usize, upto: usize, budget: &mut MemoryBudget) -> Result<Option<AnchorSnapshot>> {
        let start = self.before(first);
        let end = self.before(upto).max(start);
        if start == end { return Ok(None); }
        self.range_slots(start, end, budget).map(Some)
    }

    fn range_slots(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<AnchorSnapshot> {
        debug_assert!(start < end);
        let (begin, finish) = if self.stride != 0 {
            (start / self.stride as usize, (end - 1) / self.stride as usize + 1)
        } else {
            (self.chunks.partition_point(|chunk| chunk.end <= start), self.chunks.partition_point(|chunk| chunk.end < end) + 1)
        };
        let mut base = begin.checked_sub(1).map_or(0, |i| self.chunks[i].end);
        if finish == begin + 1 {
            let chunk = &self.chunks[begin];
            return Ok(AnchorSnapshot::one(self.grid.is_some(), chunk.points.clone(),
                chunk.start + start - base, end - start));
        }
        let count = finish - begin;
        let resident = self.retained_bytes();
        let mut plan = MaterializationPlan::new("selected anchor directory", count);
        let existing = plan.push(
            BufferKind::Overhead { bytes: resident }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let directory = plan.push(
            BufferKind::RawWords { count, elem_bytes: size_of::<AnchorChunk>() },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let header = plan.push(
            BufferKind::Overhead { bytes: share_bytes::<AnchorStore>() as u128 },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let mut scope = budget.scope(); let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(existing, resident);
        let mut chunks = admitted.alloc_vec(directory, count)?;
        chunks.extend(self.chunks[begin..finish].iter().map(|chunk| {
            let selected = AnchorChunk { points: chunk.points.clone(),
                start: chunk.start + start.saturating_sub(base), end: chunk.end.min(end) - start };
            base = chunk.end;
            selected
        }));
        let store = AnchorStore {
            grid: self.grid.map(|first| first + start * ANCHOR_SPACING), chunks, len: end - start,
            stride: if self.stride != 0 && start.is_multiple_of(self.stride as usize) { self.stride } else { 0 },
        };
        let owner = admitted.share(header, store)?;
        admitted.finish(); scope.commit();
        Ok(AnchorSnapshot::Many(owner))
    }

    fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        let after = if at == usize::MAX { self.len } else { self.before(at + 1) };
        after.checked_sub(1).map(|slot| self.selected(slot))
    }
}

#[inline]
fn combine(a: Option<AnchorSnapshot>, b: Option<AnchorSnapshot>, budget: &mut MemoryBudget) -> Result<Option<AnchorSnapshot>> {
    let (a, b) = match (a, b) { (Some(a), Some(b)) => (a, b), (a, b) => return Ok(a.or(b)) };
    merge_snapshots(a, b, budget).map(Some)
}

#[cold]
#[inline(never)]
fn merge_snapshots(a: AnchorSnapshot, b: AnchorSnapshot, budget: &mut MemoryBudget) -> Result<AnchorSnapshot> {
    let mut left = a.into_store(budget)?;
    let right = b.into_store(budget)?;
    if left.position(left.len - 1) < right.position(0) {
        left.extend(right, budget)?;
    } else {
        let count = left.len + right.len;
        let resident = left.index().retained_bytes() + right.index().retained_bytes();
        let workspace = anchor_workspace_in("selected anchor directory", count, resident,
            count as u128 * (size_of::<CheckpointRef>() + size_of::<AnchorChunk>()) as u128, budget)?;
        let mut points = workspace.alloc_vec(count, 0)?;
        merge_handles(&mut points, &left, &right);
        left = AnchorStore::from_handles(points, &workspace)?;
    }
    AnchorSnapshot::from_store(left, budget)
}

fn merge_handles(merged: &mut Vec<CheckpointRef>, left: &AnchorStore, right: &AnchorStore) {
    let mut old = (0..left.len).peekable();
    let mut new = (0..right.len).peekable();
    while let (Some(&a), Some(&b)) = (old.peek(), new.peek()) {
        match left.position(a).cmp(&right.position(b)) {
            std::cmp::Ordering::Less => { merged.push(left.selected(a)); old.next(); }
            std::cmp::Ordering::Greater => { merged.push(right.selected(b)); new.next(); }
            std::cmp::Ordering::Equal => { merged.push(left.selected(a)); old.next(); new.next(); }
        }
    }
    merged.extend(old.map(|slot| left.selected(slot)));
    merged.extend(new.map(|slot| right.selected(slot)));
}

fn dense_grid(points: &[Checkpoint]) -> Option<usize> {
    let first = points.first()?.at;
    (first % ANCHOR_SPACING == ANCHOR_SPACING - 1
        && points.windows(2).all(|pair| pair[0].at.checked_add(ANCHOR_SPACING) == Some(pair[1].at)))
        .then_some(first)
}

impl Clone for Anchors {
    fn clone(&self) -> Self {
        Self {
            held: self
                .held
                .get()
                .cloned()
                .map(std::sync::OnceLock::from)
                .unwrap_or_default(),
            frozen: self.frozen.clone(),
            forked_state: self.forked_state,
        }
    }
}

impl Anchors {
    fn memo(&self, budget: &mut MemoryBudget) -> Result<&StateShare<Mutex<Publication>>> {
        if let Some(memo) = self.held.get() { return Ok(memo); }
        let mut plan = MaterializationPlan::new("anchor publication owner", 1);
        let slot = plan.push(
            BufferKind::Overhead { bytes: share_bytes::<Mutex<Publication>>() as u128 },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let mut scope = budget.scope(); let mut admitted = plan.admit(&mut scope)?;
        let memo = admitted.share(slot, Mutex::new(Publication::default()))?;
        admitted.finish(); scope.commit();
        Ok(self.held.get_or_init(|| memo))
    }

    pub(super) fn try_share(&self) -> Result<Self> {
        self.try_share_in(&mut MemoryBudget::host_default())
    }

    pub(super) fn try_share_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        Ok(Self { held: std::sync::OnceLock::from(self.memo(budget)?.clone()), frozen: self.frozen.clone(), forked_state: self.forked_state })
    }

    /// The anchor at the latest row at or before absolute row `at`.
    pub fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        let frozen = self.frozen.as_ref().and_then(|snapshot| snapshot.nearest(at));
        let Some(store) = self.held.get() else { return frozen; };
        let held = store.get().lock().expect("anchors lock");
        let published = held.read().index().nearest(at);
        match (frozen, published) {
            (Some(a), Some(b)) => Some(if a.position() >= b.position() { a } else { b }),
            (a, b) => a.or(b),
        }
    }

    /// Keep a checkpoint. Ordered live appends touch only the open tail chunk.
    pub fn keep<C>(&self, checkpoint: C) -> Result<()>
    where C: TryInto<CheckpointRef>, VolasError: From<C::Error> {
        let point = checkpoint.try_into()?;
        if self.frozen_contains(point.position()) { return Ok(()); }
        let mut budget = MemoryBudget::host_default();
        let mut held = self.memo(&mut budget)?.get().lock().expect("anchors lock");
        let current = held.read();
        let slot = current.before(point.position());
        if slot == current.len {
            return held.update(point, &mut budget, |point| (1, points_resident(std::iter::once(&**point))),
                |store, point, _, budget| store.append(point, budget));
        }
        if current.position(slot) == point.position() { return Ok(()); }
        let count = current.len + 1;
        let workspace = anchor_workspace_in("inserted anchor directory", count, current.index().retained_bytes(),
            count as u128 * (size_of::<CheckpointRef>() + size_of::<AnchorChunk>()) as u128, &mut budget)?;
        let mut points = workspace.alloc_vec(count, 0)?;
        points.extend((0..current.len).map(|index| current.selected(index)));
        points.insert(slot, point);
        *held = Publication::Open(AnchorStore::from_handles(points, &workspace)?);
        Ok(())
    }

    /// Publish one pass in bounded chunks. Regular and sparse ordered appends
    /// never scan old history; only overlapping writes merge their sorted points.
    pub fn keep_all(&self, checkpoints: Vec<Checkpoint>) -> Result<()> {
        self.keep_all_in(checkpoints, &mut MemoryBudget::host_default())
    }
    pub(crate) fn keep_all_in(&self, checkpoints: Vec<Checkpoint>, budget: &mut MemoryBudget) -> Result<()> { self.keep_all_after_in(checkpoints, budget, false, false, |_| Ok(())) }
    pub(crate) fn keep_staged_in(&self, checkpoints: Vec<Checkpoint>, budget: &mut MemoryBudget) -> Result<()> { self.keep_all_after_in(checkpoints, budget, false, true, |_| Ok(())) }
    pub(in crate::live) fn keep_all_after<T>(
        &self, incoming: Vec<Checkpoint>, budget: &mut MemoryBudget, track_live: bool,
        commit: impl FnOnce(u128) -> Result<T>,
    ) -> Result<T> {
        self.keep_all_after_in(incoming, budget, track_live, false, commit)
    }
    fn keep_all_after_in<T>(
        &self, mut incoming: Vec<Checkpoint>, budget: &mut MemoryBudget, track_live: bool, staged: bool,
        commit: impl FnOnce(u128) -> Result<T>,
    ) -> Result<T> {
        if incoming.is_empty() { return commit(0); }
        if !incoming.windows(2).all(|pair| pair[0].at <= pair[1].at) {
            let payload = if staged { 0 } else { points_resident(incoming.iter()) };
            let resident = incoming.capacity() as u128 * size_of::<Checkpoint>() as u128 + payload;
            let count = incoming.len();
            let bytes = count as u128 * size_of::<(usize, Checkpoint)>() as u128;
            let space = anchor_workspace_in("unordered anchor checkpoints", count, resident, bytes, budget)?;
            let mut ordered = space.alloc_vec(count, 0)?;
            ordered.extend(incoming.drain(..).enumerate());
            ordered.sort_unstable_by_key(|(ordinal, point)| (point.at, *ordinal));
            incoming.extend(ordered.into_iter().map(|(_, point)| point));
        }
        incoming.dedup_by_key(|cp| cp.at);
        if self.frozen.as_ref().is_some_and(|snapshot| snapshot.position(snapshot.len() - 1) >= incoming[0].at) {
            incoming.retain(|point| !self.frozen_contains(point.at));
            if incoming.is_empty() { return commit(0); }
        }
        let mut held = self.memo(budget)?.get().lock().expect("anchors lock");
        let current = held.read();
        let incoming = AnchorStore::from_points_in(incoming, current.index().retained_bytes(), staged, budget)?;
        if current.len == 0 || current.position(current.len - 1) < incoming.position(0) {
            return held.update(incoming, budget, |incoming| (incoming.chunks.len(), incoming.index().retained_bytes()),
                |store, incoming, detached, budget| store.extend_after(incoming, budget, track_live, detached, commit));
        }
        let count = current.len + incoming.len;
        let resident = current.index().retained_bytes() + incoming.index().retained_bytes();
        let space = anchor_workspace_in("merged anchor directory", count, resident,
            count as u128 * (size_of::<CheckpointRef>() + size_of::<AnchorChunk>()) as u128, budget)?;
        let mut merged = space.alloc_vec(count, 0)?;
        merge_handles(&mut merged, current, &incoming);
        let replacement = AnchorStore::from_handles(merged, &space)?;
        let result = commit(resident + replacement.chunks.capacity() as u128 * size_of::<AnchorChunk>() as u128)?;
        *held = Publication::Open(replacement);
        Ok(result)
    }

    fn frozen_contains(&self, at: usize) -> bool {
        self.frozen.as_ref().is_some_and(|snapshot| {
            let slot = snapshot.before(at);
            slot < snapshot.len() && snapshot.position(slot) == at
        })
    }

    pub(in crate::live) fn raw_history_start(&self, name: &str) -> Option<usize> {
        let raw_start = |point: &Checkpoint| point.reads_raw_column(name).then(|| point.binding().history_start);
        let of_store = |store: &AnchorStore| {
            let mut previous_end = 0;
            store.chunks.iter().flat_map(|chunk| {
                let len = chunk.end - previous_end;
                previous_end = chunk.end;
                &chunk.points.get().slice()[chunk.start..chunk.start + len]
            }).filter_map(raw_start).min()
        };
        let frozen = match &self.frozen {
            Some(AnchorSnapshot::Dense(range) | AnchorSnapshot::Sparse(range)) => range.points().iter().filter_map(raw_start).min(),
            Some(AnchorSnapshot::Many(store)) => of_store(store.get()),
            None => None,
        };
        let held = self.held.get().and_then(|memo| of_store(memo.get().lock().expect("anchors lock").read()));
        frozen.into_iter().chain(held).min()
    }

    pub(in crate::live) fn prepare_truncate_in(&self, from: usize, budget: &mut MemoryBudget) -> Result<Option<Self>> {
        if self.nearest(usize::MAX).is_some_and(|point| point.position() >= from) {
            self.bounded_in(0, from, budget).map(Some)
        } else {
            Ok(None)
        }
    }

    pub(in crate::live) fn bounded_in(&self, first: usize, upto: usize, budget: &mut MemoryBudget) -> Result<Anchors> {
        self.selection_in(first, upto, None, budget).map(|selection| selection.0)
    }

    #[inline(always)]
    pub(in crate::live) fn selection_in(
        &self,
        first: usize,
        upto: usize,
        at: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<(Anchors, Option<CheckpointRef>)> {
        let frozen = self.frozen.as_ref().map(|snapshot| snapshot.bounded(first, upto, budget)).transpose()?.flatten();
        let mut nearest = at.and_then(|at| self.frozen.as_ref().and_then(|snapshot| snapshot.nearest(at)));
        let published = self.held.get().and_then(|store| {
            let mut held = store.get().lock().expect("anchors lock");
            let index = held.read().index();
            let start = index.before(first);
            let boundary = at.and_then(|at| {
                if first.checked_sub(1) == Some(at) {
                    start.checked_sub(1).map(|slot| index.selected(slot))
                } else { index.nearest(at) }
            });
            if let Some(point) = boundary {
                if nearest.as_ref().is_none_or(|old| old.position() < point.position()) { nearest = Some(point); }
            }
            let end = if start == index.len || index.position(start) >= upto { start }
                else { index.before(upto).max(start) };
            (start < end).then(|| held.select(start, end, budget))
        }).transpose()?;
        Ok((Anchors { held: Default::default(), frozen: combine(frozen, published, budget)?, forked_state: self.forked_state }, nearest))
    }
}

#[cfg(test)]
fn test_binding(at: usize) -> super::CheckpointBinding {
    super::CheckpointBinding {
        key: std::sync::Arc::from("anchor"),
        options: Default::default(),
        source: super::SourceGeneration::from_words([14, 32, 1]).unwrap(),
        history_start: 0,
        covered: 0..at + 1,
        phase: super::CheckpointPhase::Closed,
    }
}

#[cfg(test)]
mod chunk_index_tests {
    use super::*;
    fn point(i: usize, width: usize) -> Checkpoint {
        Checkpoint::with_state(test_binding((i + 1) * ANCHOR_SPACING - 1), volas_compute::StateWords::from_vec_in(vec![i as f64; width], &mut volas_core::MemoryBudget::host_default()).unwrap()).unwrap()
    }

    #[test]
    fn a_uniform_index_does_not_read_an_unrelated_tail_to_locate_a_bank() {
        let store = AnchorStore::from_points((0..300).map(|i| point(i, 1)).collect(), 0).unwrap();
        assert_ne!(store.stride, 0);
        TAIL_INDEX_READS.with(|reads| reads.set(0));
        for slot in [0, 127, 128, 299] {
            assert_eq!(store.selected(slot).state.as_ref().unwrap()[0], slot as f64);
        }
        assert_eq!(TAIL_INDEX_READS.with(std::cell::Cell::get), 0,
            "the cached uniform span already identifies the target bank");
    }

    #[test]
    fn uniform_chunks_cache_their_span_and_shared_partial_tails_invalidate_it() {
        let mut store = AnchorStore::from_points((0..300).map(|i| point(i, 1)).collect(), 0).unwrap();
        assert_eq!(store.stride as usize, ANCHOR_CHUNK_POINTS);
        assert_eq!(store.index().stride, store.stride);
        let held = store.selected(299);
        store.append(point(300, 1).try_into().unwrap(), &mut MemoryBudget::host_default()).unwrap();
        assert_eq!(store.stride, 0);
        assert_eq!(held.state.as_ref().unwrap()[0], 299.);
        assert_eq!(store.selected(300).state.as_ref().unwrap()[0], 300.);
    }

    #[test]
    fn variable_widths_clipping_and_partial_batch_extensions_invalidate_the_span() {
        assert_eq!(AnchorStore::from_points(vec![], 0).unwrap().stride, 0);
        let mixed = AnchorStore::from_points(
            (0..300)
                .map(|i| point(i, if i < 128 { 1 } else { 4097 }))
                .collect(),
            0,
        )
        .unwrap();
        assert_eq!(mixed.stride, 0);
        let mut store =
            AnchorStore::from_points((0..256).map(|i| point(i, 1)).collect(), 0).unwrap();
        let mut budget = MemoryBudget::host_default();
        store
            .extend(
                AnchorStore::from_points((256..300).map(|i| point(i, 1)).collect(), 0).unwrap(),
                &mut budget,
            )
            .unwrap();
        assert_eq!(store.stride as usize, ANCHOR_CHUNK_POINTS);
        let AnchorSnapshot::Many(clipped) = store.index().range_slots(96, 290, &mut budget).unwrap() else {
            panic!("multiple chunks");
        };
        assert_eq!(clipped.get().stride, 0);
        assert_eq!(clipped.get().selected(0).state.as_ref().unwrap()[0], 96.);
        store
            .extend(
                AnchorStore::from_points((300..344).map(|i| point(i, 1)).collect(), 0).unwrap(),
                &mut budget,
            )
            .unwrap();
        assert_eq!(store.stride, 0);
        assert_eq!(store.selected(343).state.as_ref().unwrap()[0], 343.);
    }
}

#[cfg(test)]
mod storage_edge_tests {
    use super::*;

    fn point(i: usize, width: usize, sparse: bool) -> Checkpoint {
        Checkpoint::with_state(
            test_binding(if sparse {
                i * 513 + 11
            } else {
                (i + 1) * ANCHOR_SPACING - 1
            }),
            volas_compute::StateWords::from_vec_in(vec![i as f64; width], &mut volas_core::MemoryBudget::host_default()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn a_bank_can_grow_past_its_initial_capacity_when_later_states_are_shorter() {
        let mut store =
            AnchorStore::from_points(vec![point(0, ANCHOR_CHUNK_WORDS / 2, false)], 0).unwrap();
        for i in 1..3 {
            store
                .append(point(i, 1, false).try_into().unwrap(), &mut MemoryBudget::host_default())
                .unwrap();
        }
        assert_eq!(store.chunks.len(), 1);
        assert_eq!(store.len, 3);
        assert_eq!(
            store.selected(0).state.as_ref().unwrap().len(),
            ANCHOR_CHUNK_WORDS / 2
        );
        assert_eq!(store.selected(2).state.as_deref(), Some([2.0].as_slice()));
    }

    #[test]
    fn an_unshared_full_tail_opens_a_new_bank_at_both_capacity_limits() {
        for (count, width) in [(ANCHOR_CHUNK_POINTS, 1), (6, 1200)] {
            let mut store =
                AnchorStore::from_points((0..count).map(|i| point(i, width, false)).collect(), 0)
                    .unwrap();
            let old = std::ptr::from_ref(store.chunks[0].points.get().point(count - 1));
            store
                .append(point(count, width, false).try_into().unwrap(), &mut MemoryBudget::host_default())
                .unwrap();
            assert_eq!(store.chunks.len(), 2);
            assert_eq!(std::ptr::from_ref(&*store.selected(count - 1)), old);
            assert_eq!(
                store.selected(count).state.as_ref().unwrap()[0],
                count as f64
            );
        }
    }

    #[test]
    fn collapsing_a_single_bank_index_preserves_its_offset_and_identity() {
        for sparse in [false, true] {
            let parent =
                AnchorStore::from_points((0..8).map(|i| point(i, 1, sparse)).collect(), 0).unwrap();
            let first = parent.selected(3);
            let mut budget = MemoryBudget::host_default();
            let workspace = anchor_workspace_in("test anchor directory", 2, 0, 1024, &mut budget).unwrap();
            let selected = AnchorStore::from_handles((3..5).map(|i| parent.selected(i)).collect(), &workspace).unwrap();
            let snapshot = AnchorSnapshot::from_store(selected, &mut budget).unwrap();
            assert_eq!(snapshot.len(), 2);
            assert!(snapshot.nearest(first.position() - 1).is_none());
            assert!(std::ptr::eq(&*snapshot.nearest(first.position()).unwrap(), &*first));
            assert_eq!(snapshot.nearest(usize::MAX).unwrap().position(), parent.position(4));
        }
    }
}
