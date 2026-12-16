//! Retained anchor banks, their directories and publication transactions.

use volas_core::materialization::StateLock;

use volas_core::materialization::{
    state::share_bytes, AdmittedWorkspace, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, PlanSlot,
    SharingMode, StateWorkspace,
};
use volas_core::MemoryReservation;

use super::{Checkpoint, CheckpointBank, CheckpointMemory, CheckpointRef, Result, StateShare};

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
    pub(super) held: std::sync::OnceLock<StateShare<StateLock<Publication>>>,
    initialize: StateLock<()>,
    pub(super) frozen: Option<AnchorSnapshot>,
    new_frozen_directory: bool,
    detached_credit: Option<StateShare<MemoryReservation>>,
}

/// Immutable batches have one shared bank, not one Arc handle per point. The
/// grid bound and chunk ends are published together under the store lock.
#[derive(Clone, Debug)]
pub(super) struct AnchorChunk {
    pub(super) points: StateShare<CheckpointBank>,
    pub(super) start: usize,
    pub(super) end: usize,
}

#[derive(Clone, Debug)]
pub(super) enum ChunkDirectory {
    Inline(Option<AnchorChunk>),
    Heap(Vec<AnchorChunk>),
}

impl Default for ChunkDirectory {
    fn default() -> Self { Self::Inline(None) }
}

impl std::ops::Deref for ChunkDirectory {
    type Target = [AnchorChunk];

    fn deref(&self) -> &[AnchorChunk] {
        match self { Self::Inline(chunk) => chunk.as_slice(), Self::Heap(chunks) => chunks }
    }
}

impl std::ops::DerefMut for ChunkDirectory {
    fn deref_mut(&mut self) -> &mut [AnchorChunk] {
        match self { Self::Inline(chunk) => chunk.as_mut_slice(), Self::Heap(chunks) => chunks }
    }
}

impl ChunkDirectory {
    fn capacity(&self) -> usize {
        match self { Self::Inline(_) => 1, Self::Heap(chunks) => chunks.capacity() }
    }

    fn heap_capacity(&self) -> usize {
        match self { Self::Inline(_) => 0, Self::Heap(chunks) => chunks.capacity() }
    }

    fn push(&mut self, next: AnchorChunk) {
        assert!(self.len() < self.capacity(), "anchor directory capacity is prepared");
        match self { Self::Inline(chunk) => *chunk = Some(next), Self::Heap(chunks) => chunks.push(next) }
    }

    fn pop(&mut self) -> Option<AnchorChunk> {
        match self { Self::Inline(chunk) => chunk.take(), Self::Heap(chunks) => chunks.pop() }
    }

    fn append(&mut self, incoming: Self) {
        match incoming {
            Self::Inline(Some(chunk)) => self.push(chunk),
            Self::Inline(None) => (),
            Self::Heap(chunks) => chunks.into_iter().for_each(|chunk| self.push(chunk)),
        }
    }
}

/// Dense and sparse histories have the same chunk ownership. Only their row
/// lookup differs: a proved regular grid uses arithmetic; sparse rows use binary search.
#[derive(Clone, Debug, Default)]
pub(super) struct AnchorStore {
    grid: Option<usize>,
    pub(super) chunks: ChunkDirectory,
    len: usize,
    /// Points per full chunk; zero when the layout is not proved uniform.
    stride: u8,
}

impl AnchorStore {
    pub(super) fn index(&self) -> AnchorIndex<'_> { AnchorIndex { grid: self.grid, chunks: &self.chunks, chunk_capacity: self.chunks.heap_capacity(), len: self.len, stride: self.stride } }
    fn selected(&self, slot: usize) -> CheckpointRef { self.index().selected(slot) }
    fn position(&self, slot: usize) -> usize { self.index().position(slot) }
    fn before(&self, at: usize) -> usize { self.index().before(at) }

    /// Admit a directory header while the directory and its banks are resident.
    fn shared_owner(self, budget: &mut MemoryBudget) -> Result<StateShare<Self>> {
        let resident = self.index().retained_bytes(budget)?;
        budget.share_state("retained anchor directory", resident, self)
    }

    fn descriptor_bytes(&self) -> u128 {
        self.chunks.heap_capacity() as u128 * size_of::<AnchorChunk>() as u128
    }

    /// Own the new immutable directory's descriptors for as long as a snapshot
    /// holds them. Its banks keep their existing physical owners.
    fn freeze_in(self, resident: u128, budget: &mut MemoryBudget) -> Result<AnchorSnapshot> {
        let ChunkDirectory::Heap(chunks) = &self.chunks else {
            unreachable!("only a multi-bank snapshot needs a directory");
        };
        let bytes = self.descriptor_bytes() + share_bytes::<Self>() as u128;
        let mut workspace = StateWorkspace::admit("selected anchor directory", resident, bytes, budget)?;
        let mut allocation = workspace.claim(chunks.len(), bytes)?;
        allocation.adopt_vec(chunks)?;
        Ok(AnchorSnapshot::Many(allocation.share(self)?))
    }

    fn copy_directory(&self, additional: usize, resident: u128, budget: &mut MemoryBudget) -> Result<Self> {
        let len = self.chunks.len();
        let count = if additional == 0 { len } else { self.grown_capacity(len.saturating_add(additional)) };
        let (mut plan, existing, resident) = self.directory_plan(
            "copied anchor directory", count, resident + share_bytes::<Self>() as u128, budget,
        )?;
        let directory = plan.push(
            BufferKind::RawWords { count, elem_bytes: size_of::<AnchorChunk>() },
            SharingMode::Owned,
            Lifetime::Transient { stage: 0 },
        );
        let mut scope = budget.scope(); let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(existing, resident);
        let mut chunks = admitted.alloc_vec(directory, count)?;
        chunks.extend_from_slice(&self.chunks);
        admitted.finish(); scope.commit();
        Ok(Self { chunks: ChunkDirectory::Heap(chunks), grid: self.grid, len: self.len, stride: self.stride })
    }

    fn directory_plan(&self, role: &'static str, count: usize, resident: u128, budget: &mut MemoryBudget) -> Result<(MaterializationPlan, PlanSlot, u128)> {
        let mut plan = MaterializationPlan::new(role, count);
        let resident = resident + self.index().retained_bytes(budget)?;
        let existing = plan.push(
            BufferKind::Overhead { bytes: resident },
            SharingMode::Owned,
            Lifetime::Transient { stage: 0 },
        );
        Ok((plan, existing, resident))
    }

    #[cfg(test)]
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
        self.chunks.push(AnchorChunk { points: point.points, start: usize::from(point.slot), end: self.len });
        Ok(())
    }

    #[cfg(test)]
    fn reserve_chunks(&mut self, additional: usize, budget: &mut MemoryBudget) -> Result<()> {
        let count = self.chunks.len().saturating_add(additional);
        if let Some(next) = self.prepare_chunks(count, 0, budget)? {
            self.install_directory(next);
        }
        Ok(())
    }

    fn prepare_chunks(&self, count: usize, resident: u128, budget: &mut MemoryBudget) -> Result<Option<Vec<AnchorChunk>>> {
        if count <= self.chunks.capacity() { return Ok(None); }
        let capacity = self.grown_capacity(count);
        let (mut plan, existing, resident) = self.directory_plan("anchor directory", count, resident, budget)?;
        let next = plan.push(
            BufferKind::Overhead { bytes: capacity as u128 * size_of::<AnchorChunk>() as u128 },
            SharingMode::Owned, Lifetime::Transient { stage: 0 },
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

    fn install_directory(&mut self, next: Vec<AnchorChunk>) {
        let old = std::mem::replace(&mut self.chunks, ChunkDirectory::Heap(next));
        self.chunks.append(old);
    }

    #[cfg(test)]
    fn from_reference(point: CheckpointRef) -> Self {
        let at = point.position();
        let grid = (at % ANCHOR_SPACING == ANCHOR_SPACING - 1).then_some(at);
        let chunk = AnchorChunk { points: point.points, start: usize::from(point.slot), end: 1 };
        Self { grid, chunks: ChunkDirectory::Inline(Some(chunk)), len: 1, stride: 1 }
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
        let directory = if bank_count > 1 { bank_count as u128 * size_of::<AnchorChunk>() as u128 } else { 0 };
        let bank_bytes = bank_count as u128 * share_bytes::<CheckpointBank>() as u128
            + bank_points as u128 * size_of::<Checkpoint>() as u128;
        let resident = resident.saturating_add(points.capacity() as u128 * size_of::<Checkpoint>() as u128)
            .saturating_add(if staged { 0 } else { points_resident(points.iter(), true, budget)? });
        let role = "anchor checkpoint banks";
        let workspace = anchor_workspace_in(role, len, resident, directory, budget)?;
        if len == 1 {
            let point = points.into_iter().next().expect("single checkpoint");
            let points = budget.share_state(role, resident + directory, CheckpointBank::One(point))?;
            let chunks = ChunkDirectory::Inline(Some(AnchorChunk { points, start: 0, end: 1 }));
            return Ok(Self { grid, chunks, len, stride: 1 });
        }
        let mut owners = StateWorkspace::admit(role, resident + directory, bank_bytes, budget)?;
        let mut chunks = if bank_count > 1 {
            ChunkDirectory::Heap(workspace.alloc_vec(bank_count, 0)?)
        } else {
            ChunkDirectory::default()
        };
        let mut source = points.into_iter();
        let mut end = 0;
        while !source.as_slice().is_empty() {
            let count = bank_sizes(source.as_slice()).next().expect("remaining bank");
            let bytes = share_bytes::<CheckpointBank>() as u128
                + if count > 1 { count as u128 * size_of::<Checkpoint>() as u128 } else { 0 };
            let mut reservation = owners.claim(count, bytes)?;
            let bank = if count == 1 {
                CheckpointBank::One(source.next().expect("remaining point"))
            } else {
                let mut points = reservation.alloc_vec(count)?;
                points.extend(source.by_ref().take(count));
                CheckpointBank::Many {
                    #[cfg(test)]
                    words: points.iter().map(Checkpoint::words).sum(),
                    points,
                }
            };
            end += count;
            chunks.push(AnchorChunk { points: reservation.share(bank)?, start: 0, end });
        }
        let width = chunks.first().map_or(0, |chunk| chunk.end);
        let regular = chunks.iter().enumerate().all(|(i, chunk)| chunk.end == ((i + 1) * width).min(len));
        let stride = if regular { width as u8 } else { 0 };
        Ok(Self { grid, chunks, len, stride })
    }

    /// Re-index an overlapping sparse merge without copying checkpoints or words.
    fn from_handles(points: Vec<CheckpointRef>, workspace: &AdmittedWorkspace) -> Result<Self> {
        let chunks = workspace.alloc_vec(points.len(), points.capacity() as u128 * size_of::<CheckpointRef>() as u128)?;
        let mut store = Self { chunks: ChunkDirectory::Heap(chunks), ..Self::default() };

        for point in points {
            let first = point.position();
            store.grid = if store.len == 0 {
                (first % ANCHOR_SPACING == ANCHOR_SPACING - 1).then_some(first)
            } else { store.grid.filter(|old| store.len.checked_mul(ANCHOR_SPACING).and_then(|d| old.checked_add(d)) == Some(first)) };
            let base = store.chunks.len().checked_sub(2).map_or(0, |i| store.chunks[i].end);
            if let Some(last) = store.chunks.last_mut() {
                if last.points.identity() == point.points.identity() && last.start + last.end - base == usize::from(point.slot) {
                    store.len += 1;
                    last.end = store.len;
                    continue;
                }
            }
            store.len += 1;
            store.chunks.push(AnchorChunk { points: point.points, start: usize::from(point.slot), end: store.len });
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
        let incoming_bytes = incoming.index().retained_bytes(budget)?;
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
        let live = if track_live { self.index().retained_bytes(budget)? + incoming_bytes + detached + replacement_bytes } else { 0 };
        let result = commit(live)?;
        if let Some(next) = replacement {
            self.install_directory(next);
        }
        if self.stride != 0 && (!self.len.is_multiple_of(self.stride as usize)
            || incoming.stride != self.stride && !(incoming.chunks.len() == 1 && incoming.len <= self.stride as usize))
        { self.stride = 0; }
        self.grid = self.grid.filter(|first| self.len.checked_mul(ANCHOR_SPACING).and_then(|d| first.checked_add(d)).is_some_and(|next| incoming.grid == Some(next)));
        for chunk in incoming.chunks.iter_mut() { chunk.end += self.len; }
        self.len += incoming.len;
        self.chunks.append(incoming.chunks);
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
        &mut self, data: D, budget: &mut MemoryBudget, footprint: impl FnOnce(&D) -> Result<(usize, u128)>,
        commit: impl FnOnce(&mut AnchorStore, D, u128, &mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::Open(store) if store.len == 0 => commit(store, data, 0, budget),
            Self::Open(store) => {
                let (_, resident) = footprint(&data)?;
                let header = StateShare::<AnchorStore>::cold_allocation_layout().size() as u128;
                let live = store.index().retained_bytes(budget)? + resident;
                let mut directory = budget.share_state("anchor directory", live, AnchorStore::default())?;
                let result = commit(store, data, header, budget)?;
                *directory.get_mut().expect("prepared anchor directory") = std::mem::take(store);
                *self = Self::Shared(directory);
                Ok(result)
            }
            Self::Shared(shared) => {
                if let Some(store) = shared.get_mut() {
                    return commit(store, data, 0, budget);
                }
                let (additional, resident) = footprint(&data)?;
                let mut replacement = shared.get().copy_directory(additional, resident, budget)?;
                let old_directory = shared.get().chunks.heap_capacity() as u128 * size_of::<AnchorChunk>() as u128
                    + shared.allocated_header_bytes() as u128;
                let header = StateShare::<AnchorStore>::cold_allocation_layout().size() as u128;
                let live = replacement.index().retained_bytes(budget)? + resident + old_directory;
                let mut directory = budget.share_state("anchor directory", live, AnchorStore::default())?;
                let result = commit(&mut replacement, data, old_directory + header, budget)?;
                *directory.get_mut().expect("prepared anchor directory") = replacement;
                *self = Self::Shared(directory);
                Ok(result)
            }
        }
    }

    fn select(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<AnchorSnapshot> {
        if let Self::Shared(store) = self {
            if start == 0 && end == store.get().len {
                return Ok(AnchorSnapshot::Many(store.clone()));
            }
        }
        self.read().index().range_slots(start, end, budget)
    }
}

fn anchor_workspace_in(role: &'static str, count: usize, resident: u128, bytes: u128, budget: &mut MemoryBudget) -> Result<AdmittedWorkspace> {
    budget.check_transient(count, bytes.saturating_add(resident), role)?;
    Ok(budget.workspace(role).with_resident(resident))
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

fn points_resident<'a>(points: impl Iterator<Item = &'a Checkpoint>, distinct_proofs: bool, budget: &MemoryBudget) -> Result<u128> {
    let mut memory = CheckpointMemory::new(budget, None);
    memory.distinct_proofs = distinct_proofs;
    for point in points {
        memory.point(point);
    }
    memory.total()
}

#[derive(Clone, Debug)]
pub(super) enum AnchorSnapshot {
    Bank { points: StateShare<CheckpointBank>, start: u8, len: u8, dense: bool },
    Many(StateShare<AnchorStore>),
}

pub(super) fn bank_range(points: &CheckpointBank, start: u8, len: u8) -> &[Checkpoint] {
    &points.slice()[usize::from(start)..usize::from(start) + usize::from(len)]
}

#[derive(Clone, Copy)]
pub(super) struct AnchorIndex<'a> {
    grid: Option<usize>,
    chunks: &'a [AnchorChunk],
    chunk_capacity: usize,
    len: usize,
    stride: u8,
}

#[cfg(test)]
thread_local! { static TAIL_INDEX_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }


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
        let resident = left.index().retained_bytes(budget)? + right.index().retained_bytes(budget)?;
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
            initialize: StateLock::new(()),
            frozen: self.frozen.clone(),
            new_frozen_directory: self.new_frozen_directory,
            detached_credit: self.detached_credit.clone(),
        }
    }
}

impl Anchors {
    fn memo(&self, budget: &mut MemoryBudget) -> Result<StateShare<StateLock<Publication>>> {
        if let Some(memo) = self.held.get() {
            return Ok(memo.clone());
        }
        budget.share_state("anchor publication owner", 0, StateLock::new(Publication::default()))
    }

    pub(super) fn try_share_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let memo = self.memo(budget)?;
        drop(memo.get().lock());
        Ok(Self {
            held: std::sync::OnceLock::from(memo),
            initialize: StateLock::new(()),
            frozen: self.frozen.clone(),
            new_frozen_directory: self.new_frozen_directory,
            detached_credit: self.detached_credit.clone(),
        })
    }

    /// The anchor at the latest row at or before absolute row `at`.
    pub fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        let frozen = self.frozen.as_ref().and_then(|snapshot| snapshot.nearest(at));
        let Some(store) = self.held.get() else { return frozen; };
        let held = store.get().lock();
        let published = held.read().index().nearest(at);
        match (frozen, published) {
            (Some(a), Some(b)) => Some(if a.position() >= b.position() { a } else { b }),
            (a, b) => a.or(b),
        }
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
            Some(AnchorSnapshot::Bank { points, start, len, .. }) => bank_range(points.get(), *start, *len).iter().filter_map(raw_start).min(),
            Some(AnchorSnapshot::Many(store)) => of_store(store.get()),
            None => None,
        };
        let held = self.held.get().and_then(|memo| of_store(memo.get().lock().read()));
        frozen.into_iter().chain(held).min()
    }

    pub(in crate::live) fn prepare_truncate_in(&self, from: usize, budget: &mut MemoryBudget) -> Result<Option<Self>> {
        if self.nearest(usize::MAX).is_some_and(|point| point.position() >= from) {
            self.selection_in(0, from, None, budget).map(|(anchors, _)| Some(anchors))
        } else {
            Ok(None)
        }
    }

    /// Freeze and fund the selected directory and banks independently of this holder.
    #[doc(hidden)]
    pub fn bounded_in(&self, first: usize, upto: usize, budget: &mut MemoryBudget) -> Result<Anchors> {
        let (mut snapshot, _) = self.selection_in(first, upto, None, budget)?;
        let Some(frozen) = &snapshot.frozen else { return Ok(snapshot); };
        if let Some(credit) = self.detached_credit.as_ref().filter(|credit| {
            credit.get().is_tracked_by(budget) && self.frozen.as_ref().is_some_and(|old| old.same_range(frozen))
        }) {
            snapshot.detached_credit = Some(credit.clone());
            return Ok(snapshot);
        }
        let funded = {
            let mut memory = CheckpointMemory::new(budget, Some(budget));
            snapshot.visit_allocations(&mut memory, false);
            memory.total()?
        };
        let bytes = snapshot.resident_bytes(budget)?.saturating_sub(funded);
        let reservation = MemoryReservation::try_reserve(budget, frozen.len(), bytes, "detached anchor directory")?;
        snapshot.detached_credit = Some(budget.share_state("detached anchor holder", 0, reservation)?);
        Ok(snapshot)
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
        let mut published_directory = None;
        let published = self.held.get().and_then(|store| {
            let held = store.get().lock();
            if let Publication::Shared(owner) = &*held {
                published_directory = Some(owner.identity());
            }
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
        let frozen = combine(frozen, published, budget)?;
        let new_frozen_directory = match &frozen {
            Some(AnchorSnapshot::Many(owner)) => {
                let old = match &self.frozen {
                    Some(AnchorSnapshot::Many(owner)) => Some(owner.identity()),
                    _ => None,
                };
                old != Some(owner.identity()) && published_directory != Some(owner.identity())
            }
            _ => false,
        };
        Ok((Anchors { frozen, new_frozen_directory, ..Anchors::default() }, nearest))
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
#[path = "chunk_index_tests.rs"]
mod chunk_index_tests;

#[cfg(test)]
#[path = "storage_edge_tests.rs"]
mod storage_edge_tests;

#[cfg(test)]
#[path = "holder_census_tests.rs"]
mod holder_census_tests;

mod accounting;
mod publication;
