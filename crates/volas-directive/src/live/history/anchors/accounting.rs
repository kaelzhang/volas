use super::*;

impl Anchors {
    pub(in crate::live) fn resident_bytes(&self, budget: &MemoryBudget) -> Result<u128> {
        let mut memory = CheckpointMemory::new(budget, None);
        self.visit_allocations(&mut memory, false);
        memory.total()
    }

    pub(in crate::live::history) fn visit_allocations(&self, memory: &mut CheckpointMemory<'_>, inherited: bool) {
        fn shared(store: &StateShare<AnchorStore>, memory: &mut CheckpointMemory<'_>) {
            if memory.share(store) {
                store.get().index().visit_allocations(memory);
            }
        }

        match &self.frozen {
            Some(AnchorSnapshot::Bank { points, .. }) if !inherited => memory.bank(points),
            Some(AnchorSnapshot::Many(store)) if !inherited => shared(store, memory),
            Some(AnchorSnapshot::Many(store)) if self.new_frozen_directory => {
                memory.share(store);
            }
            _ => {}
        }
        if let Some(memo) = self.held.get().filter(|memo| memory.share(memo)) {
            let publication = memo.get().lock();
            match &*publication {
                Publication::Open(store) => store.index().visit_allocations(memory),
                Publication::Shared(store) => shared(store, memory),
            }
        }
    }

}

impl AnchorSnapshot {
    pub(in crate::live::history) fn one(dense: bool, points: StateShare<CheckpointBank>, start: usize, len: usize) -> Self {
        debug_assert!(start + len <= ANCHOR_CHUNK_POINTS && len > 0);
        Self::Bank { points, start: start as u8, len: len as u8, dense }
    }

    pub(in crate::live::history) fn from_store(mut store: AnchorStore, budget: &mut MemoryBudget) -> Result<Self> {
        if store.chunks.len() == 1 {
            let chunk = store.chunks.pop().expect("one chunk");
            Ok(Self::one(store.grid.is_some(), chunk.points, chunk.start, store.len))
        } else {
            let resident = store.index().retained_bytes(budget)? - store.descriptor_bytes();
            store.freeze_in(resident, budget)
        }
    }

    pub(in crate::live::history) fn len(&self) -> usize {
        match self { Self::Bank { len, .. } => usize::from(*len), Self::Many(store) => store.get().len }
    }

    pub(super) fn same_range(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Many(a), Self::Many(b)) => a.identity() == b.identity(),
            (Self::Bank { points: a, start, len, .. }, Self::Bank { points: b, start: other_start, len: other_len, .. }) => {
                a.identity() == b.identity() && start == other_start && len == other_len
            }
            _ => false,
        }
    }
    pub(in crate::live::history) fn position(&self, slot: usize) -> usize {
        match self {
            Self::Bank { points, start, dense: true, .. } => {
                points.get().point(usize::from(*start)).at + slot * ANCHOR_SPACING
            }
            Self::Bank { points, start, .. } => points.get().point(usize::from(*start) + slot).at,
            Self::Many(store) => store.get().position(slot),
        }
    }
    pub(in crate::live::history) fn before(&self, at: usize) -> usize {
        match self {
            Self::Bank { points, start, len, dense: true } => at
                .saturating_sub(points.get().point(usize::from(*start)).at)
                .div_ceil(ANCHOR_SPACING).min(usize::from(*len)),
            Self::Bank { points, start, len, .. } => bank_range(points.get(), *start, *len)
                .partition_point(|point| point.at < at),
            Self::Many(store) => store.get().before(at),
        }
    }
    pub(in crate::live::history) fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        if let Self::Many(store) = self { return store.get().index().nearest(at); }
        let after = if at == usize::MAX { self.len() } else { self.before(at + 1) };
        let slot = after.checked_sub(1)?;
        let Self::Bank { points, start, .. } = self else { unreachable!() };
        Some(CheckpointRef { points: points.clone(), slot: *start + slot as u8, cached_position: self.position(slot), forked: false })
    }
    pub(in crate::live::history) fn bounded(&self, first: usize, upto: usize, budget: &mut MemoryBudget) -> Result<Option<Self>> {
        if let Self::Many(store) = self {
            let store = store.get();
            return if first <= store.position(0) && upto > store.position(store.len - 1) {
                Ok(Some(self.clone()))
            } else { store.index().range(first, upto, budget) };
        }
        let start = self.before(first);
        let end = self.before(upto).max(start);
        if start == end { return Ok(None); }
        let Self::Bank { points, start: base, dense, .. } = self else { unreachable!() };
        Ok(Some(Self::one(*dense, points.clone(), usize::from(*base) + start, end - start)))
    }
    pub(in crate::live::history) fn into_store(self, budget: &mut MemoryBudget) -> Result<AnchorStore> {
        match self {
            Self::Many(store) => match store.try_unwrap() {
                Ok(store) => Ok(store),
                Err(store) => store.get().copy_directory(0, 0, budget),
            },
            Self::Bank { points, start, len, dense } => {
                let first = points.get().point(usize::from(start)).at;
                let len = usize::from(len);
                let grid = dense.then_some(first);
                let chunks = ChunkDirectory::Inline(Some(AnchorChunk { points, start: usize::from(start), end: len }));
                Ok(AnchorStore { grid, len, stride: 0, chunks })
            }
        }
    }
}

impl AnchorIndex<'_> {
    pub(in crate::live::history) fn visit_allocations(&self, memory: &mut CheckpointMemory<'_>) {
        memory.resident(self.chunk_capacity as u128 * size_of::<AnchorChunk>() as u128);
        for chunk in self.chunks {
            memory.bank(&chunk.points);
        }
    }

    pub(in crate::live::history) fn retained_bytes(&self, budget: &MemoryBudget) -> Result<u128> {
        let mut memory = CheckpointMemory::new(budget, None);
        let mut end = 0;
        // Complete banks in an ordered directory cannot repeat a checkpoint
        // binding. Clipped banks can retain proofs outside their visible range.
        memory.distinct_proofs = self.chunks.iter().all(|chunk| {
            let width = chunk.end - end;
            end = chunk.end;
            chunk.start == 0 && width == chunk.points.get().slice().len()
        });
        self.visit_allocations(&mut memory);
        memory.total()
    }

    pub(in crate::live::history) fn locate(&self, slot: usize) -> (&AnchorChunk, usize) {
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
    pub(in crate::live::history) fn position(&self, slot: usize) -> usize {
        if let Some(first) = self.grid { return first + slot * ANCHOR_SPACING; }
        self.sparse_position(slot)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::live::history) fn sparse_position(&self, slot: usize) -> usize {
        let (chunk, slot) = self.locate(slot);
        chunk.points.get().point(slot).at
    }

    #[inline]
    pub(in crate::live::history) fn selected(&self, slot: usize) -> CheckpointRef {
        let (chunk, local) = self.locate(slot);
        CheckpointRef { points: chunk.points.clone(), slot: local as u8, cached_position: self.position(slot), forked: false }
    }

    pub(in crate::live::history) fn before(&self, at: usize) -> usize {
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

    pub(in crate::live::history) fn range(&self, first: usize, upto: usize, budget: &mut MemoryBudget) -> Result<Option<AnchorSnapshot>> {
        let start = self.before(first);
        let end = self.before(upto).max(start);
        if start == end { return Ok(None); }
        self.range_slots(start, end, budget).map(Some)
    }

    pub(in crate::live::history) fn range_slots(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<AnchorSnapshot> {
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
        let resident = self.retained_bytes(budget)?;
        let mut plan = MaterializationPlan::new("selected anchor directory", count);
        let existing = plan.push(
            BufferKind::Overhead { bytes: resident }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let directory = plan.push(
            BufferKind::RawWords { count, elem_bytes: size_of::<AnchorChunk>() },
            SharingMode::Owned, Lifetime::Transient { stage: 0 },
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
            grid: self.grid.map(|first| first + start * ANCHOR_SPACING), chunks: ChunkDirectory::Heap(chunks), len: end - start,
            stride: if self.stride != 0 && start.is_multiple_of(self.stride as usize) { self.stride } else { 0 },
        };
        admitted.finish();
        let snapshot = store.freeze_in(resident, &mut scope)?;
        scope.commit();
        Ok(snapshot)
    }

    pub(in crate::live::history) fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        let after = if at == usize::MAX { self.len } else { self.before(at + 1) };
        after.checked_sub(1).map(|slot| self.selected(slot))
    }
}
