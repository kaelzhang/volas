use super::*;

impl Anchors {
    /// Publish a sorted pass in bounded banks.
    #[doc(hidden)]
    pub fn keep_all_in(&self, checkpoints: Vec<Checkpoint>, budget: &mut MemoryBudget) -> Result<()> { self.keep_all_after_in(checkpoints, budget, false, false, |_, _| Ok(())) }
    /// Publish an already admitted anchor, retaining its bank.
    #[doc(hidden)]
    pub fn keep_ref_in(&self, point: CheckpointRef, budget: &mut MemoryBudget) -> Result<()> {
        self.keep_ref_after(point, budget, false, |_| Ok(()))
    }

    pub(in crate::live::history) fn keep_ref_after(
        &self, point: CheckpointRef, budget: &mut MemoryBudget, track_live: bool,
        commit: impl FnOnce(u128) -> Result<()>,
    ) -> Result<()> {
        if self.frozen_contains(point.position()) {
            return Ok(());
        }
        let incoming = AnchorStore::from_reference(point);
        let mut memory = CheckpointMemory::new(Some(budget));
        incoming.index().visit_allocations(&mut memory);
        let uncredited = incoming.index().retained_bytes()?.saturating_sub(memory.total()?);
        let owner = if self.held.get().is_none() { StateShare::<StateLock<Publication>>::cold_allocation_layout().size() as u128 } else { 0 };
        budget.check_transient(1, uncredited + owner, "anchor publication")?;
        self.publish_after(budget, true, track_live, |_, _| Ok(incoming), |_, growth| commit(growth))
    }

    pub(crate) fn keep_staged_in(&self, checkpoints: Vec<Checkpoint>, budget: &mut MemoryBudget) -> Result<()> { self.keep_all_after_in(checkpoints, budget, false, true, |_, _| Ok(())) }
    pub(in crate::live) fn keep_all_after<T>(
        &self, incoming: Vec<Checkpoint>, budget: &mut MemoryBudget, track_live: bool,
        commit: impl FnOnce(u128) -> Result<T>,
    ) -> Result<T> {
        self.keep_all_after_in(incoming, budget, track_live, false, |peak, _| commit(peak))
    }

    pub(in crate::live::history) fn keep_all_with_growth(
        &self, points: Vec<Checkpoint>, budget: &mut MemoryBudget,
        commit: impl FnOnce(u128) -> Result<()>,
    ) -> Result<()> {
        self.keep_all_after_in(points, budget, true, false, |_, growth| commit(growth))
    }

    fn keep_all_after_in<T>(
        &self, mut incoming: Vec<Checkpoint>, budget: &mut MemoryBudget, track_live: bool, staged: bool,
        commit: impl FnOnce(u128, u128) -> Result<T>,
    ) -> Result<T> {
        if incoming.is_empty() { return commit(0, 0); }
        if !incoming.windows(2).all(|pair| pair[0].at <= pair[1].at) {
            let payload = if staged { 0 } else { points_resident(incoming.iter(), false)? };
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
            if incoming.is_empty() { return commit(0, 0); }
        }
        let single = incoming.len() == 1;
        self.publish_after(budget, single, track_live, |current, budget| {
            AnchorStore::from_points_in(incoming, current.index().retained_bytes()?, staged, budget)
        }, commit)
    }

    fn publish_after<T>(
        &self, budget: &mut MemoryBudget, single: bool, track_live: bool,
        prepare: impl FnOnce(&AnchorStore, &mut MemoryBudget) -> Result<AnchorStore>,
        commit: impl FnOnce(u128, u128) -> Result<T>,
    ) -> Result<T> {
        let _first_publication = self.held.get().is_none()
            .then(|| self.initialize.lock());
        let mut memo = self.memo(budget)?;
        let memo_growth = if self.held.get().is_none() { StateShare::<StateLock<Publication>>::cold_allocation_layout().size() as u128 } else { 0 };
        let mut locked;
        let held = if single && self.held.get().is_none() {
            memo.get_mut().expect("new memo").get_mut()
        } else {
            locked = memo.get().lock();
            &mut *locked
        };
        let current = held.read();
        let prior_bytes = if track_live { current.index().retained_bytes()? } else { 0 };
        let finish = |peak: u128| commit(peak, peak.saturating_sub(prior_bytes) + memo_growth);
        let incoming = prepare(current, budget)?;
        if current.len == 0 || current.position(current.len - 1) < incoming.position(0) {
            let result = if current.len == 0 && incoming.chunks.len() > 1 {
                let bytes = incoming.index().retained_bytes()? + share_bytes::<AnchorStore>() as u128;
                let owner = incoming.shared_owner(budget)?;
                let result = finish(bytes)?;
                *held = Publication::Shared(owner);
                result
            } else {
                held.update(incoming, budget, |incoming| Ok((incoming.chunks.len(), incoming.index().retained_bytes()?)),
                    |store, incoming, detached, budget| store.extend_after(incoming, budget, track_live, detached, finish))?
            };
            if self.held.get().is_none() { self.held.get_or_init(|| memo.clone()); }
            return Ok(result);
        }
        let count = current.len + incoming.len;
        let resident = current.index().retained_bytes()? + incoming.index().retained_bytes()?;
        let space = anchor_workspace_in("merged anchor directory", count, resident,
            count as u128 * (size_of::<CheckpointRef>() + size_of::<AnchorChunk>()) as u128, budget)?;
        let mut merged = space.alloc_vec(count, 0)?;
        merge_handles(&mut merged, current, &incoming);
        let replacement = AnchorStore::from_handles(merged, &space)?;
        let result = finish(resident + replacement.chunks.heap_capacity() as u128 * size_of::<AnchorChunk>() as u128)?;
        *held = Publication::Open(replacement);
        Ok(result)
    }

    fn frozen_contains(&self, at: usize) -> bool {
        self.frozen.as_ref().is_some_and(|snapshot| {
            let slot = snapshot.before(at);
            slot < snapshot.len() && snapshot.position(slot) == at
        })
    }

}
