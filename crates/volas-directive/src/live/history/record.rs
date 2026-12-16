//! Live checkpoint validation and publication.

use super::*;

impl Checkpoint {
    /// Raw prefix start needed by a checkpoint's carried state, if any.
    pub(crate) fn raw_start_required(&self, node: &crate::Ast) -> volas_core::Result<Option<usize>> {
        let Some(words) = self.state.as_deref() else {
            return Ok(None);
        };
        let binding = self.binding();
        let start = crate::exec_resume::required_raw_from(node, binding.options, words)?;
        Ok(start.filter(|&start| start != binding.covered.end))
    }

    /// Coordinate order shared by sealing, serialization and proof validation.
    #[doc(hidden)]
    pub fn observation_coordinates<'a>(
        positions: &'a [usize],
        stages: impl Iterator<Item = &'a [usize]> + Clone + 'a,
    ) -> impl Iterator<Item = usize> + Clone + 'a
    {
        positions.iter().copied().chain(stages.flatten().copied())
    }

    pub(crate) fn binding_storage_for_batch(count: usize) -> u128 {
        proof::ProofBatch::new(count).allocated_bytes()
    }

    pub(crate) fn binding_storage_for_points(points: &[Self]) -> u128 {
        points.iter().map(|point| point.binding.allocated_bytes()).sum()
    }

    pub(crate) fn with_state_batch_in(
        mut points: Vec<Self>,
        count: usize,
        records: impl IntoIterator<Item = Result<(CheckpointBinding, StateWords)>>,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<Self>> {
        if !points.is_empty() || points.capacity() < count {
            return Err(VolasError::Value("checkpoint batch output must be empty and preallocated".into()));
        }
        let mut records = records.into_iter();
        proof::ProofBatch::new(count).publish_in(|| {
            let (binding, state) = records.next()
                .ok_or_else(|| {
                    VolasError::Value("checkpoint batch count does not match its records".into())
                })??;
            Self::check_state_extent(&binding)?;
            Ok((binding, state))
        }, |binding, state| points.push(Self::state_record(binding, state)), budget)?;
        if records.next().is_some() {
            return Err(VolasError::Value("checkpoint batch count does not match its records".into()));
        }
        Ok(points)
    }

    #[doc(hidden)]
    pub fn with_state_in(
        binding: CheckpointBinding,
        state: StateWords,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::check_state_extent(&binding)?;
        Ok(Self::state_record(proof::Proof::new_in(binding, budget)?, state))
    }

    fn check_state_extent(binding: &CheckpointBinding) -> Result<()> {
        if !binding.valid_extent() {
            return Err(VolasError::Value("invalid checkpoint extent".into()));
        }
        Ok(())
    }

    fn state_record(binding: proof::Proof, state: StateWords) -> Self {
        Self { at: binding.covered.end - 1, binding, state: Some(state), raw_rows: 0, raw: Box::default(), observations: None, raw_storage_bytes: 0 }
    }

    /// Lead rows before `self.at + 1` that a stateful checkpoint requires retained in the lead.
    pub(in crate::live) fn lead_rows_required(&self, node: &crate::types::Ast) -> Result<usize> {
        if self.state.is_none() {
            return Ok(0);
        }
        Ok(self.raw_start_required(node)?
            .map_or(0, |s| (self.at + 1).saturating_sub(s)))
    }

    #[doc(hidden)]
    pub fn with_raw_in(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::raw_record(binding, raw, None, budget)
    }

    #[doc(hidden)]
    pub fn with_window_history_in(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        positions: Vec<usize>,
        stages: Vec<StageHistory>,
        generations: Vec<ObservationGeneration>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut scope = budget.scope();
        scope.charge_persistent(positions.len(), Self::OBSERVATION_OWNER_BYTES, "checkpoint window history")?;
        let history = StateShare::try_new(WindowHistory { positions, stages, generations }, None, "checkpoint window history")?;
        Self::raw_record(binding, raw, Some(history), &mut scope)
    }

    #[doc(hidden)]
    pub fn stage_history(&self) -> &[StageHistory] {
        self.observations.as_ref().map_or(&[], |history| history.get().stages.as_slice())
    }

    const OBSERVATION_OWNER_BYTES: u128 = share_bytes::<WindowHistory>() as u128;

    /// Absolute coordinates of a packed observation window.
    #[doc(hidden)]
    pub fn observation_positions(&self) -> Option<&[usize]> {
        self.observations.as_ref().map(|history| history.get().positions.as_slice())
    }

    #[doc(hidden)]
    pub fn observation_generations(&self) -> &[ObservationGeneration] {
        self.observations.as_ref().map_or(&[], |history| history.get().generations.as_slice())
    }

    fn raw_record(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        observations: Option<StateShare<WindowHistory>>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let raw_rows = observations.as_ref().map_or(binding.covered.len(), |rows| rows.get().positions.len());
        if !Self::valid_raw_layout(&binding, &raw, observations.as_ref()) {
            return Err(VolasError::Value("raw checkpoint rows do not match its extent".into()));
        }
        for (i, (name, column)) in raw.iter().enumerate() {
            if raw[..i].iter().any(|(other, _)| name == other) {
                return Err(VolasError::Value(format!("duplicate raw checkpoint column \"{name}\"")));
            }
            column.check_layout()?;
        }
        let mut raw = raw;
        if raw.len() != raw.capacity() {
            let prior = raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
            let mut exact = budget.workspace("raw checkpoint columns").alloc_vec(raw.len(), prior)?;
            exact.append(&mut raw);
            raw = exact;
        }
        let raw_storage_bytes = Self::measure_raw_storage(&raw, observations.as_ref(), budget)?;
        Ok(Self {
            at: binding.covered.end - 1,
            binding: proof::Proof::new_in(binding, budget)?,
            state: None,
            raw_rows,
            raw: raw.into_boxed_slice(),
            observations,
            raw_storage_bytes,
        })
    }

    fn measure_raw_storage(
        raw: &[(String, Column)],
        observations: Option<&StateShare<WindowHistory>>,
        budget: &mut MemoryBudget,
    ) -> Result<u64> {
        let leaves = raw.iter().map(|(_, column)| column);
        let stages = observations.into_iter().flat_map(|history| history.get().stages.iter().map(StageHistory::input));
        let bytes = volas_core::DataFrame::allocated_storage_bytes_in_budget(leaves.chain(stages), None, budget)?;
        u64::try_from(bytes).map_err(|_| volas_core::materialization::capacity_overflow("raw checkpoint storage"))
    }

    /// Reprice a detached record before adopting it from a public continuation.
    pub(in crate::live) fn measure_detached_storage_in(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        self.raw_storage_bytes = Self::measure_raw_storage(&self.raw, self.observations.as_ref(), budget)?;
        Ok(())
    }

    pub fn binding(&self) -> &CheckpointBinding { &self.binding }

    pub(super) fn rebind_phase_in(&self, phase: CheckpointPhase, budget: &mut MemoryBudget) -> Result<proof::Proof> {
        if self.binding.phase == phase {
            return Ok(self.binding.clone());
        }
        proof::Proof::new_in(CheckpointBinding { phase, ..self.binding().clone() }, budget)
    }

    pub(in crate::live) fn set_phase_in(&mut self, phase: CheckpointPhase, budget: &mut MemoryBudget) -> Result<()> {
        self.binding = self.rebind_phase_in(phase, budget)?;
        Ok(())
    }

    pub(crate) fn valid_record(&self) -> bool {
        self.binding.valid_extent()
            && self.at.checked_add(1) == Some(self.binding.covered.end)
            && if self.state.is_some() {
                self.raw_rows == 0 && self.raw.is_empty() && self.observations.is_none()
            } else {
                self.raw_rows == self.observation_positions()
                    .map_or(self.binding.covered.len(), <[usize]>::len)
                    && Self::valid_raw_layout(&self.binding, &self.raw, self.observations.as_ref())
                    && self.raw.iter().enumerate().all(|(i, (name, col))| {
                        col.check_layout().is_ok() && self.raw[..i].iter().all(|(other, _)| name != other)
                    })
            }
    }

    fn valid_raw_layout(
        binding: &CheckpointBinding,
        raw: &[(String, Column)],
        observations: Option<&StateShare<WindowHistory>>,
    ) -> bool {
        let raw_rows = observations.map_or(binding.covered.len(), |owner| owner.get().positions.len());
        binding.valid_extent()
            && raw.iter().all(|(_, column)| column.len() == raw_rows)
            && observations.is_none_or(|owner| {
                let history = owner.get();
                let fits = |rows: &[usize]| {
                    rows.first().is_none_or(|&row| binding.covered.contains(&row))
                        && rows.last().is_none_or(|&row| binding.covered.contains(&row))
                        && rows.windows(2).all(|pair| pair[0] < pair[1])
                };
                history.positions.first().is_some_and(|&row| {
                    row == binding.history_start || !history.stages.is_empty() && row >= binding.history_start
                }) && fits(&history.positions)
                    && history.generations.last().is_some_and(|run| {
                        run.end == Self::observation_coordinates(&history.positions, history.stages.iter().map(StageHistory::positions)).count()
                    })
                    && history.generations[0].end > 0
                    && history.generations.windows(2).all(|pair| {
                        pair[0].end < pair[1].end && pair[0].token != pair[1].token
                    })
                    && (!raw.is_empty() || !history.stages.is_empty())
                    && history.stages.iter().all(|stage| {
                        let valid = match stage {
                            StageHistory::Input { positions, column } => {
                                column.len() == positions.len() && fits(positions)
                            }
                            StageHistory::State(column) => column.as_f64().is_some() && column.null_count() == 0,
                        };
                        valid && stage.input().check_layout().is_ok()
                    })
            })
    }

    /// Physical coordinates whose source proofs keep this record usable.
    /// The endpoint identifies its generation, even if it was omitted.
    pub(in crate::live) fn source_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let packed = self.observation_positions();
        let range = if self.state.is_none() && packed.is_none() {
            self.binding.covered.clone()
        } else {
            self.at..self.binding.covered.end
        };
        std::iter::once(range).chain(Self::observation_coordinates(
            packed.unwrap_or_default(), self.stage_history().iter().map(StageHistory::positions),
        ).map(|row| row..row.saturating_add(1)))
    }

    pub(in crate::live) fn source_matches(
        &self,
        covers: impl FnMut(Range<usize>) -> bool,
        generation_at: impl FnMut(usize) -> Option<SourceGeneration>,
    ) -> bool {
        match self.observation_positions() {
            Some(rows) => ObservationGeneration::matches(
                self.observation_generations(),
                Self::observation_coordinates(rows, self.stage_history().iter().map(StageHistory::positions)),
                generation_at,
            ),
            None => self.source_ranges().all(covers),
        }
    }

    #[inline]
    pub fn has_raw_rows(&self) -> bool {
        #[cfg(test)]
        RAW_CHECKPOINT_CHECKS.with(|checks| checks.set(checks.get() + 1));
        self.raw_rows > 0
    }

    pub fn raw_span(&self) -> Option<(usize, usize)> {
        if self.state.is_some() || self.raw_rows == 0 {
            return None;
        }
        let end = self.at.checked_add(1)?;
        let start = self.binding.history_start;
        (self.binding.valid_extent() && self.binding.covered == (start..end)).then_some((start, end))
    }

    #[inline]
    pub fn unbacked_raw_bytes(raw_rows: usize) -> u128 {
        (raw_rows as u128).saturating_mul(std::mem::size_of::<f64>() as u128)
    }

    pub(super) fn words(&self) -> usize {
        self.raw.iter().fold(self.state.as_ref().map_or(0, |state| state.len()),
            |words, (_, column)| words.saturating_add(column.len()))
    }

    pub(crate) fn raw_copy_bytes(&self) -> u128 {
        self.raw.len() as u128 * size_of::<(String, Column)>() as u128
            + self.raw.iter().map(|(name, _)| name.len() as u128).sum::<u128>()
    }

    pub(crate) fn rebind_raw_in(
        &self,
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::raw_record(binding, raw, self.observations.clone(), budget)
    }

    /// Additional physical storage when a rebound record overlaps its original.
    /// Rebinding shares the typed words and packed stage history.
    pub(crate) fn rebound_bytes_in(&self, original: &Self, budget: &mut MemoryBudget) -> Result<u128> {
        let columns = || original.raw.iter().map(|(_, column)| column);
        let held = volas_core::DataFrame::allocated_storage_bytes_in_budget(columns(), None, budget)?;
        let both = volas_core::DataFrame::allocated_storage_bytes_in_budget(
            columns().chain(self.raw.iter().map(|(_, column)| column)), None, budget,
        )?;
        let proof = if std::ptr::eq(self.binding(), original.binding()) { 0 } else { self.binding.allocated_bytes() };
        Ok(self.raw_copy_bytes() + proof + both - held)
    }

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.binding.allocated_bytes() + self.state.as_ref().map_or(0, StateWords::allocated_bytes)
            + self.raw_allocated_bytes()
    }

    fn observation_metadata_bytes(&self) -> u128 {
        self.observations.as_ref().map_or(0, |history| {
            let history = history.get();
            Self::OBSERVATION_OWNER_BYTES + history.positions.capacity() as u128 * size_of::<usize>() as u128
                + history.stages.capacity() as u128 * size_of::<StageHistory>() as u128
                + history.generations.capacity() as u128 * size_of::<ObservationGeneration>() as u128
                + history.stages.iter().map(StageHistory::coordinate_bytes).sum::<u128>()
        })
    }

    pub(super) fn raw_allocated_bytes(&self) -> u128 {
        self.staged_raw_bytes()
            + self.raw.len() as u128 * size_of::<(String, Column)>() as u128
            + self.raw.iter().map(|(name, _)| name.capacity() as u128).sum::<u128>()
    }

    pub(crate) fn staged_raw_bytes(&self) -> u128 {
        self.observation_metadata_bytes() + u128::from(self.raw_storage_bytes)
    }

    #[doc(hidden)]
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        if self.raw.is_empty() {
            return Ok(self.clone());
        }
        let mut workspace = StateWorkspace::admit("raw checkpoint metadata", 0, self.raw_copy_bytes(), budget)?;
        self.copy_in(&mut workspace)
    }

    pub(in crate::live) fn copy_in(&self, workspace: &mut StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(self.raw.len(), self.raw_copy_bytes())?;
        self.copy_reserved(&mut reservation)
    }

    pub(super) fn copy_reserved(&self, reservation: &mut StateReservation<'_>) -> Result<Self> {
        let mut raw = reservation.alloc_vec(self.raw.len())?;
        for (source, column) in &self.raw {
            let mut name = reservation.alloc_vec(source.len())?;
            name.extend_from_slice(source.as_bytes());
            raw.push((String::from_utf8(name).expect("copied a UTF-8 name"), column.clone()));
        }
        Ok(Self { at: self.at, binding: self.binding.clone(), state: self.state.clone(), raw_rows: self.raw_rows, raw: raw.into_boxed_slice(), observations: self.observations.clone(), raw_storage_bytes: self.raw_storage_bytes })
    }
}

impl LiveFrame {
    #[doc(hidden)]
    pub fn computed_anchors_ref(&self, name: &str) -> Option<AnchorView<'_>> {
        Some(AnchorView(&self.computed.get(name)?.anchors))
    }

    /// Publish a manually assembled bank for holder and allocation fixtures.
    #[cfg(test)]
    pub(crate) fn publish_anchor_batch_for_fixture(
        &mut self, name: &str, anchors: Vec<Checkpoint>, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name).filter(|_| !anchors.is_empty()) else {
            return Ok(());
        };
        for point in &anchors {
            self.validate_checkpoint(meta, point)?;
            self.check_anchor_endpoint(point)?;
        }
        self.publish_anchor_directory(name, anchors.len(), anchors.len(), budget, |owner, workspace, settle| {
            owner.keep_all_with_growth(anchors, workspace, settle)
        })
    }

    /// Exercise publication of an admitted bank without copying its checkpoint.
    #[cfg(test)]
    pub(crate) fn publish_anchor_ref_for_fixture(
        &mut self, name: &str, point: CheckpointRef, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let meta = self.require_computed(name)?;
        self.validate_checkpoint(meta, &point)?;
        self.check_anchor_endpoint(&point)?;
        let points = point.points.get().slice().len();
        self.publish_anchor_directory(name, 1, points, budget, |owner, workspace, settle| {
            owner.keep_ref_after(point, workspace, true, settle)
        })
    }

    #[cfg(test)]
    fn publish_anchor_directory(
        &mut self, name: &str, count: usize, incoming_points: usize, budget: &mut MemoryBudget,
        publish: impl FnOnce(&Anchors, &mut MemoryBudget, &mut dyn FnMut(u128) -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let role = "live anchor publication";
        let storage = self.storage_bytes_in(budget)?;
        let resident = Self::retained_from_storage(storage, self.lead.as_ref(), &self.source, &self.computed, budget)?
            .saturating_sub(self.budget_owned_state_bytes(budget)?);
        let meta = self.computed.get(name).expect("validated anchor column");
        let owner = &meta.anchors;
        let uncovered = if self.reservation.is_tracked_by(budget) {
            0
        } else {
            resident.saturating_sub(owner.resident_bytes(budget)?)
        };
        let before_credited = meta.checkpoint_bytes(budget, true)?;
        let census_budget = budget.workspace(role).sub_budget(count, uncovered)?;
        let mut census = CheckpointMemory::new(&census_budget, None);
        meta.visit_checkpoints(&mut census, |_| true);
        let before = census.total()?;
        // Each incoming record can introduce a bank, proof, and word owner.
        // The active directory can add its memo and one shared store.
        let additional = incoming_points.checked_add(2)
            .ok_or_else(|| volas_core::materialization::capacity_overflow(role))?;
        census.prepare_growth(additional)?;
        let scratch = census.allocation_bytes();
        let mut workspace = census_budget.workspace(role).sub_budget(count, scratch)?;
        let mut published = false;
        publish(owner, &mut workspace, &mut |growth| {
            let peak = resident.checked_add(growth)
                .and_then(|bytes| bytes.checked_add(scratch))
                .ok_or_else(|| volas_core::materialization::capacity_overflow(role))?;
            let stage = self.reservation.stage_growth(budget, count, peak, role)?;
            self.reservation.commit_stage(stage, peak, count, role)?;
            published = true;
            Ok(())
        })?;
        if published {
            meta.visit_checkpoints(&mut census, |_| true);
            let after = census.total().expect("preallocated anchor census");
            let mut credited = census.reuse(budget, Some(budget));
            meta.visit_checkpoints(&mut credited, |_| true);
            let after_credited = credited.total().expect("preallocated anchor credit census");
            drop(credited);
            let unrelated = resident.saturating_add(before_credited).saturating_sub(before);
            self.reservation.shrink_to(unrelated.saturating_add(after).saturating_sub(after_credited));
        }
        Ok(())
    }

    pub(in crate::live) fn check_anchor_endpoint(&self, point: &Checkpoint) -> Result<()> {
        let height = self.frame.height();
        if height > 0 && point.binding().covered.end == self.origin + height {
            return Err(VolasError::Value("an anchor requires a closed row".into()));
        }
        Ok(())
    }

    #[doc(hidden)] pub fn computed_checkpoint(&self, name: &str) -> Option<&Checkpoint> {
        self.computed_checkpoint_ref(name).map(std::ops::Deref::deref)
    }

    pub(crate) fn computed_checkpoint_ref(&self, name: &str) -> Option<&CheckpointRef> {
        let meta = self.computed.get(name)?;
        let point = meta.checkpoint.as_ref()?;
        self.validate_checkpoint_lineage(meta, point).ok().map(|()| point)
    }

    #[doc(hidden)] pub fn computed_history_lost(&self, name: &str) -> Option<&VolasError> {
        self.computed.get(name)?.lost.as_ref()
    }

    pub(in crate::live) fn install_computed_anchors(&mut self, name: &str, anchors: Anchors) {
        if let Some(meta) = self.computed.get_mut(name) {
            meta.anchors = anchors;
            meta.forked_anchors = false;
        }
    }

    pub(in crate::live) fn update_computed_anchors_with<T>(
        &mut self,
        name: &str,
        anchors: Vec<Checkpoint>,
        resident: u128,
        restarts: bool,
        budget: &mut MemoryBudget,
        commit: impl FnOnce(&mut Self, u128, &mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        if anchors.is_empty() { return commit(self, 0, budget); }
        let mut anchor_budget = budget
            .workspace("anchor checkpoints")
            .sub_budget(anchors.len(), resident)?;
        if restarts {
            let fresh = Anchors::default();
            let out = fresh.keep_all_after(anchors, &mut anchor_budget, true, |anchor_bytes| {
                commit(self, anchor_bytes, budget)
            })?;
            self.install_computed_anchors(name, fresh);
            return Ok(out);
        }
        let owner = self.require_computed(name)?.anchors.try_share_in(&mut anchor_budget)?;
        let out = owner.keep_all_after(anchors, &mut anchor_budget, true, |anchor_bytes| {
            commit(self, anchor_bytes, budget)
        })?;
        self.computed.get_mut(name).expect("published column").anchors = owner;
        Ok(out)
    }

    #[doc(hidden)] pub fn has_computed_pending(&self, name: &str, at: usize) -> bool {
        self.computed.get(name).and_then(|meta| meta.pending.as_ref())
            .is_some_and(|point| point.position() == at)
    }

    pub(crate) fn computed_pending_checkpoint(&self, name: &str, at: usize) -> Option<&Checkpoint> {
        let meta = self.computed.get(name)?;
        let point = meta.pending.as_ref().filter(|point| point.position() == at)?;
        self.validate_checkpoint(meta, point).ok()?;
        Some(point)
    }
}
