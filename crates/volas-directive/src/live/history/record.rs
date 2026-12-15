//! Live checkpoint validation and publication.

use super::*;

/// Coordinate order shared by sealing, serialization and proof validation.
fn checkpoint_coordinates<'a>(
    positions: &'a [usize], stages: &'a [StageHistory],
) -> impl Iterator<Item = usize> + 'a {
    positions.iter().chain(stages.iter().flat_map(|stage| &stage.positions)).copied()
}

impl Checkpoint {
    pub(crate) fn observation_coordinates<'a>(
        positions: &'a [usize], stages: &'a [StageHistory],
    ) -> impl Iterator<Item = usize> + 'a {
        checkpoint_coordinates(positions, stages)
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
        Self { at: binding.covered.end - 1, binding, state: Some(state), raw_rows: 0, raw: Box::default(), observations: None }
    }

    /// Lead rows before `self.at + 1` that a stateful checkpoint requires retained in the lead.
    pub(in crate::live) fn lead_rows_required(&self, node: &crate::types::Ast) -> Result<usize> {
        if self.state.is_none() {
            return Ok(0);
        }
        Ok(crate::replay::checkpoint_raw_start(node, self)?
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
        Ok(Self {
            at: binding.covered.end - 1,
            binding: proof::Proof::new_in(binding, budget)?,
            state: None,
            raw_rows,
            raw: raw.into_boxed_slice(),
            observations,
        })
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
                        run.end == checkpoint_coordinates(&history.positions, &history.stages).count()
                    })
                    && history.generations[0].end > 0
                    && history.generations.windows(2).all(|pair| {
                        pair[0].end < pair[1].end && pair[0].token != pair[1].token
                    })
                    && (!raw.is_empty() || !history.stages.is_empty())
                    && history.stages.iter().all(|stage| {
                        let aligned = stage.input.len() == stage.positions.len();
                        let state = stage.positions.is_empty() && stage.input.as_f64().is_some()
                            && stage.input.null_count() == 0;
                        (aligned || state) && stage.input.check_layout().is_ok() && fits(&stage.positions)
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
        std::iter::once(range).chain(checkpoint_coordinates(
            packed.unwrap_or_default(), self.stage_history(),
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
                checkpoint_coordinates(rows, self.stage_history()),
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

    pub(in crate::live) fn raw_copy_bytes(&self) -> u128 {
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

    pub(crate) fn observation_allocated_bytes(&self) -> u128 {
        self.observations.as_ref().map_or(0, |history| {
            let history = history.get();
            Self::OBSERVATION_OWNER_BYTES + history.positions.capacity() as u128 * size_of::<usize>() as u128
                + history.stages.capacity() as u128 * size_of::<StageHistory>() as u128
                + history.generations.capacity() as u128 * size_of::<ObservationGeneration>() as u128
                + history.stages.iter().map(StageHistory::allocated_bytes).sum::<u128>()
        })
    }

    pub(super) fn raw_allocated_bytes(&self) -> u128 {
        let metadata = self.observation_allocated_bytes()
            + self.raw.len() as u128 * size_of::<(String, Column)>() as u128
            + self.raw.iter().map(|(name, _)| name.capacity() as u128).sum::<u128>();
        metadata.saturating_add(volas_core::DataFrame::allocated_storage_bytes_in_budget(
                self.raw.iter().map(|(_, column)| column),
                None,
                &mut MemoryBudget::host_default(),
            ).unwrap_or(u128::MAX))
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
        Ok(Self { at: self.at, binding: self.binding.clone(), state: self.state.clone(), raw_rows: self.raw_rows, raw: raw.into_boxed_slice(), observations: self.observations.clone() })
    }
}

impl LiveFrame {
    #[doc(hidden)]
    pub fn computed_anchors_ref(&self, name: &str) -> Option<AnchorView<'_>> {
        Some(AnchorView(&self.computed.get(name)?.anchors))
    }

    /// Publish anchors on the holder whose reservation covers their buffers.
    #[doc(hidden)]
    pub fn keep_computed_anchors_in(
        &mut self, name: &str, anchors: Vec<Checkpoint>, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name).filter(|_| !anchors.is_empty()) else {
            return Ok(());
        };
        for point in &anchors {
            self.validate_checkpoint(meta, point)?;
            self.check_anchor_endpoint(point)?;
        }
        self.publish_anchor_directory(name, anchors.len(), budget, |owner, workspace, settle| {
            owner.keep_all_with_growth(anchors, workspace, settle)
        })
    }

    /// Publish an admitted checkpoint bank without copying its checkpoint.
    #[doc(hidden)]
    pub fn keep_computed_anchor_ref_in(
        &mut self, name: &str, point: CheckpointRef, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let meta = self.require_computed(name)?;
        self.validate_checkpoint(meta, &point)?;
        self.check_anchor_endpoint(&point)?;
        self.publish_anchor_directory(name, 1, budget, |owner, workspace, settle| {
            owner.keep_ref_after(point, workspace, true, settle)
        })
    }

    fn publish_anchor_directory(
        &mut self, name: &str, count: usize, budget: &mut MemoryBudget,
        publish: impl FnOnce(&Anchors, &mut MemoryBudget, &mut dyn FnMut(u128) -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let role = "live anchor publication";
        let resident = self.checked_retained_bytes(budget)?.saturating_sub(self.budget_owned_state_bytes(budget));
        let owner = &self.computed.get(name).expect("validated anchor column").anchors;
        let uncovered = if self.reservation.is_tracked_by(budget) {
            0
        } else {
            resident.saturating_sub(owner.resident_bytes()?)
        };
        let mut workspace = budget.workspace(role).sub_budget(count, uncovered)?;
        publish(owner, &mut workspace, &mut |growth| {
            let peak = resident.checked_add(growth)
                .ok_or_else(|| volas_core::materialization::capacity_overflow(role))?;
            let stage = self.reservation.stage_growth(budget, count, peak, role)?;
            self.reservation.commit_stage(stage, peak, count, role)
        })?;
        self.reservation.shrink_to(self.retained_bytes().saturating_sub(self.budget_owned_state_bytes(budget)));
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

    #[doc(hidden)]
    pub fn set_computed_checkpoint(
        &mut self,
        name: &str,
        checkpoint: std::result::Result<Checkpoint, Option<VolasError>>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name) else { return Ok(()); };
        let is_raw = checkpoint.as_ref().is_ok_and(Checkpoint::has_raw_rows);
        let checkpoint = match checkpoint {
            Ok(point) => Ok(self.prepare_boundary(meta, point, budget)?),
            Err(error) => Err(error),
        };
        let mut candidate = meta.clone();
        let was_raw = candidate.record_checkpoint(checkpoint)?;
        self.publish_boundary(name, candidate, budget)?;
        self.adjust_raw_checkpoints(was_raw, is_raw);
        Ok(())
    }

    #[doc(hidden)] pub fn computed_history_lost(&self, name: &str) -> Option<&VolasError> {
        self.computed.get(name)?.lost.as_ref()
    }

    #[doc(hidden)]
    pub fn set_computed_pending(
        &mut self,
        name: &str,
        checkpoint: Option<Checkpoint>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name) else { return Ok(()); };
        if checkpoint.is_none() && meta.pending.is_none() {
            return Ok(());
        }
        let pending = checkpoint.map(|point| self.prepare_boundary(meta, point, budget)).transpose()?;
        let mut candidate = meta.clone();
        candidate.pending = pending;
        self.publish_boundary(name, candidate, budget)
    }

    fn prepare_boundary(
        &self, meta: &ComputedMeta, mut point: Checkpoint, budget: &mut MemoryBudget,
    ) -> Result<CheckpointRef> {
        self.validate_checkpoint(meta, &point)?;
        budget.transient(|scope| {
            self.admit_current_in(scope)?;
            let uncovered = point.allocated_bytes().saturating_sub(point.state.as_ref().map_or(0, |words| words.charged_state_bytes(scope)));
            let mut workspace = scope.workspace("computed checkpoint publication").sub_budget(1, uncovered)?;
            if let Some(words) = &mut point.state {
                words.own_shared_credit_in(&mut workspace)?;
            }
            CheckpointRef::admit_staged(point, &mut workspace)
        })
    }

    fn publish_boundary(&mut self, name: &str, mut candidate: ComputedMeta, budget: &mut MemoryBudget) -> Result<()> {
        let current = self.require_computed(name)?;
        let target = self.checked_retained_bytes(budget)?.saturating_sub(current.retained_bytes());
        let other_credits = self.budget_owned_state_bytes(budget).saturating_sub(current.charged_state_bytes(budget));
        let endpoints = current.charged_state_bytes(budget).saturating_sub(current.checkpoint_bytes(Some(budget)));
        let coexisting_credits = other_credits + endpoints + current.checkpoint_bytes_with(Some(&candidate), Some(budget));
        let peak = target.saturating_add(current.retained_with(&candidate)).saturating_sub(coexisting_credits);
        let after = target.saturating_add(candidate.retained_bytes())
            .saturating_sub(other_credits + candidate.charged_state_bytes(budget));
        let count = self.height();
        let role = "computed checkpoint publication";
        let stage = self.reservation.stage_growth(budget, count, peak.max(after), role)?;
        self.reservation.commit_stage(stage, after, count, role)?;
        for point in candidate.checkpoint.iter_mut().chain(candidate.pending.iter_mut()) {
            point.settle_boundary_credit(&mut self.reservation);
        }
        *self.computed.get_mut(name).expect("validated computed column") = candidate;
        Ok(())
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

    #[doc(hidden)] pub fn take_computed_pending_in(
        &mut self,
        name: &str,
        at: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Checkpoint>> {
        let end = self.origin + self.frame.height();
        if !self.has_computed_pending(name, at) { return Ok(None); }
        let meta = self.computed.get_mut(name).expect("tracked column");
        let Some(point) = meta.pending.as_ref().filter(|point| point.position() == at) else { return Ok(None); };
        let closed = (point.binding().covered.end < end && point.binding().phase != CheckpointPhase::Closed)
            .then(|| point.rebind_phase_in(CheckpointPhase::Closed, budget)).transpose()?;
        let point = meta.pending.take().expect("validated pending checkpoint");
        match point.take_owned_in(budget) {
            Ok(mut point) => {
                if let Some(closed) = closed { point.binding = closed; }
                Ok(Some(point))
            }
            Err((error, point)) => {
                meta.pending = Some(point);
                Err(error)
            }
        }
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
