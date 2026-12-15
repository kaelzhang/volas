//! Transactional cache publication for [`LiveFrame`].

use std::sync::Arc;

use volas_compute::StateWords;
use volas_core::{Column, DType, MemoryBudget, Result, SeededHashMap, SliceMode, VolasError};
use volas_compute::IndicatorOptions;

use crate::types::Ast;

use super::{
    Anchors, Checkpoint, CheckpointBinding, CheckpointRef, ComputedMeta, LiveFrame, Reach,
    StateBuffer, StaleCause,
};

pub enum CacheStates<'a> {
    Unchanged,
    Endpoints([Option<StateBuffer>; 2]),
    Words([Option<Vec<f64>>; 2]),
    Replay {
        states: [Option<&'a StateWords>; 2],
        pending: Option<&'a Checkpoint>,
    },
}

#[allow(clippy::large_enum_variant)]
pub enum CachePublication<'a> {
    Install {
        values: Column,
        directive: Ast,
        reach: Reach,
        states: [Option<StateBuffer>; 2],
        anchors: Vec<Checkpoint>,
        options: IndicatorOptions,
        binding_key: Arc<str>,
        source_binding: Option<CheckpointBinding>,
    },
    RebindInstall {
        values: Column,
        directive: Ast,
        reach: Reach,
        states: [Option<StateBuffer>; 2],
        anchors: Vec<Checkpoint>,
        options: IndicatorOptions,
        binding_key: Arc<str>,
        source_binding: Option<CheckpointBinding>,
    },
    Rows {
        from: usize,
        tail: &'a Column,
        continues: bool,
        states: CacheStates<'a>,
        anchors: Vec<Checkpoint>,
        pending: Option<Option<CheckpointRef>>,
        source_binding: Option<CheckpointBinding>,
    },
    RebindWindow {
        from: usize,
        tail: &'a Column,
        states: [Option<StateBuffer>; 2],
        source_binding: &'a CheckpointBinding,
    },
    RebindRaw(RawCheckpointRebind<'a>),
    RebindState(RawCheckpointRebind<'a>),
}

pub struct RawCheckpointRebind<'a> {
    pub previous_boundary: &'a CheckpointBinding,
    pub boundary: Checkpoint,
    pub source_binding: &'a CheckpointBinding,
    pub values: Column,
    pub states: [Option<&'a StateWords>; 2],
    pub pending: Option<&'a Checkpoint>,
    pub anchors: Vec<Checkpoint>,
}

impl LiveFrame {
    #[doc(hidden)]
    pub fn publish_computed_in(
        &mut self,
        name: &str,
        publication: CachePublication<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if matches!(&publication, CachePublication::Install { .. } | CachePublication::RebindInstall { .. }) {
            return self.publish_candidate_in(name, publication, budget);
        }
        let (candidate, ()) = self.stage_mutation_in(budget, |candidate, budget| {
            let mut scope = budget.scope();
            let rows = match &publication {
                CachePublication::Rows { from, tail, .. } | CachePublication::RebindWindow { from, tail, .. } => Some((*from, *tail)),
                _ => None,
            };
            if let Some((from, tail)) = rows.filter(|(from, tail)| {
                !tail.is_empty() && tail.dtype() != DType::Utf8
                    && from.checked_add(tail.len()).is_some_and(|end| end <= candidate.height())
            }) {
                let pos = candidate.frame.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
                let output = &candidate.frame.columns()[pos];
                if output.dtype() == tail.dtype() {
                    let growth = output.scatter_growth_bytes(from, tail.has_missing())?;
                    let workspace = scope.workspace("cache tail copy");
                    scope.charge_persistent(tail.len(), growth, "cache tail copy")?;
                    if growth > 0 && output.dtype() != DType::Datetime {
                        candidate.frame.prepare_column_scatter(
                            pos, from, tail.has_missing(), 0, &workspace, "cache tail copy",
                        )?;
                    }
                }
            }
            candidate.publish_candidate_in(name, publication, &mut scope)
        })?;
        self.commit_staged_candidate(candidate, None, budget)
    }

    fn publish_candidate_in(
        &mut self,
        name: &str,
        publication: CachePublication<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let rebind_install = matches!(&publication, CachePublication::RebindInstall { .. });
        match publication {
            CachePublication::Install {
                values,
                directive,
                reach,
                states,
                anchors,
                options,
                binding_key,
                source_binding,
            } | CachePublication::RebindInstall {
                values,
                directive,
                reach,
                states,
                anchors,
                options,
                binding_key,
                source_binding,
            } => {
                let end = self
                    .origin
                    .checked_add(values.len())
                    .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;
                let since = source_binding
                    .as_ref()
                    .map_or(self.origin, |binding| binding.history_start);
                if since > self.origin || values.len() != self.frame.height() {
                    return Err(VolasError::Shape(
                        "computed values do not cover the frame".into(),
                    ));
                }
                self.check_publication_source(
                    source_binding.as_ref(),
                    &binding_key,
                    options,
                    since,
                    end,
                    values.is_empty(),
                )?;
                self.check_publication_records(&directive, &anchors, &binding_key, options, since, end)?;
                Self::check_endpoint_slots(&states, values.len())?;
                if rebind_install {
                    let meta = self.require_computed(name)?;
                    if meta.binding_key == binding_key
                        || meta.directive.as_ref() != &directive
                        || meta.options != options
                        || (meta.reach.history.recursive() && meta.since < self.origin && since != meta.since)
                        || crate::exec_resume::history::key_for(self, &directive)? != binding_key
                    {
                        return Err(VolasError::Value(
                            "computed rebind does not match the target directive and source".into(),
                        ));
                    }
                } else {
                    if self.computed_binding_key(name).is_some_and(|key| key != binding_key.as_ref()) {
                        return Err(VolasError::Value("cache installation requires an explicit rebind".into()));
                    }
                    if self.frame.column_pos(name).is_some_and(|pos| {
                        self.column_replacement_start(
                            pos, name, Some(&values), Some((&binding_key, options)), 0,
                        ).is_some()
                    }) {
                        return Err(VolasError::Value("cache installation would change its source".into()));
                    }
                }

                let (candidate, ()) = self.stage_mutation_in(budget, |frame, budget| {
                    let mut scope = budget.scope();
                    frame.admit_column_input(&values, &mut scope)?;
                    let state_bytes = StateBuffer::resident_bytes([states[0].as_ref(), states[1].as_ref()]);
                    let credit = |slot: usize| states[slot].as_ref().map_or(0, |state| state.charged_state_bytes(&scope));
                    let credited = match (&states[0], &states[1]) {
                        (Some(a), Some(b)) if a.same_allocation(b) => credit(0).max(credit(1)),
                        _ => credit(0) + credit(1),
                    };
                    scope.charge_persistent(values.len(), state_bytes.saturating_sub(credited), "computed endpoint state")?;
                    let endpoint_proofs = frame.endpoint_bindings(&binding_key, options, since, end, &states)?;
                    let bindings = super::state_binding::own_state_proofs_in(endpoint_proofs, &scope)?;
                    if bindings.is_some() {
                        scope.charge_persistent(1, super::state_binding::STATE_PROOF_BYTES, "computed endpoint proofs")?;
                    }
                    let history = Anchors::default();
                    let mut history_budget = scope.workspace("installed anchor directory").sub_budget(anchors.len(), 0)?;
                    history.keep_all_in(anchors, &mut history_budget)?;
                    scope.charge_persistent(values.len(), history.resident_bytes()?, "installed anchor directory")?;
                    if rebind_install {
                        return frame.publish_computed_rebind(name, values, binding_key, since, states, bindings, history);
                    }
                    frame.set_computed_column(name, values, (directive, reach, binding_key, options), &mut scope)?;
                    let meta = frame.computed.get_mut(name).expect("installed computed column");
                    meta.since = since;
                    meta.attach_endpoints(states, bindings);
                    frame.install_computed_anchors(name, history);
                    Ok(())
                })?;
                self.commit_staged_candidate(candidate, None, budget)
            }
            CachePublication::Rows {
                from,
                tail,
                continues,
                states,
                anchors,
                pending,
                source_binding,
            } => {
                let meta = self.require_computed(name)?;
                let height = self.frame.height();
                let end = from
                    .checked_add(tail.len())
                    .filter(|&end| end <= height)
                    .ok_or_else(|| {
                        VolasError::Shape("computed rows are outside the frame".into())
                    })?;
                let end = self.origin + end;
                let restarts = !continues
                    && from == 0
                    && source_binding
                        .as_ref()
                        .is_none_or(|binding| binding.history_start != meta.since);
                let since = if restarts {
                    self.origin
                } else {
                    meta.since
                };
                self.check_publication_source(
                    source_binding.as_ref(),
                    &meta.binding_key,
                    meta.options,
                    since,
                    end,
                    tail.is_empty(),
                )?;
                self.check_publication_records(
                    &meta.directive,
                    &anchors,
                    &meta.binding_key,
                    meta.options,
                    since,
                    end,
                )?;
                if let Some(point) = pending.as_ref().and_then(Option::as_ref) {
                    self.check_publication_point(
                        &meta.directive,
                        point,
                        &meta.binding_key,
                        meta.options,
                        since,
                        end,
                    )?;
                }
                if let CacheStates::Replay {
                    pending: Some(point),
                    ..
                } = &states
                {
                    self.check_publication_point(
                        &meta.directive,
                        point,
                        &meta.binding_key,
                        meta.options,
                        since,
                        end,
                    )?;
                }
                if tail.is_empty() {
                    let new_state = match &states {
                        CacheStates::Unchanged => false,
                        CacheStates::Endpoints(states) => states.iter().any(Option::is_some),
                        CacheStates::Words(words) => words.iter().any(Option::is_some),
                        CacheStates::Replay {
                            states, pending, ..
                        } => states.iter().any(Option::is_some) || pending.is_some(),
                    };
                    if new_state
                        || !anchors.is_empty()
                        || pending.as_ref().is_some_and(Option::is_some)
                    {
                        return Err(VolasError::Value(
                            "an empty computed range cannot publish continuation records".into(),
                        ));
                    }
                    if matches!(pending, Some(None)) {
                        self.computed.get_mut(name).expect("tracked above").pending = None;
                    }
                    return Ok(());
                }
                let restarts_history = restarts && self.require_computed(name)?.since != self.origin;
                self.update_computed_anchors_with(
                    name,
                    anchors,
                    tail.allocated_bytes(),
                    restarts_history,
                    budget,
                    |frame, anchor_bytes, budget| {
                        frame.publish_rows(
                            name,
                            (from, tail, continues, restarts),
                            states,
                            pending,
                            anchor_bytes,
                            budget,
                        )
                    },
                )
            }
            CachePublication::RebindWindow {
                from,
                tail,
                states,
                source_binding,
            } => self.publish_window_rebind(name, (from, tail), states, source_binding, budget),
            CachePublication::RebindRaw(rebind) => self.publish_checkpoint_rebind(name, rebind, false, budget),
            CachePublication::RebindState(rebind) => self.publish_checkpoint_rebind(name, rebind, true, budget),
        }
    }

    /// Single owner for a full-column rebind of an existing cached computed
    /// column: updates column values, binding key, endpoints, and anchors without
    /// rewriting `self.source` or invalidating sibling cached columns.
    #[allow(clippy::too_many_arguments)]
    fn publish_computed_rebind(
        &mut self,
        name: &str,
        values: Column,
        binding_key: Arc<str>,
        since: usize,
        states: [Option<StateBuffer>; 2],
        bindings: Option<super::state_binding::StateProofs>,
        history: Anchors,
    ) -> Result<()> {
        let pos = self.require_column_pos(name)?;
        let (origin, height) = (self.origin, self.frame.height());
        values.check_layout()?;
        self.frame.replace_column_at(pos, values)?;
        let meta = self
            .computed
            .get_mut(name)
            .expect("validated cached column");
        let was_raw = meta.has_raw_checkpoint();
        meta.binding_key = binding_key;
        meta.since = since;
        meta.checkpoint = None;
        meta.checkpoint_lead_rows = 0;
        meta.pending = None;
        meta.lost = None;
        meta.first_present = None;
        meta.anchors = history;
        meta.forked_anchors = false;
        meta.attach_endpoints(states, bindings);
        meta.valid_rows = height;
        meta.note_written(&self.frame.columns()[pos], origin, 0, height);
        self.adjust_raw_checkpoints(was_raw, false);
        self.note_append();
        Ok(())
    }

    fn publish_window_rebind(
        &mut self,
        name: &str,
        (from, tail): (usize, &Column),
        states: [Option<StateBuffer>; 2],
        source_binding: &CheckpointBinding,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let pos = self.require_column_pos(name)?;
        let meta = self.require_computed(name)?;
        let (origin, height) = (self.origin, self.frame.height());
        let key = &source_binding.key;
        let since = source_binding.history_start;
        if meta.reach.history.recursive()
            || *key == meta.binding_key
            || (since != meta.since && !(from == 0 && since == origin))
        {
            return Err(VolasError::Value(
                "computed window cannot rebind its history".into(),
            ));
        }
        if from > meta.valid_rows || tail.is_empty() || from.checked_add(tail.len()) != Some(height)
        {
            return Err(VolasError::Shape(
                "computed window tail does not cover its stale range".into(),
            ));
        }
        if crate::exec_resume::history::key_for(self, &meta.directive)?.as_ref() != key.as_ref() {
            return Err(VolasError::Value(
                "computed window key does not match its directive and source".into(),
            ));
        }
        self.check_publication_source(
            Some(source_binding),
            key,
            meta.options,
            since,
            origin + height,
            false,
        )?;
        Self::check_endpoint_slots(&states, height)?;
        let bindings = super::state_binding::own_state_proofs_in(
            self.endpoint_bindings(key, meta.options, since, origin + height, &states)?,
            budget,
        )?;
        self.frame.write_column_rows(pos, from, tail, budget)?;

        let meta = self
            .computed
            .get_mut(name)
            .expect("validated cached column");
        let was_raw = meta.has_raw_checkpoint();
        let first_present = meta.first_present_before(origin + from);
        meta.restart_history(since);
        meta.binding_key = Arc::clone(key);
        meta.restore_first_present(first_present);
        meta.attach_endpoints(states, bindings);
        meta.valid_rows = height;
        meta.note_written(&self.frame.columns()[pos], origin, from, height);
        self.adjust_raw_checkpoints(was_raw, false);
        self.note_append();
        Ok(())
    }

    fn publish_checkpoint_rebind(
        &mut self,
        name: &str,
        rebind: RawCheckpointRebind<'_>,
        is_state: bool,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let RawCheckpointRebind {
            previous_boundary,
            boundary,
            source_binding,
            values,
            states,
            pending,
            anchors,
        } = rebind;
        let pos = self.require_column_pos(name)?;
        let meta = self.require_computed(name)?;
        let invalid_boundary =
            || VolasError::Value("raw rebind does not match the retained boundary".into());
        let old = meta.checkpoint.as_deref().ok_or_else(invalid_boundary)?;
        self.validate_checkpoint_lineage(meta, old)?;
        let (origin, height) = (self.origin, self.frame.height());
        let (since, end, options) = (meta.since, origin + height, meta.options);
        let binding = boundary.binding();
        let key = binding.key.clone();
        if old.binding() != previous_boundary
            || previous_boundary.covered != binding.covered
            || key == meta.binding_key
        {
            return Err(invalid_boundary());
        }
        self.check_publication_point(&meta.directive, &boundary, &key, options, since, end)?;
        let boundary_ok = if is_state {
            Self::same_state_boundary(old, &boundary)
        } else {
            self.normalized_raw_boundary(old, &boundary)
        };
        if !boundary_ok {
            return Err(invalid_boundary());
        }
        let expected_key = crate::exec_resume::history::key_for(self, &meta.directive)?;
        crate::exec_resume::history::validate_checkpoint_record(
            &meta.directive,
            &expected_key,
            options,
            since,
            &boundary,
        )?;
        if values.is_empty() || values.len() != height {
            return Err(VolasError::Shape(
                "raw rebind values must cover the whole frame".into(),
            ));
        }
        values.check_layout()?;
        self.check_publication_source(Some(source_binding), &key, options, since, end, false)?;
        self.check_publication_records(&meta.directive, &anchors, &key, options, since, end)?;
        if let Some(point) = pending {
            self.check_publication_point(&meta.directive, point, &key, options, since, end)?;
        }
        Self::check_endpoint_slots(&states, height)?;

        let resident = values.allocated_bytes()
            + meta.state_bytes()
            + old.allocated_bytes()
            + CheckpointRef::HEADER_BYTES as u128;
        let staged_resident =
            resident + boundary.allocated_bytes() + pending.map_or(0, Checkpoint::allocated_bytes);
        let mut budget = budget.scope();
        let checkpoint = CheckpointRef::admit_owned(boundary, resident, &mut budget)?;
        let mut anchor_budget = if anchors.is_empty() {
            budget.workspace("raw checkpoint rebind").sub_budget(0, 0)?
        } else {
            budget
                .workspace("anchor checkpoints")
                .sub_budget(anchors.len(), staged_resident)?
        };
        let history = Anchors::default();
        let (states, pending, bindings) =
            history.keep_all_after(anchors, &mut anchor_budget, true, |anchor_bytes| {
                let proof_bytes = if states[0].is_some() {
                    super::state_binding::STATE_PROOF_BYTES
                } else {
                    0
                };
                let resident = staged_resident + anchor_bytes + proof_bytes;
                budget.check_transient(height, resident, "raw checkpoint rebind")?;
                let bindings = super::state_binding::own_state_proofs_in(
                    self.endpoint_bindings(&key, options, since, end, &states)?,
                    &budget,
                )?;
                let (states, pending) =
                    super::history::stage_replay(states, pending, resident, &mut budget)?;
                Ok((states, pending, bindings))
            })?;

        self.frame.replace_column_at(pos, values)?;
        let meta = self
            .computed
            .get_mut(name)
            .expect("validated cached column");
        let was_raw = meta.has_raw_checkpoint();
        meta.binding_key = key;
        meta.checkpoint = Some(checkpoint);
        meta.checkpoint_lead_rows = 0;
        meta.lost = None;
        meta.pending = pending;
        meta.anchors = history;
        meta.forked_anchors = false;
        meta.attach_endpoints(states, bindings);
        meta.valid_rows = height;
        meta.note_written(&self.frame.columns()[pos], origin, 0, height);
        let has_raw = meta.has_raw_checkpoint();
        self.adjust_raw_checkpoints(was_raw, has_raw);
        budget.commit();
        Ok(())
    }

    fn same_state_boundary(old: &Checkpoint, new: &Checkpoint) -> bool {
        let (Some(before), Some(after)) = (old.state.as_deref(), new.state.as_deref()) else {
            return false;
        };
        old.raw.is_empty()
            && new.raw.is_empty()
            && before.len() == after.len()
            && before.iter().zip(after).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn normalized_raw_boundary(&self, old: &Checkpoint, new: &Checkpoint) -> bool {
        old.raw_span().is_some()
            && old.raw_span() == new.raw_span()
            && old.observation_positions() == new.observation_positions()
            && old.raw.len() == new.raw.len()
            && old.raw.iter().all(|(name, before)| {
                let Ok(visible) = self.frame.column(name) else {
                    return false;
                };
                new.raw.iter().any(|(input, after)| {
                    input == name
                        && after.dtype() == visible.dtype()
                        && !self.is_computed(name)
                        && after.len() == before.len()
                        && if before.dtype().is_numeric() && after.dtype().is_numeric() {
                            super::computed::same_indicator_f64_prefix(before, after, before.len())
                        } else {
                            before.dtype() == after.dtype()
                                && (0..before.len()).all(|row| super::computed::same_cell(before, row, after, row))
                        }
                })
            })
    }

    fn check_publication_source(
        &self,
        binding: Option<&CheckpointBinding>,
        key: &str,
        options: IndicatorOptions,
        since: usize,
        end: usize,
        empty: bool,
    ) -> Result<()> {
        let valid = match binding {
            None => empty,
            Some(binding) => {
                binding.covered.end == end
                    && binding.same_history(key, options, since)
                    && self.proves_checkpoint(binding)
            }
        };
        if !valid {
            return Err(VolasError::Value(
                "computed publication does not match its source".into(),
            ));
        }
        Ok(())
    }

    fn check_publication_point(
        &self,
        node: &Ast,
        point: &Checkpoint,
        key: &str,
        options: IndicatorOptions,
        since: usize,
        end: usize,
    ) -> Result<()> {
        let binding = point.binding();
        if !point.valid_record()
            || binding.covered.end > end
            || binding.key.as_ref() != key
            || binding.options != options
            || !crate::exec_resume::history::checkpoint_history_start_matches(node, point, since)
            || !self.proves_checkpoint(binding)
        {
            return Err(VolasError::Value(
                "computed publication has an invalid checkpoint".into(),
            ));
        }
        Ok(())
    }

    fn check_publication_records(
        &self,
        node: &Ast,
        anchors: &[Checkpoint],
        key: &str,
        options: IndicatorOptions,
        since: usize,
        end: usize,
    ) -> Result<()> {
        for point in anchors {
            self.check_publication_point(node, point, key, options, since, end)?;
            self.check_anchor_endpoint(point)?;
        }
        Ok(())
    }

    fn check_endpoint_slots<T>(states: &[Option<T>; 2], valid: usize) -> Result<()> {
        if (states[0].is_some() && valid == 0)
            || (states[1].is_some() && (valid < 2 || states[0].is_none()))
        {
            return Err(VolasError::Value(
                "computed states do not match the output extent".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn selection_point_in(
        &self,
        point: Option<CheckpointRef>,
        end: usize,
        has_rows: bool,
        budget: &mut MemoryBudget,
    ) -> Result<Option<CheckpointRef>> {
        let Some(point) = point else {
            return Ok(None);
        };
        let phase = if has_rows && point.binding().covered.end == end {
            super::CheckpointPhase::Forming
        } else {
            super::CheckpointPhase::Closed
        };
        if point.binding().phase == phase {
            return Ok(Some(point));
        }
        let mut owned = point.into_owned_in(budget)?;
        owned.set_phase_in(phase, budget)?;
        Ok(Some(CheckpointRef::admit_owned(owned, 0, budget)?))
    }

    pub(crate) fn stage_prefix_in(
        &self,
        name: &str,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<LiveFrame> {
        let meta = self.require_computed(name)?;
        debug_assert!(meta.valid_rows <= end && end <= self.frame.height());
        let sliced = self
            .frame
            .slice_rows_in_budget(0, end, SliceMode::LiveAppend, budget)?;
        let mut computed = SeededHashMap::default();
        let end_at = self.origin + end;
        let mut record = meta.forked_in(self.origin, true, budget)?;
        record.checkpoint = self.selection_point_in(
            record.checkpoint.filter(|point| point.position() < end_at),
            end_at,
            end > 0,
            budget,
        )?;
        record.pending = self.selection_point_in(
            record.pending.filter(|point| point.position() < end_at),
            end_at,
            end > 0,
            budget,
        )?;
        computed.insert(
            self.computed
                .get_key_value(name)
                .expect("found above")
                .0
                .clone(),
            record,
        );
        let source = self.source.select(
            self.origin - self.lead_rows()..end_at,
            meta.checkpoint
                .iter()
                .chain(&meta.pending)
                .filter(|point| point.position() < end_at)
                .flat_map(|point| point.source_ranges()),
            budget,
        )?;
        let mut staged = LiveFrame {
            frame: sliced,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin: self.origin,
            stale_by: StaleCause::Append,
            lead: self.lead.clone(),
            raw_checkpoints: 0,
            source,
            window: None,
            reservation: volas_core::materialization::MemoryReservation::untracked(),
        };
        staged.replace_computed(computed);
        staged.refresh_first_computed();
        Ok(staged)
    }

    #[doc(hidden)]
    pub fn computed_tail_in(
        &self,
        name: &str,
        from: usize,
        budget: &mut MemoryBudget,
    ) -> Result<(Column, [Option<StateBuffer>; 2])> {
        let pos = self.require_column_pos(name)?;
        let meta = self.require_computed(name)?;
        let workspace = budget.workspace("cached output slice");
        let tail = crate::exec::slice_operand(&self.frame.columns()[pos], from, meta.valid_rows, &workspace)?;
        Ok((tail, [meta.state.clone(), meta.state_before_last.clone()]))
    }

    fn publish_rows(
        &mut self,
        name: &str,
        (from, tail, continues, restarts): (usize, &Column, bool, bool),
        states: CacheStates<'_>,
        pending: Option<Option<CheckpointRef>>,
        anchor_bytes: u128,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let pos = self.require_column_pos(name)?;
        let meta = self.require_computed(name)?;
        let (origin, height) = (self.origin, self.frame.height());
        let len = tail.len();
        let end = from.checked_add(len).filter(|&end| end <= height);
        if continues {
            if end != Some(height) {
                return Err(VolasError::Shape(format!(
                    "a replay of \"{name}\" from row {from} wrote {len} rows of {height}"
                )));
            }
        } else {
            let end = end.ok_or_else(|| VolasError::Shape(format!(
                "cannot write {len} computed rows of \"{name}\" from row {from}: the frame has {height} rows"
            )))?;
            debug_assert!(end <= height);
            if from > meta.valid_rows {
                return Err(VolasError::Shape(format!(
                    "cannot write computed rows of \"{name}\" from row {from}: rows {} to {from} are not valid yet",
                    meta.valid_rows
                )));
            }
        }
        let end = from + len;
        let valid = if continues {
            height
        } else {
            meta.valid_rows.max(end)
        };
        let growth = if matches!(&states, CacheStates::Replay { .. })
            && self.frame.columns()[pos].dtype() == tail.dtype()
            && tail.dtype() != DType::Utf8
        {
            self.frame.columns()[pos].scatter_growth_bytes(from, tail.has_missing())?
        } else {
            0
        };
        if end < valid && !matches!(&states, CacheStates::Unchanged) {
            return Err(VolasError::Value(
                "computed states do not reach the cache cursor".into(),
            ));
        }
        let since = if restarts {
            origin
        } else {
            meta.since
        };
        let staged = self.stage_states(meta, states, tail, since, valid, growth + anchor_bytes, budget)?;
        let dtype = self.frame.columns()[pos].dtype();
        self.frame
            .write_column_rows(pos, from, tail, budget)
            .map_err(|err| match err {
                VolasError::DType(_) => VolasError::DType(format!(
                    "computed tail dtype {} does not match column \"{name}\" dtype {dtype}",
                    tail.dtype()
                )),
                other => other,
            })?;
        let meta = self.computed.get_mut(name).expect("tracked above");
        let mut cleared_raw_checkpoint = false;
        if restarts && meta.since != origin {
            cleared_raw_checkpoint = meta.has_raw_checkpoint();
            meta.restart_history(origin);
            meta.note_written(&self.frame.columns()[pos], origin, 0, valid);
        } else {
            meta.note_written(&self.frame.columns()[pos], origin, from, end);
        }
        meta.valid_rows = valid;
        if !meta.reach.history.recursive() && valid == height {
            meta.lost = None;
        }
        if let Some((states, staged_pending, bindings)) = staged {
            meta.attach_endpoints(states, bindings);
            if let Some(point) = staged_pending {
                meta.pending = Some(point);
            }
        } else if !meta.resume_ready(origin) {
            meta.state = None;
            meta.state_before_last = None;
            meta.state_bindings = None;
        }
        if let Some(point) = pending {
            meta.pending = point;
        }
        if cleared_raw_checkpoint {
            self.adjust_raw_checkpoints(true, false);
        }
        self.note_append();
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    #[expect(
        clippy::too_many_arguments,
        reason = "endpoint staging threads publication range, growth bytes, and caller budget"
    )]
    fn stage_states(
        &self,
        meta: &ComputedMeta,
        states: CacheStates<'_>,
        tail: &Column,
        since: usize,
        valid: usize,
        growth: u128,
        budget: &mut MemoryBudget,
    ) -> Result<
        Option<(
            [Option<StateBuffer>; 2],
            Option<CheckpointRef>,
            Option<super::state_binding::StateProofs>,
        )>,
    > {
        let resident = meta.state_bytes();
        let end = self.origin + valid;
        Ok(Some(match states {
            CacheStates::Unchanged => return Ok(None),
            CacheStates::Endpoints(states) => {
                Self::check_endpoint_slots(&states, valid)?;
                let bindings = super::state_binding::own_state_proofs_in(
                    self.endpoint_bindings(&meta.binding_key, meta.options, since, end, &states)?,
                    budget,
                )?;
                (states, None, bindings)
            }
            CacheStates::Words(words) => {
                Self::check_endpoint_slots(&words, valid)?;
                let states = StateBuffer::word_pair_in_budget(words, resident, budget)?;
                let bindings = super::state_binding::own_state_proofs_in(
                    self.endpoint_bindings(&meta.binding_key, meta.options, since, end, &states)?,
                    budget,
                )?;
                (states, None, bindings)
            }
            CacheStates::Replay {
                states,
                pending,
            } => {
                Self::check_endpoint_slots(&states, valid)?;
                let proof_bytes = if states.iter().any(Option::is_some) {
                    super::state_binding::STATE_PROOF_BYTES
                } else {
                    0
                };
                let bindings = super::state_binding::own_state_proofs_in(
                    self.endpoint_bindings(&meta.binding_key, meta.options, since, end, &states)?,
                    budget,
                )?;
                let (states, staged_pending) = super::history::stage_replay(
                    states,
                    pending,
                    resident + tail.allocated_bytes() + growth + proof_bytes,
                    budget,
                )?;
                (states, staged_pending, bindings)
            }
        }))
    }
}

impl ComputedMeta {
    pub(super) fn attach_endpoints(
        &mut self,
        [state, before]: [Option<StateBuffer>; 2],
        bindings: Option<super::state_binding::StateProofs>,
    ) {
        self.state = state;
        self.state_before_last = before;
        self.state_bindings = bindings;
    }
}
