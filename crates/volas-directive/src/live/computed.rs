//! Materialized-directive (computed) column cache lifecycle on [`LiveFrame`].

use std::sync::Arc;

use volas_compute::StateWords;
use volas_core::{Column, DType, MemoryBudget, Result, SeededHashMap, VolasError};
use volas_compute::IndicatorOptions;

use crate::types::Ast;

use super::{
    Anchors, Checkpoint, CheckpointBinding, ComputedMeta, LiveFrame, Reach,
    StateBuffer, StateSnapshot, StaleCause,
};

#[derive(Clone, Debug)]
pub struct StaleComputed<Name = String> {
    pub name: Name,
    pub directive: Arc<Ast>,
    pub reach: Reach,
    pub valid_rows: usize,
    pub since: usize,
    pub warm: bool,
    #[doc(hidden)]
    pub state_ready: bool,
    pub first_present: Option<usize>,
}

impl ComputedMeta {
    pub(super) fn state_bytes(&self) -> u128 {
        StateBuffer::resident_bytes([self.state.as_ref(), self.state_before_last.as_ref()])
    }

    pub(super) fn retained_bytes(&self) -> u128 {
        self.state_bytes()
            .saturating_add(self.checkpoint_bytes(None))
            .saturating_add(self.state_bindings.as_ref().map_or(0, |_| super::state_binding::STATE_PROOF_BYTES))
    }

    pub(super) fn retained_with(&self, other: &Self) -> u128 {
        let endpoints = StateBuffer::resident_bytes([
            self.state.as_ref(), self.state_before_last.as_ref(),
            other.state.as_ref(), other.state_before_last.as_ref(),
        ]);
        let proofs = match (self.state_bindings.as_ref(), other.state_bindings.as_ref()) {
            (None, None) => 0,
            (Some(a), Some(b)) if a.identity() != b.identity() => 2,
            _ => 1,
        };
        endpoints
            .saturating_add(self.checkpoint_bytes_with(Some(other), None))
            .saturating_add(proofs * super::state_binding::STATE_PROOF_BYTES)
    }

    pub(super) fn charged_state_bytes(&self, budget: &MemoryBudget) -> u128 {
        let endpoints = match (self.state.as_ref(), self.state_before_last.as_ref()) {
            (Some(a), Some(b)) if a.same_allocation(b) => a.charged_state_bytes(budget),
            (Some(a), Some(b)) => a
                .charged_state_bytes(budget)
                .saturating_add(b.charged_state_bytes(budget)),
            (Some(a), None) | (None, Some(a)) => a.charged_state_bytes(budget),
            (None, None) => 0,
        };
        endpoints.saturating_add(self.checkpoint_bytes(Some(budget)))
    }

    pub(super) fn mark_forked(&mut self) {
        for state in self.state.iter_mut().chain(&mut self.state_before_last) {
            state.mark_forked();
        }
        for point in self.checkpoint.iter_mut().chain(&mut self.pending) {
            point.mark_forked();
        }
        self.forked_anchors = self.anchors.has_snapshot();
    }

    pub(super) fn first_present_row(&self) -> Option<usize> {
        self.first_present.map(|at| at.get() - 1)
    }

    pub(super) fn first_present_before(&self, end: usize) -> Option<usize> {
        self.first_present_row().filter(|&at| at >= self.since && at < end)
    }

    pub(super) fn restore_first_present(&mut self, at: Option<usize>) {
        self.first_present = at.filter(|&p| p >= self.since).and_then(|p| std::num::NonZeroUsize::new(p + 1));
    }

    pub(super) fn note_written(&mut self, col: &Column, origin: usize, from: usize, end: usize) {
        if self.first_present_row().is_some_and(|f| f < origin + from) {
            return;
        }
        let found = (from..end).find(|&i| col.is_valid(i)).map(|i| origin + i);
        if found.is_some() || self.first_present_row().is_some_and(|f| f < origin + end) {
            self.restore_first_present(found);
        }
    }

    pub(super) fn last_valid(&self, origin: usize) -> Option<usize> {
        (origin + self.valid_rows).checked_sub(1).filter(|_| self.valid_rows > 0)
    }

    pub fn warm(&self, origin: usize) -> bool {
        origin + self.valid_rows >= self.since.saturating_add(self.reach.lookback)
    }

    pub(super) fn resume_ready(&self, origin: usize) -> bool {
        self.state.is_some() && self.last_valid(origin).is_some_and(|at| self.proof_at(at + 1, false).is_some())
    }

    #[inline]
    pub(super) fn has_raw_checkpoint(&self) -> bool {
        self.checkpoint.as_ref().is_some_and(|cp| cp.has_raw_rows())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn restart_history(&mut self, origin: usize) {
        self.since = origin;
        self.first_present = None;
        self.state = None;
        self.state_before_last = None;
        self.state_bindings = None;
        self.land_active_checkpoint(Err(None), 0);
        self.pending = None;
        self.anchors = Anchors::default();
        self.forked_anchors = false;
    }

    fn rewind_endpoint(&mut self, at: usize, row: usize) {
        self.restore_first_present(self.first_present_before(at));
        if self.valid_rows <= row { return; }
        self.valid_rows = row;
        let before = row > 0 && self.proof_at(at, false).is_some();
        self.state = self.state_before_last.take().filter(|_| before);
        if self.state.is_none() {
            self.state_bindings = None;
        }
    }

    pub(super) fn released_by_forming_row(
        &self, at: usize, row: usize, invalidates: bool, budget: &MemoryBudget,
    ) -> u128 {
        let mut released = 0;
        if row < self.valid_rows {
            let current = self.state_bytes();
            let own_state = |state: &StateBuffer| state.charged_state_bytes(budget);
            let owned = self.state.as_ref().map_or(0, own_state)
                + self.state_before_last.as_ref().filter(|before| {
                    self.state.as_ref().is_none_or(|state| !state.same_allocation(before))
                }).map_or(0, own_state);
            let before = self.state_before_last.as_ref().filter(|_| row > 0 && self.proof_at(at, false).is_some());
            let retained = before.map_or(0, |state| state.allocated_bytes().saturating_sub(own_state(state)));
            released += current.saturating_sub(owned).saturating_sub(retained);
            if before.is_none() && self.state_bindings.is_some() {
                released += super::state_binding::STATE_PROOF_BYTES;
            }
        }
        if invalidates && self.checkpoint.iter().chain(&self.pending).any(|point| point.position() >= at) {
            let keep = |point: &super::CheckpointRef| point.position() < at;
            let held = self.checkpoint_bytes(None).saturating_sub(self.checkpoint_bytes(Some(budget)));
            let retained = self.checkpoint_bytes_where(None, None, keep)
                .saturating_sub(self.checkpoint_bytes_where(None, Some(budget), keep));
            released += held.saturating_sub(retained);
        }
        released
    }

    pub(super) fn matches_binding(&self, binding: &CheckpointBinding) -> bool {
        binding.same_history(&self.binding_key, self.options, self.since)
    }

    pub(super) fn matches_checkpoint(&self, point: &Checkpoint, current_key: impl FnOnce() -> bool) -> bool {
        let binding = point.binding();
        crate::exec_resume::history::checkpoint_history_start_matches(&self.directive, point, self.since)
            && binding.options == self.options
            && (binding.key == self.binding_key || current_key())
    }
}

fn stale_snapshot<Name>(name: Name, meta: &ComputedMeta, origin: usize) -> StaleComputed<Name> {
    StaleComputed {
        name,
        directive: Arc::clone(&meta.directive),
        reach: meta.reach,
        valid_rows: meta.valid_rows,
        since: meta.since,
        warm: meta.warm(origin),
        state_ready: meta.resume_ready(origin),
        first_present: meta.first_present_row(),
    }
}

impl LiveFrame {
    fn settle_raw_checkpoints(count: &mut usize, was_raw: bool, is_raw: bool) {
        *count = *count - usize::from(was_raw) + usize::from(is_raw);
    }

    pub(super) fn publish_active_checkpoint(
        count: &mut usize, meta: &mut ComputedMeta,
        publish: impl FnOnce(&mut ComputedMeta),
    ) {
        let was_raw = meta.has_raw_checkpoint();
        publish(meta);
        Self::settle_raw_checkpoints(count, was_raw, meta.has_raw_checkpoint());
    }

    pub(super) fn replace_computed(&mut self, computed: SeededHashMap<Arc<str>, ComputedMeta>) {
        self.raw_checkpoints = computed.values().filter(|meta| meta.has_raw_checkpoint()).count();
        self.computed = computed;
    }

    pub(super) fn refresh_first_computed(&mut self) {
        self.first_computed = self.computed.keys()
            .filter_map(|k| self.frame.column_pos(k.as_ref()))
            .min();
    }

    pub(super) fn on_computed_removed(&mut self, removed: ComputedMeta) {
        self.note_append();
        Self::settle_raw_checkpoints(&mut self.raw_checkpoints, removed.has_raw_checkpoint(), false);
        self.refresh_first_computed();
    }

    #[doc(hidden)]
    pub fn replace_column_role(
        &mut self,
        pos: usize,
        name: &str,
        values: Option<Column>,
        computed: Option<(Ast, Reach, Arc<str>, IndicatorOptions)>,
        protected_rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if self.frame.names().get(pos).is_none_or(|column| column != name) {
            return Err(VolasError::ColumnNotFound(name.to_owned()));
        }
        if computed.is_some() {
            self.check_computed_positions()?;
        }
        if let Some(col) = &values {
            if col.len() != self.frame.height() {
                return Err(VolasError::Shape(format!(
                    "column \"{name}\" has {} rows, expected {}",
                    col.len(),
                    self.frame.height()
                )));
            }
        }
        let was_computed = self.is_computed(name);
        let promoting = !was_computed && computed.is_some();
        let anchors = if promoting {
            self.prepare_raw_history_for_promotion(name, values.is_none(), budget)?
        } else {
            if let Some(col) = &values {
                self.check_lead_dtype(name, col)?;
                self.check_checkpoint_dtype(name, col)?;
            }
            Vec::new()
        };
        let exact_dtype_change = !was_computed && computed.is_none() && values.as_ref().is_some_and(|col| {
            let previous = &self.frame.columns()[pos];
            previous.dtype() != col.dtype() && same_indicator_f64_prefix(previous, col, col.len())
        });
        if exact_dtype_change {
            self.frame.replace_column_at(pos, values.expect("exact replacement has values"))?;
            let at = self.origin + protected_rows;
            let mut affected = false;
            for meta in self.computed.values_mut() {
                let unrelated = crate::exec_resume::history::all_columns(meta.directive.node(), &mut |input| input != name);
                if !unrelated {
                    meta.rewind_endpoint(at, protected_rows);
                    affected = true;
                }
            }
            if affected {
                self.note_write();
            }
            return Ok(());
        }
        let mut scope = budget.scope();
        let next_lead = if was_computed {
            self.prepared_trimmed_lead(|k| k == name, &mut scope)?
        } else {
            None
        };
        let identity = computed.as_ref().map(|(_, _, key, options)| (key, *options));
        let from = self.column_replacement_start(pos, name, values.as_ref(), identity, protected_rows);
        let changed = from.map(|at| {
            Ok::<_, VolasError>((
                self.source.rewrite(at, self.origin + self.frame.height(), &mut scope)?,
                self.prepare_cached_suffix_in(at, &mut scope)?,
            ))
        }).transpose()?;
        let writer = self.prepare_anchor_writer(computed.as_ref(), &mut scope)?;
        let has_values = values.is_some();
        if let Some(col) = values {
            self.frame.replace_column_at(pos, col)?;
        }
        if promoting {
            self.frame.bump_schema_identity();
            self.discard_raw_lead_column(name);
            for (cached, anchors) in anchors {
                self.computed.get_mut(cached.as_ref()).expect("prepared cache").anchors = anchors;
            }
        }
        if let Some(lead) = next_lead {
            self.lead = lead;
        }
        if has_values && computed.is_none() {
            self.remove_computed_role(pos);
        }
        if let (Some(at), Some((source, anchors))) = (from, changed) {
            self.source = source;
            self.install_kept_anchors(anchors);
            if !self.computed.is_empty() || computed.is_none() {
                self.invalidate_cached_suffix(at, StaleCause::Write);
            }
        }
        if let Some(identity) = computed {
            self.record_computed(name, identity, writer);
        }
        scope.commit();
        Ok(())
    }

    pub(super) fn column_replacement_start(
        &self,
        pos: usize,
        name: &str,
        values: Option<&Column>,
        identity: Option<(&Arc<str>, IndicatorOptions)>,
        protected_rows: usize,
    ) -> Option<usize> {
        let old = self.computed.get(name);
        let column = &self.frame.columns()[pos];
        let height = self.frame.height();
        match (old, identity, values) {
            (Some(meta), Some((key, options)), _) if meta.binding_key == *key && meta.options == options
                && values.is_none_or(|col| column.dtype() == col.dtype()) => None,
            (Some(_), _, _) => Some(self.origin),
            (None, Some(_), _) => Some(self.origin),
            (_, _, Some(col)) if column.dtype() != col.dtype()
                && (protected_rows != 0
                    || Column::history_join_dtype(column.dtype(), col.dtype()).is_ok_and(|joined| joined == col.dtype())) =>
                Some(self.origin + protected_rows),
            (_, _, Some(col)) if column.dtype() != col.dtype() => Some(self.changed_column_start(name)),
            (_, _, Some(col)) => (protected_rows..height).find(|&row| !same_cell(column, row, col, row))
                .map(|row| self.origin + row),
            (_, _, None) => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn prepare_raw_history_for_promotion(
        &self,
        name: &str,
        keep_anchors: bool,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<(Arc<str>, Anchors)>> {
        let mut frozen = Vec::new();
        for (cached, meta) in &self.computed {
            let refuse = || {
                VolasError::Value(format!(
                    "cannot mark column \"{name}\" as computed: a raw checkpoint of \"{cached}\" reads it"
                ))
            };
            if meta.checkpoint.iter().chain(&meta.pending).any(|point| point.reads_raw_column(name)) {
                return Err(refuse());
            }
            let anchors = meta.anchors.frozen_without_raw_column(name, budget)?.ok_or_else(refuse)?;
            if keep_anchors {
                frozen.push((Arc::clone(cached), anchors));
            }
        }
        Ok(frozen)
    }

    pub(super) fn prepare_anchor_writer(
        &self,
        computed: Option<&(Ast, Reach, Arc<str>, IndicatorOptions)>,
        budget: &mut MemoryBudget,
    ) -> Result<Anchors> {
        if computed.is_some_and(|(_, reach, _, _)| reach.history.recursive()) {
            Anchors::with_writer_in(self.origin, self.height(), budget)
        } else {
            Ok(Anchors::default())
        }
    }

    pub(super) fn record_computed(
        &mut self,
        name: &str,
        (directive, reach, binding_key, options): (Ast, Reach, Arc<str>, IndicatorOptions),
        anchors: Anchors,
    ) {
        let height = self.frame.height();
        if let Some(old) = self.computed.insert(
            Arc::from(name),
            ComputedMeta {
                directive: Arc::new(directive),
                reach,
                options,
                binding_key,
                state_bindings: None,
                valid_rows: height,
                state: None,
                state_before_last: None,
                since: self.origin,
                checkpoint: None,
                checkpoint_lead_rows: 0,
                pending: None,
                anchors,
                forked_anchors: false,
                lost: None,
                first_present: None,
            },
        ) {
            Self::settle_raw_checkpoints(&mut self.raw_checkpoints, old.has_raw_checkpoint(), false);
        }
        let origin = self.origin;
        if let (Some(pos), Some(meta)) = (self.frame.column_pos(name), self.computed.get_mut(name)) {
            meta.note_written(&self.frame.columns()[pos], origin, 0, height);
        }
        self.refresh_first_computed();
        self.note_append();
    }

    #[doc(hidden)]
    pub fn computed_options(&self, name: &str) -> Option<IndicatorOptions> {
        Some(self.computed.get(name)?.options)
    }

    #[doc(hidden)]
    pub fn computed_binding_key(&self, name: &str) -> Option<&str> {
        Some(&self.computed.get(name)?.binding_key)
    }

    #[doc(hidden)]
    pub fn computed_state_binding(&self, name: &str, previous: bool) -> Option<&CheckpointBinding> {
        let meta = self.computed.get(name)?;
        if previous && meta.state_before_last.is_none() { return None; }
        let end = (self.origin + meta.valid_rows).checked_sub(usize::from(previous))?;
        let binding = meta.proof_at(end, end == self.origin + self.frame.height())?;
        (meta.matches_binding(binding) && self.proves_checkpoint(binding)).then_some(binding)
    }

    pub(super) fn endpoint_bindings<T>(
        &self,
        key: &Arc<str>,
        options: IndicatorOptions,
        since: usize,
        end: usize,
        states: &[Option<T>; 2],
    ) -> Result<[Option<CheckpointBinding>; 2]> {
        let binding = |index: usize| {
            states[index].as_ref().map(|_| {
                let covered = end.checked_sub(index)
                    .ok_or_else(|| VolasError::Value("invalid computed state endpoint".into()))?;
                self.checkpoint_binding(key.clone(), options, since, covered)
            }).transpose()
        };
        Ok([binding(0)?, binding(1)?])
    }

    pub(super) fn validate_checkpoint(&self, meta: &ComputedMeta, point: &Checkpoint) -> Result<()> {
        self.validate_checkpoint_lineage(meta, point)?;
        if !meta.matches_checkpoint(point, || {
            crate::exec_resume::history::key_for(self, &meta.directive)
                .is_ok_and(|key| key == point.binding().key)
        }) {
            return Err(VolasError::Value("checkpoint does not match the computed binding".into()));
        }
        Ok(())
    }

    /// A boundary previously admitted on this holder keeps its source proof
    /// through exact dtype changes, including a cut made between changes.
    pub(super) fn validate_checkpoint_lineage(&self, meta: &ComputedMeta, point: &Checkpoint) -> Result<()> {
        let binding = point.binding();
        if !point.valid_record() || binding.options != meta.options
            || !crate::exec_resume::history::same_binding_lineage(&meta.binding_key, &binding.key)
            || !crate::exec_resume::history::checkpoint_history_start_matches(&meta.directive, point, meta.since)
            || !self.proves_checkpoint_record(point)
        {
            return Err(VolasError::Value("checkpoint does not match the computed column or its source".into()));
        }
        Ok(())
    }

    #[doc(hidden)]
    #[inline]
    pub fn is_stale_by_write(&self) -> bool {
        self.stale_by == StaleCause::Write
    }

    /// Whether any cached computed column has stale rows waiting for a refresh.
    pub fn has_stale_computed(&self) -> bool {
        let height = self.frame.height();
        self.computed.values().any(|m| m.valid_rows < height)
    }

    #[doc(hidden)]
    pub fn stale_cause(&self) -> Option<&'static str> {
        self.has_stale_computed().then_some(self.stale_by.as_str())
    }

    #[doc(hidden)]
    pub fn computed_resume_state(&self, name: &str) -> Option<(&[f64], usize)> {
        Some((self.computed_resume_buffer(name)?.words()?, self.origin))
    }

    #[doc(hidden)]
    pub fn copy_computed_checkpoint_words_in(
        &self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Vec<f64>>> {
        self.computed_resume_buffer(name).map(|state| {
            let resident = self.computed_resume_resident(name) + StateWords::OWNED_HEADER_BYTES;
            state.copy_snapshot(resident, budget).map(StateSnapshot::into_owned)
        }).transpose()
    }

    #[doc(hidden)]
    pub fn computed_resume_buffer(&self, name: &str) -> Option<&StateBuffer> {
        let meta = self.computed.get(name)?;
        if !meta.resume_ready(self.origin) || self.computed_state_binding(name, false).is_none() {
            return None;
        }
        meta.state.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn resume_prior_resident(
        &self, name: &str, prior: &StateBuffer, budget: &MemoryBudget,
    ) -> u128 {
        if self.reservation.is_tracked_by(budget)
            && self.computed.get(name).is_some_and(|meta| {
                meta.state.iter().chain(&meta.state_before_last)
                    .any(|state| state.same_allocation(prior))
            })
        {
            0
        } else {
            prior.uncredited_bytes(budget)
        }
    }

    #[cfg(test)]
    pub(crate) fn resume_state_resident(
        &self, name: &str, prior: &StateBuffer, budget: &MemoryBudget,
    ) -> u128 {
        let prior_bytes = self.resume_prior_resident(name, prior, budget);
        if self.reservation.is_tracked_by(budget) {
            return prior_bytes;
        }
        let Some(meta) = self.computed.get(name) else { return prior_bytes; };
        let mut resident = prior_bytes;
        let mut last = prior;
        for state in meta.state.iter().chain(&meta.state_before_last) {
            if !state.same_allocation(prior) && !state.same_allocation(last) {
                resident = resident.saturating_add(state.uncredited_bytes(budget));
                last = state;
            }
        }
        resident
    }

    pub(crate) fn computed_resume_resident(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, |meta| {
            meta.state_bytes() - StateBuffer::resident_bytes([meta.state.as_ref()])
        })
    }

    #[doc(hidden)]
    pub fn computed_since(&self, name: &str) -> Option<usize> {
        Some(self.computed.get(name)?.since)
    }

    #[doc(hidden)]
    pub fn computed_directive(&self, name: &str) -> Option<&Ast> {
        self.computed.get(name).map(|meta| &*meta.directive)
    }

    #[doc(hidden)]
    pub fn computed_first_present(&self, name: &str) -> Option<usize> {
        self.computed.get(name)?.first_present_row()
    }

    #[doc(hidden)]
    pub fn computed_warmed_at(&self, name: &str, row: usize) -> bool {
        self.computed.get(name).is_some_and(|meta| {
            if meta.first_present_row().is_none_or(|first| first > row) || meta.lost.is_some() {
                return false;
            }
            if !meta.reach.history.recursive() {
                return true;
            }
            let lead = self.lead_rows();
            let held = self.origin - lead;
            let next = self.origin + meta.valid_rows;
            meta.since >= held
                || meta.checkpoint.as_ref().is_some_and(|point| {
                    point.position() + 1 >= held && point.position() < row.max(next)
                })
                || (meta.resume_ready(self.origin) && meta.valid_rows + lead >= meta.reach.resume)
        })
    }

    #[doc(hidden)]
    pub fn computed_columns(&self) -> Vec<(String, ComputedMeta)> {
        self.computed
            .iter()
            .map(|(k, v)| (k.as_ref().to_owned(), v.clone()))
            .collect()
    }

    #[doc(hidden)]
    pub fn stale_computed_columns(&self, only: Option<&str>) -> Vec<StaleComputed> {
        self.stale_metadata(only)
            .map(|(name, meta)| stale_snapshot(name.as_ref().to_owned(), meta, self.origin))
            .collect()
    }

    #[doc(hidden)]
    pub fn shared_stale_computed_columns(&self, only: Option<&str>) -> impl Iterator<Item = StaleComputed<Arc<str>>> + use<> {
        let mut items = self.stale_metadata(only)
            .map(|(name, meta)| stale_snapshot(Arc::clone(name), meta, self.origin));
        let first = items.next();
        let rest: Vec<_> = items.collect();
        first.into_iter().chain(rest)
    }

    fn stale_metadata<'a>(&'a self, only: Option<&'a str>) -> impl Iterator<Item = (&'a Arc<str>, &'a ComputedMeta)> {
        let height = self.frame.height();
        self.computed.iter().filter(move |(name, meta)| {
            meta.valid_rows < height && only.is_none_or(|target| target == name.as_ref())
        })
    }

    pub(crate) fn cold_stale_computed_names(&self) -> Vec<Arc<str>> {
        let height = self.frame.height();
        let cold = |meta: &ComputedMeta| {
            meta.first_present.is_none()
                && meta.valid_rows < height
                && (meta.lost.is_none() || !meta.reach.history.recursive())
        };
        if !self.computed.values().any(cold) {
            return Vec::new();
        }
        self.computed.iter().filter(|(_, meta)| cold(meta)).map(|(name, _)| Arc::clone(name)).collect()
    }

    #[doc(hidden)]
    pub fn stale_computed_names(&self) -> impl Iterator<Item = &str> {
        self.stale_metadata(None).map(|(name, _)| name.as_ref())
    }

    pub(super) fn invalidate_computed_forming_row(&mut self, last_row: usize) {
        debug_assert!(last_row < self.frame.height());
        self.invalidate_cached_suffix(self.origin + last_row, StaleCause::Append);
    }

    pub(super) fn remove_computed_role(&mut self, col: usize) {
        let name = self.frame.names()[col].clone();
        if let Some(old) = self.computed.remove(name.as_str()) {
            self.frame.bump_schema_identity();
            self.on_computed_removed(old);
        }
    }

    pub(super) fn prepare_cached_suffix_in(
        &self,
        at: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<(Arc<str>, Anchors)>> {
        let mut prepared = Vec::new();
        for (name, meta) in &self.computed {
            if let Some(anchors) = meta.anchors.prepare_truncate_in(at, budget)? {
                volas_core::reserve_row_storage(1, "retained anchors", |count| prepared.try_reserve(count))?;
                prepared.push((name.clone(), anchors));
            }
        }
        Ok(prepared)
    }

    pub(super) fn install_kept_anchors(&mut self, anchors: Vec<(Arc<str>, Anchors)>) {
        for (name, anchors) in anchors {
            if let Some(meta) = self.computed.get_mut(name.as_ref()) {
                meta.anchors = anchors;
            }
        }
    }

    pub(super) fn note_append(&mut self) {
        if self.stale_by != StaleCause::Write || !self.has_stale_computed() {
            self.stale_by = StaleCause::Append;
        }
    }

    pub(super) fn note_write(&mut self) {
        self.stale_by = StaleCause::Write;
    }

    pub(super) fn invalidate_cached_suffix(&mut self, at: usize, cause: StaleCause) {
        match cause {
            StaleCause::Append => self.note_append(),
            StaleCause::Write => self.note_write(),
        }
        let row = at.saturating_sub(self.origin);
        for meta in self.computed.values_mut() {
            if meta.checkpoint.as_ref().is_some_and(|point| point.position() >= at) {
                Self::publish_active_checkpoint(&mut self.raw_checkpoints, meta, |meta| {
                    let lost = meta.lost.take();
                    meta.land_active_checkpoint(Err(lost), 0);
                });
            }
            if meta.pending.as_ref().is_some_and(|point| point.position() >= at) {
                meta.pending = None;
            }
            meta.rewind_endpoint(at, row);
        }
    }

    pub(super) fn revisit_computed_forming_row(&mut self) {
        self.note_append();
        let row = self.frame.height() - 1;
        for meta in self.computed.values_mut() {
            meta.rewind_endpoint(self.origin + row, row);
        }
    }

    pub(super) fn require_computed(&self, name: &str) -> Result<&ComputedMeta> {
        self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))
    }

    pub(super) fn require_column_pos(&self, name: &str) -> Result<usize> {
        self.frame.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))
    }
}

/// Whether both prefixes produce the same bit pattern at every valid indicator input.
pub(crate) fn same_indicator_f64_prefix(
    old: &volas_core::Column,
    new: &volas_core::Column,
    rows: usize,
) -> bool {
    if rows > old.len() || rows > new.len() || !old.dtype().is_numeric() || !new.dtype().is_numeric() {
        return false;
    }
    if !old.dtype().is_float() && !new.dtype().is_float() {
        return (0..rows).all(|row| old.cell_key(row) == new.cell_key(row));
    }
    if old.inexact_i64_for_float(0, rows).is_some() || new.inexact_i64_for_float(0, rows).is_some() {
        return false;
    }
    (0..rows).all(|row| match (old.is_valid(row), new.is_valid(row)) {
        (false, false) => true,
        (true, true) => old.get_f64(row).to_bits() == new.get_f64(row).to_bits(),
        _ => false,
    })
}

pub(super) fn same_cell(left: &Column, row: usize, right: &Column, other: usize) -> bool {
    if !left.is_valid(row) || !right.is_valid(other) {
        return left.is_valid(row) == right.is_valid(other);
    }
    match (left.dtype(), right.dtype()) {
        (DType::F64, DType::F64) => left.get_f64(row).to_bits() == right.get_f64(other).to_bits(),
        (DType::F32, DType::F32) => {
            match (left.numeric_scalar_at(row), right.numeric_scalar_at(other)) {
                (Ok(volas_core::Scalar::F32(a)), Ok(volas_core::Scalar::F32(b))) => {
                    a.to_bits() == b.to_bits()
                }
                _ => unreachable!("valid float32 cells"),
            }
        }
        _ => left.cell_key(row) == right.cell_key(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::DataFrame;

    #[test]
    fn indicator_prefix_checks_integer_precision_validity_and_signed_zero() {
        let columns = [
            Column::i32(vec![4, -16]), Column::i64(vec![4, -16]),
            Column::f32(vec![4.0, -16.0]), Column::f64(vec![4.0, -16.0]),
        ];
        for previous in &columns {
            for current in &columns {
                assert!(same_indicator_f64_prefix(previous, current, 2));
                assert!(!same_indicator_f64_prefix(previous, current, 3));
            }
        }
        let exact = 1_i64 << 53;
        let rounded = Column::f64(vec![exact as f64]);
        assert!(same_indicator_f64_prefix(&Column::i64(vec![exact]), &rounded, 1));
        assert!(!same_indicator_f64_prefix(&Column::i64(vec![exact + 1]), &rounded, 1));
        assert!(!same_indicator_f64_prefix(&Column::f64(vec![-0.0]), &Column::i32(vec![0]), 1));
        let missing = Column::na_of(DType::F64, 1).unwrap();
        assert!(!same_indicator_f64_prefix(&missing, &Column::f32(vec![0.0]), 1));
        assert!(same_indicator_f64_prefix(&missing, &Column::na_of(DType::I32, 1).unwrap(), 1));
    }

    #[test]
    fn gapped_slices_continue_after_exact_replacement_in_each_order() {
        let data = |from: usize, to: usize, narrow: bool| {
            let valid = volas_core::Validity::from_valid_iter(
                to - from, (from..to).map(|row| row % 3 != 1),
            ).unwrap();
            let col = if narrow {
                Column::f32_with((from..to).map(|row| (3 * row) as f32).collect(), valid)
            } else {
                Column::f64_with((from..to).map(|row| (3 * row) as f64).collect(), valid)
            }.unwrap();
            DataFrame::new(vec!["close".into()], vec![col], None).unwrap()
        };
        let replace = |frame: &mut LiveFrame, from, to, budget: &mut MemoryBudget| {
            let col = data(from, to, true).column("close").unwrap().clone();
            frame.assign_column_with_tf("close", col, None, budget).unwrap();
        };
        for order in 0..3 {
            let mut budget = MemoryBudget::host_default();
            let mut parent = LiveFrame::new(data(0, 22, false)).unwrap();
            let ast = crate::bind_live_frame(&parent, &crate::parse("ma:3").unwrap()).unwrap();
            parent.install_computed("ma:3", ast, IndicatorOptions::default(), &mut budget).unwrap();
            if order < 2 {
                replace(&mut parent, 0, 22, &mut budget);
                if order == 0 {
                    parent.refresh_cached(None, &mut budget).unwrap();
                }
            }
            let mut slice = parent.slice_rows(14, 22, &mut budget).unwrap();
            if order == 2 {
                replace(&mut slice, 14, 22, &mut budget);
            }
            slice.refresh_cached(None, &mut budget).unwrap();
            slice.append_rows(&data(22, 27, true), &mut budget).unwrap();
            slice.refresh_cached(None, &mut budget).unwrap();
            let values = slice.frame().column("ma:3").unwrap();
            for row in 14..27 {
                let local = row - 14;
                assert_eq!(values.is_valid(local), row % 3 != 1, "{row}, {order}");
                if row % 3 != 1 {
                    let sum = (0..=row).rev().filter(|i| i % 3 != 1).take(3).sum::<usize>();
                    assert_eq!(values.get_f64(local).to_bits(), (sum as f64).to_bits(), "{row}, {order}");
                }
            }
        }
    }

    #[test]
    fn an_unreferenced_exact_dtype_change_preserves_the_recursive_cursor() {
        let data = DataFrame::new(
            vec!["close".into(), "volume".into(), "open".into()],
            vec![Column::f64((1..=30).map(f64::from).collect()), Column::f64(vec![2.0; 30]),
                Column::f64(vec![8.0; 30])],
            None,
        ).unwrap();
        let name = "obv";
        let mut budget = MemoryBudget::host_default();
        let mut frame = LiveFrame::bounded(data, 6, &[name], IndicatorOptions::default(), &mut budget).unwrap();
        let proof = frame.computed_state_binding(name, false).unwrap().clone();
        frame.assign_column_with_tf("open", Column::i32(vec![8; 6]), None, &mut budget).unwrap();
        assert!(!frame.has_stale_computed());
        assert_eq!(frame.computed_state_binding(name, false), Some(&proof));
    }

    #[test]
    fn replace_column_role_rolls_back_budget_on_failure() {
        let values: Vec<f64> = (1..=32).map(|i| i as f64).collect();
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(values)], None).unwrap();
        let mut live = LiveFrame::new(df).unwrap();
        let options = IndicatorOptions::default();
        let ast = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|c| live.frame().has_column(c)).unwrap();
        let mut host = MemoryBudget::host_default();
        crate::PreparedCache::prepare_in(&live, &ast, "ema:5", 0, options, &mut host)
            .unwrap()
            .publish_in(&mut live, &mut host)
            .unwrap();
        live.compact_to(16, &mut host).unwrap();

        // Find a cap where self.source.rewrite succeeds (charging budget) or prepared_trimmed_lead
        // charges budget, then a subsequent step fails, or directly trigger a tight budget failure.
        let pos = live.frame().column_pos("close").unwrap();
        let replacement = Column::f64(vec![99.0; 16]);
        for cap in [128_u64, 256, 512, 1024, 2048] {
            let mut probe = live.try_clone(&mut MemoryBudget::host_default()).unwrap();
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let res = probe.replace_column_role(pos, "close", Some(replacement.clone()), None, 0, &mut budget);
            if res.is_err() {
                assert_eq!(
                    budget.committed(),
                    0,
                    "failed replace_column_role at cap={cap} must not leak committed budget"
                );
            }
        }
    }
}
