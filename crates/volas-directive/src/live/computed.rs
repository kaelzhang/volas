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
            .saturating_add(self.checkpoint.as_ref().map_or(0, |cp| cp.retained_bytes()))
            .saturating_add(self.pending.as_ref().map_or(0, |cp| cp.retained_bytes()))
            .saturating_add(self.anchors.retained_bytes())
    }

    pub(super) fn charged_state_bytes(&self, budget: &MemoryBudget) -> u128 {
        let mut owned = if self.anchors.forked_state & Anchors::FORKED_ENDPOINTS != 0 {
            0
        } else {
            match (self.state.as_ref(), self.state_before_last.as_ref()) {
                (Some(a), Some(b)) if a.same_allocation(b) => a.charged_state_bytes(budget),
                (Some(a), Some(b)) => a
                    .charged_state_bytes(budget)
                    .saturating_add(b.charged_state_bytes(budget)),
                (Some(a), None) | (None, Some(a)) => a.charged_state_bytes(budget),
                (None, None) => 0,
            }
        };
        if self.anchors.forked_state & Anchors::FORKED_CHECKPOINTS == 0 {
            if let Some(cp) = &self.checkpoint {
                owned = owned.saturating_add(cp.charged_state_bytes(budget));
            }
            if let Some(cp) = &self.pending {
                owned = owned.saturating_add(cp.charged_state_bytes(budget));
            }
        }
        if self.anchors.forked_state & Anchors::FORKED_ANCHORS == 0 {
            owned = owned.saturating_add(self.anchors.charged_state_bytes(budget));
        }
        owned
    }

    /// Invariant: `self.first_present` is always `None` or `Some(at)` with `at >= self.since`.
    pub(super) fn first_present_before(&self, end: usize) -> Option<usize> {
        self.first_present.filter(|&at| at >= self.since && at < end)
    }

    pub(super) fn restore_first_present(&mut self, at: Option<usize>) {
        self.first_present = at.filter(|&p| p >= self.since);
    }

    pub(super) fn note_written(&mut self, col: &Column, origin: usize, from: usize, end: usize) {
        if self.first_present.is_some_and(|f| f < origin + from) {
            return;
        }
        let found = (from..end).find(|&i| col.is_valid(i)).map(|i| origin + i);
        if found.is_some() || self.first_present.is_some_and(|f| f < origin + end) {
            self.first_present = found;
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
        self.checkpoint = None;
        self.pending = None;
        self.anchors = Anchors::default();
        self.lost = None;
    }

    fn rewind_endpoint(&mut self, at: usize, row: usize) {
        self.first_present = self.first_present.filter(|&first| first >= self.since && first < at);
        if self.valid_rows <= row { return; }
        self.valid_rows = row;
        let before = row > 0 && self.proof_at(at, false).is_some();
        self.state = self.state_before_last.take().filter(|_| before);
        if self.state.is_none() {
            self.state_bindings = None;
        }
    }

    pub(super) fn matches_binding(&self, binding: &CheckpointBinding) -> bool {
        binding.same_history(&self.binding_key, self.options, self.since)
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
        first_present: meta.first_present,
    }
}

impl LiveFrame {
    #[inline]
    pub(super) fn adjust_raw_checkpoints(&mut self, was_raw: bool, is_raw: bool) {
        if was_raw != is_raw {
            if is_raw {
                self.raw_checkpoints += 1;
            } else {
                self.raw_checkpoints -= 1;
            }
        }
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
        self.adjust_raw_checkpoints(removed.has_raw_checkpoint(), false);
        self.refresh_first_computed();
    }

    #[doc(hidden)]
    pub fn set_computed(&mut self, name: &str, directive: Ast, reach: Reach) -> Result<()> {
        let Some(pos) = self.frame.column_pos(name) else { return Ok(()) };
        self.check_computed_positions()?;
        self.replace_column_role(pos, name, None, Some((directive, reach, Arc::from(name), Default::default())), 0, &mut MemoryBudget::host_default())
    }

    pub(super) fn replace_column_role(
        &mut self,
        pos: usize,
        name: &str,
        values: Option<Column>,
        computed: Option<(Ast, Reach, Arc<str>, IndicatorOptions)>,
        protected_rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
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
            self.record_computed(name, identity);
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
                    || lossless_widening(column.dtype(), col.dtype())
                    || same_exact_f64_to_i64_prefix(column, col, height)) =>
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

    pub(super) fn record_computed(
        &mut self,
        name: &str,
        (directive, reach, binding_key, options): (Ast, Reach, Arc<str>, IndicatorOptions),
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
                anchors: Anchors::default(),
                lost: None,
                first_present: None,
            },
        ) {
            self.adjust_raw_checkpoints(old.has_raw_checkpoint(), false);
        }
        let origin = self.origin;
        if let (Some(pos), Some(meta)) = (self.frame.column_pos(name), self.computed.get_mut(name)) {
            meta.note_written(&self.frame.columns()[pos], origin, 0, height);
        }
        self.refresh_first_computed();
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
        if !point.valid_record() || !meta.matches_binding(point.binding()) || !self.proves_checkpoint(point.binding()) {
            return Err(VolasError::Value("checkpoint does not match the computed column or its source".into()));
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn computed_state_bytes(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, |meta| meta.state_bytes())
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
    pub fn copy_computed_checkpoint_words(&self, name: &str) -> Result<Option<Vec<f64>>> {
        self.copy_computed_checkpoint_words_in(name, &mut MemoryBudget::host_default())
    }

    pub(crate) fn copy_computed_checkpoint_words_in(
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
        self.computed.get(name)?.first_present
    }

    #[doc(hidden)]
    pub fn computed_warmed_at(&self, name: &str, row: usize) -> bool {
        self.computed.get(name).is_some_and(|meta| {
            if meta.first_present.is_none_or(|first| first > row) || meta.lost.is_some() {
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
        debug_assert_eq!(last_row + 1, self.frame.height());
        self.invalidate_cached_suffix(self.origin + last_row, StaleCause::Append);
    }

    pub(super) fn remove_computed_role(&mut self, col: usize) {
        let name = self.frame.names()[col].clone();
        if let Some(old) = self.computed.remove(name.as_str()) {
            self.frame.bump_schema_identity();
            self.on_computed_removed(old);
        }
    }

    #[doc(hidden)]
    pub fn invalidate_computed_on_write(&mut self, written_name: &str) -> Result<()> {
        let Some(pos) = self.frame.column_pos(written_name) else { return Ok(()); };
        let at = self.changed_column_start(written_name);
        let mut budget = MemoryBudget::host_default();
        let source = self.source.rewrite(at, self.origin + self.frame.height(), &mut budget)?;
        let anchors = self.prepare_cached_suffix_in(at, &mut budget)?;
        let next_lead = self.prepared_trimmed_lead(|k| k == written_name, &mut budget)?;
        self.remove_computed_role(pos);
        if let Some(lead) = next_lead {
            self.lead = lead;
        }
        self.source = source;
        self.install_kept_anchors(anchors);
        self.invalidate_cached_suffix(at, StaleCause::Write);
        Ok(())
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
        let mut removed_raw = 0;
        for meta in self.computed.values_mut() {
            if meta.checkpoint.as_ref().is_some_and(|point| point.position() >= at) {
                removed_raw += usize::from(meta.has_raw_checkpoint());
                meta.checkpoint = None;
            }
            if meta.pending.as_ref().is_some_and(|point| point.position() >= at) {
                meta.pending = None;
            }
            meta.rewind_endpoint(at, row);
        }
        self.raw_checkpoints -= removed_raw;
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

fn lossless_widening(old: DType, new: DType) -> bool {
    old != new && Column::history_join_dtype(old, new).is_ok_and(|dtype| dtype == new)
}

fn same_exact_f64_to_i64_prefix(old: &Column, new: &Column, rows: usize) -> bool {
    if old.dtype() != DType::F64 {
        return false;
    }
    let Some(i64s) = new.as_i64() else {
        return false;
    };
    (0..rows).all(|row| match (old.is_valid(row), new.is_valid(row)) {
        (false, false) => true,
        (true, true) => {
            let was = old.get_f64(row);
            let now = i64s[row];
            was.is_finite() && was.fract() == 0.0 && (now as f64) == was
        }
        _ => false,
    })
}

pub(super) fn same_protected_prefix(old: &Column, new: &Column, rows: usize) -> bool {
    if same_exact_f64_to_i64_prefix(old, new, rows) {
        return true;
    }
    if old.dtype() != DType::F64 || new.dtype() != DType::F32 {
        return same_lossless_prefix(old, new, rows);
    }
    (0..rows).all(|row| match (old.is_valid(row), new.is_valid(row)) {
        (false, false) => true,
        (true, true) => {
            let was = old.get_f64(row);
            let now = new.get_f64(row);
            was.to_bits() == now.to_bits() || (was.is_nan() && now.is_nan())
        }
        _ => false,
    })
}

pub(super) fn same_lossless_prefix(old: &Column, new: &Column, rows: usize) -> bool {
    if old.dtype() == new.dtype() {
        return (0..rows).all(|row| same_cell(old, row, new, row));
    }
    let float = new.dtype() == DType::F64;
    if !lossless_widening(old.dtype(), new.dtype()) || float && old.inexact_i64_for_float(0, rows).is_some() {
        return false;
    }
    (0..rows).all(|row| {
        let present = old.is_valid(row);
        present == new.is_valid(row) && (!present || if float {
            old.get_f64(row).to_bits() == new.get_f64(row).to_bits()
        } else {
            old.membership_key(row) == new.membership_key(row)
        })
    })
}

pub(super) fn same_cell(left: &Column, row: usize, right: &Column, other: usize) -> bool {
    if !left.is_valid(row) || !right.is_valid(other) {
        return left.is_valid(row) == right.is_valid(other);
    }
    match (left.dtype(), right.dtype()) {
        (DType::F64, DType::F64) | (DType::F32, DType::F32) => {
            left.get_f64(row).to_bits() == right.get_f64(other).to_bits()
        }
        _ => left.cell_key(row) == right.cell_key(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::DataFrame;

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
