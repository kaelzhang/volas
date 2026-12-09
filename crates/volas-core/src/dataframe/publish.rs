//! The one prepare / publish interface of a cached directive column. A refresh, a
//! replay and a new cache prepare their result aside and hand it to
//! [`DataFrame::publish_computed`], which validates the rows, stages every fallible
//! piece (endpoint copies, anchors), writes the values and only then moves the cursor,
//! the endpoints, the pending boundary and the warm-up position together. A failure
//! before the write leaves the cached column exactly as it was.
//!
//! A one-row advance is [`DataFrame::advance_computed`]: the core lends the column's
//! continuation to one closure, whose step decides the next row before anything is
//! written; the core commits and publishes that row only when the closure succeeds,
//! and otherwise (an error, a decline, a panic) hands the session back unchanged. The
//! lent session is bound to that frame and column for the closure's call, so it cannot
//! be published anywhere else, kept, or swapped with another.
//!
//! The warm-up position (`ComputedMeta::first_present`) is a field this publication
//! keeps: every published row is scanned while the first present output is unknown,
//! so the position is recorded the first time any path produces it.

use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::{IndicatorOptions, MemoryBudget};

use super::{Anchors, Checkpoint, CheckpointBinding, CheckpointRef, ComputedMeta, DataFrame, Directive, Reach, StateBuffer, StateWords};

mod advance;

pub use advance::CacheSession;

/// The continuation at the cache cursor after publication. For a frame held at
/// absolute origin `O` with a cached prefix of `V` rows after publication, slot 0
/// describes the state after absolute row `O + V - 1`. Slot 1 describes the
/// state after `O + V - 2` and requires slot 0 and at least two cached held
/// rows. In a continuation, `V` is the whole held frame's height, including
/// any retained lead stored as frame rows. The length of the replacement tail
/// and the extent of a separate replay input do not determine these slots.
///
/// Core binds slots 0 and 1 to the absolute half-open intervals `since..O + V`
/// and `since..O + V - 1`, where `since` is the directive's history start.
/// A preceding hidden-history state can seed a one-row replay as a checkpoint.
pub enum CacheStates<'a> {
    /// The carried endpoints stay as they are (a stateless recompute carries none).
    Unchanged,
    /// Endpoints at the new cache cursor, in the slots described above.
    Endpoints([Option<StateBuffer>; 2]),
    /// Endpoint words, admitted when they are installed.
    Words([Option<Vec<f64>>; 2]),
    /// Frozen replay endpoints and the pending boundary the replay passed, copied
    /// under `budget` before anything is written.
    Replay {
        states: [Option<&'a StateWords>; 2],
        pending: Option<&'a Checkpoint>,
        budget: &'a mut MemoryBudget,
    },
}

/// A cached result prepared aside, published as one transaction. A one-row advance is
/// not one of them: it is published by [`DataFrame::advance_computed`] on the column it
/// was lent from, so no lent continuation can be published on another column.
pub enum CachePublication<'a> {
    /// A new cached column holding `values`, which compute `directive`.
    Install {
        values: Column,
        directive: Directive,
        reach: Reach,
        states: [Option<StateBuffer>; 2],
        anchors: Vec<Checkpoint>,
        options: IndicatorOptions,
        binding_key: Arc<str>,
        source_binding: Option<CheckpointBinding>,
    },
    /// Rows `[from, from + tail.len())`. A row range that `continues` the column's
    /// history ends on the last row and may start past the valid rows (rows the frame
    /// vouches for). Otherwise it starts at or before the valid rows, and a range from
    /// row 0 recomputed the column on this frame's own rows, so its history restarts.
    /// `source_binding` must cover `since..O + from + tail.len()`, where `since`
    /// is the resulting history start and `O` is the held frame's absolute origin.
    /// A range carrying endpoints must reach the resulting cache cursor.
    Rows {
        from: usize,
        tail: &'a Column,
        continues: bool,
        states: CacheStates<'a>,
        anchors: Vec<Checkpoint>,
        pending: Option<Option<CheckpointRef>>,
        source_binding: Option<CheckpointBinding>,
    },
    /// Replace a finite window's stale tail after recomputing it under the
    /// current raw schema. The key validator binds the registered directive
    /// against that schema. Supplied endpoints must also be freshly computed.
    RebindWindow {
        from: usize,
        tail: &'a Column,
        states: [Option<StateBuffer>; 2],
        source_binding: &'a CheckpointBinding,
        validate_key: &'a WindowKeyValidator<'a>,
    },
    /// Replay a hidden raw warm-up boundary losslessly widened to the current raw
    /// schema. The old binding identifies the exact installed boundary. The new
    /// boundary and full-frame end proof carry the new key. The directive layer
    /// checks that key against the registered directive and the frame's raw schema.
    RebindRaw(RawCheckpointRebind<'a>),
}

/// A full cache replay prepared under the new schema, including the metadata to
/// replace the old cache record. The endpoints and pending point are copied under
/// the same publication budget as for a regular replay.
pub struct RawCheckpointRebind<'a> {
    pub previous_boundary: &'a CheckpointBinding,
    pub boundary: Checkpoint,
    pub source_binding: &'a CheckpointBinding,
    pub values: Column,
    pub states: [Option<&'a StateWords>; 2],
    pub pending: Option<&'a Checkpoint>,
    pub anchors: Vec<Checkpoint>,
    pub budget: &'a mut MemoryBudget,
    pub validate_schema: &'a RawSchemaValidator<'a>,
}

type RawSchemaValidator<'a> = dyn Fn(&DataFrame, &Directive, &Checkpoint) -> Result<()> + 'a;
type WindowKeyValidator<'a> = dyn Fn(&DataFrame, &Directive, &str) -> Result<()> + 'a;

impl DataFrame {
    /// Publish a prepared cache result (see [`CachePublication`]). Every fallible step —
    /// row checks, endpoint copies, anchors — precedes the column write, and the cursor,
    /// endpoints, pending boundary and warm-up position move only with it.
    ///
    /// No other public write reaches a cached column's endpoints, anchors or pending
    /// boundary around this interface:
    ///
    /// ```compile_fail,E0624
    /// # fn around(df: &mut volas_core::DataFrame) { let _ = df.publish_rows("a", (0, &volas_core::Column::f64(vec![]), false),
    /// # volas_core::dataframe::CacheStates::Unchanged, None, 0); }
    /// ```
    ///
    /// ```compile_fail,E0624
    /// # fn around(df: &mut volas_core::DataFrame) { df.install_computed_anchors("a", volas_core::Anchors::default()); }
    /// ```
    ///
    /// ```compile_fail,E0624
    /// # fn around(df: &mut volas_core::DataFrame) { let _ = df.update_computed_anchors_with("a", Vec::new(), None, |_, _| Ok(())); }
    /// ```
    pub fn publish_computed(&mut self, name: &str, publication: CachePublication<'_>) -> Result<()> {
        match publication {
            CachePublication::Install { values, directive, reach, states, anchors, options, binding_key, source_binding } => {
                let end = self.origin.checked_add(values.len())
                    .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;
                let since = source_binding.as_ref().map_or(self.origin, |binding| binding.history_start);
                if since > self.origin || values.len() != self.height {
                    return Err(VolasError::Shape("computed values do not cover the frame".into()));
                }
                self.check_publication_source(source_binding.as_ref(), &binding_key, options, since, end, values.is_empty())?;
                self.check_publication_records(&anchors, &binding_key, options, since, end)?;
                Self::check_endpoint_slots(&states, values.len())?;
                let bindings = super::state_binding::own_state_proofs(
                    self.endpoint_bindings(&binding_key, options, since, end, &states)?,
                )?;
                let history = Anchors::default();
                history.keep_all(anchors)?;
                if self.column_pos(name).is_some_and(|pos| {
                    self.column_replacement_start(pos, name, Some(&values), Some((&binding_key, options)), 0).is_some()
                }) {
                    return Err(VolasError::Value("cache installation would change its source".into()));
                }
                self.set_computed_column(name, values, directive, reach, binding_key, options)?;
                let meta = self.computed.get_mut(name).expect("installed computed column");
                meta.since = since;
                meta.attach_endpoints(states, bindings);
                self.install_computed_anchors(name, history);
                Ok(())
            }
            CachePublication::Rows { from, tail, continues, states, anchors, pending, source_binding } => {
                let meta = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
                let end = from.checked_add(tail.len()).filter(|&end| end <= self.height)
                    .ok_or_else(|| VolasError::Shape("computed rows are outside the frame".into()))?;
                let end = self.origin + end;
                let since = if !continues && from == 0 { self.origin } else { meta.since };
                self.check_publication_source(source_binding.as_ref(), &meta.binding_key, meta.options, since, end, tail.is_empty())?;
                self.check_publication_records(&anchors, &meta.binding_key, meta.options, since, end)?;
                if let Some(point) = pending.as_ref().and_then(Option::as_ref) {
                    self.check_publication_point(point, &meta.binding_key, meta.options, since, end)?;
                }
                if let CacheStates::Replay { pending: Some(point), .. } = &states {
                    self.check_publication_point(point, &meta.binding_key, meta.options, since, end)?;
                }
                if tail.is_empty() {
                    let new_state = match &states {
                        CacheStates::Unchanged => false,
                        CacheStates::Endpoints(states) => states.iter().any(Option::is_some),
                        CacheStates::Words(words) => words.iter().any(Option::is_some),
                        CacheStates::Replay { states, pending, .. } => states.iter().any(Option::is_some) || pending.is_some(),
                    };
                    if new_state || !anchors.is_empty() || pending.as_ref().is_some_and(Option::is_some) {
                        return Err(VolasError::Value("an empty computed range cannot publish continuation records".into()));
                    }
                    if matches!(pending, Some(None)) {
                        self.computed.get_mut(name).expect("tracked above").pending = None;
                    }
                    return Ok(());
                }
                let anchor_cap = match &states {
                    CacheStates::Replay { budget, .. } => {
                        Some(budget.remaining().saturating_sub(tail.allocated_bytes()) as u64)
                    }
                    _ => None,
                };
                self.update_computed_anchors_with(name, anchors, anchor_cap, |frame, anchor_bytes| {
                    frame.publish_rows(name, (from, tail, continues), states, pending, anchor_bytes)
                })
            }
            CachePublication::RebindWindow { from, tail, states, source_binding, validate_key } => {
                self.publish_window_rebind(name, (from, tail), states, source_binding, validate_key)
            }
            CachePublication::RebindRaw(rebind) => self.publish_raw_rebind(name, rebind),
        }
    }

    fn publish_window_rebind(
        &mut self, name: &str, (from, tail): (usize, &Column), states: [Option<StateBuffer>; 2],
        source_binding: &CheckpointBinding, validate_key: &WindowKeyValidator<'_>,
    ) -> Result<()> {
        let pos = self.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
        let meta = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
        let (origin, height) = (self.origin, self.height);
        let key = &source_binding.key;
        let since = source_binding.history_start;
        if meta.reach.history.recursive() || *key == meta.binding_key
            || (since != meta.since && !(from == 0 && since == origin))
        {
            return Err(VolasError::Value("computed window cannot rebind its history".into()));
        }
        if from > meta.valid_rows || tail.is_empty() || from.checked_add(tail.len()) != Some(height) {
            return Err(VolasError::Shape("computed window tail does not cover its stale range".into()));
        }
        validate_key(self, &meta.directive, key)?;
        self.check_publication_source(Some(source_binding), key, meta.options, since, origin + height, false)?;
        Self::check_endpoint_slots(&states, height)?;
        let bindings = super::state_binding::own_state_proofs(
            self.endpoint_bindings(key, meta.options, since, origin + height, &states)?,
        )?;
        self.columns[pos].write_rows(from, tail)?;

        let meta = self.computed.get_mut(name).expect("validated cached column");
        let was_raw = meta.has_raw_checkpoint();
        let first_present = meta.first_present_before(origin + from);
        meta.restart_history(since);
        meta.binding_key = Arc::clone(key);
        meta.first_present = first_present;
        meta.attach_endpoints(states, bindings);
        meta.valid_rows = height;
        meta.note_written(&self.columns[pos], origin, from, height);
        self.adjust_raw_checkpoints(was_raw, false);
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    fn publish_raw_rebind(&mut self, name: &str, rebind: RawCheckpointRebind<'_>) -> Result<()> {
        let RawCheckpointRebind {
            previous_boundary, boundary, source_binding, values, states, pending, anchors, budget, validate_schema,
        } = rebind;
        let pos = self.column_pos(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
        let meta = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?;
        let invalid_boundary = || VolasError::Value("raw rebind does not match the retained boundary".into());
        let old = meta.checkpoint.as_deref().ok_or_else(invalid_boundary)?;
        self.validate_checkpoint(meta, old)?;
        let (origin, height) = (self.origin, self.height);
        let (since, end, options) = (meta.since, origin + height, meta.options);
        let binding = boundary.binding();
        let key = binding.key.clone();
        let vouched = origin + meta.valid_rows;
        if old.binding() != previous_boundary || previous_boundary.covered != binding.covered
            || key == meta.binding_key
        {
            return Err(invalid_boundary());
        }
        self.check_publication_point(&boundary, &key, options, since, vouched)?;
        if !self.normalized_raw_boundary(old, &boundary) {
            return Err(invalid_boundary());
        }
        validate_schema(self, &meta.directive, &boundary)?;
        if values.is_empty() || values.len() != height {
            return Err(VolasError::Shape("raw rebind values must cover the whole frame".into()));
        }
        values.check_layout()?;
        self.check_publication_source(Some(source_binding), &key, options, since, end, false)?;
        self.check_publication_records(&anchors, &key, options, since, end)?;
        if let Some(point) = pending {
            self.check_publication_point(point, &key, options, since, end)?;
        }
        Self::check_endpoint_slots(&states, height)?;

        let resident = values.allocated_bytes() + meta.state_bytes() + old.allocated_bytes()
            + CheckpointRef::HEADER_BYTES as u128;
        let staged_resident = resident + boundary.allocated_bytes() + pending.map_or(0, Checkpoint::allocated_bytes);
        let mut budget = budget.scope();
        let checkpoint = CheckpointRef::admit_owned(boundary, resident, &mut budget)?;
        let cap = budget.remaining().saturating_sub(staged_resident) as u64;
        let history = Anchors::default();
        let (states, pending, bindings) = history.keep_all_after(anchors, Some(cap), |anchor_bytes| {
            let proof_bytes = if states[0].is_some() { super::state_binding::STATE_PROOF_BYTES } else { 0 };
            let resident = staged_resident + anchor_bytes + proof_bytes;
            budget.check_transient(height, resident, "raw checkpoint rebind")?;
            let bindings = super::state_binding::own_state_proofs(
                self.endpoint_bindings(&key, options, since, end, &states)?,
            )?;
            let (states, pending) = super::history::stage_replay(states, pending, resident, &mut budget)?;
            Ok((states, pending, bindings))
        })?;

        if self.columns[pos].dtype() != values.dtype() {
            Arc::make_mut(&mut self.names);
        }
        self.columns[pos] = values;
        let meta = self.computed.get_mut(name).expect("validated cached column");
        meta.binding_key = key;
        meta.checkpoint = Some(checkpoint);
        meta.checkpoint_raw_rows = 0;
        meta.lost = None;
        meta.pending = pending;
        meta.anchors = history;
        meta.attach_endpoints(states, bindings);
        meta.valid_rows = height;
        meta.note_written(&self.columns[pos], origin, 0, height);
        budget.commit();
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    fn normalized_raw_boundary(&self, old: &Checkpoint, new: &Checkpoint) -> bool {
        old.raw_span().is_some() && old.raw_span() == new.raw_span() && old.raw.len() == new.raw.len()
            && old.raw.iter().all(|(name, before)| {
                let Ok(visible) = self.column(name) else { return false };
                new.raw.iter().any(|(input, after)| {
                    input == name && after.dtype() == visible.dtype() && !self.is_computed(name)
                        && after.len() == before.len()
                        && super::computed::same_lossless_prefix(before, after, before.len())
                })
            })
            && old.raw.iter().any(|(name, before)| self.column(name).is_ok_and(|column| column.dtype() != before.dtype()))
    }

    fn check_publication_source(
        &self, binding: Option<&CheckpointBinding>, key: &str, options: IndicatorOptions,
        since: usize, end: usize, empty: bool,
    ) -> Result<()> {
        let valid = match binding {
            None => empty,
            Some(binding) => binding.covered.end == end
                && binding.same_history(key, options, since) && self.proves_checkpoint(binding),
        };
        if !valid {
            return Err(VolasError::Value("computed publication does not match its source".into()));
        }
        Ok(())
    }

    fn check_publication_point(
        &self, point: &Checkpoint, key: &str, options: IndicatorOptions, since: usize, end: usize,
    ) -> Result<()> {
        if !point.valid_record() || point.binding().covered.end > end
            || !point.binding().same_history(key, options, since) || !self.proves_checkpoint(point.binding())
        {
            return Err(VolasError::Value("computed publication has an invalid checkpoint".into()));
        }
        Ok(())
    }

    fn check_publication_records(
        &self, anchors: &[Checkpoint], key: &str, options: IndicatorOptions, since: usize, end: usize,
    ) -> Result<()> {
        for point in anchors {
            self.check_publication_point(point, key, options, since, end)?;
            self.check_anchor_endpoint(point)?;
        }
        Ok(())
    }

    fn check_endpoint_slots<T>(states: &[Option<T>; 2], valid: usize) -> Result<()> {
        if (states[0].is_some() && valid == 0) || (states[1].is_some() && (valid < 2 || states[0].is_none())) {
            return Err(VolasError::Value("computed states do not match the output extent".into()));
        }
        Ok(())
    }

    /// Rows `[0, end)` of this frame staged to refresh cached column `name` alone: its
    /// data, origin, lead and that column's cache record, whose valid rows lie inside
    /// them. Its result is published here with [`computed_tail`](Self::computed_tail).
    #[doc(hidden)]
    pub fn stage_prefix(&self, name: &str, end: usize) -> Result<DataFrame> {
        let meta = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))?;
        debug_assert!(meta.valid_rows <= end && end <= self.height);
        let mut staged = self.derive_slice(0, end, super::Derivation::Continue)?;
        let mut computed = crate::SeededHashMap::default();
        let end_at = self.origin + end;
        let mut record = meta.forked(self.origin)?;
        record.checkpoint = self.selection_point(record.checkpoint.filter(|point| point.position() < end_at), end_at, end > 0)?;
        record.pending = self.selection_point(record.pending.filter(|point| point.position() < end_at), end_at, end > 0)?;
        computed.insert(self.computed.get_key_value(name).expect("found above").0.clone(), record);
        staged.replace_computed(computed);
        staged.refresh_first_computed();
        staged.lead = self.lead.clone();
        staged.source = self.source.select(
            self.origin - self.lead_rows()..self.origin + end,
            meta.checkpoint.iter().chain(&meta.pending)
                .filter(|point| point.position() < self.origin + end)
                .map(|point| point.source_rows()),
            &mut MemoryBudget::host_default(),
        )?;
        Ok(staged)
    }

    /// Cached column `name`'s rows from `from` through its last valid row and the
    /// endpoints it carries: what a refresh of a staged frame publishes on its source.
    #[doc(hidden)]
    pub fn computed_tail(&self, name: &str, from: usize) -> Result<(Column, [Option<StateBuffer>; 2])> {
        let meta = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))?;
        let tail = self.column(name)?.slice(from, meta.valid_rows)?;
        Ok((tail, [meta.state.clone(), meta.state_before_last.clone()]))
    }

    fn publish_rows(
        &mut self, name: &str, (from, tail, continues): (usize, &Column, bool),
        states: CacheStates<'_>, pending: Option<Option<CheckpointRef>>, anchor_bytes: u128,
    ) -> Result<()> {
        let pos = self
            .column_pos(name)
            .filter(|_| self.computed.contains_key(name))
            .ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))?;
        let (origin, height) = (self.origin, self.height);
        let len = tail.len();
        let end = from.checked_add(len).filter(|&end| end <= height);
        let meta = &self.computed[name];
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
        #[cfg(test)]
        super::computed::WRITE_CURSOR_LOOKUPS.with(|lookups| lookups.set(lookups.get() + 1));
        let end = from + len;
        let valid = if continues { height } else { meta.valid_rows.max(end) };
        let growth = if matches!(&states, CacheStates::Replay { .. })
            && self.columns[pos].dtype() == tail.dtype() && tail.dtype() != crate::DType::Utf8
        {
            self.columns[pos].scatter_growth_bytes(from, tail.has_missing())?
        } else {
            0
        };
        if end < valid && !matches!(&states, CacheStates::Unchanged) {
            return Err(VolasError::Value("computed states do not reach the cache cursor".into()));
        }
        let staged = Self::stage_states(meta, states, tail, valid, growth + anchor_bytes)?;
        let since = if !continues && from == 0 { origin } else { meta.since };
        let bindings = staged.as_ref().map(|(states, _)| {
            super::state_binding::own_state_proofs(
                self.endpoint_bindings(&meta.binding_key, meta.options, since, origin + valid, states)?,
            )
        }).transpose()?;
        let column = &mut self.columns[pos];
        let dtype = column.dtype();
        column.write_rows(from, tail).map_err(|err| match err {
            VolasError::DType(_) => VolasError::DType(format!(
                "computed tail dtype {} does not match column \"{name}\" dtype {dtype}",
                tail.dtype()
            )),
            other => other,
        })?;
        let meta = self.computed.get_mut(name).expect("tracked above");
        let mut cleared_raw_checkpoint = false;
        if !continues && from == 0 && meta.since != origin {
            cleared_raw_checkpoint = meta.has_raw_checkpoint();
            meta.restart_history(origin);
            meta.note_written(&self.columns[pos], origin, 0, valid);
        } else {
            meta.note_written(&self.columns[pos], origin, from, end);
        }
        meta.valid_rows = valid;
        if let Some((states, staged_pending)) = staged {
            meta.attach_endpoints(states, bindings.expect("staged endpoints"));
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
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    /// Stage the endpoints a row range leaves before its write: endpoints as of the
    /// last of `valid` rows and the row before it. `None` keeps the carried ones.
    #[allow(clippy::type_complexity)]
    fn stage_states(
        meta: &ComputedMeta, states: CacheStates<'_>, tail: &Column, valid: usize, growth: u128,
    ) -> Result<Option<([Option<StateBuffer>; 2], Option<CheckpointRef>)>> {
        let resident = meta.state_bytes();
        Ok(Some(match states {
            CacheStates::Unchanged => return Ok(None),
            CacheStates::Endpoints(states) => {
                Self::check_endpoint_slots(&states, valid)?;
                (states, None)
            }
            CacheStates::Words(words) => {
                Self::check_endpoint_slots(&words, valid)?;
                (StateBuffer::word_pair(words, resident)?, None)
            }
            CacheStates::Replay { states, pending, budget } => {
                Self::check_endpoint_slots(&states, valid)?;
                super::history::stage_replay(states, pending, resident + tail.allocated_bytes() + growth, budget)?
            }
        }))
    }
}

impl ComputedMeta {
    /// Attach endpoints that describe the last valid row (and the row before it). A
    /// column without a valid row carries none, one with a single row none before it.
    pub(super) fn attach_endpoints(
        &mut self, [state, before]: [Option<StateBuffer>; 2],
        bindings: Option<super::state_binding::StateProofs>,
    ) {
        self.state = state;
        self.state_before_last = before;
        self.state_bindings = bindings;
    }
}
