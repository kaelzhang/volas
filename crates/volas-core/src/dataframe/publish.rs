//! The one prepare / publish interface of a cached directive column. A refresh, a
//! replay, a new cache and a one-row advance each prepare their result aside and hand
//! it to [`DataFrame::publish_computed`], which validates the rows, stages every
//! fallible piece (endpoint copies, anchors), writes the values and only then moves the
//! cursor, the endpoints, the pending boundary and the warm-up position together. A
//! failure before the write leaves the cached column exactly as it was.
//!
//! The warm-up position (`ComputedMeta::first_present`) is a field this publication
//! keeps: every published row is scanned while the first present output is unknown,
//! so the position is recorded the first time any path produces it.

use crate::column::{Column, ColumnData};
use crate::error::{Result, VolasError};
use crate::MemoryBudget;

use super::{Anchors, Checkpoint, CheckpointRef, ComputedMeta, DataFrame, Directive, Reach, StateBuffer, StateWords};

/// The continuation a published row range leaves.
pub enum CacheStates<'a> {
    /// The carried endpoints stay as they are (a stateless recompute carries none).
    Unchanged,
    /// Endpoints as of the last published row and the row before it.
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

/// A cached result prepared aside, published as one transaction.
pub enum CachePublication<'a> {
    /// A new cached column holding `values`, which compute `directive`.
    Install {
        values: Column,
        directive: Directive,
        reach: Reach,
        states: [Option<StateBuffer>; 2],
        anchors: Vec<Checkpoint>,
    },
    /// Rows `[from, from + tail.len())`. A row range that `continues` the column's
    /// history ends on the last row and may start past the valid rows (rows the frame
    /// vouches for). Otherwise it starts at or before the valid rows, and a range from
    /// row 0 recomputed the column on this frame's own rows, so its history restarts.
    Rows {
        from: usize,
        tail: &'a Column,
        continues: bool,
        states: CacheStates<'a>,
        anchors: Vec<Checkpoint>,
        pending: Option<Option<CheckpointRef>>,
    },
    /// The value of the row after the last valid one, advanced in `session`.
    Next { value: f64, session: CacheSession },
}

enum Advanced {
    Words(StateBuffer),
    Live(Option<StateBuffer>),
}

/// The continuation of one cached column lent out for a one-row trial advance
/// ([`DataFrame::open_computed_session`]). It is published with the row's value
/// ([`CachePublication::Next`]) or handed back unchanged
/// ([`DataFrame::abort_computed_session`]). A refused step leaves it as it was.
pub struct CacheSession {
    pos: usize,
    committed: StateBuffer,
    before: Option<StateBuffer>,
    projected: bool,
    scratch: Option<StateBuffer>,
    advanced: Option<Advanced>,
}

impl CacheSession {
    /// Advance frozen state words by one row: `step` gets the frame, the words, the
    /// frame's origin and a buffer of their length, and writes the next words into it.
    pub fn step_words(
        &mut self, frame: &DataFrame, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>> {
        debug_assert!(self.advanced.is_none());
        let undo = self.before.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let mut next = self.scratch.take();
        let stepped = DataFrame::step_word_buffer(frame, &self.committed, &mut next, undo, step);
        match (stepped, next) {
            (Ok(Some(value)), Some(next)) => {
                self.advanced = Some(Advanced::Words(next));
                Ok(Some(value))
            }
            (result, next) => {
                self.scratch = next;
                result
            }
        }
    }

    /// Advance a live session in place: `open` binds the committed state, `step`
    /// advances it and keeps its last-row record. A session another frame still
    /// shares, or a frozen state, is first copied once into an admitted exclusive slot.
    /// A decline or an error restores the committed session exactly.
    pub fn step_live<T: super::LiveState<Item = ()>>(
        &mut self, frame: &DataFrame,
        open: impl FnOnce(&StateBuffer) -> Option<T>,
        step: impl FnOnce(&DataFrame, &mut T) -> Result<Option<f64>>,
    ) -> Result<Option<f64>> {
        debug_assert!(self.advanced.is_none());
        let Some(session) = open(&self.committed) else { return Ok(None) };
        // An exclusive session advances in place: it was admitted when it was created.
        let entered = self.committed.enter_live(session);
        let mut candidate = None;
        if entered.is_none() {
            let resident = StateBuffer::resident_bytes([Some(&self.committed), self.before.as_ref(), self.scratch.as_ref()]);
            StateBuffer::stage_shared_copy(&mut candidate, session, resident)?;
        }
        let slot = candidate.as_mut().unwrap_or(&mut self.committed);
        match step(frame, slot.live_slot::<T>()) {
            Ok(Some(value)) => {
                self.advanced = Some(Advanced::Live(candidate));
                Ok(Some(value))
            }
            other => {
                if let Some(prior) = entered {
                    self.committed.restore_live(prior);
                }
                other
            }
        }
    }
}

impl DataFrame {
    /// Lend out cached column `name`'s continuation for a one-row advance. `None` when
    /// the column is untracked, has no stale row, carries no state of its last valid
    /// row, or holds neither floats nor truths.
    pub fn open_computed_session(&mut self, name: &str) -> Option<CacheSession> {
        let pos = self.name_to_idx.get(name).copied()?;
        let (origin, height) = (self.origin, self.height);
        // A one-row value is a float or a truth; another dtype publishes its rows whole.
        let scalar = matches!(self.columns[pos].data, ColumnData::F64(_) | ColumnData::Bool(..));
        let meta = self.computed.get_mut(name).filter(|meta| scalar && meta.resume_ready(origin) && meta.valid_rows < height)?;
        let committed = meta.state.take().expect("a resumable column carries a state");
        // The previous-row handle of a live session is a projection, not a second owner.
        let before = meta.state_before_last.take();
        let projected = before.as_ref().is_some_and(|before| before.same_allocation(&committed));
        let before = before.filter(|_| !projected);
        let scratch = meta.scratch.take();
        Some(CacheSession { pos, committed, before, projected, scratch, advanced: None })
    }

    /// Hand back a session that did not advance: the column carries exactly the
    /// continuation it lent out.
    pub fn abort_computed_session(&mut self, name: &str, session: CacheSession) {
        let CacheSession { committed, before, projected, scratch, advanced, .. } = session;
        debug_assert!(advanced.is_none(), "an advanced session is published");
        let meta = self.computed.get_mut(name).expect("a lent session belongs to a cached column");
        meta.state_before_last = if projected { committed.previous() } else { before };
        meta.state = Some(committed);
        meta.scratch = scratch;
    }

    /// Publish a prepared cache result (see [`CachePublication`]). Every fallible step —
    /// row checks, endpoint copies, anchors — precedes the column write, and the cursor,
    /// endpoints, pending boundary and warm-up position move only with it.
    pub fn publish_computed(&mut self, name: &str, publication: CachePublication<'_>) -> Result<()> {
        match publication {
            CachePublication::Install { values, directive, reach, states: [state, before], anchors } => {
                let history = Anchors::default();
                history.keep_all(anchors)?;
                self.set_computed_column(name, values, directive, reach)?;
                self.set_computed_buffers(name, state, before);
                self.install_computed_anchors(name, history);
                Ok(())
            }
            CachePublication::Next { value, session } => {
                self.publish_next(name, value, session);
                Ok(())
            }
            CachePublication::Rows { from, tail, continues, states, anchors, pending } => {
                self.update_computed_anchors_with(name, anchors, |frame| {
                    frame.publish_rows(name, (from, tail, continues), states, pending)
                })
            }
        }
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
        computed.insert(std::sync::Arc::clone(self.computed.get_key_value(name).expect("found above").0), meta.forked(self.origin)?);
        staged.replace_computed(computed);
        staged.refresh_first_computed();
        staged.lead = self.lead.clone();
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

    fn publish_next(&mut self, name: &str, value: f64, session: CacheSession) {
        let CacheSession { pos, committed, before, scratch, advanced, .. } = session;
        let (origin, height) = (self.origin, self.height);
        let meta = self.computed.get_mut(name).expect("a lent session belongs to a cached column");
        let row = meta.valid_rows;
        debug_assert!(row < height);
        // The dtype was checked when the session was lent.
        write_scalar(&mut self.columns[pos], row, value);
        meta.note_written(&self.columns[pos], origin, row, row + 1);
        meta.valid_rows = row + 1;
        meta.state_at += 1;
        match advanced.expect("a published session advanced one row") {
            Advanced::Words(next) => {
                meta.scratch = before;
                meta.state_before_last = Some(committed);
                meta.state = Some(next);
            }
            Advanced::Live(candidate) => {
                let advanced = candidate.unwrap_or(committed);
                meta.state_before_last = advanced.previous();
                meta.state = Some(advanced);
                drop((before, scratch));
            }
        }
        #[cfg(debug_assertions)]
        self.debug_check();
    }

    fn publish_rows(
        &mut self, name: &str, (from, tail, continues): (usize, &Column, bool),
        states: CacheStates<'_>, pending: Option<Option<CheckpointRef>>,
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
        let staged = Self::stage_states(meta, states, tail, valid)?;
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
            meta.attach_endpoints(origin, states);
            if let Some(point) = staged_pending {
                meta.pending = Some(point);
            }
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
        meta: &ComputedMeta, states: CacheStates<'_>, tail: &Column, valid: usize,
    ) -> Result<Option<([Option<StateBuffer>; 2], Option<CheckpointRef>)>> {
        // A state describes the last row: a column without rows carries none, one with a
        // single row none before it.
        fn keep<S>([state, before]: [Option<S>; 2], valid: usize) -> [Option<S>; 2] {
            let before = before.filter(|_| valid > 1 && state.is_some());
            [state.filter(|_| valid > 0), before]
        }
        let resident = meta.state_bytes();
        Ok(Some(match states {
            CacheStates::Unchanged => return Ok(None),
            CacheStates::Endpoints(states) => (keep(states, valid), None),
            CacheStates::Words(words) => (StateBuffer::word_pair(keep(words, valid), resident)?, None),
            CacheStates::Replay { states, pending, budget } => {
                let states = keep(states, valid);
                super::history::stage_replay(states, pending, resident + tail.storage_bytes(), budget)?
            }
        }))
    }
}

impl ComputedMeta {
    /// Attach endpoints that describe the last valid row (and the row before it). A
    /// column without a valid row carries none, one with a single row none before it.
    pub(super) fn attach_endpoints(&mut self, origin: usize, [state, before]: [Option<StateBuffer>; 2]) {
        match self.last_valid(origin) {
            Some(at) => {
                self.state_at = at;
                self.state_before_last = before.filter(|_| at > origin && state.is_some());
                self.state = state;
            }
            None => {
                self.state = None;
                self.state_before_last = None;
            }
        }
    }
}

fn write_scalar(col: &mut Column, row: usize, value: f64) {
    match col {
        Column { data: ColumnData::Bool(buf, valid) } => {
            valid.set_in_bounds(row, buf.len(), !value.is_nan());
            buf.put(row, value != 0.0);
        }
        // The session was lent only for a float or boolean column.
        Column { data } => if let ColumnData::F64(buf) = data { buf.set(row, value) },
    }
}
