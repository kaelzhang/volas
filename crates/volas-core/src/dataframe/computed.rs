//! The materialized-directive (computed) column cache lifecycle on a
//! [`DataFrame`]: recording a cached directive result, tracking staleness
//! after an append, incrementally refreshing its tail, and invalidating it on
//! a manual write. The cache (`DataFrame::computed`) is private frame state;
//! these methods own its invariants:
//! - rows `[0, valid_rows)` hold valid values, and only a contiguous extension of
//!   them (a write starting at or before `valid_rows`, ending inside the frame) moves
//!   the cursor;
//! - a carried state is resumed only from the row it describes (`state_at`), which is
//!   the last valid row;
//! - warm-up is counted on the column's processed history (`since` to the last valid
//!   row, absolute positions), never on a slice's local row numbers.

use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};

use super::{Anchors, ComputedMeta, DataFrame, Directive, Reach, StateBuffer, STALE_BY_APPEND, STALE_BY_WRITE};

#[cfg(test)]
thread_local! { pub(super) static WRITE_CURSOR_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// A stale cached column as the refresh reads it: its name, bound directive, reach,
/// valid-row cursor, and whether its processed history is past the warm-up
/// ([`ComputedMeta::warm`]).
/// `Name` defaults to `String`; shared snapshots use `Arc<str>` without copying names.
#[derive(Clone, Debug)]
pub struct StaleComputed<Name = String> {
    /// The column (= its canonical directive), owned or shared by the snapshot.
    pub name: Name,
    /// The bound directive it computes.
    pub directive: Directive,
    /// The rows the column reads around its own.
    pub reach: Reach,
    /// Rows `[0, valid_rows)` hold valid values.
    pub valid_rows: usize,
    /// The absolute position of the row the column's history starts at
    /// ([`ComputedMeta::since`]): before this frame's row 0 when the frame dropped it.
    pub since: usize,
    /// More than `lookback` rows of the column's history are processed.
    pub warm: bool,
    /// Whether the carried state describes this snapshot's last valid row.
    /// The step checks the live cursor again before using its words.
    #[doc(hidden)]
    pub state_ready: bool,
    /// The absolute position of the column's first present output, once one was
    /// published ([`DataFrame::computed_first_present`]).
    pub first_present: Option<usize>,
}

impl ComputedMeta {
    pub(super) fn resume_ready(&self, origin: usize) -> bool {
        self.state.is_some() && self.last_valid(origin) == Some(self.state_at)
    }

    #[inline]
    pub(super) fn has_raw_checkpoint(&self) -> bool {
        self.checkpoint.as_ref().is_some_and(|cp| cp.has_raw_rows())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn restart_history(&mut self, origin: usize) {
        self.since = origin;
        // An output before the frame's rows still ended the series' warm-up.
        self.first_present = self.first_present.filter(|&at| at < origin);
        self.state = None;
        self.state_before_last = None;
        self.checkpoint = None;
        self.pending = None;
        self.anchors = Anchors::default();
        self.lost = None;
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

impl DataFrame {
    /// Adjust `raw_checkpoints` in O(1) when one cached column's checkpoint changes
    /// between holding raw warm-up rows (`was_raw`) and not (`is_raw`).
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

    /// Install a freshly built `computed` map and count its raw warm-up checkpoints
    /// in one linear pass.
    pub(super) fn replace_computed(
        &mut self,
        computed: crate::seeded_hash::SeededHashMap<Arc<str>, ComputedMeta>,
    ) {
        self.raw_checkpoints = computed.values().filter(|meta| meta.has_raw_checkpoint()).count();
        self.computed = computed;
    }

    /// Re-derive `first_computed` after the set of cached columns changed.
    pub(super) fn refresh_first_computed(&mut self) {
        self.first_computed = self.computed.keys().filter_map(|k| self.name_to_idx.get(k.as_ref()).copied()).min();
    }

    /// Maintain derived cache metadata after removing one entry from `computed`.
    pub(super) fn on_computed_removed(&mut self, removed: ComputedMeta) {
        self.adjust_raw_checkpoints(removed.has_raw_checkpoint(), false);
        self.refresh_first_computed();
    }

    /// Record that column `name` is a materialized result of `directive` (valid for all
    /// current rows), its history starting at this frame's row 0, reading `reach` rows
    /// around its own. An absent column name leaves the frame unchanged. Positions
    /// outside the float64-exact range are rejected before marking a column.
    /// A data column's raw lead is released. If a raw checkpoint, pending
    /// checkpoint or anchor reads the column, the call returns `VolasError::Value`.
    pub fn set_computed(&mut self, name: &str, directive: Directive, reach: Reach) -> Result<()> {
        let Some(pos) = self.column_pos(name) else { return Ok(()) };
        self.check_computed_positions()?;
        self.replace_column_role(pos, name, None, Some((directive, reach)))
    }

    /// Prepare history before publishing a whole-column write or marking existing
    /// values as computed. Replacing a cache starts its history at the current origin.
    pub(super) fn replace_column_role(
        &mut self, pos: usize, name: &str, values: Option<Column>, computed: Option<(Directive, Reach)>,
    ) -> Result<()> {
        let was_computed = self.is_computed(name);
        let promoting = !was_computed && computed.is_some();
        let anchors = if promoting {
            self.prepare_raw_history_for_promotion(name, values.is_none())?
        } else {
            if let Some(col) = &values {
                // A data write must still join the historical rows the frame keeps.
                self.check_lead_dtype(name, col)?;
                self.check_checkpoint_dtype(name, col)?;
            }
            Vec::new()
        };
        let next_lead = if was_computed {
            self.prepared_trimmed_lead(|k| k == name)?
        } else {
            None
        };
        if promoting {
            Arc::make_mut(&mut self.names); // cached fold layouts may no longer write this column
            self.discard_raw_lead_column(name);
            for (cached, anchors) in anchors {
                self.computed.get_mut(cached.as_ref()).expect("prepared cache").anchors = anchors;
            }
        }
        if let Some(lead) = next_lead {
            self.lead = lead;
        }
        if let Some(col) = values {
            if self.columns[pos].dtype() != col.dtype() {
                Arc::make_mut(&mut self.names);
            }
            self.columns[pos] = col;
            if computed.is_none() {
                self.remove_computed_role(pos);
            }
            self.stale_every_computed();
        }
        if let Some((directive, reach)) = computed {
            self.record_computed(name, directive, reach);
        }
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn prepare_raw_history_for_promotion(&self, name: &str, keep_anchors: bool) -> Result<Vec<(Arc<str>, Anchors)>> {
        // A raw checkpoint needs all of its operands when replayed. Dropping just
        // one operand would leave a structurally valid but unusable checkpoint.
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
            let anchors = meta.anchors.frozen_without_raw_column(name)?.ok_or_else(refuse)?;
            if keep_anchors {
                frozen.push((Arc::clone(cached), anchors));
            }
        }
        Ok(frozen)
    }

    /// Install metadata after the column and its retained raw history are prepared.
    pub(super) fn record_computed(&mut self, name: &str, directive: Directive, reach: Reach) {
        if let Some(old) = self.computed.insert(
            Arc::from(name),
            ComputedMeta {
                directive,
                reach,
                valid_rows: self.height,
                state: None,
                state_before_last: None,
                since: self.origin,
                state_at: 0,
                scratch: None,
                checkpoint: None,
                pending: None,
                anchors: Anchors::default(),
                lost: None,
                first_present: None,
            },
        ) {
            self.adjust_raw_checkpoints(old.has_raw_checkpoint(), false);
        }
        let (origin, height) = (self.origin, self.height);
        if let (Some(pos), Some(meta)) = (self.name_to_idx.get(name), self.computed.get_mut(name)) {
            meta.note_written(&self.columns[*pos], origin, 0, height);
        }
        self.refresh_first_computed();
    }

    /// Attach (or replace) both carried states of a cached column: `state` as of its
    /// last valid row and `before_last` as of the row before it (see [`ComputedMeta`]).
    /// A column with no valid row carries none; one with a single valid row no state
    /// before it. No-op if `name` is not a tracked computed column.
    pub fn set_computed_states(
        &mut self,
        name: &str,
        state: Option<Vec<f64>>,
        before_last: Option<Vec<f64>>,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name) else { return Ok(()); };
        let last = meta.last_valid(self.origin);
        let before_last = before_last.filter(|_| state.is_some() && last.is_some_and(|at| at > self.origin));
        let [state, before_last] = StateBuffer::word_pair([state.filter(|_| last.is_some()), before_last], meta.state_bytes())?;
        self.set_computed_buffers(name, state, before_last);
        Ok(())
    }

    /// Attach the endpoints of a completed continuation at the cache cursor.
    #[doc(hidden)]
    pub fn set_computed_buffers(
        &mut self,
        name: &str,
        state: Option<StateBuffer>,
        before_last: Option<StateBuffer>,
    ) {
        let origin = self.origin;
        if let Some(meta) = self.computed.get_mut(name) {
            meta.attach_endpoints(origin, [state, before_last]);
        }
    }

    /// Capacity of the old endpoints and scratch that coexist with a recompute.
    #[doc(hidden)]
    pub fn computed_state_bytes(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, |meta| meta.state_bytes())
    }

    pub(super) fn step_word_buffer(
        frame: &DataFrame, prev: &StateBuffer, scratch: &mut Option<StateBuffer>, undo: u128,
        step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>> {
        let scratch_bytes = scratch.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let snapshot;
        let (words, encoded) = if let Some(words) = prev.words() {
            (words, 0)
        } else {
            snapshot = prev.copy_snapshot(undo + scratch_bytes, &mut crate::MemoryBudget::host_default())?;
            (snapshot.as_ref(), size_of_val(snapshot.as_ref()) as u128)
        };
        let next = StateBuffer::scratch_words(scratch, words.len(), prev.allocated_bytes() + undo + encoded)?;
        Ok(step(frame, words, frame.origin, next))
    }

    /// Whether this frame carries any cached directive column.
    #[inline]
    pub fn has_computed(&self) -> bool {
        !self.computed.is_empty()
    }

    /// Whether the recorded stale cause is a column write rather than an append.
    #[doc(hidden)]
    #[inline]
    pub fn is_stale_by_write(&self) -> bool {
        self.stale_by == STALE_BY_WRITE
    }

    /// Whether any materialized directive column is stale (its `valid_rows` lags
    /// `height` after an `append`), i.e. a bulk read would see NaN until `fulfill`.
    pub fn has_stale_computed(&self) -> bool {
        self.computed.values().any(|m| m.valid_rows < self.height)
    }

    /// What left a cached column stale — "an append" or "a column write" — or `None`
    /// while every cached column is fresh.
    pub fn stale_cause(&self) -> Option<&'static str> {
        self.has_stale_computed().then_some(self.stale_by)
    }

    /// Borrow a cached column's already frozen resume state and the frame's origin — the
    /// `(&[f64], usize)` the resume kernels read — **without cloning** the state
    /// `Vec`. Lets the live refresh / rollover-finalize loops continue the recursion
    /// straight off the stored state instead of snapshotting a per-column copy.
    /// `None` if `name` is untracked or carries no state of its last valid row.
    pub fn computed_resume_state(&self, name: &str) -> Option<(&[f64], usize)> {
        Some((self.computed_resume_buffer(name)?.words()?, self.origin))
    }

    /// Copy the current words for a checkpoint while its source is still resident.
    #[doc(hidden)]
    pub fn copy_computed_checkpoint_words(&self, name: &str) -> Result<Option<Vec<f64>>> {
        self.computed_resume_buffer(name).map(|state| {
            let resident = self.computed_resume_resident(name) + super::StateWords::OWNED_HEADER_BYTES;
            state.copy_snapshot(resident, &mut crate::MemoryBudget::host_default()).map(super::StateSnapshot::into_owned)
        }).transpose()
    }

    /// Access the current continuation without freezing any live activity.
    #[doc(hidden)]
    pub fn computed_resume_buffer(&self, name: &str) -> Option<&StateBuffer> {
        let meta = self.computed.get(name)?;
        if !meta.resume_ready(self.origin) {
            return None;
        }
        meta.state.as_ref()
    }

    /// Bytes of undo and scratch states held beside the resume state during a
    /// block refresh. A projection of the resume state's own session is free.
    #[doc(hidden)]
    pub fn computed_resume_resident(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, |meta| {
            meta.state_bytes() - StateBuffer::resident_bytes([meta.state.as_ref()])
        })
    }

    /// The absolute position of the row cached column `name`'s history starts at
    /// ([`ComputedMeta::since`]), if it is one.
    pub fn computed_since(&self, name: &str) -> Option<usize> {
        Some(self.computed.get(name)?.since)
    }

    /// The bound directive the cached column computes.
    pub fn computed_directive(&self, name: &str) -> Option<&Directive> {
        self.computed.get(name).map(|meta| &meta.directive)
    }

    /// The absolute position of cached column `name`'s first present value — where its
    /// warm-up ended — if one has been computed.
    pub fn computed_first_present(&self, name: &str) -> Option<usize> {
        self.computed.get(name)?.first_present
    }

    /// Whether the cached column has warmed up by `row` and still has recoverable history.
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

    /// Snapshot of the materialized-directive columns (`name`, meta).
    pub fn computed_columns(&self) -> Vec<(String, ComputedMeta)> {
        self.computed
            .iter()
            .map(|(k, v)| (k.as_ref().to_owned(), v.clone()))
            .collect()
    }

    /// The stale materialized-directive columns ([`StaleComputed`]: the small cursor
    /// fields only, **never the carried `state` Vec**) — all of them, or just `only`.
    /// The live fulfill loop drives off this owned list (so it can take `&mut self` to
    /// write the refreshed tail) and borrows each column's state (and origin) on demand
    /// via [`computed_resume_state`](Self::computed_resume_state) just before resuming
    /// it, so no per-column `Vec<f64>` is deep-copied per fulfill.
    pub fn stale_computed_columns(&self, only: Option<&str>) -> Vec<StaleComputed> {
        self.stale_metadata(only)
            .map(|(name, meta)| stale_snapshot(name.as_ref().to_owned(), meta, self.origin))
            .collect()
    }

    /// An owned stale-column snapshot with shared names. A single column needs no
    /// allocation: the first item is inline and only further items use a Vec. Like
    /// `stale_computed_columns`, it holds no frame borrow or carried state, so the
    /// frame may be refreshed while consuming it.
    pub fn shared_stale_computed_columns(&self, only: Option<&str>) -> impl Iterator<Item = StaleComputed<Arc<str>>> + use<> {
        let mut items = self.stale_metadata(only)
            .map(|(name, meta)| stale_snapshot(Arc::clone(name), meta, self.origin));
        let first = items.next();
        let rest: Vec<_> = items.collect();
        first.into_iter().chain(rest)
    }

    fn stale_metadata<'a>(&'a self, only: Option<&'a str>) -> impl Iterator<Item = (&'a Arc<str>, &'a ComputedMeta)> {
        self.computed.iter().filter(move |(name, meta)| {
            meta.valid_rows < self.height && only.is_none_or(|target| target == name.as_ref())
        })
    }

    /// Stale cached columns with no first output yet, in no particular order. Checks
    /// without allocating while every cached column has one or is fresh.
    #[doc(hidden)]
    pub fn cold_stale_computed_names(&self) -> Vec<Arc<str>> {
        let cold = |meta: &ComputedMeta| meta.first_present.is_none() && meta.valid_rows < self.height;
        if !self.computed.values().any(cold) {
            return Vec::new();
        }
        self.computed.iter().filter(|(_, meta)| cold(meta)).map(|(name, _)| Arc::clone(name)).collect()
    }

    /// Names of the cached columns whose values need refreshing.
    #[doc(hidden)]
    pub fn stale_computed_names(&self) -> impl Iterator<Item = &str> {
        self.stale_metadata(None).map(|(name, _)| name.as_ref())
    }

    /// The last row changed in place (a time-frame forming bar folded or replaced, or a
    /// row appended with the last row's label): mark each cached column stale from
    /// `last_row` on but **keep** what it carries. A column that was valid through that
    /// row drops back by one: its state as of the row before (`state_before_last`)
    /// becomes its state, so the refresh recomputes just that row from it (O(1) for a
    /// recursive kernel). The dropped buffer is kept for the next step. Unlike
    /// [`invalidate_computed_on_write_at`] this never zeroes `valid_rows`, so the live
    /// path never forces a full O(buffer) recompute.
    pub(super) fn invalidate_computed_forming_row(&mut self, last_row: usize) {
        self.stale_by = STALE_BY_APPEND;
        let position = self.origin + last_row;
        for meta in self.computed.values_mut() {
            if meta.first_present == Some(position) {
                meta.first_present = None; // the replaced row produced it
            }
            if meta.pending.as_ref().is_some_and(|p| p.position() >= position) {
                meta.pending = None; // it covers the replaced row
            }
            if meta.valid_rows > last_row {
                meta.valid_rows = last_row;
                let replaced = std::mem::replace(&mut meta.state, meta.state_before_last.take());
                if let Some(buf) = replaced {
                    // A live session's earlier row is a projection of the same
                    // allocation: no second handle may keep it shared.
                    let projected = meta.state.as_ref().is_some_and(|state| state.same_allocation(&buf));
                    meta.scratch = (!projected).then_some(buf);
                    meta.state_at = meta.state_at.saturating_sub(1);
                }
            }
        }
    }

    /// A user write to column `col` invalidates the directive cache: `col` loses any
    /// computed status, and every OTHER cached directive column is marked fully stale —
    /// it may have been derived from `col`, so it is recomputed on next access (a bulk
    /// read raises until `fulfill`, exactly like an append). Conservative (no per-column
    /// dependency tracking), but writes are rare relative to reads.
    pub(super) fn invalidate_computed_on_write_at(&mut self, col: usize) {
        // Only CellWrites::land calls this: its opaque plan has already
        // checked every column position, prepared any trimmed lead, and cannot
        // change the schema's width.
        self.remove_computed_role(col);
        self.stale_every_computed();
    }

    fn remove_computed_role(&mut self, col: usize) {
        if let Some(old) = self.computed.remove(self.names[col].as_str()) {
            Arc::make_mut(&mut self.names);
            self.on_computed_removed(old);
        }
    }

    /// Name-based variant for the `df[name] = value` whole-column replace path.
    pub fn invalidate_computed_on_write(&mut self, written_name: &str) -> Result<()> {
        let next_lead = self.prepared_trimmed_lead(|k| k == written_name)?;
        if let Some(pos) = self.column_pos(written_name) {
            self.remove_computed_role(pos);
        }
        if let Some(lead) = next_lead {
            self.lead = lead;
        }
        self.stale_every_computed();
        Ok(())
    }

    /// Every cached column is stale from row 0, carrying nothing.
    pub(super) fn stale_every_computed(&mut self) {
        self.stale_by = STALE_BY_WRITE;
        let origin = self.origin;
        for meta in self.computed.values_mut() {
            meta.valid_rows = 0;
            // A first output among the frame's rows may have read the written rows;
            // one before them belongs to history no write reaches.
            meta.first_present = meta.first_present.filter(|&at| at < origin);
            // The carried recursive state described row `valid_rows - 1`; resetting
            // `valid_rows` to 0 breaks that correspondence, so drop it. A later refresh
            // recomputes from scratch (correct) and repopulates the state.
            meta.state = None;
            meta.state_before_last = None;
            meta.pending = None;
            meta.anchors = Anchors::default(); // the history's inputs changed
        }
    }
}
