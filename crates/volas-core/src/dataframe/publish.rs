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

use std::marker::PhantomData;

use crate::column::{Column, ColumnData};
use crate::error::{Result, VolasError};
use crate::materialization::{AdmittedWorkspace, MaterializationPlan, StateWorkspace};
use crate::MemoryBudget;

use super::state_buffer::{WordScratch, WordSession};
use super::state_buffer::ring::{RingLayout, RingSeed, RingSnapshot, RingStep};
use super::{Anchors, Checkpoint, CheckpointRef, ComputedMeta, DataFrame, Directive, LiveState, Reach, StateBuffer, StateWords};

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
}

/// The continuation of one cached column, lent by [`DataFrame::advance_computed`] to
/// its closure and bound to that call (`'id`): it can only be stepped there. A step
/// decides at most one next row without changing the committed continuation; the
/// entry commits it only when the closure succeeds.
pub struct CacheSession<'id> {
    committed: StateBuffer,
    before: Option<StateBuffer>,
    projected: bool,
    advanced: Option<(Candidate, f64)>,
    workspace: Option<AdmittedWorkspace>,
    _call: PhantomData<fn(&'id ()) -> &'id ()>,
}

enum Candidate {
    Exclusive(StagedWrite),
    Copied(StateBuffer),
    StagedCopy(StateBuffer, StagedWrite),
}

enum StagedWrite {
    Activity,
    Words(WordScratch),
}

impl StagedWrite {
    fn commit(self, state: &mut StateBuffer) {
        match self {
            Self::Activity => {
                let committed = state.commit_staged();
                assert!(committed, "the candidate did not stage a continuation");
            }
            Self::Words(mut scratch) => state.commit_words(&mut scratch),
        }
    }
}

impl CacheSession<'_> {
    /// Advance state words by one row: `step` gets the frame, the words, the frame's
    /// origin and spare words of their length, and writes the next words into them
    /// only when it returns the row's value. The spare words are neither the words nor
    /// the row before, which an exclusive live session keeps as its record; frozen or
    /// shared words are first copied once into an admitted exclusive session. `None`
    /// declines (as does a session that already advanced) and leaves it as it was.
    pub fn step_words(
        &mut self, frame: &DataFrame, step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Option<f64>,
    ) -> Result<Option<f64>> {
        self.step_words_in(frame, |frame, words, origin, next, _, _| Ok(step(frame, words, origin, next)))
    }

    #[doc(hidden)]
    pub fn step_words_in(
        &mut self, frame: &DataFrame,
        step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64], Option<&AdmittedWorkspace>, u128) -> Result<Option<f64>>,
    ) -> Result<Option<f64>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let mut scratch = WordScratch::take(self.snapshot_words(), self.resident(), self.workspace.as_ref())?;
        let mut candidate = None;
        if self.committed.staging::<WordSession>().is_none() {
            self.stage_word_copy(&mut candidate)?;
        }
        let source = candidate.as_ref().unwrap_or(&self.committed);
        let words = source.words().expect("an exclusive word session");
        let resident = self.resident() + WordScratch::active_bytes()
            + candidate.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let Some(value) = step(frame, words, frame.origin, scratch.words(), self.workspace.as_ref(), resident)?
        else { return Ok(None) };
        self.stage(candidate, StagedWrite::Words(scratch), value);
        Ok(Some(value))
    }

    fn stage(&mut self, copy: Option<StateBuffer>, write: StagedWrite, value: f64) {
        let candidate = match copy {
            Some(copy) => Candidate::StagedCopy(copy, write),
            None => Candidate::Exclusive(write),
        };
        self.advanced = Some((candidate, value));
    }

    fn resident(&self) -> u128 {
        StateBuffer::resident_bytes([Some(&self.committed), self.before.as_ref()])
    }

    fn state_resident(&self) -> u128 {
        let workspace = self.workspace.as_ref();
        self.committed.workspace_resident(workspace) + self.before.as_ref()
            .map_or(0, |state| state.workspace_resident(workspace))
    }

    #[doc(hidden)]
    pub fn recovery_workspace(&self, role: &'static str, resident: u128) -> Result<AdmittedWorkspace> {
        let resident = resident.saturating_add(self.resident()).saturating_add(WordScratch::active_bytes());
        if let Some(workspace) = &self.workspace {
            return Ok(workspace.with_resident(resident));
        }
        let mut plan = MaterializationPlan::new(role, 1);
        let slot = plan.push_workspace(0, resident);
        let (plan, workspace) = plan.admit_with_conditional_workspace(&mut MemoryBudget::host_default(), slot)?;
        plan.finish();
        Ok(workspace.with_resident(resident))
    }

    /// Size of the canonical snapshot at the lent endpoint, without encoding it.
    #[doc(hidden)]
    pub fn snapshot_words(&self) -> usize {
        self.committed.snapshot_len()
    }

    /// Whether this session already carries a native rolling state.
    #[doc(hidden)]
    pub fn has_live_ring(&self) -> bool {
        self.committed.is_ring()
    }

    /// Admit the transient descriptors of a chain too large for inline layout storage.
    #[doc(hidden)]
    pub fn admit_ring_layouts(&self, count: usize) -> Result<()> {
        let resident = self.resident() + WordScratch::active_bytes();
        let bytes = resident + count as u128 * size_of::<RingLayout>() as u128;
        match &self.workspace {
            Some(workspace) => workspace.check(count, bytes),
            None => MemoryBudget::host_default().check_transient(count, bytes, "rolling state layouts"),
        }
    }

    /// Advance an admitted set of mirrored tails and kernel words. The decoder
    /// binds frozen words once. A shared live source opens from its logical spans.
    pub fn step_ring_words(
        &mut self, frame: &DataFrame, layouts: &[RingLayout], snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: for<'a> fn(RingSnapshot<'a>, &mut [f64]),
        step: impl FnOnce(&DataFrame, &mut RingStep<'_>) -> Result<Option<f64>>,
    ) -> Result<Option<f64>> {
        self.step_ring_words_in(frame, layouts, snapshot_words, decode, encode, |frame, ring, _, _| step(frame, ring))
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn step_ring_words_in(
        &mut self, frame: &DataFrame, layouts: &[RingLayout], snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: for<'a> fn(RingSnapshot<'a>, &mut [f64]),
        step: impl FnOnce(&DataFrame, &mut RingStep<'_>, Option<&AdmittedWorkspace>, u128) -> Result<Option<f64>>,
    ) -> Result<Option<f64>> {
        if self.advanced.is_some() || snapshot_words != self.snapshot_words() {
            return Ok(None);
        }
        let mut copy = None;
        let layout_bytes = if layouts.len() > RingLayout::INLINE_NODES { size_of_val(layouts) as u128 } else { 0 };
        let resident = self.resident() + WordScratch::active_bytes() + layout_bytes;
        if !self.committed.ring_is_exclusive() {
            let opening = self.state_resident() + WordScratch::active_bytes() + layout_bytes;
            copy = self.committed.open_ring(layouts, snapshot_words, decode, encode, opening, self.workspace.as_ref())?;
            if copy.is_none() {
                return Ok(None);
            }
        }
        let resident = resident + copy.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let slot = copy.as_mut().unwrap_or(&mut self.committed);
        let mut ring = slot.exclusive_ring().expect("exclusive rolling state");
        if !ring.matches(layouts) {
            return Ok(None);
        }
        let Some(value) = step(frame, &mut ring, self.workspace.as_ref(), resident)? else { return Ok(None); };
        if !ring.prepare() {
            return Ok(None);
        }
        self.stage(copy, StagedWrite::Activity, value);
        Ok(Some(value))
    }

    /// Copy the committed words (frozen, shared, or another session's) into a new
    /// exclusive word session, admitted with the committed endpoints still resident.
    #[cold]
    #[inline(never)]
    fn stage_word_copy(&self, candidate: &mut Option<StateBuffer>) -> Result<()> {
        let source = self.committed.workspace_resident(self.workspace.as_ref());
        let before = self.state_resident() - source + WordScratch::active_bytes();
        let words = match &self.workspace {
            Some(workspace) => self.committed.snapshot_in(before, workspace)?,
            None => self.committed.snapshot(before, &mut MemoryBudget::host_default())?,
        };
        let len = words.len();
        let count = len.checked_mul(WordSession::REGIONS).ok_or_else(|| VolasError::Memory("continuation state capacity overflows".into()))?;
        let bytes = StateBuffer::stage_bytes::<WordSession>(candidate, count)?;
        // An encoded copy of a live state stays resident until the session holds it.
        let encoded = if self.workspace.is_none() && self.committed.words().is_none() { len as u128 * 8 } else { 0 };
        let resident = source + before + encoded;
        let mut workspace = match &self.workspace {
            Some(workspace) => StateWorkspace::within("live continuation state", &workspace.with_resident(resident)),
            None => StateWorkspace::admit_host("live continuation state", resident, bytes)?,
        };
        StateBuffer::stage_live(candidate, count, &mut workspace, |storage| WordSession::seed(&words, storage))?;
        Ok(())
    }

    /// Advance a live session by one row: `open` binds the committed state and `step`
    /// advances a copy of that activity, keeping its last-row record. The committed
    /// session is not touched: the stepped activity is staged beside it, or, for a
    /// session another frame still shares or a state of another form, in a copy
    /// admitted once. A decline or an error (and a session that already advanced)
    /// leaves it exactly as it was.
    pub fn step_live<T: LiveState>(
        &mut self, frame: &DataFrame,
        open: impl FnOnce(&StateBuffer) -> Option<T>,
        step: impl FnOnce(&DataFrame, &mut T) -> Result<Option<f64>>,
    ) -> Result<Option<f64>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let Some(mut next) = open(&self.committed) else { return Ok(None) };
        let Some(value) = step(frame, &mut next)? else { return Ok(None) };
        let candidate = if let Some(staging) = self.committed.staging::<T>() {
            if staging.session.storage_len() != next.storage_len() || staging.storage_len != next.storage_len() {
                return Ok(None);
            }
            *staging.staged = Some(next);
            Candidate::Exclusive(StagedWrite::Activity)
        } else {
            let resident = self.state_resident() + WordScratch::active_bytes();
            let mut copy = None;
            if !StateBuffer::stage_copy_in(&mut copy, next, &self.committed, resident, self.workspace.as_ref())? {
                return Ok(None);
            }
            Candidate::Copied(copy.expect("an initialized continuation"))
        };
        self.advanced = Some((candidate, value));
        Ok(Some(value))
    }
}

impl DataFrame {
    /// Advance cached column `name` by its next row through `advance`, which steps the
    /// lent session ([`CacheSession::step_live`] or [`CacheSession::step_words`]). The
    /// row a step decided is committed and published with the column's continuation
    /// only once the closure returns `Ok`: the result is that published value, or an
    /// error with nothing published. A session that did not advance, a closure that
    /// fails (before or after its step) and a closure that panics all hand the session
    /// back unchanged, so the next advance resumes it in place. `None` when nothing
    /// advanced: the column has no stale row, carries no state of its last valid row,
    /// holds neither floats nor truths, or every step declined.
    ///
    /// The session is bound to this call: it cannot leave the closure, be published on
    /// another column or frame, or be swapped with another call's session.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use volas_core::{Column, DataFrame, History, Reach, Result};
    /// # use volas_core::dataframe::CachePublication;
    /// # fn main() -> Result<()> {
    /// // A running total of `x`, carried as one state word.
    /// let x = |values: Vec<f64>| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None);
    /// let mut df = x(vec![1.0, 2.0])?;
    /// let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    /// df.publish_computed("sum", CachePublication::Install {
    ///     values: Column::f64(vec![1.0, 3.0]), directive: Arc::new(()), reach,
    ///     states: [Some(vec![3.0].try_into()?), None], anchors: Vec::new(),
    /// })?;
    /// df.append(&x(vec![4.0])?)?;
    /// let value = df.advance_computed("sum", |frame, session| {
    ///     session.step_words(frame, |frame, sum, _, next| {
    ///         next[0] = sum[0] + frame.column("x").ok()?.get_f64(2);
    ///         Some(next[0])
    ///     })?;
    ///     Ok(())
    /// })?;
    /// assert_eq!(value, Some(7.0));
    /// assert_eq!(df.column("sum")?.get_f64(2), 7.0);
    /// # Ok(()) }
    /// ```
    ///
    /// ```compile_fail,E0521
    /// # use volas_core::DataFrame;
    /// fn swap(a: &mut DataFrame, b: &mut DataFrame) -> volas_core::Result<Option<f64>> {
    ///     a.advance_computed("x", |_, ours| {
    ///         b.advance_computed("x", |_, theirs| { std::mem::swap(ours, theirs); Ok(()) })?;
    ///         Ok(())
    ///     })
    /// }
    /// ```
    ///
    /// ```compile_fail,E0521
    /// # use volas_core::DataFrame;
    /// fn keep(a: &mut DataFrame) {
    ///     let mut kept = None;
    ///     let _ = a.advance_computed("x", |_, session| { kept = Some(session); Ok(()) });
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// [`VolasError::ColumnNotFound`] when `name` is not a cached column; a step's error
    /// or the closure's own error, with the session handed back unchanged.
    pub fn advance_computed(
        &mut self, name: &str, advance: impl for<'id> FnOnce(&DataFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<f64>> {
        self.advance_computed_impl(name, None, advance)
    }

    #[doc(hidden)]
    pub fn advance_computed_in(
        &mut self, name: &str, workspace: &AdmittedWorkspace,
        advance: impl for<'id> FnOnce(&DataFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<f64>> {
        self.advance_computed_impl(name, Some(workspace.clone()), advance)
    }

    fn advance_computed_impl(
        &mut self, name: &str, workspace: Option<AdmittedWorkspace>,
        advance: impl for<'id> FnOnce(&DataFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<f64>> {
        let Some((pos, mut session)) = self.lend_computed(name)? else { return Ok(None) };
        session.workspace = workspace;
        // An unwinding closure is caught only to hand the session back; the panic resumes.
        let frame = &*self;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| advance(frame, &mut session)));
        match (outcome, session.advanced.take()) {
            (Ok(Ok(())), Some((candidate, value))) => {
                let row = self.computed[name].valid_rows;
                let prepared = (|| {
                    let column = &mut self.columns[pos];
                    let missing = value.is_nan();
                    let bytes = column.scatter_growth_bytes(row, missing)?;
                    if bytes == 0 { return Ok(()); }
                    let copied = match &candidate {
                        Candidate::Exclusive(_) => 0,
                        Candidate::Copied(copy) | Candidate::StagedCopy(copy, _) => copy.allocated_bytes(),
                    };
                    let resident = session.resident() + copied + WordScratch::active_bytes();
                    let (plan, slot) = MaterializationPlan::single(
                        "cache row publication", 1, crate::BufferKind::Overhead { bytes },
                    );
                    let mut admitted = match &session.workspace {
                        Some(workspace) => plan.admit_in_workspace(workspace.clone(), resident)?,
                        None => {
                            let mut budget = MemoryBudget::host_default();
                            budget.charge_persistent(1, resident, "cache row publication")?;
                            plan.admit(&mut budget)?
                        }
                    };
                    let validity = column.stage_scatter_admitted(row, missing, &mut admitted, slot)?;
                    admitted.finish();
                    column.install_staged_validity(validity);
                    Ok(())
                })();
                if let Err(error) = prepared {
                    drop(candidate);
                    self.hand_back(name, session);
                    return Err(error);
                }
                self.publish_next(name, pos, value, session, candidate);
                Ok(Some(value))
            }
            (Ok(result), _) => {
                self.hand_back(name, session);
                result.map(|()| None)
            }
            (Err(panic), _) => {
                self.hand_back(name, session);
                std::panic::resume_unwind(panic)
            }
        }
    }

    /// Lend cached column `name`'s continuation for a one-row advance, with the
    /// column's position. `None` when it has no stale row, carries no state of its last
    /// valid row, or holds neither floats nor truths; an error when `name` is not a
    /// cached column.
    fn lend_computed<'id>(&mut self, name: &str) -> Result<Option<(usize, CacheSession<'id>)>> {
        let (origin, height) = (self.origin, self.height);
        let (Some(&pos), Some(meta)) = (self.name_to_idx.get(name), self.computed.get_mut(name)) else {
            return Err(VolasError::ColumnNotFound(name.to_string()));
        };
        // A one-row value is a float or a truth; another dtype publishes its rows whole.
        let scalar = matches!(self.columns[pos].data, ColumnData::F64(_) | ColumnData::Bool(..));
        if !(scalar && meta.resume_ready(origin) && meta.valid_rows < height) {
            return Ok(None);
        }
        let committed = meta.state.take().expect("a resumable column carries a state");
        // The previous-row handle of a live session is a projection, not a second owner.
        let before = meta.state_before_last.take();
        let projected = before.as_ref().is_some_and(|before| before.same_allocation(&committed));
        let before = before.filter(|_| !projected);
        Ok(Some((pos, CacheSession { committed, before, projected, advanced: None, workspace: None, _call: PhantomData })))
    }

    /// Hand back a session whose row is not published: any staged row is dropped and
    /// the column carries exactly the continuation it lent out.
    fn hand_back(&mut self, name: &str, session: CacheSession<'_>) {
        let CacheSession { mut committed, before, projected, .. } = session;
        committed.discard_staged();
        let meta = self.computed.get_mut(name).expect("lent by this call");
        meta.state_before_last = if projected { committed.previous() } else { before };
        meta.state = Some(committed);
    }

    /// Publish a prepared cache result (see [`CachePublication`]). Every fallible step —
    /// row checks, endpoint copies, anchors — precedes the column write, and the cursor,
    /// endpoints, pending boundary and warm-up position move only with it.
    ///
    /// No other public write reaches a cached column's endpoints, anchors or pending
    /// boundary around this interface:
    ///
    /// ```compile_fail,E0624
    /// # fn around(df: &mut volas_core::DataFrame) { df.set_computed_buffers("a", None, None); }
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
            CachePublication::Install { values, directive, reach, states: [state, before], anchors } => {
                let history = Anchors::default();
                history.keep_all(anchors)?;
                self.set_computed_column(name, values, directive, reach)?;
                self.set_computed_buffers(name, state, before);
                self.install_computed_anchors(name, history);
                Ok(())
            }
            CachePublication::Rows { from, tail, continues, states, anchors, pending } => {
                let anchor_cap = match &states {
                    CacheStates::Replay { budget, .. } => {
                        Some(budget.remaining().saturating_sub(tail.storage_bytes()) as u64)
                    }
                    _ => None,
                };
                self.update_computed_anchors_with(name, anchors, anchor_cap, |frame, anchor_bytes| {
                    frame.publish_rows(name, (from, tail, continues), states, pending, anchor_bytes)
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

    fn publish_next(&mut self, name: &str, pos: usize, value: f64, session: CacheSession<'_>, candidate: Candidate) {
        let CacheSession { mut committed, .. } = session;
        let advanced = match candidate {
            Candidate::Exclusive(write) => {
                write.commit(&mut committed);
                committed
            }
            Candidate::Copied(copy) => copy,
            Candidate::StagedCopy(mut copy, write) => {
                write.commit(&mut copy);
                copy
            }
        };
        let (origin, height) = (self.origin, self.height);
        let meta = self.computed.get_mut(name).expect("lent by this call");
        let row = meta.valid_rows;
        debug_assert!(row < height);
        // The dtype was checked when the session was lent.
        write_scalar(&mut self.columns[pos], row, value);
        meta.note_written(&self.columns[pos], origin, row, row + 1);
        meta.valid_rows = row + 1;
        meta.state_at += 1;
        meta.state_before_last = advanced.previous();
        meta.state = Some(advanced);
        #[cfg(debug_assertions)]
        self.debug_check();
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
        let staged = Self::stage_states(meta, states, tail, valid, growth + anchor_bytes)?;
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
        meta: &ComputedMeta, states: CacheStates<'_>, tail: &Column, valid: usize, growth: u128,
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
                super::history::stage_replay(states, pending, resident + tail.storage_bytes() + growth, budget)?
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
