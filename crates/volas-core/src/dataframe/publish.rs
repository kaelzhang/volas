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

use std::{marker::PhantomData, sync::Arc};

use crate::column::{Column, ColumnData, Scalar};
use crate::error::{Result, VolasError};
use crate::materialization::{AdmittedWorkspace, MaterializationPlan, StateWorkspace};
use crate::{IndicatorOptions, MemoryBudget};

use super::state_buffer::{WordScratch, WordSession};
use super::state_buffer::ring::{RingLayout, RingSeed, RingSnapshot, RingStep};
use super::{Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, ComputedMeta, DataFrame, Directive, LiveState, Reach, StateBuffer, StateWords};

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
        options: IndicatorOptions,
        binding_key: Arc<str>,
        source_binding: Option<CheckpointBinding>,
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
        source_binding: Option<CheckpointBinding>,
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
    advanced: Option<(Candidate, Scalar)>,
    dtype: crate::DType,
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
        &mut self, frame: &DataFrame,
        step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.step_words_in(frame, |frame, words, origin, next, _, _| step(frame, words, origin, next))
    }

    #[doc(hidden)]
    pub fn step_words_in(
        &mut self, frame: &DataFrame,
        step: impl FnOnce(&DataFrame, &[f64], usize, &mut [f64], Option<&AdmittedWorkspace>, u128) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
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
        Self::check_value(self.dtype, value)?;
        self.stage(candidate, StagedWrite::Words(scratch), value);
        Ok(Some(value))
    }

    fn check_value(dtype: crate::DType, value: Scalar) -> Result<()> {
        let actual = match value {
            Scalar::NA(dtype) => dtype,
            Scalar::F32(_) => crate::DType::F32,
            Scalar::F64(_) => crate::DType::F64,
            Scalar::Bool(_) => crate::DType::Bool,
            Scalar::I32(_) => crate::DType::I32,
            Scalar::I64(_) => crate::DType::I64,
        };
        if actual != dtype {
            return Err(VolasError::DType(format!("cannot publish a {actual} result into a {dtype} column")));
        }
        Ok(())
    }

    fn stage(&mut self, copy: Option<StateBuffer>, write: StagedWrite, value: Scalar) {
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
        step: impl FnOnce(&DataFrame, &mut RingStep<'_>) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.step_ring_words_in(frame, layouts, snapshot_words, decode, encode, |frame, ring, _, _| step(frame, ring))
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn step_ring_words_in(
        &mut self, frame: &DataFrame, layouts: &[RingLayout], snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: for<'a> fn(RingSnapshot<'a>, &mut [f64]),
        step: impl FnOnce(&DataFrame, &mut RingStep<'_>, Option<&AdmittedWorkspace>, u128) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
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
        Self::check_value(self.dtype, value)?;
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
        step: impl FnOnce(&DataFrame, &mut T) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let Some(mut next) = open(&self.committed) else { return Ok(None) };
        let Some(value) = step(frame, &mut next)? else { return Ok(None) };
        Self::check_value(self.dtype, value)?;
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
    /// let options = volas_core::IndicatorOptions::default();
    /// let binding_key = Arc::from("sum:x");
    /// let source_binding = Some(df.checkpoint_binding(Arc::clone(&binding_key), options, 0, 2)?);
    /// df.publish_computed("sum", CachePublication::Install {
    ///     values: Column::f64(vec![1.0, 3.0]), directive: Arc::new(()), reach,
    ///     states: [Some(vec![3.0].try_into()?), None], anchors: Vec::new(),
    ///     options, binding_key, source_binding,
    /// })?;
    /// df.append(&x(vec![4.0])?)?;
    /// let value = df.advance_computed("sum", |frame, session| {
    ///     session.step_words(frame, |frame, sum, _, next| {
    ///         next[0] = sum[0] + frame.column("x")?.get_f64(2);
    ///         Ok(Some(volas_core::Scalar::F64(next[0])))
    ///     })?;
    ///     Ok(())
    /// })?;
    /// assert_eq!(value, Some(volas_core::Scalar::F64(7.0)));
    /// assert_eq!(df.column("sum")?.get_f64(2), 7.0);
    /// # Ok(()) }
    /// ```
    ///
    /// ```compile_fail,E0521
    /// # use volas_core::DataFrame;
    /// fn swap(a: &mut DataFrame, b: &mut DataFrame) -> volas_core::Result<Option<volas_core::Scalar>> {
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
    ) -> Result<Option<Scalar>> {
        self.advance_computed_impl(name, None, advance)
    }

    #[doc(hidden)]
    pub fn advance_computed_in(
        &mut self, name: &str, workspace: &AdmittedWorkspace,
        advance: impl for<'id> FnOnce(&DataFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<Scalar>> {
        self.advance_computed_impl(name, Some(workspace.clone()), advance)
    }

    fn advance_computed_impl(
        &mut self, name: &str, workspace: Option<AdmittedWorkspace>,
        advance: impl for<'id> FnOnce(&DataFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<Scalar>> {
        let Some((pos, mut session)) = self.lend_computed(name)? else { return Ok(None) };
        session.workspace = workspace;
        // An unwinding closure is caught only to hand the session back; the panic resumes.
        let frame = &*self;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| advance(frame, &mut session)));
        match (outcome, session.advanced.take()) {
            (Ok(Ok(())), Some((candidate, value))) => {
                let meta = &self.computed[name];
                let row = meta.valid_rows;
                let end = self.origin + row + 1;
                let bindings = self.endpoint_bindings(&meta.binding_key, meta.options, meta.since, end, &[Some(()), Some(())]);
                let bindings = match bindings {
                    Ok(bindings) => bindings,
                    Err(error) => {
                        self.hand_back(name, session);
                        return Err(error);
                    }
                };
                let prepared = (|| {
                    let column = &mut self.columns[pos];
                    let missing = matches!(value, Scalar::NA(_));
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
                self.publish_next(name, pos, value, session, candidate, bindings);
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
        let proven = self.computed_state_binding(name, false).is_some();
        let (Some(&pos), Some(meta)) = (self.name_to_idx.get(name), self.computed.get_mut(name)) else {
            return Err(VolasError::ColumnNotFound(name.to_string()));
        };
        // A one-row value is a float or a truth; another dtype publishes its rows whole.
        let dtype = self.columns[pos].dtype();
        let scalar = dtype.is_numeric() || dtype == crate::DType::Bool;
        if !(scalar && proven && meta.resume_ready(origin) && meta.valid_rows < height) {
            return Ok(None);
        }
        let committed = meta.state.take().expect("a resumable column carries a state");
        // The previous-row handle of a live session is a projection, not a second owner.
        let before = meta.state_before_last.take();
        let projected = before.as_ref().is_some_and(|before| before.same_allocation(&committed));
        let before = before.filter(|_| !projected);
        Ok(Some((pos, CacheSession { committed, before, projected, dtype, advanced: None, workspace: None, _call: PhantomData })))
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
                let bindings = self.endpoint_bindings(&binding_key, options, since, end, &states)?;
                let history = Anchors::default();
                history.keep_all(anchors)?;
                if self.column_pos(name).is_some_and(|pos| {
                    self.column_replacement_start(pos, name, Some(&values), Some((&binding_key, options))).is_some()
                }) {
                    return Err(VolasError::Value("cache installation would change its source".into()));
                }
                self.set_computed_column(name, values, directive, reach, binding_key, options)?;
                let meta = self.computed.get_mut(name).expect("installed computed column");
                meta.since = since;
                meta.attach_endpoints(self.origin, states, bindings);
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
        }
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
        record.checkpoint = record.checkpoint.filter(|point| point.position() < end_at);
        record.pending = record.pending.filter(|point| point.position() < end_at);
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
        if end < self.height {
            if let Some(binding) = staged.computed.get_mut(name).and_then(|meta| meta.state_bindings[0].as_mut()) {
                if binding.covered.end == self.origin + end {
                    binding.phase = CheckpointPhase::Forming;
                }
            }
        }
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

    fn publish_next(
        &mut self, name: &str, pos: usize, value: Scalar, session: CacheSession<'_>, candidate: Candidate,
        mut bindings: [Option<CheckpointBinding>; 2],
    ) {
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
        self.columns[pos].finish_growth();
        meta.note_written(&self.columns[pos], origin, row, row + 1);
        meta.valid_rows = row + 1;
        meta.state_at += 1;
        meta.state_before_last = advanced.previous();
        meta.state = Some(advanced);
        if meta.state_before_last.is_none() { bindings[1] = None; }
        meta.state_bindings = bindings;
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
        if end < valid && !matches!(&states, CacheStates::Unchanged) {
            return Err(VolasError::Value("computed states do not reach the cache cursor".into()));
        }
        let staged = Self::stage_states(meta, states, tail, valid, growth + anchor_bytes)?;
        let since = if !continues && from == 0 { origin } else { meta.since };
        let bindings = staged.as_ref().map(|(states, _)| {
            self.endpoint_bindings(&meta.binding_key, meta.options, since, origin + valid, states)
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
            meta.attach_endpoints(origin, states, bindings.expect("staged endpoints"));
            if let Some(point) = staged_pending {
                meta.pending = Some(point);
            }
        } else if meta.last_valid(origin) != Some(meta.state_at) {
            meta.state = None;
            meta.state_before_last = None;
            meta.state_bindings = [None, None];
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
        &mut self, origin: usize, [state, before]: [Option<StateBuffer>; 2],
        bindings: [Option<CheckpointBinding>; 2],
    ) {
        self.state_at = self.last_valid(origin).unwrap_or(0);
        self.state = state;
        self.state_before_last = before;
        self.state_bindings = bindings;
    }
}

fn write_scalar(col: &mut Column, row: usize, value: Scalar) {
    let len = col.len();
    match (&mut col.data, value) {
        (ColumnData::F64(buf, valid), Scalar::F64(value)) => {
            buf.set(row, value);
            valid.set_in_bounds(row, len, true);
        }
        (ColumnData::F32(buf, valid), Scalar::F32(value)) => {
            buf.set(row, value);
            valid.set_in_bounds(row, len, true);
        }
        (ColumnData::I64(buf, valid), Scalar::I64(value)) => {
            buf.put(row, value);
            valid.set_in_bounds(row, len, true);
        }
        (ColumnData::I32(buf, valid), Scalar::I32(value)) => {
            buf.put(row, value);
            valid.set_in_bounds(row, len, true);
        }
        (ColumnData::Bool(buf, valid), Scalar::Bool(value)) => {
            buf.put(row, value);
            valid.set_in_bounds(row, len, true);
        }
        (ColumnData::F64(_, valid) | ColumnData::F32(_, valid) | ColumnData::I64(_, valid)
        | ColumnData::I32(_, valid) | ColumnData::Bool(_, valid), Scalar::NA(_)) => {
            valid.set_in_bounds(row, len, false);
        }
        _ => unreachable!("scalar dtype was checked before staging"),
    }
}
