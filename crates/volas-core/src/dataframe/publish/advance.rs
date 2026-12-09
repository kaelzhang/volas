//! Lend, stage and commit a one-row continuation of a cached column.

use std::marker::PhantomData;

use crate::column::{Column, ColumnData, Scalar};
use crate::error::{Result, VolasError};
use crate::materialization::{AdmittedWorkspace, MaterializationPlan};
use crate::MemoryBudget;

use super::super::state_binding::PreparedStateProofs;
use super::super::state_buffer::WordScratch;
use super::super::state_buffer::ring::{RingLayout, RingSeed, RingSnapshot, RingStep};
use super::super::{CheckpointBinding, DataFrame, LiveState, StateBuffer};

/// The continuation of one cached column, lent by [`DataFrame::advance_computed`] to
/// its closure and bound to that call (`'id`): it can only be stepped there. A step
/// decides at most one next row without changing the committed continuation; the
/// entry commits it only when the closure succeeds.
pub struct CacheSession<'id> {
    committed: StateBuffer,
    before: Option<StateBuffer>,
    projected: bool,
    advanced: Option<(Candidate, Scalar)>,
    word_scratch: Option<WordScratch>,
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
    Words,
}

impl StagedWrite {
    fn commit(self, state: &mut StateBuffer, scratch: &mut Option<WordScratch>) {
        match self {
            Self::Activity => {
                let committed = state.commit_staged();
                assert!(committed, "the candidate did not stage a continuation");
            }
            Self::Words => state.commit_words(scratch.as_mut().expect("staged word scratch")),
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
        if !self.committed.can_step_words() {
            self.stage_word_copy(&mut candidate)?;
        }
        let source = candidate.as_ref().unwrap_or(&self.committed);
        let words = source.words().expect("an exclusive word session");
        let resident = self.resident() + WordScratch::active_bytes()
            + candidate.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let Some(value) = step(frame, words, frame.origin, scratch.words(), self.workspace.as_ref(), resident)?
        else { return Ok(None) };
        Self::check_value(self.dtype, value)?;
        self.word_scratch = Some(scratch);
        self.stage(candidate, StagedWrite::Words, value);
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
        AdmittedWorkspace::host_scratch(role, resident)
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
    /// `next_snapshot_words` is the canonical width of the staged endpoint.
    pub fn step_ring_words(
        &mut self, frame: &DataFrame, layouts: &[RingLayout], next_snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: for<'a> fn(RingSnapshot<'a>, &mut [f64]),
        step: impl FnOnce(&DataFrame, &mut RingStep<'_>) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.step_ring_words_in(frame, layouts, next_snapshot_words, decode, encode, |frame, ring, _, _| step(frame, ring))
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn step_ring_words_in(
        &mut self, frame: &DataFrame, layouts: &[RingLayout], next_snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: for<'a> fn(RingSnapshot<'a>, &mut [f64]),
        step: impl FnOnce(&DataFrame, &mut RingStep<'_>, Option<&AdmittedWorkspace>, u128) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let mut copy = None;
        let layout_bytes = if layouts.len() > RingLayout::INLINE_NODES { size_of_val(layouts) as u128 } else { 0 };
        let resident = self.resident() + WordScratch::active_bytes() + layout_bytes;
        if !self.committed.ring_is_exclusive() {
            let opening = self.state_resident() + WordScratch::active_bytes() + layout_bytes;
            copy = self.committed.open_ring(layouts, decode, encode, opening, self.workspace.as_ref())?;
            if copy.is_none() {
                return Ok(None);
            }
        }
        let resident = resident + copy.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let slot = copy.as_mut().unwrap_or(&mut self.committed);
        let mut ring = slot.exclusive_ring(next_snapshot_words).expect("exclusive rolling state");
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
        let resident = self.state_resident() + WordScratch::active_bytes();
        *candidate = Some(self.committed.copy_word_session(resident, self.workspace.as_ref())?);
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
        let Some((pos, prior, mut session)) = self.lend_computed(name)? else { return Ok(None) };
        session.workspace = workspace;
        // An unwinding closure is caught only to hand the session back; the panic resumes.
        let frame = &*self;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| advance(frame, &mut session)));
        match (outcome, session.advanced.take()) {
            (Ok(Ok(())), Some((candidate, value))) => {
                let row = prior.covered.end - self.origin;
                let bindings = self.prepare_step_proofs(name, prior);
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
                self.publish_next(name, (pos, row), value, session, candidate, bindings);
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
    fn lend_computed<'id>(&mut self, name: &str) -> Result<Option<(usize, CheckpointBinding, CacheSession<'id>)>> {
        let (origin, height) = (self.origin, self.height);
        let proof = self.computed_state_binding(name, false).cloned();
        let (Some(&pos), Some(meta)) = (self.name_to_idx.get(name), self.computed.get_mut(name)) else {
            return Err(VolasError::ColumnNotFound(name.to_string()));
        };
        // A one-row value is a float or a truth; another dtype publishes its rows whole.
        let dtype = self.columns[pos].dtype();
        let scalar = dtype.is_numeric() || dtype == crate::DType::Bool;
        if !(scalar && meta.resume_ready(origin) && meta.valid_rows < height) {
            return Ok(None);
        }
        let Some(proof) = proof else { return Ok(None); };
        let committed = meta.state.take().expect("a resumable column carries a state");
        // The previous-row handle of a live session is a projection, not a second owner.
        let before = meta.state_before_last.take();
        let projected = before.as_ref().is_some_and(|before| before.same_allocation(&committed));
        let before = before.filter(|_| !projected);
        Ok(Some((pos, proof, CacheSession {
            committed, before, projected, dtype, advanced: None, word_scratch: None, workspace: None, _call: PhantomData,
        })))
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

    fn publish_next(
        &mut self, name: &str, (pos, row): (usize, usize), value: Scalar, session: CacheSession<'_>, candidate: Candidate,
        bindings: PreparedStateProofs,
    ) {
        let CacheSession { mut committed, mut word_scratch, .. } = session;
        let advanced = match candidate {
            Candidate::Exclusive(write) => {
                write.commit(&mut committed, &mut word_scratch);
                committed
            }
            Candidate::Copied(copy) => copy,
            Candidate::StagedCopy(mut copy, write) => {
                write.commit(&mut copy, &mut word_scratch);
                copy
            }
        };
        let (origin, height) = (self.origin, self.height);
        let meta = self.computed.get_mut(name).expect("lent by this call");
        debug_assert_eq!(row, meta.valid_rows);
        debug_assert!(row < height);
        // The dtype was checked when the session was lent.
        write_scalar(&mut self.columns[pos], row, value);
        self.columns[pos].finish_growth();
        meta.note_written(&self.columns[pos], origin, row, row + 1);
        meta.valid_rows = row + 1;
        meta.state_before_last = advanced.previous();
        meta.state = Some(advanced);
        bindings.land(meta);
        #[cfg(debug_assertions)]
        self.debug_check();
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
