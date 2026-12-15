//! Lend, stage and commit a one-row continuation of a cached column on [`LiveFrame`].

use std::marker::PhantomData;

use volas_compute::ring::{RingLayout, RingSeed, RingStep};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{DType, DataFrame, MemoryBudget, Result, Scalar, VolasError};

use crate::exec_resume::state::inline::InlineRecurrence;

use super::state_binding::PreparedStateProofs;
use super::state_buffer::WordScratch;
use super::{CheckpointBinding, LiveFrame, StateBuffer};

/// The continuation of one cached column, lent by [`LiveFrame::advance_computed_in`] to
/// its closure and bound to that call (`'id`): it can only be stepped there.
pub struct CacheSession<'id> {
    committed: StateBuffer,
    before: Option<StateBuffer>,
    projected: bool,
    advanced: Option<(Candidate, Scalar)>,
    word_scratch: Option<WordScratch>,
    dtype: DType,
    workspace: AdmittedWorkspace,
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
    pub fn step_words(
        &mut self,
        frame: &LiveFrame,
        step: impl FnOnce(&LiveFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.step_words_in(frame, |frame, words, origin, next, _, _| {
            step(frame, words, origin, next)
        })
    }

    pub(crate) fn step_words_in(
        &mut self,
        frame: &LiveFrame,
        step: impl FnOnce(
            &LiveFrame,
            &[f64],
            usize,
            &mut [f64],
            &AdmittedWorkspace,
            u128,
        ) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let mut scratch = WordScratch::take(
            self.snapshot_words(),
            self.resident(),
            &self.workspace,
        )?;
        let mut candidate = None;
        if !self.committed.can_step_words() {
            self.stage_word_copy(&mut candidate, scratch.allocated_bytes())?;
        }
        let source = candidate.as_ref().unwrap_or(&self.committed);
        let words = source.words().expect("an exclusive word session");
        let resident = self.resident()
            + scratch.allocated_bytes()
            + candidate.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let Some(value) = step(
            frame,
            words,
            frame.origin,
            scratch.words(),
            &self.workspace,
            resident,
        )?
        else {
            return Ok(None);
        };
        Self::check_value(self.dtype, value)?;
        self.word_scratch = Some(scratch);
        self.stage(candidate, StagedWrite::Words, value);
        Ok(Some(value))
    }

    fn check_value(dtype: DType, value: Scalar) -> Result<()> {
        let actual = match value {
            Scalar::NA(dtype) => dtype,
            Scalar::F32(_) => DType::F32,
            Scalar::F64(_) => DType::F64,
            Scalar::Bool(_) => DType::Bool,
            Scalar::I32(_) => DType::I32,
            Scalar::I64(_) => DType::I64,
        };
        if actual != dtype {
            return Err(VolasError::DType(format!(
                "cannot publish a {actual} result into a {dtype} column"
            )));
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
        self.word_scratch.as_ref().map_or(0, WordScratch::allocated_bytes)
    }

    pub(crate) fn recovery_workspace(
        &self,
        _role: &'static str,
        resident: u128,
    ) -> Result<AdmittedWorkspace> {
        Ok(self.workspace.with_resident(resident.saturating_add(self.resident())))
    }

    pub(crate) fn snapshot_words(&self) -> usize {
        self.committed.snapshot_len()
    }

    pub(crate) fn admit_ring_layouts(&self, count: usize) -> Result<()> {
        let bytes = self.resident() + count as u128 * size_of::<RingLayout>() as u128;
        self.workspace.check(count, bytes)
    }

    pub fn step_ring_words(
        &mut self,
        frame: &LiveFrame,
        layouts: &[RingLayout],
        next_snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: volas_compute::ring::RingEncode,
        step: impl FnOnce(&LiveFrame, &mut RingStep<'_>) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        self.step_ring_words_in(
            frame,
            layouts,
            next_snapshot_words,
            decode,
            encode,
            |frame, ring, _, _| step(frame, ring),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_ring_words_in(
        &mut self,
        frame: &LiveFrame,
        layouts: &[RingLayout],
        next_snapshot_words: usize,
        decode: impl for<'a> FnOnce(&'a [f64], &mut [RingSeed<'a>]) -> Option<()>,
        encode: volas_compute::ring::RingEncode,
        step: impl FnOnce(
            &LiveFrame,
            &mut RingStep<'_>,
            &AdmittedWorkspace,
            u128,
        ) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let mut copy = None;
        let layout_bytes = if layouts.len() > RingLayout::INLINE_NODES {
            size_of_val(layouts) as u128
        } else {
            0
        };
        let resident = self.resident() + layout_bytes;
        if !self.committed.ring_is_exclusive() {
            let opening = self.resident() + layout_bytes;
            copy = self.committed.open_ring(
                layouts,
                decode,
                encode,
                opening,
                &self.workspace,
            )?;
            if copy.is_none() {
                return Ok(None);
            }
        }
        let resident = resident + copy.as_ref().map_or(0, StateBuffer::allocated_bytes);
        let slot = copy.as_mut().unwrap_or(&mut self.committed);
        let mut ring = slot
            .exclusive_ring(next_snapshot_words)
            .expect("exclusive rolling state");
        if !ring.matches(layouts) {
            return Ok(None);
        }
        let Some(value) = step(frame, &mut ring, &self.workspace, resident)? else {
            return Ok(None);
        };
        Self::check_value(self.dtype, value)?;
        if !ring.prepare() {
            return Ok(None);
        }
        self.stage(copy, StagedWrite::Activity, value);
        Ok(Some(value))
    }

    #[cold]
    #[inline(never)]
    fn stage_word_copy(&self, candidate: &mut Option<StateBuffer>, scratch_bytes: u128) -> Result<()> {
        let resident = self.resident() + scratch_bytes;
        *candidate = Some(
            self.committed
                .copy_word_session(resident, &self.workspace)?,
        );
        Ok(())
    }

    /// Advance a concrete inline recurrence by one row without any type erasure.
    pub(crate) fn step_inline(
        &mut self,
        frame: &LiveFrame,
        open: impl FnOnce(&StateBuffer) -> Option<InlineRecurrence>,
        step: impl FnOnce(&LiveFrame, &mut InlineRecurrence) -> Result<Option<Scalar>>,
    ) -> Result<Option<Scalar>> {
        if self.advanced.is_some() {
            return Ok(None);
        }
        let Some(mut next) = open(&self.committed) else {
            return Ok(None);
        };
        let Some(value) = step(frame, &mut next)? else {
            return Ok(None);
        };
        Self::check_value(self.dtype, value)?;
        let candidate = if let Some((_, staged)) = self.committed.staging_inline() {
            *staged = Some(next);
            Candidate::Exclusive(StagedWrite::Activity)
        } else {
            let resident = self.resident();
            let mut copy = None;
            StateBuffer::stage_inline_copy(&mut copy, next, resident, &self.workspace)?;
            Candidate::Copied(copy.expect("an initialized inline continuation"))
        };
        self.advanced = Some((candidate, value));
        Ok(Some(value))
    }
}

impl LiveFrame {
    /// Advance cached column `name` by its next row through `advance`.
    ///
    /// The session is bound to this call: it cannot leave the closure, be published on
    /// another column or frame, or be swapped with another call's session.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use volas_core::{Column, DataFrame, MemoryBudget, Result};
    /// # use volas_directive::live::{CachePublication, History, LiveFrame, Reach};
    /// # fn main() -> Result<()> {
    /// let x = |values: Vec<f64>| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None);
    /// let mut df = LiveFrame::new(x(vec![1.0, 2.0])?)?;
    /// let ast = volas_directive::parse("x")?;
    /// let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Recursive };
    /// let options = volas_compute::IndicatorOptions::default();
    /// let binding_key = Arc::from("sum:x");
    /// let source_binding = Some(df.checkpoint_binding(Arc::clone(&binding_key), options, 0, 2)?);
    /// let mut budget = MemoryBudget::host_default();
    /// let state = volas_directive::live::StateBuffer::try_from_in(&[3.0], &mut budget)?;
    /// df.publish_computed_in("sum", CachePublication::Install {
    ///     values: Column::f64(vec![1.0, 3.0]), directive: (*ast).clone(), reach,
    ///     states: [Some(state), None], anchors: Vec::new(),
    ///     options, binding_key, source_binding,
    /// }, &mut budget)?;
    /// let _ = df.frame();
    /// # Ok(()) }
    /// ```
    ///
    /// ```compile_fail,E0521
    /// # use volas_core::MemoryBudget;
    /// # use volas_directive::live::LiveFrame;
    /// fn swap(a: &mut LiveFrame, b: &mut LiveFrame) -> volas_core::Result<Option<volas_core::Scalar>> {
    ///     let mut first = MemoryBudget::host_default();
    ///     let mut second = MemoryBudget::host_default();
    ///     a.advance_computed_in("x", &mut first, |_, ours| {
    ///         b.advance_computed_in("x", &mut second, |_, theirs| { std::mem::swap(ours, theirs); Ok(()) })?;
    ///         Ok(())
    ///     })
    /// }
    /// ```
    ///
    /// ```compile_fail,E0521
    /// # use volas_core::MemoryBudget;
    /// # use volas_directive::live::LiveFrame;
    /// fn keep(a: &mut LiveFrame) {
    ///     let mut kept = None;
    ///     let mut budget = MemoryBudget::host_default();
    ///     let _ = a.advance_computed_in("x", &mut budget, |_, session| { kept = Some(session); Ok(()) });
    /// }
    /// ```
    #[doc(hidden)]
    pub fn advance_computed_in(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
        advance: impl for<'id> FnOnce(&LiveFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<Scalar>> {
        let adopted = self.reservation.adopt_sole_ledger(budget);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let resident = self.uncovered_resident_in(budget)?;
            let workspace = budget.workspace("cache row advance").with_resident(resident);
            self.advance_computed_with(name, workspace, budget, advance)
        }));
        if adopted && !matches!(&outcome, Ok(Ok(Some(_)))) {
            self.reservation.detach_adopted_ledger(budget);
        }
        match outcome {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }

    fn advance_computed_with(
        &mut self,
        name: &str,
        workspace: AdmittedWorkspace,
        budget: &mut MemoryBudget,
        advance: impl for<'id> FnOnce(&LiveFrame, &mut CacheSession<'id>) -> Result<()>,
    ) -> Result<Option<Scalar>> {
        let Some((pos, prior, mut session)) = self.lend_computed(name, workspace)? else {
            return Ok(None);
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            advance(self, &mut session)
        }));
        match (outcome, session.advanced.take()) {
            (Ok(Ok(())), Some((candidate, value))) => {
                let row = prior.covered.end - self.origin;
                let copied = match &candidate {
                    Candidate::Exclusive(_) => 0,
                    Candidate::Copied(copy) | Candidate::StagedCopy(copy, _) => copy.allocated_bytes(),
                };
                let resident = session.resident() + copied;
                let bindings = session.workspace.sub_budget(1, resident)
                    .and_then(|step_budget| self.prepare_step_proofs(name, prior, &step_budget));
                match bindings {
                    Ok(bindings) => self.publish_reserved_step(
                        name, (pos, row), value, session, candidate, bindings, budget,
                    ),
                    Err(error) => {
                        drop(candidate);
                        self.hand_back(name, session);
                        Err(error)
                    }
                }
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

    fn lend_computed<'id>(
        &mut self,
        name: &str,
        workspace: AdmittedWorkspace,
        ) -> Result<Option<(usize, CheckpointBinding, CacheSession<'id>)>> {
        let (origin, height) = (self.origin, self.frame.height());
        let proof = self.computed_state_binding(name, false).cloned();
        let (Some(pos), Some(meta)) = (self.frame.column_pos(name), self.computed.get_mut(name))
        else {
            return Err(VolasError::ColumnNotFound(name.to_string()));
        };
        let dtype = self.frame.columns()[pos].dtype();
        let scalar = dtype.is_numeric() || dtype == DType::Bool;
        if !(scalar && meta.resume_ready(origin) && meta.valid_rows < height) {
            return Ok(None);
        }
        let Some(proof) = proof else {
            return Ok(None);
        };
        let committed = meta
            .state
            .take()
            .expect("a resumable column carries a state");
        let before = meta.state_before_last.take();
        let projected = before
            .as_ref()
            .is_some_and(|before| before.same_allocation(&committed));
        let before = before.filter(|_| !projected);
        Ok(Some((
            pos,
            proof,
            CacheSession {
                committed,
                before,
                projected,
                dtype,
                advanced: None,
                word_scratch: None,
                workspace,
                _call: PhantomData,
            },
        )))
    }

    fn hand_back(&mut self, name: &str, session: CacheSession<'_>) {
        let CacheSession {
            mut committed,
            before,
            projected,
            ..
        } = session;
        committed.discard_staged();
        let meta = self.computed.get_mut(name).expect("lent by this call");
        meta.state_before_last = if projected {
            committed.previous()
        } else {
            before
        };
        meta.state = Some(committed);
    }

    #[expect(clippy::too_many_arguments, reason = "scalar publication carries its prepared candidate and loan")]
    fn publish_reserved_step(
        &mut self,
        name: &str,
        (pos, row): (usize, usize),
        value: Scalar,
        session: CacheSession<'_>,
        candidate: Candidate,
        bindings: PreparedStateProofs,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Scalar>> {
        let role = "cache row publication";
        let missing = matches!(value, Scalar::NA(_));
        if matches!(&candidate, Candidate::Exclusive(_))
            && session.before.is_none()
            && !bindings.replaces()
            && self.frame.columns()[pos].scatter_growth_bytes(row, missing).is_ok_and(|bytes| bytes == 0)
            && self.reservation.is_tracked_by(budget)
        {
            let data_before = self.frame.columns()[pos].allocated_bytes();
            self.publish_next(name, (pos, row), value, session, candidate, bindings);
            if self.frame.columns()[pos].allocated_bytes() < data_before {
                let released = data_before - self.frame.columns()[pos].allocated_bytes();
                self.reservation.shrink_to(self.reservation.covered_bytes(budget).saturating_sub(released));
            }
            return Ok(Some(value));
        }
        let next = match &candidate {
            Candidate::Exclusive(_) => &session.committed,
            Candidate::Copied(copy) | Candidate::StagedCopy(copy, _) => copy,
        };
        let next_bytes = next.allocated_bytes();
        let credited = next.charged_state_bytes(budget);
        let proof_delta = if bindings.replaces()
            && self.computed.get(name).is_some_and(|meta| meta.state_bindings.is_none())
        {
            super::state_binding::STATE_PROOF_BYTES
        } else {
            0
        };
        let prepared = (|| -> Result<_> {
            let storage_bytes = |frame: &DataFrame, budget: &mut MemoryBudget| {
                DataFrame::allocated_storage_bytes_in_budget(
                    frame.columns().iter().chain(self.lead.iter().flat_map(super::lead::Lead::columns)),
                    Some(frame.index()),
                    budget,
                )
            };
            let held = storage_bytes(&self.frame, budget)?;
            if self.frame.columns()[pos].scatter_growth_bytes(row, missing)? == 0 {
                return Ok((None, None, held, held));
            }
            let copied = match &candidate {
                Candidate::Exclusive(_) => 0,
                Candidate::Copied(copy) | Candidate::StagedCopy(copy, _) => copy.allocated_bytes(),
            };
            let scratch = session.word_scratch.as_ref().map_or(0, WordScratch::allocated_bytes);
            let proofs = if bindings.replaces() { super::state_binding::STATE_PROOF_BYTES } else { 0 };
            let live = copied + scratch + proofs;
            if let Some((validity, bytes)) = self.frame.stage_scalar_validity(
                pos, row, missing, live, &session.workspace,
            )? {
                let retained = self.frame.storage_with_validity_in_budget(
                    pos, &validity, self.lead.iter().flat_map(super::lead::Lead::columns), budget,
                )?;
                return Ok((None, Some(validity), held.saturating_add(bytes), retained));
            }
            let mut data = self.frame.try_clone()?;
            data.prepare_column_scatter(pos, row, missing, live, &session.workspace, role)?;
            let storage = storage_bytes(&data, budget)?;
            Ok((Some(data), None, storage, storage))
        })();
        let (data, validity, peak_storage, storage) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                drop(candidate);
                self.hand_back(name, session);
                return Err(error);
            }
        };
        let resident = Self::retained_from_storage(storage, self.lead.as_ref(), &self.source, &self.computed);
        let additional = proof_delta.saturating_add(next_bytes.saturating_sub(credited));
        let peak = resident.saturating_add(additional).saturating_add(peak_storage.saturating_sub(storage));
        let settled = resident.saturating_add(additional).saturating_sub(self.budget_owned_state_bytes(budget));
        let mut prepared = Some((data, validity, session, candidate, bindings));
        let result = self.with_staged_reservation(
            budget, (1, peak, settled), role, |_, _| Ok(()),
            |frame, ()| {
                let (data, validity, session, candidate, bindings) = prepared.take().expect("prepared cache row");
                if let Some(data) = data {
                    frame.frame = data;
                }
                if let Some(validity) = validity {
                    frame.frame.publish_scalar_validity(pos, validity);
                }
                let before = frame.frame.columns()[pos].allocated_bytes();
                frame.publish_next(name, (pos, row), value, session, candidate, bindings);
                let released = before.saturating_sub(frame.frame.columns()[pos].allocated_bytes());
                frame.reservation.shrink_to(settled.saturating_sub(released));
                Some(value)
            },
        );
        if let Some((_, _, session, candidate, _)) = prepared {
            drop(candidate);
            self.hand_back(name, session);
        }
        result
    }

    fn publish_next(
        &mut self,
        name: &str,
        (pos, row): (usize, usize),
        value: Scalar,
        session: CacheSession<'_>,
        candidate: Candidate,
        bindings: PreparedStateProofs,
    ) {
        let CacheSession {
            mut committed,
            mut word_scratch,
            ..
        } = session;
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
        let (origin, height) = (self.origin, self.frame.height());
        let meta = self.computed.get_mut(name).expect("lent by this call");
        debug_assert_eq!(row, meta.valid_rows);
        debug_assert!(row < height);
        self.frame
            .write_admitted_scalar_at(pos, row, value)
            .expect("pre-admitted column write");
        meta.note_written(&self.frame.columns()[pos], origin, row, row + 1);
        meta.valid_rows = row + 1;
        meta.state_before_last = advanced.previous();
        meta.state = Some(advanced);
        bindings.land(meta);
        self.note_append();
    }
}
