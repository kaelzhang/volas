//! What a cached directive column's values depend on before its own row, and the
//! [`Checkpoint`] a frame keeps of a recursion's history once it no longer holds the
//! rows the history started on.

use std::{ops::Range, sync::Arc};

use volas_compute::StateWords;
use volas_core::materialization::{
    state::{share_bytes, StateReservation, StateShare},
    BufferKind, Lifetime, MaterializationPlan, MemoryBudget, SharingMode, StateWorkspace,
};
use volas_core::{Column, IndicatorOptions, Result, VolasError};

use super::{ComputedMeta, LiveFrame, SourceGeneration, StateBuffer};

mod anchors;
mod proof;
mod role;

pub use anchors::{Anchors, ANCHOR_CHUNK_POINTS, ANCHOR_SPACING};
pub use crate::spec::History;

/// The rows a cached directive column reads around its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    pub lookback: usize,
    pub resume: usize,
    pub continuation: usize,
    pub history: History,
}

impl Reach {
    pub fn lead(&self) -> usize {
        self.continuation.max(self.resume).max(self.lookback + 1)
    }
}

/// Checkpoint update carried into head compaction.
#[derive(Clone, Debug)]
pub enum CompactionCheckpoint {
    PromotePending { at: usize },
    Set(std::result::Result<Checkpoint, Option<VolasError>>),
}

/// Carried state snapshots returned by replay at a selection's end.
#[derive(Clone, Debug, Default)]
pub struct CarriedStates {
    pub last: Option<Vec<f64>>,
    pub before_last: Option<Vec<f64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointPhase { Closed, Forming }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointBinding {
    pub key: Arc<str>,
    pub options: IndicatorOptions,
    pub source: SourceGeneration,
    pub history_start: usize,
    pub covered: Range<usize>,
    pub phase: CheckpointPhase,
}

impl CheckpointBinding {
    pub(super) fn valid_extent(&self) -> bool {
        self.covered.start == self.history_start && !self.covered.is_empty()
    }

    pub(super) fn fits_frame(&self, origin: usize, height: usize) -> bool {
        let end = origin + height;
        self.covered.end <= end
            && (self.covered.end < end || height == 0 || self.phase == CheckpointPhase::Forming)
    }

    pub(super) fn same_history(&self, key: &str, options: IndicatorOptions, since: usize) -> bool {
        self.key.as_ref() == key && self.options == options && self.history_start == since
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    binding: proof::Proof,
    pub at: usize,
    pub state: Option<StateWords>,
    pub raw_rows: usize,
    pub raw: Vec<(String, Column)>,
}

#[derive(Clone)]
pub struct CheckpointRef {
    points: StateShare<CheckpointBank>,
    slot: usize,
    cached_position: usize,
}

#[derive(Debug)]
enum CheckpointBank {
    One(Checkpoint),
    Many { points: Vec<Checkpoint>, words: usize },
}

impl Checkpoint {
    pub(crate) fn binding_storage_for_batch(count: usize) -> u128 {
        proof::ProofBatch::new(count).allocated_bytes()
    }

    pub(crate) fn binding_storage_for_points(points: &[Self]) -> u128 {
        let mut page = None;
        points.iter().map(|point| point.binding.resident_bytes(&mut page)).sum()
    }

    pub(crate) fn with_state_batch(
        mut points: Vec<Self>,
        count: usize,
        records: impl IntoIterator<Item = Result<(CheckpointBinding, StateWords)>>,
    ) -> Result<Vec<Self>> {
        if !points.is_empty() || points.capacity() < count {
            return Err(VolasError::Value("checkpoint batch output must be empty and preallocated".into()));
        }
        let mut records = records.into_iter();
        proof::ProofBatch::new(count).publish(|| {
            let (binding, state) = records.next()
                .ok_or_else(|| {
                    VolasError::Value("checkpoint batch count does not match its records".into())
                })??;
            Self::check_state_extent(&binding)?;
            Ok((binding, state))
        }, |binding, state| points.push(Self::state_record(binding, state)))?;
        if records.next().is_some() {
            return Err(VolasError::Value("checkpoint batch count does not match its records".into()));
        }
        Ok(points)
    }

    pub fn with_state(binding: CheckpointBinding, state: StateWords) -> Result<Self> {
        Self::check_state_extent(&binding)?;
        Ok(Self::state_record(proof::Proof::new(binding)?, state))
    }

    fn check_state_extent(binding: &CheckpointBinding) -> Result<()> {
        if !binding.valid_extent() {
            return Err(VolasError::Value("invalid checkpoint extent".into()));
        }
        Ok(())
    }

    fn state_record(binding: proof::Proof, state: StateWords) -> Self {
        Self { at: binding.covered.end - 1, binding, state: Some(state), raw_rows: 0, raw: Vec::new() }
    }

    pub(super) fn raw_rows_in_lead(&self, lead_start: Option<usize>) -> usize {
        lead_start.filter(|_| self.state.is_some())
            .map_or(0, |start| self.binding().covered.end.saturating_sub(start))
    }

    pub fn with_raw(binding: CheckpointBinding, raw: Vec<(String, Column)>) -> Result<Self> {
        let raw_rows = binding.covered.len();
        if !binding.valid_extent() || raw.iter().any(|(_, column)| column.len() != raw_rows) {
            return Err(VolasError::Value("raw checkpoint rows do not match its extent".into()));
        }
        for (i, (name, column)) in raw.iter().enumerate() {
            if raw[..i].iter().any(|(other, _)| name == other) {
                return Err(VolasError::Value(format!("duplicate raw checkpoint column \"{name}\"")));
            }
            column.check_layout()?;
        }
        Ok(Self { at: binding.covered.end - 1, binding: proof::Proof::new(binding)?, state: None, raw_rows, raw })
    }

    pub fn binding(&self) -> &CheckpointBinding { &self.binding }

    fn rebind_phase_in(&self, phase: CheckpointPhase, budget: &mut MemoryBudget) -> Result<proof::Proof> {
        if self.binding.phase == phase {
            return Ok(self.binding.clone());
        }
        proof::Proof::new_in(CheckpointBinding { phase, ..self.binding().clone() }, budget)
    }

    pub(super) fn set_phase(&mut self, phase: CheckpointPhase) -> Result<()> {
        self.set_phase_in(phase, &mut MemoryBudget::host_default())
    }

    pub(super) fn set_phase_in(&mut self, phase: CheckpointPhase, budget: &mut MemoryBudget) -> Result<()> {
        self.binding = self.rebind_phase_in(phase, budget)?;
        Ok(())
    }

    pub(super) fn valid_record(&self) -> bool {
        self.binding.valid_extent()
            && self.at.checked_add(1) == Some(self.binding.covered.end)
            && if self.state.is_some() {
                self.raw_rows == 0 && self.raw.is_empty()
            } else {
                self.raw_rows == self.binding.covered.len()
                    && self.raw.iter().enumerate().all(|(i, (name, col))| {
                        col.len() == self.raw_rows && col.check_layout().is_ok()
                            && self.raw[..i].iter().all(|(other, _)| name != other)
                    })
            }
    }

    pub(super) fn source_rows(&self) -> Range<usize> {
        if self.state.is_none() {
            self.binding.covered.clone()
        } else {
            self.at..self.binding.covered.end
        }
    }

    #[inline]
    pub fn has_raw_rows(&self) -> bool {
        #[cfg(test)]
        RAW_CHECKPOINT_CHECKS.with(|checks| checks.set(checks.get() + 1));
        self.raw_rows > 0
    }

    pub fn raw_span(&self) -> Option<(usize, usize)> {
        if self.state.is_some() || self.raw_rows == 0 {
            return None;
        }
        let end = self.at.checked_add(1)?;
        let start = end.checked_sub(self.raw_rows)?;
        (self.binding.valid_extent() && self.binding.covered == (start..end)).then_some((start, end))
    }

    #[inline]
    pub fn unbacked_raw_bytes(raw_rows: usize) -> u128 {
        (raw_rows as u128).saturating_mul(std::mem::size_of::<f64>() as u128)
    }

    fn words(&self) -> usize {
        self.raw.iter().fold(self.state.as_ref().map_or(0, |state| state.len()),
            |words, (_, column)| words.saturating_add(column.len()))
    }

    pub(super) fn raw_copy_bytes(&self) -> u128 {
        self.raw.len() as u128 * size_of::<(String, Column)>() as u128
            + self.raw.iter().map(|(name, _)| name.len() as u128).sum::<u128>()
    }

    pub(super) fn allocated_bytes(&self) -> u128 {
        self.binding.allocated_bytes() + self.state.as_ref().map_or(0, StateWords::allocated_bytes)
            + self.raw.capacity() as u128 * size_of::<(String, Column)>() as u128
            + self.raw.iter().map(|(name, _)| name.capacity() as u128).sum::<u128>()
            + volas_core::sum_column_bytes(self.raw.iter().map(|(_, column)| column), Column::allocated_bytes)
    }

    #[doc(hidden)]
    pub fn try_clone(&self) -> Result<Self> {
        self.try_clone_in(&mut MemoryBudget::host_default())
    }

    pub(crate) fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        if self.raw.is_empty() {
            return Ok(self.clone());
        }
        let mut workspace = StateWorkspace::admit("raw checkpoint metadata", 0, self.raw_copy_bytes(), budget)?;
        self.copy_in(&mut workspace)
    }

    pub(super) fn copy_in(&self, workspace: &mut StateWorkspace) -> Result<Self> {
        let mut reservation = workspace.claim(self.raw.len(), self.raw_copy_bytes())?;
        self.copy_reserved(&mut reservation)
    }

    fn copy_reserved(&self, reservation: &mut StateReservation<'_>) -> Result<Self> {
        let mut raw = reservation.alloc_vec(self.raw.len())?;
        for (source, column) in &self.raw {
            let mut name = reservation.alloc_vec(source.len())?;
            name.extend_from_slice(source.as_bytes());
            raw.push((String::from_utf8(name).expect("copied a UTF-8 name"), column.clone()));
        }
        Ok(Self { at: self.at, binding: self.binding.clone(), state: self.state.clone(), raw_rows: self.raw_rows, raw })
    }
}

impl CheckpointBank {
    fn point(&self, slot: usize) -> &Checkpoint {
        match self { Self::One(point) => point, Self::Many { points, .. } => &points[slot] }
    }
    fn slice(&self) -> &[Checkpoint] {
        match self { Self::One(point) => std::slice::from_ref(point), Self::Many { points, .. } => points }
    }
    fn words(&self) -> usize {
        match self { Self::One(point) => point.words(), Self::Many { words, .. } => *words }
    }
}

impl CheckpointRef {
    #[doc(hidden)]
    pub const HEADER_BYTES: usize = share_bytes::<CheckpointBank>();

    pub(super) fn position(&self) -> usize { self.cached_position }

    pub fn into_owned(self) -> Result<Checkpoint> {
        self.into_owned_in(&mut MemoryBudget::host_default())
    }

    pub(crate) fn into_owned_in(self, budget: &mut MemoryBudget) -> Result<Checkpoint> {
        self.take_owned_in(budget).map_err(|(error, _)| error)
    }

    fn take_owned_in(self, budget: &mut MemoryBudget) -> std::result::Result<Checkpoint, (VolasError, Self)> {
        match self.points.try_unwrap() {
            Ok(CheckpointBank::One(point)) => Ok(point),
            Ok(CheckpointBank::Many { mut points, .. }) => Ok(points.swap_remove(self.slot)),
            Err(points) => points.get().point(self.slot).try_clone_in(budget)
                .map_err(|error| (error, Self { points, ..self })),
        }
    }
}

impl TryFrom<Checkpoint> for CheckpointRef {
    type Error = VolasError;

    fn try_from(point: Checkpoint) -> Result<Self> {
        Self::admit_owned(point, 0, &mut MemoryBudget::host_default())
    }
}

impl CheckpointRef {
    pub(crate) fn admit_owned(point: Checkpoint, resident: u128, budget: &mut MemoryBudget) -> Result<Self> {
        if !point.valid_record() {
            return Err(VolasError::Value("invalid checkpoint record".into()));
        }
        let resident = resident + point.allocated_bytes();
        let mut plan = MaterializationPlan::new("checkpoint reference", 1);
        let existing = plan.push(
            BufferKind::Overhead { bytes: resident }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let header = plan.push(
            BufferKind::Overhead { bytes: Self::HEADER_BYTES as u128 },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope)?;
        admitted.claim_external(existing, resident);
        let at = point.at;
        let points = admitted.share(header, CheckpointBank::One(point))?;
        admitted.finish();
        scope.commit();
        Ok(Self { cached_position: at, points, slot: 0 })
    }
}

impl TryFrom<Arc<Checkpoint>> for CheckpointRef {
    type Error = VolasError;

    fn try_from(point: Arc<Checkpoint>) -> Result<Self> {
        Self::try_from(match Arc::try_unwrap(point) {
            Ok(point) => point,
            Err(point) => point.try_clone()?,
        })
    }
}

#[cfg(test)]
thread_local! {
    static BANK_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static RAW_CHECKPOINT_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl std::ops::Deref for CheckpointRef {
    type Target = Checkpoint;
    fn deref(&self) -> &Checkpoint {
        #[cfg(test)]
        BANK_READS.with(|reads| reads.set(reads.get() + 1));
        self.points.get().point(self.slot)
    }
}

impl std::fmt::Debug for CheckpointRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::ops::Deref::deref(self).fmt(f)
    }
}

impl PartialEq for CheckpointRef {
    fn eq(&self, other: &Self) -> bool {
        std::ops::Deref::deref(self) == std::ops::Deref::deref(other)
    }
}

impl ComputedMeta {
    pub(super) fn record_checkpoint(
        &mut self, checkpoint: std::result::Result<CheckpointRef, Option<VolasError>>, lead_start: Option<usize>,
    ) -> bool {
        let was_raw = self.has_raw_checkpoint();
        self.checkpoint_raw_rows = checkpoint.as_ref().ok().map_or(0, |point| point.raw_rows_in_lead(lead_start));
        (self.checkpoint, self.lost) = match checkpoint {
            Ok(cp) => (Some(cp), None), Err(why) => (None, why),
        };
        was_raw
    }

    fn with_anchors(&self, anchors: Anchors) -> Self {
        Self {
            directive: self.directive.clone(),
            reach: self.reach,
            options: self.options,
            binding_key: self.binding_key.clone(),
            valid_rows: self.valid_rows,
            state_bindings: self.state_bindings.clone(),
            state: self.state.clone(),
            state_before_last: self.state_before_last.clone(),
            since: self.since,
            checkpoint: self.checkpoint.clone(),
            checkpoint_raw_rows: self.checkpoint_raw_rows,
            pending: self.pending.clone(),
            anchors,
            lost: self.lost.clone(),
            first_present: self.first_present,
        }
    }

    pub(super) fn forked(&self, origin: usize) -> Result<Self> {
        self.forked_in(origin, &mut MemoryBudget::host_default())
    }

    pub(super) fn forked_in(&self, origin: usize, budget: &mut MemoryBudget) -> Result<Self> {
        let upto = origin + self.valid_rows;
        Ok(self.with_anchors(self.anchors.bounded_in(0, upto, budget)?))
    }
}

impl Clone for ComputedMeta {
    fn clone(&self) -> Self { self.with_anchors(self.anchors.clone()) }
}

impl LiveFrame {
    pub fn computed_anchors(&self, name: &str) -> Option<Anchors> {
        self.computed_anchors_ref(name).and_then(|anchors| anchors.try_share().ok())
    }

    #[doc(hidden)]
    pub fn computed_anchors_ref(&self, name: &str) -> Option<&Anchors> {
        Some(&self.computed.get(name)?.anchors)
    }

    pub fn keep_computed_anchors(&self, name: &str, anchors: Vec<Checkpoint>) -> Result<()> {
        self.keep_computed_anchors_in(name, anchors, &mut MemoryBudget::host_default())
    }

    pub(crate) fn keep_computed_anchors_in(
        &self,
        name: &str,
        anchors: Vec<Checkpoint>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            for point in &anchors {
                self.validate_checkpoint(meta, point)?;
                self.check_anchor_endpoint(point)?;
            }
            meta.anchors.keep_all_in(anchors, budget)?;
        }
        Ok(())
    }

    pub(super) fn check_anchor_endpoint(&self, point: &Checkpoint) -> Result<()> {
        let height = self.frame.height();
        if height > 0 && point.binding().covered.end == self.origin + height {
            return Err(VolasError::Value("an anchor requires a closed row".into()));
        }
        Ok(())
    }

    pub fn computed_checkpoint(&self, name: &str) -> Option<&Checkpoint> {
        self.computed_checkpoint_ref(name).map(std::ops::Deref::deref)
    }

    pub(crate) fn computed_checkpoint_ref(&self, name: &str) -> Option<&CheckpointRef> {
        let meta = self.computed.get(name)?;
        let point = meta.checkpoint.as_ref()?;
        (meta.matches_binding(point.binding()) && self.proves_checkpoint(point.binding())).then_some(point)
    }

    pub fn set_computed_checkpoint(&mut self, name: &str, checkpoint: std::result::Result<Checkpoint, Option<VolasError>>) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            if let Ok(point) = &checkpoint { self.validate_checkpoint(meta, point)?; }
            let lead_start = self.lead.as_ref().map(|lead| self.origin - lead.len());
            let meta = self.computed.get_mut(name).expect("tracked column");
            let is_raw = checkpoint.as_ref().is_ok_and(Checkpoint::has_raw_rows);
            let checkpoint = match checkpoint { Ok(point) => Ok(point.try_into()?), Err(error) => Err(error) };
            let was_raw = meta.record_checkpoint(checkpoint, lead_start);
            self.adjust_raw_checkpoints(was_raw, is_raw);
        }
        Ok(())
    }

    pub fn computed_history_lost(&self, name: &str) -> Option<&VolasError> {
        self.computed.get(name)?.lost.as_ref()
    }

    pub fn set_computed_pending(&mut self, name: &str, checkpoint: Option<Checkpoint>) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            if let Some(point) = &checkpoint { self.validate_checkpoint(meta, point)?; }
            let meta = self.computed.get_mut(name).expect("tracked column");
            meta.pending = checkpoint.map(CheckpointRef::try_from).transpose()?;
        }
        Ok(())
    }

    pub(super) fn install_computed_anchors(&mut self, name: &str, anchors: Anchors) {
        if let Some(meta) = self.computed.get_mut(name) {
            meta.anchors = anchors;
        }
    }

    pub(super) fn update_computed_anchors_with<T>(
        &mut self, name: &str, anchors: Vec<Checkpoint>, cap: Option<u64>, restarts: bool,
        commit: impl FnOnce(&mut Self, u128) -> Result<T>,
    ) -> Result<T> {
        if anchors.is_empty() { return commit(self, 0); }
        if restarts {
            let fresh = Anchors::default();
            let out = fresh.keep_all_after(anchors, cap, |anchor_bytes| commit(self, anchor_bytes))?;
            self.install_computed_anchors(name, fresh);
            return Ok(out);
        }
        let owner = self.require_computed(name)?.anchors.try_share_in(cap)?;
        owner.keep_all_after(anchors, cap, |anchor_bytes| commit(self, anchor_bytes))
    }

    pub fn take_computed_pending(&mut self, name: &str, at: usize) -> Result<Option<Checkpoint>> {
        let end = self.origin + self.frame.height();
        if !self.has_computed_pending(name, at) { return Ok(None); }
        let meta = self.computed.get_mut(name).expect("tracked column");
        let Some(point) = meta.pending.as_ref().filter(|point| point.position() == at) else { return Ok(None); };
        let closed = (point.binding().covered.end < end && point.binding().phase != CheckpointPhase::Closed)
            .then(|| point.rebind_phase_in(CheckpointPhase::Closed, &mut MemoryBudget::host_default())).transpose()?;
        let point = meta.pending.take().expect("validated pending checkpoint");
        match point.take_owned_in(&mut MemoryBudget::host_default()) {
            Ok(mut point) => {
                if let Some(closed) = closed { point.binding = closed; }
                Ok(Some(point))
            }
            Err((error, point)) => {
                meta.pending = Some(point);
                Err(error)
            }
        }
    }

    pub fn carried_histories(&self) -> Vec<(String, usize, usize)> {
        self.computed.iter().filter(|(_, m)| m.reach.history.recursive())
            .map(|(name, m)| (name.as_ref().to_owned(), m.reach.resume, m.since)).collect()
    }

    pub fn has_computed_pending(&self, name: &str, at: usize) -> bool {
        self.computed.get(name).and_then(|meta| meta.pending.as_ref())
            .is_some_and(|point| point.position() == at)
    }

    pub(crate) fn computed_pending_checkpoint(&self, name: &str, at: usize) -> Option<&Checkpoint> {
        let meta = self.computed.get(name)?;
        let point = meta.pending.as_ref().filter(|point| point.position() == at)?;
        self.validate_checkpoint(meta, point).ok()?;
        Some(point)
    }
}

pub(super) fn stage_replay(
    [state, before]: [Option<&StateWords>; 2], pending: Option<&Checkpoint>, resident: u128, budget: &mut MemoryBudget,
) -> Result<([Option<StateBuffer>; 2], Option<CheckpointRef>)> {
    let sources = [state, before, pending.and_then(|point| point.state.as_ref())];
    let sources_bytes = sources.iter().enumerate().filter_map(|(i, words)| {
        let words = (*words)?;
        (!sources[..i].iter().flatten().any(|prior| prior.identity() == words.identity()))
            .then(|| words.allocated_bytes())
    }).sum::<u128>();
    let copies = state.map_or(0, |_| StateBuffer::FROZEN_HEADER_BYTES as u128)
        + [state, before].into_iter().flatten().map(|words| words.len() as u128 * 8).sum::<u128>();
    let raw = pending.map_or(0, Checkpoint::raw_copy_bytes);
    let header = pending.map_or(0, |_| CheckpointRef::HEADER_BYTES as u128);
    let resident = resident + sources_bytes + raw;
    let mut workspace = StateWorkspace::admit("checkpoint replay publication", resident, copies + raw + header, budget)?;
    let states = StateBuffer::copy_word_pair_in([state.map(|words| &**words), before.map(|words| &**words)], &mut workspace)?;
    let pending = pending.map(|point| {
        let at = point.at;
        let mut reservation = workspace.claim(1, raw + header)?;
        let point = point.copy_reserved(&mut reservation)?;
        let points = reservation.share(CheckpointBank::One(point))?;
        Ok::<_, VolasError>(CheckpointRef { points, slot: 0, cached_position: at })
    }).transpose()?;
    Ok((states, pending))
}

#[cfg(test)]
mod history_seam_tests {
    use super::*;
    use crate::live::{ComputedContinuation, LiveContinuation, SourceHistory};
    use volas_core::DataFrame;

    fn dummy_ast() -> crate::Ast {
        (*crate::parse("x").unwrap()).clone()
    }

    fn state_at(df: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
        let binding = df
            .checkpoint_binding(Arc::from(name), Default::default(), 0, at + 1)
            .unwrap();
        Checkpoint::with_state(binding, words.try_into().unwrap()).unwrap()
    }

    fn restored_binding(
        history: &SourceHistory,
        meta: &ComputedContinuation,
        at: usize,
    ) -> CheckpointBinding {
        CheckpointBinding {
            key: meta.binding_key.clone(),
            options: meta.options,
            source: history.spans[0].generation,
            history_start: meta.since,
            covered: meta.since..at + 1,
            phase: CheckpointPhase::Closed,
        }
    }

    #[test]
    fn testing_a_pending_position_never_reads_its_cold_bank() {
        let mut frame = LiveFrame::new(
            DataFrame::new(vec!["ema".into()], vec![Column::f64(vec![1.0; 4])], None).unwrap(),
        )
        .unwrap();
        frame
            .set_computed(
                "ema",
                dummy_ast(),
                Reach {
                    lookback: 2,
                    resume: 0,
                    continuation: 2,
                    history: History::Recursive,
                },
            )
            .unwrap();
        let binding = frame
            .checkpoint_binding(Arc::from("ema"), Default::default(), 0, 3)
            .unwrap();
        let point = Checkpoint::with_state(binding, vec![42.0].try_into().unwrap()).unwrap();
        frame.set_computed_pending("ema", Some(point)).unwrap();
        BANK_READS.with(|reads| reads.set(0));
        assert!(frame.has_computed_pending("ema", 2));
        assert!(!frame.has_computed_pending("ema", 3));
        assert!(!frame.has_computed_pending("missing", 2));
        assert_eq!(
            BANK_READS.with(std::cell::Cell::get),
            0,
            "pending positions belong to hot immutable metadata"
        );
        let selected = frame.slice_rows(0, 4).unwrap();
        BANK_READS.with(|reads| reads.set(0));
        assert!(selected.has_computed_pending("ema", 2));
        frame.invalidate_computed_forming_row(3);
        assert!(frame.has_computed_pending("ema", 2));
        assert_eq!(
            BANK_READS.with(std::cell::Cell::get),
            0,
            "pending positions belong to hot immutable metadata"
        );
    }

    #[test]
    fn raw_checkpoint_maintenance_scales_linearly_across_compaction_and_updates() {
        let reach = Reach {
            lookback: 2,
            resume: 0,
            continuation: 2,
            history: History::Recursive,
        };
        let build_cached = |count: usize, origin: usize, height: usize| {
            let mut names = Vec::with_capacity(count + 1);
            let mut cols = Vec::with_capacity(count + 1);
            names.push("x".into());
            cols.push(Column::i64((0..height as i64).collect()));
            for i in 0..count {
                names.push(format!("c{i}"));
                cols.push(Column::f64(vec![1.0; height]));
            }
            let mut df = crate::checkpoint_fixtures::with_origin(
                DataFrame::new(names, cols, None).unwrap(),
                origin,
            );
            for i in 0..count {
                df.set_computed(&format!("c{i}"), dummy_ast(), reach)
                    .unwrap();
            }
            df
        };
        let take_checks = || RAW_CHECKPOINT_CHECKS.with(|c| c.replace(0));

        for count in [8usize, 16, 32] {
            let (loop_limit, compact_limit) = (2 * count, 3 * count);
            // 1. Compaction promoting pending state checkpoints (live EMA path).
            let mut df = build_cached(count, 0, 6);
            for i in 0..count {
                let name = format!("c{i}");
                df.set_computed_checkpoint(&name, Ok(state_at(&df, &name, 1, vec![1.0])))
                    .unwrap();
                df.set_computed_pending(&name, Some(state_at(&df, &name, 2, vec![2.0])))
                    .unwrap();
            }
            take_checks();
            df.compact_to(3, &mut MemoryBudget::host_default()).unwrap();
            let compact_checks = take_checks();
            assert!(
                compact_checks <= compact_limit,
                "compaction with pending promotion for {count} columns evaluated has_raw_rows {compact_checks} times (limit {compact_limit})",
            );
            for i in 0..count {
                assert_eq!(df.computed_checkpoint(&format!("c{i}")).unwrap().at, 2);
            }

            // 2. Compaction replacing existing state checkpoints via set_computed_checkpoint.
            let mut df_set = build_cached(count, 0, 6);
            for i in 0..count {
                let name = format!("c{i}");
                df_set
                    .set_computed_checkpoint(&name, Ok(state_at(&df_set, &name, 1, vec![1.0])))
                    .unwrap();
            }
            take_checks();
            for i in 0..count {
                let name = format!("c{i}");
                df_set
                    .set_computed_checkpoint(&name, Ok(state_at(&df_set, &name, 2, vec![2.0])))
                    .unwrap();
            }
            let replace_checks = take_checks();
            assert!(
                replace_checks <= loop_limit,
                "set_computed_checkpoint replacement loop for {count} columns evaluated has_raw_rows {replace_checks} times (limit {loop_limit})",
            );
            df_set
                .compact_to(3, &mut MemoryBudget::host_default())
                .unwrap();
            let set_compact_checks = replace_checks + take_checks();
            assert!(
                set_compact_checks <= compact_limit,
                "compaction with set_computed_checkpoint for {count} columns evaluated has_raw_rows {set_compact_checks} times (limit {compact_limit})",
            );

            // 3. Initial checkpointing from None across all carried columns.
            let mut df_init = build_cached(count, 0, 6);
            take_checks();
            for i in 0..count {
                let name = format!("c{i}");
                df_init
                    .set_computed_checkpoint(&name, Ok(state_at(&df_init, &name, 2, vec![2.0])))
                    .unwrap();
            }
            let init_checks = take_checks();
            assert!(
                init_checks <= count,
                "initial checkpoint loop for {count} columns evaluated has_raw_rows {init_checks} times (limit {count})",
            );

            // 4. Restarting one column's history from row 0 on a non-zero-origin frame clears its raw
            // checkpoint in O(1) without rescanning the other state-checkpointed columns.
            let shifted_seed = build_cached(count + 1, 2, 3);
            let mut carried = shifted_seed.continuation().unwrap();
            carried.source_history.spans[0].rows.start = 0;
            for meta in &mut carried.computed {
                meta.since = 0;
                meta.checkpoint = Some(
                    Checkpoint::with_state(
                        restored_binding(&carried.source_history, meta, 1),
                        vec![1.0].try_into().unwrap(),
                    )
                    .unwrap(),
                );
            }
            carried.computed[count].checkpoint = Some(
                Checkpoint::with_raw(
                    restored_binding(&carried.source_history, &carried.computed[count], 1),
                    vec![("x".into(), Column::f64(vec![1.0, 2.0]))],
                )
                .unwrap(),
            );
            let raw_name = format!("c{count}");
            let mut shifted = LiveFrame::new(
                DataFrame::new(
                    shifted_seed.frame().names().to_vec(),
                    shifted_seed.frame().columns().to_vec(),
                    None,
                )
                .unwrap(),
            )
            .unwrap()
            .with_continuation(carried, |_| Ok((dummy_ast(), reach)), |_, _| true)
            .unwrap();
            let tail = Column::f64(vec![1.0, 2.0, 3.0]);
            let source_binding = shifted
                .checkpoint_binding(
                    Arc::from(raw_name.as_str()),
                    Default::default(),
                    shifted.origin(),
                    shifted.origin() + tail.len(),
                )
                .unwrap();
            take_checks();
            shifted
                .publish_computed(
                    &raw_name,
                    crate::live::CachePublication::Rows {
                        from: 0,
                        tail: &tail,
                        continues: false,
                        states: crate::live::CacheStates::Words([None, None]),
                        source_binding: Some(source_binding),
                        pending: None,
                        anchors: Vec::new(),
                    },
                )
                .unwrap();
            let restart_checks = take_checks();
            assert!(
                restart_checks <= 1,
                "restarting one column alongside {count} state checkpoints evaluated has_raw_rows {restart_checks} times (limit 1)",
            );

            // 5. Removing or overwriting one cached column adjusts raw count in O(1) without rescanning.
            let mut df_inv = build_cached(count + 1, 0, 3);
            for i in 0..count {
                let name = format!("c{i}");
                df_inv
                    .set_computed_checkpoint(&name, Ok(state_at(&df_inv, &name, 1, vec![1.0])))
                    .unwrap();
            }
            let raw_binding = df_inv
                .checkpoint_binding(Arc::from(raw_name.as_str()), Default::default(), 0, 2)
                .unwrap();
            df_inv
                .set_computed_checkpoint(
                    &raw_name,
                    Ok(Checkpoint::with_raw(
                        raw_binding,
                        vec![("x".into(), Column::f64(vec![1.0, 2.0]))],
                    )
                    .unwrap()),
                )
                .unwrap();
            let mut df_inv = df_inv.slice_rows(2, 3).unwrap();
            let mut df_col = df_inv.clone();
            let mut df_rec = df_inv.clone();

            take_checks();
            df_inv.invalidate_computed_on_write(&raw_name).unwrap();
            let inv_checks = take_checks();
            assert!(
                inv_checks <= 1,
                "invalidate_computed_on_write alongside {count} state checkpoints evaluated has_raw_rows {inv_checks} times (limit 1)",
            );

            take_checks();
            df_col
                .set_data_column(&raw_name, Column::f64(vec![9.0]), 0)
                .unwrap();
            let col_checks = take_checks();
            assert!(
                col_checks <= 1,
                "set_column alongside {count} state checkpoints evaluated has_raw_rows {col_checks} times (limit 1)",
            );

            take_checks();
            df_rec.set_computed(&raw_name, dummy_ast(), reach).unwrap();
            let rec_checks = take_checks();
            assert!(
                rec_checks <= 1,
                "set_computed overwrite alongside {count} state checkpoints evaluated has_raw_rows {rec_checks} times (limit 1)",
            );
        }
    }

    #[test]
    fn installing_a_computed_role_releases_only_its_raw_lead() {
        let reach = Reach {
            lookback: 2,
            resume: 2,
            continuation: 2,
            history: History::Window,
        };
        let mut base = LiveFrame::new(
            DataFrame::new(
                vec!["x".into(), "m".into()],
                vec![
                    Column::f64((0..8).map(|i| i as f64).collect()),
                    Column::f64((0..8).map(|i| i as f64 * 2.0).collect()),
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        base.set_computed("m", dummy_ast(), reach).unwrap();
        let continued = base.slice_rows(4, 8).unwrap();

        let mut source = LiveFrame::new(
            DataFrame::new(
                continued.frame().names().to_vec(),
                continued.frame().columns().to_vec(),
                None,
            )
            .unwrap(),
        )
        .unwrap();
        source
            .set_data_column("peer", Column::f64(vec![20.0, 21.0, 22.0, 23.0]), 0)
            .unwrap();
        let mut carried: LiveContinuation = continued.continuation().unwrap();
        let peer = Column::f64(vec![17.0, 18.0, 19.0]);
        carried.lead.push(("peer".into(), peer.clone()));
        carried.source_history.spans[0].rows.start = 0;
        let cp_binding = CheckpointBinding {
            key: carried.computed[0].binding_key.clone(),
            options: carried.computed[0].options,
            source: carried.source_history.spans[0].generation,
            history_start: carried.computed[0].since,
            covered: carried.computed[0].since..4,
            phase: CheckpointPhase::Closed,
        };
        let checkpoint = Checkpoint::with_raw(
            cp_binding,
            vec![("peer".into(), Column::f64(vec![16.0, 17.0, 18.0, 19.0]))],
        )
        .unwrap();
        carried.computed[0].checkpoint = Some(checkpoint.clone());
        let mut df = source
            .with_continuation(carried, |_| Ok((dummy_ast(), reach)), |_, _| true)
            .unwrap();

        df.set_computed_column(
            "x",
            Column::f64(vec![10.0, 11.0, 12.0, 13.0]),
            (dummy_ast(), reach, Arc::from("x"), Default::default()),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        let saved = df.continuation().unwrap();
        assert!(df.is_computed("x") && df.is_computed("m"));
        assert_eq!(saved.lead, [("peer".into(), peer.clone())]);
        assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));

        df.set_data_column("x", Column::f64(vec![30.0, 31.0, 32.0, 33.0]), 0)
            .unwrap();
        let saved = df.continuation().unwrap();
        assert!(!df.is_computed("x") && df.is_computed("m"));
        assert_eq!(saved.lead, [("peer".into(), peer)]);
        assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));
    }
}
