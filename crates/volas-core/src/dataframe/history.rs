//! What a cached directive column's values depend on before its own row, and the
//! [`Checkpoint`] a frame keeps of a recursion's history once it no longer holds the
//! rows the history started on (a bounded window that dropped its head).
//!
//! Every directive has one of three history classes, owned by the command spec: its
//! values depend on a trailing window (class 1), on a running accumulator over a trailing
//! window (class 2), or on every row before — a recursion, a cumulative line, an unbounded
//! count (class 3). A bounded window computes class 1 whenever its margin holds the
//! window, and classes 2 and 3 only when they are declared. A class-1 or class-2 column,
//! and a class-3 count whose values are a function of its window, are recomputed exactly
//! by any frame holding the window. A recursion depends on every row before: a frame
//! that dropped the rows its history started on recomputes it only from a checkpoint —
//! the state as of a row before the rows it keeps, plus the inputs a resume reads before
//! its first row — and **replays** forward from it. The checkpoint's content is produced
//! and consumed by the directive layer (it knows what a command reads); this module owns
//! where it lives and how it moves with the column.

use std::{ops::Range, sync::Arc};

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::IndicatorOptions;
use crate::materialization::{
    state::{share_bytes, StateReservation, StateShare}, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, SharingMode, StateWorkspace,
};

use super::{SourceGeneration, ComputedMeta, DataFrame, StateBuffer, StateWords};

mod anchors;
mod proof;
mod role;

pub use anchors::{Anchors, ANCHOR_CHUNK_POINTS, ANCHOR_SPACING};

/// How a cached column's values depend on the rows before them: its history class and,
/// for class 3, how a frame keeps it (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum History {
    /// Class 1: a trailing window of [`Reach::lookback`](super::Reach::lookback) rows,
    /// no running accumulator.
    Window,
    /// Class 2: a running accumulator over a trailing window (its sums are exact, so a
    /// value is a function of the window).
    Accumulator,
    /// Class 3, a count over a trailing window (`increase`): declared only, and kept by
    /// recomputing its window.
    Counted,
    /// Class 3, kept by the directive's continuation state (Own or Chain).
    Carried,
}

impl History {
    /// The history class: 1, 2 or 3.
    pub fn class(self) -> u8 {
        match self {
            History::Window => 1,
            History::Accumulator => 2,
            History::Counted | History::Carried => 3,
        }
    }

    /// Whether a value depends on every row before it (a recursion anywhere): only a
    /// carried state or the whole history reproduces it.
    pub fn recursive(self) -> bool {
        matches!(self, History::Carried)
    }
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

/// The history of a recursive cached column before a row a frame keeps: everything a
/// replay of the column from the row after [`at`](Self::at) reads besides the frame's
/// own rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    binding: proof::Proof,
    /// The absolute position of the last row the checkpoint covers; a replay continues
    /// from the row after it.
    pub at: usize,
    /// The column's carried state as of that row (as of its last complete row up to
    /// it); `None` while the history up to it is too short to define one (inside the
    /// warm-up), when [`raw_rows`](Self::raw_rows) and [`raw`](Self::raw) hold the
    /// warm-up prefix instead.
    pub state: Option<StateWords>,
    /// Number of warm-up rows covered up through [`at`](Self::at), independent of
    /// whether the directive reads any real input column (`0` when [`state`](Self::state)
    /// is present). Every column in [`raw`](Self::raw) has length `raw_rows`.
    pub raw_rows: usize,
    /// Raw frame columns from the history's start while the continuation is warming
    /// up. The directive owns their meaning; core only stores them.
    pub raw: Vec<(String, Column)>,
}

/// A shared immutable checkpoint, either a single point or one point of a batch.
/// Batch points share one allocation; looking one up does not allocate or copy words.
/// A frame derivation bounds its retained point and words through this owner.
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
    /// Exact proof storage for a batch of `count` checkpoints. Quote a separately
    /// constructed checkpoint as its own one-point publication.
    #[doc(hidden)]
    pub fn binding_storage_for_batch(count: usize) -> u128 {
        proof::ProofBatch::new(count).allocated_bytes()
    }

    /// Live proof storage, counting adjacent references to the same page once.
    #[doc(hidden)]
    pub fn binding_storage_for_points(points: &[Self]) -> u128 {
        let mut page = None;
        points.iter().map(|point| point.binding.resident_bytes(&mut page)).sum()
    }

    /// Form exactly `count` seeded checkpoints in a preallocated empty output.
    /// The caller admits this output and `binding_storage_for_batch(count)`
    /// together with its live input. Records are consumed in order.
    #[doc(hidden)]
    pub fn with_state_batch(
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
                .ok_or_else(|| VolasError::Value("checkpoint batch count does not match its records".into()))??;
            Self::check_state_extent(&binding)?;
            Ok((binding, state))
        }, |binding, state| points.push(Self::state_record(binding, state)))?;
        if records.next().is_some() {
            return Err(VolasError::Value("checkpoint batch count does not match its records".into()));
        }
        Ok(points)
    }

    /// A seeded state checkpoint at the binding's endpoint.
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

    // A state installed without Replay can still borrow any of the existing lead.
    pub(super) fn raw_rows_in_lead(&self, lead_start: Option<usize>) -> usize {
        lead_start.filter(|_| self.state.is_some())
            .map_or(0, |start| self.binding().covered.end.saturating_sub(start))
    }

    /// Raw warm-up rows covering the binding, including a zero-column prefix.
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

    fn rebind_phase(&self, phase: CheckpointPhase) -> Result<proof::Proof> {
        if self.binding.phase == phase {
            return Ok(self.binding.clone());
        }
        proof::Proof::new(CheckpointBinding { phase, ..self.binding().clone() })
    }

    pub(super) fn set_phase(&mut self, phase: CheckpointPhase) -> Result<()> {
        self.binding = self.rebind_phase(phase)?;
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

    /// Whether this checkpoint retains raw warm-up rows (`raw_rows > 0`).
    #[inline]
    pub fn has_raw_rows(&self) -> bool {
        #[cfg(test)]
        RAW_CHECKPOINT_CHECKS.with(|checks| checks.set(checks.get() + 1));
        self.raw_rows > 0
    }

    /// The `[start, end)` absolute row span of a raw warm-up checkpoint, independent of
    /// whether the directive reads any input column.
    pub fn raw_span(&self) -> Option<(usize, usize)> {
        if self.state.is_some() || self.raw_rows == 0 {
            return None;
        }
        let end = self.at.checked_add(1)?;
        let start = end.checked_sub(self.raw_rows)?;
        (self.binding.valid_extent() && self.binding.covered == (start..end)).then_some((start, end))
    }

    /// Minimum byte footprint of an unbacked raw warm-up checkpoint span (`raw.is_empty()`):
    /// one 8-byte `f64` slot per declared warm-up row.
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
            + crate::sum_column_bytes(self.raw.iter().map(|(_, column)| column), Column::allocated_bytes)
    }

    /// Copy raw names and slots while sharing the underlying values and state words.
    #[doc(hidden)]
    pub fn try_clone(&self) -> Result<Self> {
        self.try_clone_in(&mut MemoryBudget::host_default())
    }

    fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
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
    /// Size of an individually owned checkpoint header.
    #[doc(hidden)]
    pub const HEADER_BYTES: usize = share_bytes::<CheckpointBank>();

    /// Immutable row metadata, usable without touching the cold checkpoint bank.
    pub(super) fn position(&self) -> usize { self.cached_position }

    /// Obtain an owned checkpoint, sharing its opaque state words.
    pub fn into_owned(self) -> Result<Checkpoint> {
        self.into_owned_in(&mut MemoryBudget::host_default())
    }

    /// Transfer an exclusive checkpoint or admit the metadata of a shared copy.
    #[doc(hidden)]
    pub fn into_owned_in(self, budget: &mut MemoryBudget) -> Result<Checkpoint> {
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
    pub(super) fn admit_owned(point: Checkpoint, resident: u128, budget: &mut MemoryBudget) -> Result<Self> {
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
        let mut admitted = plan.admit(budget)?;
        admitted.claim_external(existing, resident);
        let at = point.at;
        let points = admitted.share(header, CheckpointBank::One(point))?;
        admitted.finish();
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
    fn record_checkpoint(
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
            directive: Arc::clone(&self.directive), reach: self.reach, options: self.options, binding_key: self.binding_key.clone(), valid_rows: self.valid_rows,
            state_bindings: self.state_bindings.clone(),
            state: self.state.clone(), state_before_last: self.state_before_last.clone(),
            since: self.since,
            checkpoint: self.checkpoint.clone(), checkpoint_raw_rows: self.checkpoint_raw_rows,
            pending: self.pending.clone(), anchors,
            lost: self.lost.clone(), first_present: self.first_present,
        }
    }

    /// Frame copies share today's immutable prefix and publish independently.
    pub(super) fn forked(&self, origin: usize) -> Result<Self> {
        let upto = origin + self.valid_rows;
        Ok(self.with_anchors(self.anchors.bounded(0, upto)?))
    }
}

impl Clone for ComputedMeta {
    fn clone(&self) -> Self { self.with_anchors(self.anchors.clone()) }
}

impl DataFrame {
    /// The anchors of cached column `name`'s history ([`Anchors`]), if it is cached.
    pub fn computed_anchors(&self, name: &str) -> Option<Anchors> {
        self.computed_anchors_ref(name).cloned()
    }

    /// Borrow this frame's history owner for replay, without materializing a
    /// publication memo merely to read an immutable selection.
    #[doc(hidden)]
    pub fn computed_anchors_ref(&self, name: &str) -> Option<&Anchors> {
        Some(&self.computed.get(name)?.anchors)
    }

    /// Keep `anchors` as anchors of cached column `name`'s history ([`Anchors`]): the
    /// checkpoints a computation over its whole history passed. No-op for an untracked
    /// column.
    pub fn keep_computed_anchors(&self, name: &str, anchors: Vec<Checkpoint>) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            for point in &anchors {
                self.validate_checkpoint(meta, point)?;
                self.check_anchor_endpoint(point)?;
            }
            meta.anchors.keep_all(anchors)?;
        }
        Ok(())
    }

    pub(super) fn check_anchor_endpoint(&self, point: &Checkpoint) -> Result<()> {
        if self.height > 0 && point.binding().covered.end == self.origin + self.height {
            return Err(VolasError::Value("an anchor requires a closed row".into()));
        }
        Ok(())
    }

    /// The checkpoint of cached column `name`'s history, if it keeps one.
    pub fn computed_checkpoint(&self, name: &str) -> Option<&Checkpoint> {
        self.computed_checkpoint_ref(name).map(std::ops::Deref::deref)
    }

    /// Borrow the existing checkpoint owner; replay need not re-box its value.
    #[doc(hidden)]
    pub fn computed_checkpoint_ref(&self, name: &str) -> Option<&CheckpointRef> {
        let meta = self.computed.get(name)?;
        let point = meta.checkpoint.as_ref()?;
        (meta.matches_binding(point.binding()) && self.proves_checkpoint(point.binding())).then_some(point)
    }

    /// Keep `checkpoint` as cached column `name`'s history — or, when none could be
    /// formed, the error that prevented it, if any (`Err`). A checkpoint covers rows before
    /// the ones the frame keeps after the coming drop, so it is set before it. No-op for an
    /// untracked column.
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

    /// Why cached column `name` keeps no checkpoint of its history, if an error prevented
    /// it.
    pub fn computed_history_lost(&self, name: &str) -> Option<&VolasError> {
        self.computed.get(name)?.lost.as_ref()
    }

    /// Keep `checkpoint` as the one cached column `name`'s history will need at the next
    /// drop of the head (see [`take_computed_pending`](Self::take_computed_pending)); a
    /// change to the rows it covers drops it. No-op for an untracked column.
    pub fn set_computed_pending(&mut self, name: &str, checkpoint: Option<Checkpoint>) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            if let Some(point) = &checkpoint { self.validate_checkpoint(meta, point)?; }
            let meta = self.computed.get_mut(name).expect("tracked column");
            meta.pending = checkpoint.map(CheckpointRef::try_from).transpose()?;
        }
        Ok(())
    }

    /// Replace the empty anchors of a newly installed cached column.
    pub(super) fn install_computed_anchors(&mut self, name: &str, anchors: Anchors) {
        if let Some(meta) = self.computed.get_mut(name) {
            meta.anchors = anchors;
        }
    }

    /// Publish anchors only after committing their cached values and endpoints.
    pub(super) fn update_computed_anchors_with<T>(
        &mut self, name: &str, anchors: Vec<Checkpoint>, cap: Option<u64>,
        commit: impl FnOnce(&mut Self, u128) -> Result<T>,
    ) -> Result<T> {
        if anchors.is_empty() { return commit(self, 0); }
        let owner = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?.anchors.try_share_in(cap)?;
        owner.keep_all_after(anchors, cap, |anchor_bytes| commit(self, anchor_bytes))
    }

    /// The pending checkpoint of cached column `name` as of absolute row `at`, taken out,
    /// if it has one there; one as of another row stays.
    pub fn take_computed_pending(&mut self, name: &str, at: usize) -> Result<Option<Checkpoint>> {
        let end = self.origin + self.height;
        if !self.has_computed_pending(name, at) { return Ok(None); }
        let meta = self.computed.get_mut(name).expect("tracked column");
        let Some(point) = meta.pending.as_ref().filter(|point| point.position() == at) else { return Ok(None); };
        let closed = (point.binding().covered.end < end && point.binding().phase != CheckpointPhase::Closed)
            .then(|| point.rebind_phase(CheckpointPhase::Closed)).transpose()?;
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

    /// Promote the captured boundary at `at` into retained history.
    #[doc(hidden)]
    pub fn promote_computed_pending(&mut self, name: &str, at: usize) -> bool {
        if !self.has_computed_pending(name, at) { return false; }
        let lead_start = self.lead.as_ref().map(|lead| self.origin - lead.len());
        let meta = self.computed.get_mut(name).expect("tracked column");
        let Some(cp) = meta.pending.take_if(|p| p.position() == at) else { return false; };
        let is_raw = cp.has_raw_rows();
        let was_raw = meta.record_checkpoint(Ok(cp), lead_start);
        self.adjust_raw_checkpoints(was_raw, is_raw);
        true
    }

    /// The name, resume reach and absolute history start of every carried column.
    /// Compaction uses this snapshot to move the checkpoints before dropping rows.
    pub fn carried_histories(&self) -> Vec<(String, usize, usize)> {
        self.computed.iter().filter(|(_, m)| m.reach.history.recursive())
            .map(|(name, m)| (name.as_ref().to_owned(), m.reach.resume, m.since)).collect()
    }

    /// Whether cached column `name` keeps a pending checkpoint as of absolute row `at`.
    pub fn has_computed_pending(&self, name: &str, at: usize) -> bool {
        self.computed.get(name).and_then(|meta| meta.pending.as_ref())
            .is_some_and(|point| point.position() == at)
    }

    /// Borrow the pending point at `at` to prepare it for a retention boundary.
    #[doc(hidden)]
    pub fn computed_pending_checkpoint(&self, name: &str, at: usize) -> Option<&Checkpoint> {
        let meta = self.computed.get(name)?;
        let point = meta.pending.as_ref().filter(|point| point.position() == at)?;
        self.validate_checkpoint(meta, point).ok()?;
        Some(point)
    }
}

/// Copy frozen replay endpoints and the pending boundary the replay passed under
/// `budget`, before a publication writes anything. `resident` is the cached column's
/// own endpoints and the published tail, which coexist with the copies.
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
mod pending_read_cost_tests {
    use super::*;

    #[test]
    fn testing_a_pending_position_never_reads_its_cold_bank() {
        let mut frame = DataFrame::new(vec!["ema".into()], vec![Column::f64(vec![1.0; 4])], None).unwrap();
        frame.set_computed("ema", Arc::new(()), super::super::Reach {
            lookback: 2, resume: 0, continuation: 2, history: History::Carried,
        }).unwrap();
        let binding = frame.checkpoint_binding(Arc::from("ema"), Default::default(), 0, 3).unwrap();
        let point = Checkpoint::with_state(binding, vec![42.0].try_into().unwrap()).unwrap();
        frame.set_computed_pending("ema", Some(point)).unwrap();
        BANK_READS.with(|reads| reads.set(0));
        assert!(frame.has_computed_pending("ema", 2));
        assert!(!frame.has_computed_pending("ema", 3));
        assert!(!frame.has_computed_pending("missing", 2));
        assert_eq!(BANK_READS.with(std::cell::Cell::get), 0, "pending positions belong to hot immutable metadata");
        let selected = frame.rows(0, 4, &super::super::derive::NoReplay).unwrap();
        BANK_READS.with(|reads| reads.set(0));
        assert!(selected.has_computed_pending("ema", 2));
        frame.invalidate_computed_forming_row(3);
        assert!(frame.has_computed_pending("ema", 2));
        assert_eq!(BANK_READS.with(std::cell::Cell::get), 0, "pending positions belong to hot immutable metadata");
    }
}


#[cfg(test)]
mod raw_record_tests {
    use super::super::snapshot::tests::{admit, continued, directive, full_source, proof, raw, reach, rebuilt, state, with_checkpoint};
    use super::super::{ComputedContinuation, Continuation};
    use crate::{GenerationSpan, SourceHistory};

    use super::*;

    #[test]
    fn a_checkpoint_outside_the_history_and_the_rows_or_of_other_raw_rows_is_refused() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let rows = |n: usize| Column::f64(vec![1.0; n]);
        let read = |carried: Continuation| rebuilt(&df).with_continuation(carried, bind, admit);
        // the history's first row to the frame's last ([0, 8)), raw rows up to it
        for at in [0, 7] {
            assert!(read(with_checkpoint(at, vec![("x".into(), rows(at + 1))])).is_ok(), "{at}");
        }
        for (at, raw, field) in [
            (8, vec![], "checkpoint.at"),
            (usize::MAX, vec![], "checkpoint.at"),
            (3, vec![("x".into(), rows(5))], "checkpoint.raw"),
            (3, vec![("x".into(), rows(2))], "checkpoint.raw"),
            (3, vec![("x".into(), rows(4)), ("x".into(), rows(1))], "checkpoint.raw"),
            // the raw rows of data columns: each once, of a dtype its column continues
            (3, vec![("x".into(), rows(4)), ("x".into(), rows(4))], "checkpoint.raw"),
            (3, vec![("m".into(), rows(4))], "checkpoint.raw"),
            (3, vec![("absent".into(), rows(4))], "checkpoint.raw"),
            (3, vec![("x".into(), Column::str_with(vec!["a".to_string(); 4], crate::Validity::dense()).unwrap())], "checkpoint.raw"),
        ] {
            let error = read(with_checkpoint(at, raw)).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains(&format!("\"{field}\" of the cached column \"m\""))), "{error}");
        }
    }

    #[test]
    fn raw_checkpoint_rows_and_visible_rows_share_a_lossless_dtype() {
        let inexact = (1_i64 << 53) + 1;
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        for (raw, visible, accepted) in [
            (Column::i64(vec![inexact; 4]), Column::f64(vec![1.; 4]), false),
            (Column::f64(vec![1.; 4]), Column::i64(vec![inexact; 4]), false),
            (Column::i64(vec![inexact; 4]), Column::i64(vec![inexact; 4]), true),
        ] {
            let mut frame = rebuilt(&df);
            frame.set_column("x", visible).unwrap();
            let mut carried = with_checkpoint(3, vec![("x".into(), raw)]);
            carried.lead_rows = 0;
            carried.lead.clear();
            let result = frame.with_continuation(carried, bind, admit);
            if accepted {
                assert!(result.is_ok(), "{result:?}");
            } else {
                assert!(matches!(result, Err(VolasError::Value(why)) if why.contains("checkpoint.raw")));
            }
        }
    }

    #[test]
    fn zero_column_raw_checkpoint_preserves_and_validates_row_extent() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let mut template = df.continuation().unwrap();
        full_source(&mut template);
        let read = |cp: Checkpoint| {
            let mut carried = template.clone();
            carried.computed[0].checkpoint = Some(cp);
            rebuilt(&df).with_continuation(carried, bind, admit)
        };
        let current = raw(&template, 3, vec![]);
        let restored = read(current.clone()).unwrap();
        let cp = restored.computed_checkpoint("m").unwrap();
        assert_eq!((cp.at, cp.raw_rows, cp.raw.len()), (3, 4, 0));
        assert_eq!(cp.raw_span(), Some((0, 4)));
        assert!(state(&template, 3, vec![1.0]).raw_span().is_none());
        for rows in [0, 5] {
            let mut bad = current.clone();
            bad.raw_rows = rows;
            assert!(read(bad).is_err());
        }
        let mut bad = state(&template, 3, vec![1.0]);
        bad.raw_rows = 1;
        assert!(read(bad).is_err());
        assert!(Checkpoint::with_raw(proof(&template, 3), vec![("x".into(), Column::f64(vec![1.0; 2]))]).is_err());
    }

    #[test]
    fn zero_column_raw_checkpoint_exceeding_host_memory_is_refused() {
        let bind = |_: &str| Ok((directive(), reach(2)));
        let host = crate::host_memory() as usize;
        let over = host / std::mem::size_of::<f64>() + 1;
        let half = host / (2 * std::mem::size_of::<f64>()) + 1;

        let generation = SourceGeneration::from_words([77, 12, 1]).unwrap();
        let key: Arc<str> = Arc::from("indicator");
        let raw_to = |end| Checkpoint::with_raw(CheckpointBinding {
            key: key.clone(), options: Default::default(), source: generation,
            history_start: 0, covered: 0..end, phase: CheckpointPhase::Closed,
        }, Vec::new()).unwrap();
        let directory = |end| SourceHistory { spans: vec![GenerationSpan { rows: 0..end, generation }] };

        // Single zero-column raw warm-up checkpoint past physical memory.
        let one = DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![1.0])],
            None,
        ).unwrap();
        let single = Continuation {
            origin: over,
            source_history: directory(over + 1),
            stale_by_write: false,
            lead_rows: 0,
            lead: vec![],
            computed: vec![ComputedContinuation {
                name: "m".into(),
                options: Default::default(),
                binding_key: key.clone(),
                valid_rows: 1,
                since: 0,
                first_present: None,
                state: None,
                state_before_last: None,
                checkpoint: Some(raw_to(over)),
                lost: None,
            }],
        };
        let err = one.with_continuation(single, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(msg) if msg.contains("checkpoint raw rows")), "{err}");

        // Two zero-column raw checkpoints that each fit alone but cumulatively exceed host memory.
        let two = DataFrame::new(
            vec!["x".into(), "m1".into(), "m2".into()],
            vec![Column::f64(vec![1.0]); 3],
            None,
        ).unwrap();
        let pair = Continuation {
            origin: half,
            source_history: directory(half + 1),
            stale_by_write: false,
            lead_rows: 0,
            lead: vec![],
            computed: ["m1", "m2"].into_iter().map(|name| ComputedContinuation {
                name: name.into(),
                options: Default::default(),
                binding_key: key.clone(),
                valid_rows: 1,
                since: 0,
                first_present: None,
                state: None,
                state_before_last: None,
                checkpoint: Some(raw_to(half)),
                lost: None,
            }).collect(),
        };
        let err = two.with_continuation(pair, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(msg) if msg.contains("checkpoint raw rows")), "{err}");
    }
}
