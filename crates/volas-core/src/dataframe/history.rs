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

use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};
use crate::materialization::{
    state::{share_bytes, StateReservation, StateShare}, BufferKind, Lifetime, MaterializationPlan, MemoryBudget, SharingMode, StateWorkspace,
};

use super::{ComputedMeta, DataFrame, StateBuffer, StateWords};

mod anchors;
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

/// The history of a recursive cached column before a row a frame keeps: everything a
/// replay of the column from the row after [`at`](Self::at) reads besides the frame's
/// own rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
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
    /// A seeded state checkpoint as of absolute row `at`.
    pub fn with_state(at: usize, state: StateWords) -> Self {
        Self { at, state: Some(state), raw_rows: 0, raw: Vec::new() }
    }

    /// A raw warm-up checkpoint covering `raw_rows` rows through absolute row `at`.
    pub fn with_raw(at: usize, raw_rows: usize, raw: Vec<(String, Column)>) -> Self {
        Self { at, state: None, raw_rows, raw }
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
        Some((start, end))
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
        Ok(Self { at: self.at, state: self.state.clone(), raw_rows: self.raw_rows, raw })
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
        let resident = point.state.as_ref().map_or(0, StateWords::allocated_bytes)
            + crate::sum_column_bytes(point.raw.iter().map(|(_, column)| column), Column::storage_bytes);
        let mut plan = MaterializationPlan::new("checkpoint reference", 1);
        let existing = plan.push(
            BufferKind::Overhead { bytes: resident }, SharingMode::Owned, Lifetime::Transient { stage: 0 },
        );
        let header = plan.push(
            BufferKind::Overhead { bytes: Self::HEADER_BYTES as u128 },
            SharingMode::Owned, Lifetime::Persistent,
        );
        let mut admitted = plan.admit(&mut MemoryBudget::host_default())?;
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
    fn record_checkpoint(&mut self, checkpoint: std::result::Result<CheckpointRef, Option<VolasError>>) -> bool {
        let was_raw = self.has_raw_checkpoint();
        (self.checkpoint, self.lost) = match checkpoint {
            Ok(cp) => (Some(cp), None), Err(why) => (None, why),
        };
        was_raw
    }

    fn with_anchors(&self, anchors: Anchors) -> Self {
        Self {
            directive: Arc::clone(&self.directive), reach: self.reach, valid_rows: self.valid_rows,
            state: self.state.clone(), state_before_last: self.state_before_last.clone(),
            since: self.since, state_at: self.state_at, scratch: self.scratch.clone(),
            checkpoint: self.checkpoint.clone(), pending: self.pending.clone(), anchors,
            lost: self.lost.clone(), first_present: self.first_present,
        }
    }

    /// Frame copies share today's immutable prefix and publish independently.
    pub(super) fn forked(&self, origin: usize) -> Result<Self> {
        let upto = origin.saturating_add(self.valid_rows).saturating_sub(1);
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
            meta.anchors.keep_all(anchors)?;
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
        self.computed.get(name)?.checkpoint.as_ref()
    }

    /// Keep `checkpoint` as cached column `name`'s history — or, when none could be
    /// formed, the error that prevented it, if any (`Err`). A checkpoint covers rows before
    /// the ones the frame keeps after the coming drop, so it is set before it. No-op for an
    /// untracked column.
    pub fn set_computed_checkpoint(&mut self, name: &str, checkpoint: std::result::Result<Checkpoint, Option<VolasError>>) -> Result<()> {
        if let Some(meta) = self.computed.get_mut(name) {
            let is_raw = checkpoint.as_ref().is_ok_and(Checkpoint::has_raw_rows);
            let checkpoint = match checkpoint { Ok(point) => Ok(point.try_into()?), Err(error) => Err(error) };
            let was_raw = meta.record_checkpoint(checkpoint);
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
        if let Some(meta) = self.computed.get_mut(name) {
            meta.pending = checkpoint.map(CheckpointRef::try_from).transpose()?;
        }
        Ok(())
    }

    /// Install an already materialized pending checkpoint.
    #[doc(hidden)]
    pub fn set_computed_pending_ref(&mut self, name: &str, checkpoint: Option<CheckpointRef>) {
        if let Some(meta) = self.computed.get_mut(name) {
            meta.pending = checkpoint;
        }
    }

    /// Replace the empty anchors of a newly installed cached column.
    #[doc(hidden)]
    pub fn install_computed_anchors(&mut self, name: &str, anchors: Anchors) {
        if let Some(meta) = self.computed.get_mut(name) {
            meta.anchors = anchors;
        }
    }

    /// Publish anchors only after committing their cached values and endpoints.
    #[doc(hidden)]
    pub fn update_computed_anchors_with<T>(
        &mut self, name: &str, anchors: Vec<Checkpoint>, commit: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if anchors.is_empty() { return commit(self); }
        let owner = self.computed.get(name).ok_or_else(|| VolasError::ColumnNotFound(name.to_owned()))?.anchors.try_share()?;
        owner.keep_all_after(anchors, || commit(self))
    }

    /// The pending checkpoint of cached column `name` as of absolute row `at`, taken out,
    /// if it has one there; one as of another row stays.
    pub fn take_computed_pending(&mut self, name: &str, at: usize) -> Result<Option<Checkpoint>> {
        let Some(meta) = self.computed.get_mut(name) else { return Ok(None); };
        let Some(point) = meta.pending.take_if(|point| point.position() == at) else { return Ok(None); };
        match point.take_owned_in(&mut MemoryBudget::host_default()) {
            Ok(point) => Ok(Some(point)),
            Err((error, point)) => {
                meta.pending = Some(point);
                Err(error)
            }
        }
    }

    /// Promote the captured boundary at `at` into retained history.
    #[doc(hidden)]
    pub fn promote_computed_pending(&mut self, name: &str, at: usize) -> bool {
        let Some(meta) = self.computed.get_mut(name) else { return false; };
        let Some(cp) = meta.pending.take_if(|p| p.position() == at) else { return false; };
        let is_raw = cp.has_raw_rows();
        let was_raw = meta.record_checkpoint(Ok(cp));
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
        self.computed.get(name).and_then(|m| m.pending.as_ref()).is_some_and(|p| p.position() == at)
    }

    /// A replay continued cached column `name` from its checkpoint: rows `[from,
    /// from + tail.len())` — through the last row — take `tail`, the column is valid
    /// through the last row and carries `state` (as of the last row; none inside the
    /// warm-up) and `before_last` (as of the row before). The history still starts where it did: the rows before
    /// `from` belong to it and keep their values (a bounded frame's hidden history, which
    /// it never shows). An untracked column, or a tail that does not end on the last row,
    /// is an error and nothing is written.
    pub fn continue_computed(
        &mut self,
        name: &str,
        from: usize,
        tail: &Column,
        state: Option<Vec<f64>>,
        before_last: Option<Vec<f64>>,
    ) -> Result<()> {
        let before_last = before_last.filter(|_| self.height > 1 && state.is_some());
        let state = state.filter(|_| self.height > 0);
        self.continue_computed_with(name, from, tail, |resident| {
            Ok((StateBuffer::word_pair([state, before_last], resident)?, None))
        })
    }

    /// Publish a continued tail with its already admitted cache endpoints.
    #[doc(hidden)]
    pub fn continue_computed_buffers(
        &mut self, name: &str, from: usize, tail: &Column,
        state: Option<StateBuffer>, before_last: Option<StateBuffer>,
    ) -> Result<()> {
        let before_last = before_last.filter(|_| self.height > 1 && state.is_some());
        let state = state.filter(|_| self.height > 0);
        self.continue_computed_with(name, from, tail, |_| Ok(([state, before_last], None)))
    }

    /// Stage both terminal copies and the pending checkpoint together before writing the tail.
    #[doc(hidden)]
    pub fn continue_computed_replay(
        &mut self, name: &str, from: usize, tail: &Column, states: [Option<&StateWords>; 2],
        pending: Option<&Checkpoint>, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let [state, before] = states;
        let before = before.filter(|_| self.height > 1 && state.is_some());
        let state = state.filter(|_| self.height > 0);
        let sources = [state, before, pending.and_then(|point| point.state.as_ref())];
        let sources_bytes = sources.iter().enumerate().filter_map(|(i, words)| {
            let words = (*words)?;
            (!sources[..i].iter().flatten().any(|prior| prior.identity() == words.identity()))
                .then(|| words.allocated_bytes())
        }).sum::<u128>();
        let copies = sources[..2].iter().flatten().map(|words| {
            StateBuffer::FROZEN_HEADER_BYTES as u128 + words.len() as u128 * 8
        }).sum::<u128>();
        let raw = pending.map_or(0, Checkpoint::raw_copy_bytes);
        let header = pending.map_or(0, |_| CheckpointRef::HEADER_BYTES as u128);
        self.continue_computed_with(name, from, tail, |resident| {
            let resident = resident + sources_bytes + tail.storage_bytes() + raw;
            let mut workspace = StateWorkspace::admit("checkpoint replay publication", resident, copies + raw + header, budget)?;
            let mut copy = |words: Option<&[f64]>| words.map(|words| StateBuffer::copy_words_in(words, &mut workspace)).transpose();
            let states = [copy(state.map(|words| &**words))?, copy(before.map(|words| &**words))?];
            let pending = pending.map(|point| {
                let at = point.at;
                let mut reservation = workspace.claim(1, raw + header)?;
                let point = point.copy_reserved(&mut reservation)?;
                let points = reservation.share(CheckpointBank::One(point))?;
                Ok::<_, VolasError>(CheckpointRef { points, slot: 0, cached_position: at })
            }).transpose()?;
            Ok((states, pending))
        })
    }

    fn continue_computed_with(
        &mut self, name: &str, from: usize, tail: &Column,
        stage: impl FnOnce(u128) -> Result<([Option<StateBuffer>; 2], Option<CheckpointRef>)>,
    ) -> Result<()> {
        let pos = self
            .column_pos(name)
            .filter(|_| self.computed.contains_key(name))
            .ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))?;
        if from.checked_add(tail.len()) != Some(self.height) {
            return Err(VolasError::Shape(format!(
                "a replay of \"{name}\" from row {from} wrote {} rows of {}",
                tail.len(),
                self.height
            )));
        }
        let ([state, before_last], pending) = stage(self.computed[name].state_bytes())?;
        self.columns[pos].write_rows(from, tail)?;
        let origin = self.origin;
        let height = self.height;
        let meta = self.computed.get_mut(name).expect("tracked above");
        meta.note_written(&self.columns[pos], origin, from, height);
        meta.valid_rows = height;
        // a state describes the last row: a frame without rows carries none
        let last = meta.last_valid(origin);
        meta.state_at = last.unwrap_or(origin);
        meta.state_before_last = before_last;
        meta.state = state;
        if let Some(point) = pending { meta.pending = Some(point); }
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(())
    }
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
        frame.set_computed_pending("ema", Some(Checkpoint::with_state(2, vec![42.0].try_into().unwrap()))).unwrap();
        BANK_READS.with(|reads| reads.set(0));
        assert!(frame.has_computed_pending("ema", 2));
        assert!(!frame.has_computed_pending("ema", 3));
        assert!(!frame.has_computed_pending("missing", 2));
        let selected = frame.rows(0, 4, &super::super::derive::NoReplay).unwrap();
        assert!(selected.has_computed_pending("ema", 2));
        frame.invalidate_computed_forming_row(3);
        assert!(frame.has_computed_pending("ema", 2));
        assert_eq!(BANK_READS.with(std::cell::Cell::get), 0, "pending positions belong to hot immutable metadata");
    }
}
