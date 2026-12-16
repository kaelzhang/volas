//! What a cached directive column's values depend on before its own row, and the
//! [`Checkpoint`] a frame keeps of a recursion's history once it no longer holds the
//! rows the history started on.

use std::{ops::Range, sync::Arc};

use volas_compute::StateWords;
use volas_core::materialization::{
    state::{share_bytes, StateReservation, StateShare},
    MemoryBudget, StateWorkspace,
};
use volas_core::{Column, Result, VolasError};
use volas_compute::IndicatorOptions;

use super::{ComputedMeta, LiveFrame, ObservationGeneration, SourceGeneration, StateBuffer};

mod anchors;
#[cfg(test)]
mod observation_tests;
mod proof;
mod record;
mod role;

pub use anchors::{Anchors, ANCHOR_CHUNK_POINTS, ANCHOR_SPACING};
pub use crate::lookback::Reach;
pub use crate::spec::History;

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

/// A stage's retained input with absolute row coordinates. A typed stage stores
/// its cursor and kernel words in a dense float column with no row coordinates.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub enum StageHistory {
    Input { positions: Vec<usize>, column: Column },
    State(Column),
}

impl StageHistory {
    pub fn positions(&self) -> &[usize] {
        match self {
            Self::Input { positions, .. } => positions,
            Self::State(_) => &[],
        }
    }

    pub fn input(&self) -> &Column {
        match self {
            Self::Input { column, .. } | Self::State(column) => column,
        }
    }

    fn coordinate_bytes(&self) -> u128 {
        match self {
            Self::Input { positions, .. } => positions.capacity() as u128 * size_of::<usize>() as u128,
            Self::State(_) => 0,
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.coordinate_bytes() + self.input().allocated_bytes()
    }
}

#[derive(Debug)]
struct WindowHistory {
    positions: Vec<usize>,
    stages: Vec<StageHistory>,
    generations: Vec<ObservationGeneration>,
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    binding: proof::Proof,
    pub at: usize,
    pub state: Option<StateWords>,
    pub raw_rows: usize,
    pub raw: Box<[(String, Column)]>,
    observations: Option<StateShare<WindowHistory>>,
    raw_storage_bytes: u64,
}

impl PartialEq for Checkpoint {
    fn eq(&self, other: &Self) -> bool {
        self.binding == other.binding
            && self.at == other.at
            && self.state == other.state
            && self.raw_rows == other.raw_rows
            && self.raw == other.raw
            && self.observation_positions() == other.observation_positions()
            && self.stage_history() == other.stage_history()
            && self.observation_generations() == other.observation_generations()
    }
}

#[derive(Clone)]
pub struct CheckpointRef {
    points: StateShare<CheckpointBank>,
    slot: u8,
    cached_position: usize,
    forked: bool,
}

#[derive(Debug)]
enum CheckpointBank {
    One(Checkpoint),
    Many {
        points: Vec<Checkpoint>,
        #[cfg(test)]
        words: usize,
    },
}

#[derive(Default)]
struct AllocationIdentities {
    inline: [usize; 8],
    len: usize,
    overflow: volas_core::SeededHashSet<usize>,
    #[cfg(test)]
    fixed_capacity: bool,
}

impl AllocationIdentities {
    const ROLE: &'static str = "checkpoint allocation identities";

    fn insert(&mut self, id: usize, live: u128, budget: &MemoryBudget) -> Result<bool> {
        if self.inline[..self.len].contains(&id) {
            return Ok(false);
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = id;
            self.len += 1;
            return Ok(true);
        }
        if self.overflow.contains(&id) {
            return Ok(false);
        }
        if self.overflow.len() == self.overflow.capacity() {
            #[cfg(test)]
            if self.fixed_capacity {
                return Err(volas_core::materialization::reservation_error(1, Self::ROLE));
            }
            let target = self.overflow.capacity().saturating_mul(2).max(1);
            volas_core::grow_hashset_with_base(
                budget, live.saturating_sub(self.allocation_bytes()), &mut self.overflow,
                target, Self::ROLE,
            )?;
        }
        Ok(self.overflow.insert(id))
    }

    fn allocation_bytes(&self) -> u128 {
        volas_core::hashset_table_bytes::<usize>(self.overflow.capacity())
    }

    #[cfg(test)]
    fn prepare_growth(&mut self, additional: usize, live: u128, budget: &MemoryBudget) -> Result<()> {
        let count = (self.len + self.overflow.len()).checked_add(additional)
            .ok_or_else(|| volas_core::materialization::capacity_overflow(Self::ROLE))?;
        let overflow = count.saturating_sub(self.inline.len());
        if overflow > self.overflow.capacity() {
            budget.check_transient(overflow,
                live.saturating_add(volas_core::hashset_table_bytes::<usize>(overflow)), Self::ROLE)?;
            volas_core::reserve_row_storage(overflow, Self::ROLE, |target| {
                self.overflow.try_reserve(target - self.overflow.len())
            })?;
        }
        self.fixed_capacity = true;
        self.clear();
        Ok(())
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.len = 0;
        self.overflow.clear();
    }
}

/// Account for the allocations held by checkpoint references and anchor stores.
struct CheckpointMemory<'a> {
    workspace: &'a MemoryBudget,
    budget: Option<&'a MemoryBudget>,
    seen: AllocationIdentities,
    seen_proofs: AllocationIdentities,
    seen_words: AllocationIdentities,
    distinct_proofs: bool,
    bytes: u128,
    error: Option<VolasError>,
}

impl<'a> CheckpointMemory<'a> {
    fn total(&self) -> Result<u128> {
        self.error.as_ref().map_or(Ok(self.bytes), |error| Err(error.clone()))
    }

    fn new(workspace: &'a MemoryBudget, budget: Option<&'a MemoryBudget>) -> Self {
        Self {
            workspace,
            budget,
            seen: AllocationIdentities::default(),
            seen_proofs: AllocationIdentities::default(),
            seen_words: AllocationIdentities::default(),
            distinct_proofs: false,
            bytes: 0,
            error: None,
        }
    }

    fn allocation_bytes(&self) -> u128 {
        self.seen.allocation_bytes() + self.seen_proofs.allocation_bytes() + self.seen_words.allocation_bytes()
    }

    #[cfg(test)]
    fn prepare_growth(&mut self, additional: usize) -> Result<()> {
        let live = self.allocation_bytes();
        self.seen.prepare_growth(additional, live, self.workspace)?;
        let live = self.allocation_bytes();
        self.seen_proofs.prepare_growth(additional, live, self.workspace)?;
        let live = self.allocation_bytes();
        self.seen_words.prepare_growth(additional, live, self.workspace)?;
        self.bytes = 0;
        Ok(())
    }

    #[cfg(test)]
    fn reuse<'b>(self, workspace: &'b MemoryBudget, budget: Option<&'b MemoryBudget>) -> CheckpointMemory<'b> {
        let Self { mut seen, mut seen_proofs, mut seen_words, .. } = self;
        seen.clear();
        seen_proofs.clear();
        seen_words.clear();
        CheckpointMemory { workspace, budget, seen, seen_proofs, seen_words, distinct_proofs: false, bytes: 0, error: None }
    }

    fn record_identity(error: &mut Option<VolasError>, result: Result<bool>) -> bool {
        match result {
            Ok(inserted) => inserted,
            Err(refused) => {
                *error = Some(refused);
                false
            }
        }
    }

    fn resident(&mut self, bytes: u128) {
        if self.budget.is_none() {
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }

    fn share<T>(&mut self, share: &StateShare<T>) -> bool {
        let live = self.allocation_bytes();
        if self.error.is_some() || !Self::record_identity(&mut self.error, self.seen.insert(share.identity(), live, self.workspace)) {
            return false;
        }
        let bytes = self.budget.map_or_else(|| share.allocated_header_bytes() as u128, |budget| budget.state_bytes(share));
        self.bytes = self.bytes.saturating_add(bytes);
        true
    }

    fn point(&mut self, point: &Checkpoint) {
        if self.error.is_some() { return; }
        if let Some(words) = &point.state {
            let id = words.identity();
            let live = self.allocation_bytes();
            if Self::record_identity(&mut self.error, self.seen_words.insert(id, live, self.workspace)) {
                let bytes = self.budget.map_or_else(|| words.allocated_bytes(), |budget| words.charged_state_bytes(budget));
                self.bytes = self.bytes.saturating_add(bytes);
            }
        }
        if self.budget.is_none() {
            let proof = std::ptr::from_ref(point.binding()) as usize;
            let live = self.allocation_bytes();
            if self.distinct_proofs || Self::record_identity(&mut self.error, self.seen_proofs.insert(proof, live, self.workspace)) {
                self.resident(point.binding.allocated_bytes());
            }
            self.resident(point.raw_allocated_bytes());
        }
    }

    fn bank(&mut self, bank: &StateShare<CheckpointBank>) {
        if self.distinct_proofs {
            self.resident(bank.allocated_header_bytes() as u128);
        } else if !self.share(bank) {
            return;
        }
        if let CheckpointBank::Many { points, .. } = bank.get() {
            self.resident(points.capacity() as u128 * size_of::<Checkpoint>() as u128);
        }
        for point in bank.get().slice() {
            self.point(point);
        }
    }
}

pub(super) fn charge_staged_checkpoint_bytes(
    checkpoint: Option<&Checkpoint>,
    anchors: &[Checkpoint],
    budget: &mut volas_core::BudgetScope<'_>,
    role: &'static str,
) -> Result<()> {
    let measure = |credit: Option<&MemoryBudget>| {
        let mut memory = CheckpointMemory::new(budget, credit);
        for point in checkpoint.into_iter().chain(anchors) {
            memory.point(point);
        }
        memory.total()
    };
    let bytes = measure(None)?.saturating_sub(measure(Some(budget))?);
    budget.charge_persistent(anchors.len() + usize::from(checkpoint.is_some()), bytes, role)
}

impl CheckpointBank {
    fn point(&self, slot: usize) -> &Checkpoint {
        match self { Self::One(point) => point, Self::Many { points, .. } => &points[slot] }
    }
    fn slice(&self) -> &[Checkpoint] {
        match self { Self::One(point) => std::slice::from_ref(point), Self::Many { points, .. } => points }
    }
    #[cfg(test)]
    fn words(&self) -> usize {
        match self { Self::One(point) => point.words(), Self::Many { words, .. } => *words }
    }
}

impl CheckpointRef {
    #[doc(hidden)]
    pub const HEADER_BYTES: usize = share_bytes::<CheckpointBank>();

    #[doc(hidden)]
    pub const COLD_ALLOCATION_LAYOUT: std::alloc::Layout =
        StateShare::<CheckpointBank>::cold_allocation_layout();

    pub(super) fn position(&self) -> usize { self.cached_position }

    pub(super) fn settle_boundary_credit(&mut self, reservation: &mut volas_core::materialization::MemoryReservation) {
        let Some(CheckpointBank::One(point)) = self.points.get_mut() else { return; };
        if let Some(words) = &mut point.state {
            words.settle_state_credit(reservation);
        }
    }

    #[doc(hidden)]
    pub fn into_owned_in(self, budget: &mut MemoryBudget) -> Result<Checkpoint> {
        match self.points.try_unwrap() {
            Ok(CheckpointBank::One(point)) => Ok(point),
            Ok(CheckpointBank::Many { mut points, .. }) => Ok(points.swap_remove(usize::from(self.slot))),
            Err(points) => points.get().point(usize::from(self.slot)).try_clone_in(budget),
        }
    }
}

impl CheckpointRef {
    #[doc(hidden)]
    pub fn admit_owned(point: Checkpoint, resident: u128, budget: &mut MemoryBudget) -> Result<Self> {
        Self::admit_impl(point, resident, false, budget)
    }

    /// Wrap a checkpoint whose payload is already charged persistently in `budget`,
    /// admitting only the shared-bank header without double-charging `point.allocated_bytes()`.
    pub(crate) fn admit_staged(point: Checkpoint, budget: &mut MemoryBudget) -> Result<Self> {
        Self::admit_impl(point, 0, true, budget)
    }

    fn admit_impl(point: Checkpoint, resident: u128, staged: bool, budget: &mut MemoryBudget) -> Result<Self> {
        if !point.valid_record() {
            return Err(VolasError::Value("invalid checkpoint record".into()));
        }
        let resident = if staged {
            resident
        } else {
            let credited = point.state.as_ref().map_or(0, |words| words.charged_state_bytes(budget));
            resident + point.allocated_bytes().saturating_sub(credited)
        };
        let at = point.at;
        let points = budget.share_state("checkpoint reference", resident, CheckpointBank::One(point))?;
        Ok(Self {
            cached_position: at,
            forked: false,
            points,
            slot: 0,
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
        self.points.get().point(usize::from(self.slot))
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
    pub(super) fn land_active_checkpoint(
        &mut self, checkpoint: std::result::Result<CheckpointRef, Option<VolasError>>,
        lead_rows: usize,
    ) {
        (self.checkpoint, self.lost, self.checkpoint_lead_rows) = match checkpoint {
            Ok(point) => (Some(point), None, lead_rows),
            Err(lost) => (None, lost, 0),
        };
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
            checkpoint_lead_rows: self.checkpoint_lead_rows,
            pending: self.pending.clone(),
            anchors,
            forked_anchors: self.forked_anchors,
            lost: self.lost.clone(),
            first_present: self.first_present,
        }
    }

    pub(super) fn forked_in(
        &self, origin: usize, independent: bool, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let upto = origin + self.valid_rows;
        let (anchors, _) = self.anchors.selection_in(0, upto, None, budget)?;
        let mut fork = self.with_anchors(anchors);
        if independent {
            fork.mark_forked();
        }
        Ok(fork)
    }
}

impl CheckpointRef {
    pub(super) fn mark_forked(&mut self) {
        self.forked = true;
    }
}

impl ComputedMeta {
    pub(super) fn checkpoint_bytes(&self, budget: &MemoryBudget, credited: bool) -> Result<u128> {
        self.checkpoint_bytes_with(None, budget, credited)
    }

    pub(super) fn checkpoint_bytes_with(
        &self, also: Option<&Self>, budget: &MemoryBudget, credited: bool,
    ) -> Result<u128> {
        self.checkpoint_bytes_where(also, budget, credited, |_| true)
    }

    pub(super) fn checkpoint_bytes_where(
        &self, also: Option<&Self>, budget: &MemoryBudget, credited: bool,
        keep: impl Fn(&CheckpointRef) -> bool,
    ) -> Result<u128> {
        Self::checkpoints_bytes(std::iter::once(self).chain(also), budget, credited.then_some(budget), keep)
    }

    pub(super) fn checkpoints_bytes<'a>(
        metas: impl Iterator<Item = &'a Self>, workspace: &MemoryBudget, credit: Option<&MemoryBudget>,
        keep: impl Fn(&CheckpointRef) -> bool,
    ) -> Result<u128> {
        let mut memory = CheckpointMemory::new(workspace, credit);
        for meta in metas {
            meta.visit_checkpoints(&mut memory, &keep);
        }
        memory.total()
    }

    fn visit_checkpoints(&self, memory: &mut CheckpointMemory<'_>, keep: impl Fn(&CheckpointRef) -> bool) {
        for point in self.checkpoint.iter().chain(&self.pending) {
            if keep(point) && (memory.budget.is_none() || !point.forked) {
                memory.bank(&point.points);
            }
        }
        self.anchors.visit_allocations(memory, memory.budget.is_some() && self.forked_anchors);
    }

}

impl Clone for ComputedMeta {
    fn clone(&self) -> Self { self.with_anchors(self.anchors.clone()) }
}

/// Read access to a frame's admitted anchor directory.
///
/// Publication requires the mutable frame so it can settle the reservation.
/// ```compile_fail
/// fn publish(frame: &volas_directive::LiveFrame, budget: &mut volas_core::MemoryBudget) {
///     frame.computed_anchors_ref("cache").unwrap().keep_all_in(Vec::new(), budget).unwrap();
/// }
/// ```
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct AnchorView<'a>(&'a Anchors);

impl AnchorView<'_> {
    pub fn nearest(&self, at: usize) -> Option<CheckpointRef> {
        self.0.nearest(at)
    }

    /// Freeze a standalone snapshot for a caller that owns a separate directory.
    pub fn snapshot_in(&self, budget: &mut MemoryBudget) -> Result<Anchors> {
        self.0.bounded_in(0, usize::MAX, budget)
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
        Ok::<_, VolasError>(CheckpointRef {
            points,
            slot: 0,
            cached_position: at,
            forked: false,
        })
    }).transpose()?;
    Ok((states, pending))
}

#[cfg(test)]
mod history_seam_tests;
