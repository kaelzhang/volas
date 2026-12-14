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

use super::{ComputedMeta, LiveFrame, SourceGeneration, StateBuffer};

mod anchors;
mod proof;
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

/// The retained input of a finite stage, ordered by its source coordinates.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct StageHistory {
    pub positions: Vec<usize>,
    pub input: Column,
}

impl StageHistory {
    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.positions.capacity() as u128 * size_of::<usize>() as u128 + self.input.allocated_bytes()
    }
}

#[derive(Debug)]
struct WindowHistory {
    positions: Vec<usize>,
    stages: Vec<StageHistory>,
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    binding: proof::Proof,
    pub at: usize,
    pub state: Option<StateWords>,
    pub raw_rows: usize,
    pub raw: Box<[(String, Column)]>,
    observations: Option<StateShare<WindowHistory>>,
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

impl Checkpoint {
    pub(crate) fn binding_storage_for_batch(count: usize) -> u128 {
        proof::ProofBatch::new(count).allocated_bytes()
    }

    pub(crate) fn binding_storage_for_points(points: &[Self]) -> u128 {
        points.iter().map(|point| point.binding.allocated_bytes()).sum()
    }

    pub(crate) fn with_state_batch_in(
        mut points: Vec<Self>,
        count: usize,
        records: impl IntoIterator<Item = Result<(CheckpointBinding, StateWords)>>,
        budget: &mut MemoryBudget,
    ) -> Result<Vec<Self>> {
        if !points.is_empty() || points.capacity() < count {
            return Err(VolasError::Value("checkpoint batch output must be empty and preallocated".into()));
        }
        let mut records = records.into_iter();
        proof::ProofBatch::new(count).publish_in(|| {
            let (binding, state) = records.next()
                .ok_or_else(|| {
                    VolasError::Value("checkpoint batch count does not match its records".into())
                })??;
            Self::check_state_extent(&binding)?;
            Ok((binding, state))
        }, |binding, state| points.push(Self::state_record(binding, state)), budget)?;
        if records.next().is_some() {
            return Err(VolasError::Value("checkpoint batch count does not match its records".into()));
        }
        Ok(points)
    }

    #[doc(hidden)]
    pub fn with_state_in(
        binding: CheckpointBinding,
        state: StateWords,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::check_state_extent(&binding)?;
        Ok(Self::state_record(proof::Proof::new_in(binding, budget)?, state))
    }

    fn check_state_extent(binding: &CheckpointBinding) -> Result<()> {
        if !binding.valid_extent() {
            return Err(VolasError::Value("invalid checkpoint extent".into()));
        }
        Ok(())
    }

    fn state_record(binding: proof::Proof, state: StateWords) -> Self {
        Self { at: binding.covered.end - 1, binding, state: Some(state), raw_rows: 0, raw: Box::default(), observations: None }
    }

    /// Lead rows before `self.at + 1` that a stateful checkpoint requires retained in the lead.
    pub(super) fn lead_rows_required(&self, node: &crate::types::Ast) -> Result<usize> {
        if self.state.is_none() {
            return Ok(0);
        }
        Ok(crate::replay::checkpoint_raw_start(node, self)?
            .map_or(0, |s| (self.at + 1).saturating_sub(s)))
    }

    #[doc(hidden)]
    pub fn with_raw_in(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::raw_record(binding, raw, None, budget)
    }

    /// A finite observation window represented by its participating inputs and
    /// their absolute row coordinates.
    #[doc(hidden)]
    pub fn with_observations_in(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        positions: Vec<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::with_window_history_in(binding, raw, positions, Vec::new(), budget)
    }

    #[doc(hidden)]
    pub fn with_window_history_in(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        positions: Vec<usize>,
        stages: Vec<StageHistory>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        budget.check_transient(positions.len(), Self::OBSERVATION_OWNER_BYTES, "checkpoint window history")?;
        let history = StateShare::try_new(WindowHistory { positions, stages }, None, "checkpoint window history")?;
        Self::raw_record(binding, raw, Some(history), budget)
    }

    #[doc(hidden)]
    pub fn stage_history(&self) -> &[StageHistory] {
        self.observations.as_ref().map_or(&[], |history| history.get().stages.as_slice())
    }

    const OBSERVATION_OWNER_BYTES: u128 = share_bytes::<WindowHistory>() as u128;

    /// Absolute coordinates of a packed observation window.
    #[doc(hidden)]
    pub fn observation_positions(&self) -> Option<&[usize]> {
        self.observations.as_ref().map(|history| history.get().positions.as_slice())
    }

    fn raw_record(
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        observations: Option<StateShare<WindowHistory>>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let raw_rows = observations.as_ref().map_or(binding.covered.len(), |rows| rows.get().positions.len());
        let extent = observations.as_ref().is_none_or(|history| {
            let history = history.get();
            let rows = &history.positions;
            rows.first().is_some_and(|&row| {
                row == binding.history_start || !history.stages.is_empty() && row >= binding.history_start
            }) && rows.last().is_some_and(|last| *last < binding.covered.end)
                && rows.windows(2).all(|pair| pair[0] < pair[1])
                && (!raw.is_empty() || !history.stages.is_empty())
        });
        let valid_stages = observations.as_ref().is_none_or(|history| history.get().stages.iter().all(|stage| {
            stage.input.len() == stage.positions.len() && stage.input.check_layout().is_ok()
                && stage.positions.first().is_none_or(|&row| row >= binding.history_start)
                && stage.positions.last().is_none_or(|&row| row < binding.covered.end)
                && stage.positions.windows(2).all(|pair| pair[0] < pair[1])
        }));
        if !extent || !valid_stages || !binding.valid_extent() || raw.iter().any(|(_, column)| column.len() != raw_rows) {
            return Err(VolasError::Value("raw checkpoint rows do not match its extent".into()));
        }
        for (i, (name, column)) in raw.iter().enumerate() {
            if raw[..i].iter().any(|(other, _)| name == other) {
                return Err(VolasError::Value(format!("duplicate raw checkpoint column \"{name}\"")));
            }
            column.check_layout()?;
        }
        let mut raw = raw;
        if raw.len() != raw.capacity() {
            let prior = raw.capacity() as u128 * size_of::<(String, Column)>() as u128;
            let mut exact = budget.workspace("raw checkpoint columns").alloc_vec(raw.len(), prior)?;
            exact.append(&mut raw);
            raw = exact;
        }
        Ok(Self {
            at: binding.covered.end - 1,
            binding: proof::Proof::new_in(binding, budget)?,
            state: None,
            raw_rows,
            raw: raw.into_boxed_slice(),
            observations,
        })
    }

    pub fn binding(&self) -> &CheckpointBinding { &self.binding }

    fn rebind_phase_in(&self, phase: CheckpointPhase, budget: &mut MemoryBudget) -> Result<proof::Proof> {
        if self.binding.phase == phase {
            return Ok(self.binding.clone());
        }
        proof::Proof::new_in(CheckpointBinding { phase, ..self.binding().clone() }, budget)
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
                self.raw_rows == self.observation_positions()
                    .map_or(self.binding.covered.len(), <[usize]>::len)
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
        let start = self.binding.history_start;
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

    pub(crate) fn rebind_raw_in(
        &self,
        binding: CheckpointBinding,
        raw: Vec<(String, Column)>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        Self::raw_record(binding, raw, self.observations.clone(), budget)
    }

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.binding.allocated_bytes() + self.state.as_ref().map_or(0, StateWords::allocated_bytes)
            + self.raw_allocated_bytes()
    }

    pub(crate) fn observation_allocated_bytes(&self) -> u128 {
        self.observations.as_ref().map_or(0, |history| {
            let history = history.get();
            Self::OBSERVATION_OWNER_BYTES + history.positions.capacity() as u128 * size_of::<usize>() as u128
                + history.stages.capacity() as u128 * size_of::<StageHistory>() as u128
                + history.stages.iter().map(StageHistory::allocated_bytes).sum::<u128>()
        })
    }

    fn raw_allocated_bytes(&self) -> u128 {
        self.observation_allocated_bytes() + self.raw.len() as u128 * size_of::<(String, Column)>() as u128
            + self.raw.iter().map(|(name, _)| name.capacity() as u128).sum::<u128>()
            + volas_core::DataFrame::allocated_storage_bytes(self.raw.iter().map(|(_, column)| column), None)
    }

    #[doc(hidden)]
    pub fn try_clone_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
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
        Ok(Self { at: self.at, binding: self.binding.clone(), state: self.state.clone(), raw_rows: self.raw_rows, raw: raw.into_boxed_slice(), observations: self.observations.clone() })
    }
}

#[derive(Default)]
struct AllocationIdentities {
    inline: [usize; 8],
    len: usize,
    overflow: Vec<usize>,
    exhausted: bool,
}

impl AllocationIdentities {
    fn insert(&mut self, id: usize) -> bool {
        if self.inline[..self.len].contains(&id) || self.overflow.contains(&id) {
            return false;
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = id;
            self.len += 1;
        } else {
            if self.exhausted || self.overflow.try_reserve(1).is_err() {
                self.exhausted = true;
                return false;
            }
            self.overflow.push(id);
        }
        true
    }
}

/// Account for the allocations held by checkpoint references and anchor stores.
struct CheckpointMemory<'a> {
    budget: Option<&'a MemoryBudget>,
    seen: AllocationIdentities,
    seen_proofs: AllocationIdentities,
    seen_words: AllocationIdentities,
    distinct_proofs: bool,
    bytes: u128,
}

impl<'a> CheckpointMemory<'a> {
    fn total(&self) -> Result<u128> {
        if self.seen.exhausted || self.seen_proofs.exhausted || self.seen_words.exhausted {
            return Err(volas_core::materialization::reservation_error(1, "checkpoint allocation identities"));
        }
        Ok(self.bytes)
    }

    fn new(budget: Option<&'a MemoryBudget>) -> Self {
        Self {
            budget,
            seen: AllocationIdentities::default(),
            seen_proofs: AllocationIdentities::default(),
            seen_words: AllocationIdentities::default(),
            distinct_proofs: false,
            bytes: 0,
        }
    }

    fn resident(&mut self, bytes: u128) {
        if self.budget.is_none() {
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }

    fn share<T>(&mut self, share: &StateShare<T>) -> bool {
        if !self.seen.insert(share.identity()) {
            return false;
        }
        let bytes = self.budget.map_or(share_bytes::<T>() as u128, |budget| budget.state_bytes(share));
        self.bytes = self.bytes.saturating_add(bytes);
        true
    }

    fn point(&mut self, point: &Checkpoint) {
        if let Some(words) = &point.state {
            let id = words.identity();
            if self.seen_words.insert(id) {
                let bytes = self.budget.map_or_else(|| words.allocated_bytes(), |budget| words.charged_state_bytes(budget));
                self.bytes = self.bytes.saturating_add(bytes);
            }
        }
        if self.budget.is_none() {
            let proof = std::ptr::from_ref(point.binding()) as usize;
            if self.distinct_proofs || self.seen_proofs.insert(proof) {
                self.resident(point.binding.allocated_bytes());
            }
            self.resident(point.raw_allocated_bytes());
        }
    }

    fn bank(&mut self, bank: &StateShare<CheckpointBank>) {
        if self.distinct_proofs {
            self.resident(share_bytes::<CheckpointBank>() as u128);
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
        let mut memory = CheckpointMemory::new(credit);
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

    fn settle_boundary_credit(&mut self, reservation: &mut volas_core::materialization::MemoryReservation) {
        let Some(CheckpointBank::One(point)) = self.points.get_mut() else { return; };
        if let Some(words) = &mut point.state {
            words.settle_state_credit(reservation);
        }
    }

    #[doc(hidden)]
    pub fn into_owned_in(self, budget: &mut MemoryBudget) -> Result<Checkpoint> {
        self.take_owned_in(budget).map_err(|(error, _)| error)
    }

    fn take_owned_in(self, budget: &mut MemoryBudget) -> std::result::Result<Checkpoint, (VolasError, Self)> {
        match self.points.try_unwrap() {
            Ok(CheckpointBank::One(point)) => Ok(point),
            Ok(CheckpointBank::Many { mut points, .. }) => Ok(points.swap_remove(usize::from(self.slot))),
            Err(points) => points.get().point(usize::from(self.slot)).try_clone_in(budget)
                .map_err(|error| (error, Self { points, ..self })),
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
    pub(super) fn record_checkpoint(
        &mut self, checkpoint: std::result::Result<CheckpointRef, Option<VolasError>>,
    ) -> Result<bool> {
        let was_raw = self.has_raw_checkpoint();
        self.checkpoint_lead_rows = match &checkpoint {
            Ok(point) => point.lead_rows_required(&self.directive)?,
            Err(_) => 0,
        };
        (self.checkpoint, self.lost) = match checkpoint {
            Ok(cp) => (Some(cp), None), Err(why) => (None, why),
        };
        Ok(was_raw)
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
        let mut fork = self.with_anchors(self.anchors.bounded_in(0, upto, budget)?);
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
    pub(super) fn checkpoint_bytes(&self, budget: Option<&MemoryBudget>) -> u128 {
        self.checkpoint_bytes_with(None, budget)
    }

    pub(super) fn checkpoint_bytes_with(
        &self, also: Option<&Self>, budget: Option<&MemoryBudget>,
    ) -> u128 {
        let mut memory = CheckpointMemory::new(budget);
        for meta in std::iter::once(self).chain(also) {
            for point in meta.checkpoint.iter().chain(&meta.pending) {
                if budget.is_none() || !point.forked {
                    memory.bank(&point.points);
                }
            }
            meta.anchors.visit_allocations(&mut memory, budget.is_some() && meta.forked_anchors);
        }
        // A capacity quote that cannot finish must refuse admission. A failed
        // credit lookup must leave all of the bytes payable by the holder.
        memory.total().unwrap_or(if budget.is_none() { u128::MAX } else { 0 })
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

impl LiveFrame {
    #[doc(hidden)]
    pub fn computed_anchors_ref(&self, name: &str) -> Option<AnchorView<'_>> {
        Some(AnchorView(&self.computed.get(name)?.anchors))
    }

    /// Publish anchors on the holder whose reservation covers their buffers.
    #[doc(hidden)]
    pub fn keep_computed_anchors_in(
        &mut self, name: &str, anchors: Vec<Checkpoint>, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name).filter(|_| !anchors.is_empty()) else {
            return Ok(());
        };
        for point in &anchors {
            self.validate_checkpoint(meta, point)?;
            self.check_anchor_endpoint(point)?;
        }
        self.publish_anchor_directory(name, anchors.len(), budget, |owner, workspace, settle| {
            owner.keep_all_with_growth(anchors, workspace, settle)
        })
    }

    /// Publish an admitted checkpoint bank without copying its checkpoint.
    #[doc(hidden)]
    pub fn keep_computed_anchor_ref_in(
        &mut self, name: &str, point: CheckpointRef, budget: &mut MemoryBudget,
    ) -> Result<()> {
        let meta = self.require_computed(name)?;
        self.validate_checkpoint(meta, &point)?;
        self.check_anchor_endpoint(&point)?;
        self.publish_anchor_directory(name, 1, budget, |owner, workspace, settle| {
            owner.keep_ref_after(point, workspace, true, settle)
        })
    }

    fn publish_anchor_directory(
        &mut self, name: &str, count: usize, budget: &mut MemoryBudget,
        publish: impl FnOnce(&Anchors, &mut MemoryBudget, &mut dyn FnMut(u128) -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let role = "live anchor publication";
        let resident = self.checked_retained_bytes()?.saturating_sub(self.budget_owned_state_bytes(budget));
        let owner = &self.computed.get(name).expect("validated anchor column").anchors;
        let uncovered = if self.reservation.is_tracked_by(budget) {
            0
        } else {
            resident.saturating_sub(owner.resident_bytes()?)
        };
        let mut workspace = budget.workspace(role).sub_budget(count, uncovered)?;
        publish(owner, &mut workspace, &mut |growth| {
            let peak = resident.checked_add(growth)
                .ok_or_else(|| volas_core::materialization::capacity_overflow(role))?;
            let stage = self.reservation.stage_growth(budget, count, peak, role)?;
            self.reservation.commit_stage(stage, peak, count, role)
        })?;
        self.reservation.shrink_to(self.retained_bytes().saturating_sub(self.budget_owned_state_bytes(budget)));
        Ok(())
    }

    pub(super) fn check_anchor_endpoint(&self, point: &Checkpoint) -> Result<()> {
        let height = self.frame.height();
        if height > 0 && point.binding().covered.end == self.origin + height {
            return Err(VolasError::Value("an anchor requires a closed row".into()));
        }
        Ok(())
    }

    #[doc(hidden)] pub fn computed_checkpoint(&self, name: &str) -> Option<&Checkpoint> {
        self.computed_checkpoint_ref(name).map(std::ops::Deref::deref)
    }

    pub(crate) fn computed_checkpoint_ref(&self, name: &str) -> Option<&CheckpointRef> {
        let meta = self.computed.get(name)?;
        let point = meta.checkpoint.as_ref()?;
        self.validate_checkpoint_lineage(meta, point).ok().map(|()| point)
    }

    #[doc(hidden)]
    pub fn set_computed_checkpoint(
        &mut self,
        name: &str,
        checkpoint: std::result::Result<Checkpoint, Option<VolasError>>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name) else { return Ok(()); };
        let is_raw = checkpoint.as_ref().is_ok_and(Checkpoint::has_raw_rows);
        let checkpoint = match checkpoint {
            Ok(point) => Ok(self.prepare_boundary(meta, point, budget)?),
            Err(error) => Err(error),
        };
        let mut candidate = meta.clone();
        let was_raw = candidate.record_checkpoint(checkpoint)?;
        self.publish_boundary(name, candidate, budget)?;
        self.adjust_raw_checkpoints(was_raw, is_raw);
        Ok(())
    }

    #[doc(hidden)] pub fn computed_history_lost(&self, name: &str) -> Option<&VolasError> {
        self.computed.get(name)?.lost.as_ref()
    }

    #[doc(hidden)]
    pub fn set_computed_pending(
        &mut self,
        name: &str,
        checkpoint: Option<Checkpoint>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name) else { return Ok(()); };
        if checkpoint.is_none() && meta.pending.is_none() {
            return Ok(());
        }
        let pending = checkpoint.map(|point| self.prepare_boundary(meta, point, budget)).transpose()?;
        let mut candidate = meta.clone();
        candidate.pending = pending;
        self.publish_boundary(name, candidate, budget)
    }

    fn prepare_boundary(
        &self, meta: &ComputedMeta, mut point: Checkpoint, budget: &mut MemoryBudget,
    ) -> Result<CheckpointRef> {
        self.validate_checkpoint(meta, &point)?;
        budget.transient(|scope| {
            self.admit_current_in(scope)?;
            let uncovered = point.allocated_bytes().saturating_sub(point.state.as_ref().map_or(0, |words| words.charged_state_bytes(scope)));
            let mut workspace = scope.workspace("computed checkpoint publication").sub_budget(1, uncovered)?;
            if let Some(words) = &mut point.state {
                words.own_shared_credit_in(&mut workspace)?;
            }
            CheckpointRef::admit_staged(point, &mut workspace)
        })
    }

    fn publish_boundary(&mut self, name: &str, mut candidate: ComputedMeta, budget: &mut MemoryBudget) -> Result<()> {
        let current = self.require_computed(name)?;
        let target = self.checked_retained_bytes()?.saturating_sub(current.retained_bytes());
        let other_credits = self.budget_owned_state_bytes(budget).saturating_sub(current.charged_state_bytes(budget));
        let endpoints = current.charged_state_bytes(budget).saturating_sub(current.checkpoint_bytes(Some(budget)));
        let coexisting_credits = other_credits + endpoints + current.checkpoint_bytes_with(Some(&candidate), Some(budget));
        let peak = target.saturating_add(current.retained_with(&candidate)).saturating_sub(coexisting_credits);
        let after = target.saturating_add(candidate.retained_bytes())
            .saturating_sub(other_credits + candidate.charged_state_bytes(budget));
        let count = self.height();
        let role = "computed checkpoint publication";
        let stage = self.reservation.stage_growth(budget, count, peak.max(after), role)?;
        self.reservation.preflight_stage(stage, after, count, role)?.publish();
        for point in candidate.checkpoint.iter_mut().chain(candidate.pending.iter_mut()) {
            point.settle_boundary_credit(&mut self.reservation);
        }
        *self.computed.get_mut(name).expect("validated computed column") = candidate;
        Ok(())
    }

    pub(super) fn install_computed_anchors(&mut self, name: &str, anchors: Anchors) {
        if let Some(meta) = self.computed.get_mut(name) {
            meta.anchors = anchors;
            meta.forked_anchors = false;
        }
    }

    pub(super) fn update_computed_anchors_with<T>(
        &mut self,
        name: &str,
        anchors: Vec<Checkpoint>,
        resident: u128,
        restarts: bool,
        budget: &mut MemoryBudget,
        commit: impl FnOnce(&mut Self, u128, &mut MemoryBudget) -> Result<T>,
    ) -> Result<T> {
        if anchors.is_empty() { return commit(self, 0, budget); }
        let mut anchor_budget = budget
            .workspace("anchor checkpoints")
            .sub_budget(anchors.len(), resident)?;
        if restarts {
            let fresh = Anchors::default();
            let out = fresh.keep_all_after(anchors, &mut anchor_budget, true, |anchor_bytes| {
                commit(self, anchor_bytes, budget)
            })?;
            self.install_computed_anchors(name, fresh);
            return Ok(out);
        }
        let owner = self.require_computed(name)?.anchors.try_share_in(&mut anchor_budget)?;
        let out = owner.keep_all_after(anchors, &mut anchor_budget, true, |anchor_bytes| {
            commit(self, anchor_bytes, budget)
        })?;
        self.computed.get_mut(name).expect("published column").anchors = owner;
        Ok(out)
    }

    #[doc(hidden)] pub fn take_computed_pending_in(
        &mut self,
        name: &str,
        at: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Checkpoint>> {
        let end = self.origin + self.frame.height();
        if !self.has_computed_pending(name, at) { return Ok(None); }
        let meta = self.computed.get_mut(name).expect("tracked column");
        let Some(point) = meta.pending.as_ref().filter(|point| point.position() == at) else { return Ok(None); };
        let closed = (point.binding().covered.end < end && point.binding().phase != CheckpointPhase::Closed)
            .then(|| point.rebind_phase_in(CheckpointPhase::Closed, budget)).transpose()?;
        let point = meta.pending.take().expect("validated pending checkpoint");
        match point.take_owned_in(budget) {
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

    #[doc(hidden)] pub fn has_computed_pending(&self, name: &str, at: usize) -> bool {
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
