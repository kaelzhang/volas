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
        let mut page = None;
        points.iter().map(|point| point.binding.resident_bytes(&mut page)).sum()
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
        Self { at: binding.covered.end - 1, binding, state: Some(state), raw_rows: 0, raw: Vec::new() }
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
        Ok(Self {
            at: binding.covered.end - 1,
            binding: proof::Proof::new_in(binding, budget)?,
            state: None,
            raw_rows,
            raw,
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

    pub(crate) fn allocated_bytes(&self) -> u128 {
        self.binding.allocated_bytes() + self.state.as_ref().map_or(0, StateWords::allocated_bytes)
            + self.raw_allocated_bytes()
    }

    fn raw_allocated_bytes(&self) -> u128 {
        self.raw.capacity() as u128 * size_of::<(String, Column)>() as u128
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
        Ok(Self { at: self.at, binding: self.binding.clone(), state: self.state.clone(), raw_rows: self.raw_rows, raw })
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
    seen_words: AllocationIdentities,
    distinct_proofs: bool,
    bytes: u128,
}

impl<'a> CheckpointMemory<'a> {
    fn total(&self) -> Result<u128> {
        if self.seen.exhausted || self.seen_words.exhausted {
            return Err(volas_core::materialization::reservation_error(1, "checkpoint allocation identities"));
        }
        Ok(self.bytes)
    }

    fn new(budget: Option<&'a MemoryBudget>) -> Self {
        Self { budget, seen: AllocationIdentities::default(), seen_words: AllocationIdentities::default(), distinct_proofs: false, bytes: 0 }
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
            if self.distinct_proofs || self.seen.insert(proof) {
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

    pub(super) fn forked_in(&self, origin: usize, budget: &mut MemoryBudget) -> Result<Self> {
        let upto = origin + self.valid_rows;
        Ok(self.with_anchors(self.anchors.bounded_in(0, upto, budget)?))
    }
}

impl CheckpointRef {
    pub(super) fn mark_forked(&mut self) {
        self.forked = true;
    }
}

impl ComputedMeta {
    pub(super) fn checkpoint_bytes(&self, budget: Option<&MemoryBudget>) -> u128 {
        let mut memory = CheckpointMemory::new(budget);
        for point in self.checkpoint.iter().chain(&self.pending) {
            if budget.is_none() || !point.forked {
                memory.bank(&point.points);
            }
        }
        if budget.is_none() || !self.forked_anchors {
            self.anchors.visit_allocations(&mut memory);
        }
        // A capacity quote that cannot finish must refuse admission. A failed
        // credit lookup must leave all of the bytes payable by the holder.
        memory.total().unwrap_or(if budget.is_none() { u128::MAX } else { 0 })
    }
}

impl Clone for ComputedMeta {
    fn clone(&self) -> Self { self.with_anchors(self.anchors.clone()) }
}

impl LiveFrame {
    #[doc(hidden)]
    pub fn computed_anchors_ref(&self, name: &str) -> Option<&Anchors> {
        Some(&self.computed.get(name)?.anchors)
    }

    /// Publish anchors on the holder whose reservation covers their buffers.
    #[doc(hidden)]
    pub fn keep_computed_anchors_in(
        &mut self,
        name: &str,
        anchors: Vec<Checkpoint>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let Some(meta) = self.computed.get(name).filter(|_| !anchors.is_empty()) else {
            return Ok(());
        };
        for point in &anchors {
            self.validate_checkpoint(meta, point)?;
            self.check_anchor_endpoint(point)?;
        }
        let (candidate, ()) = self.stage_mutation_in(budget, |candidate, scope| {
            let record = candidate.computed.get_mut(name).expect("validated anchor column");
            let detached = record.anchors.bounded_in(0, usize::MAX, scope)?;
            detached.keep_all_in(anchors, scope)?;
            record.anchors = detached;
            Ok(())
        })?;
        self.commit_staged_candidate(candidate, budget)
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
        self.validate_checkpoint(meta, point).ok().map(|()| point)
    }

    #[doc(hidden)] pub fn set_computed_checkpoint(&mut self, name: &str, checkpoint: std::result::Result<Checkpoint, Option<VolasError>>, budget: &mut MemoryBudget) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            if let Ok(point) = &checkpoint { self.validate_checkpoint(meta, point)?; }
            let meta = self.computed.get_mut(name).expect("tracked column");
            let is_raw = checkpoint.as_ref().is_ok_and(Checkpoint::has_raw_rows);
            let checkpoint = match checkpoint { Ok(point) => Ok(CheckpointRef::admit_owned(point, 0, budget)?), Err(error) => Err(error) };
            let was_raw = meta.record_checkpoint(checkpoint)?;
            self.adjust_raw_checkpoints(was_raw, is_raw);
        }
        Ok(())
    }

    #[doc(hidden)] pub fn computed_history_lost(&self, name: &str) -> Option<&VolasError> {
        self.computed.get(name)?.lost.as_ref()
    }

    #[doc(hidden)] pub fn set_computed_pending(&mut self, name: &str, checkpoint: Option<Checkpoint>, budget: &mut MemoryBudget) -> Result<()> {
        if let Some(meta) = self.computed.get(name) {
            if let Some(point) = &checkpoint { self.validate_checkpoint(meta, point)?; }
            let meta = self.computed.get_mut(name).expect("tracked column");
            meta.pending = checkpoint.map(|point| CheckpointRef::admit_owned(point, 0, budget)).transpose()?;
        }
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
