//! Live directive execution aggregate root ([`LiveFrame`]), checkpoint history,
//! bounded window retention, and directive namespace ownership.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::materialization::MemoryReservation;
use volas_core::{Column, DataFrame, MaterializationPlan, MemoryBudget, Result, SeededHashMap, SliceMode, VolasError};
use volas_compute::IndicatorOptions;

use crate::types::Ast;

mod advance;
mod compact;
mod computed;
mod derive;
mod generation;
mod history;
mod lead;
mod mutate;
pub mod namespace;
mod publish;
mod service;
mod snapshot;
mod state_binding;
mod state_buffer;
mod window;

pub use self::advance::CacheSession;
pub use self::computed::StaleComputed;
pub use self::derive::{Derivation, TfDerivation};
pub use self::generation::{GenerationSpan, SourceGeneration, SourceHistory};
pub use self::history::{
    Anchors, CarriedStates, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef,
    CompactionCheckpoint, History, Reach, ANCHOR_CHUNK_POINTS, ANCHOR_SPACING,
};
pub(crate) use self::lead::{lead_frame_in, lead_frame_metadata_bytes};
pub use self::publish::{CachePublication, CacheStates, RawCheckpointRebind};
pub use self::service::{CachedColumn, ResolvedColumn, ServiceError};
pub use self::snapshot::{BoundStateWords, Carried, ComputedContinuation, LiveContinuation};
pub use self::state_buffer::{StateBuffer, StateSnapshot};
pub use self::window::BoundRejection;
#[doc(hidden)]
pub use self::window::{
    BoundRejectionKind, BoundedError, BoundedLookback, BoundedOptions, DeclarableConflict,
    WindowState,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StaleCause {
    Append,
    Write,
}

impl StaleCause {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Append => "an append",
            Self::Write => "a column write",
        }
    }
}

/// Metadata for a materialized (cached) directive column.
#[derive(Debug)]
#[repr(align(16))]
pub struct ComputedMeta {
    /// Concrete bound directive AST (no `Arc<dyn Any>`).
    pub directive: Arc<Ast>,
    /// Rows this column reads around its own.
    pub reach: Reach,
    /// Participation and clock options of the bound directive.
    pub options: IndicatorOptions,
    pub(super) binding_key: Arc<str>,
    state_bindings: Option<state_binding::StateProofs>,
    pub valid_rows: usize,
    pub state: Option<StateBuffer>,
    pub state_before_last: Option<StateBuffer>,
    pub since: usize,
    pub(super) checkpoint: Option<CheckpointRef>,
    pub(super) checkpoint_lead_rows: usize,
    pub(super) pending: Option<CheckpointRef>,
    pub(super) anchors: Anchors,
    pub(super) lost: Option<VolasError>,
    pub(super) first_present: Option<usize>,
}

/// Concrete live frame combining a pure tabular [`DataFrame`] with cached directive
/// metadata, source generations, lead history, and optional bounded window retention.
pub struct LiveFrame {
    pub(super) frame: DataFrame,
    pub(super) computed: SeededHashMap<Arc<str>, ComputedMeta>,
    pub(super) first_computed: Option<usize>,
    pub(super) origin: usize,
    pub(super) stale_by: StaleCause,
    lead: Option<lead::Lead>,
    pub(super) raw_checkpoints: usize,
    source: generation::SourceDirectory,
    pub(super) window: Option<WindowState>,
    pub(super) reservation: MemoryReservation,
}

/// Bind a directive against a [`LiveFrame`] by data identity (data columns only,
/// excluding cached directive columns).
pub fn bind_live_frame(frame: &LiveFrame, node: &Ast) -> Result<Ast> {
    let resolve = |name: &str| namespace::data_column_name(frame, name, true);
    crate::bind::bind_frame_resolved(node, &resolve)
}

pub(crate) fn bind_for_live<'a>(frame: &LiveFrame, node: &'a Ast) -> Result<Cow<'a, Ast>> {
    if node.frame_bound {
        return Ok(Cow::Borrowed(node));
    }
    bind_live_frame(frame, node).map(Cow::Owned)
}

#[inline]
pub(super) fn retention_earliest(held: usize, head: usize) -> usize {
    held.max(head.saturating_sub(ANCHOR_SPACING))
}

pub(super) fn charge_staged_checkpoint_bytes(
    checkpoint: Option<&Checkpoint>,
    anchors: &[Checkpoint],
    budget: &mut volas_core::BudgetScope<'_>,
    role: &'static str,
) -> Result<()> {
    let mut staged_bytes = checkpoint.map_or(0, crate::exec_resume::history::checkpoint_bytes);
    if !anchors.is_empty() {
        staged_bytes = staged_bytes.saturating_add(
            anchors
                .iter()
                .map(crate::exec_resume::history::checkpoint_bytes)
                .sum::<u128>(),
        );
    }
    if staged_bytes > 0 {
        budget.charge_persistent(1, staged_bytes, role)?;
    }
    Ok(())
}

type ContinuedColumns = (
    SeededHashMap<Arc<str>, ComputedMeta>,
    Vec<(Arc<str>, Vec<Checkpoint>)>,
);

impl LiveFrame {
    /// Wrap a pure tabular [`DataFrame`] in a fresh [`LiveFrame`].
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Value`] if `frame` contains conflicting column directive identities,
    /// or [`VolasError::Memory`] if initial source tracking storage cannot be allocated.
    pub fn new(frame: DataFrame) -> Result<Self> {
        let source = generation::SourceDirectory::new(0..frame.height())?;
        let live = Self {
            frame,
            computed: SeededHashMap::default(),
            first_computed: None,
            origin: 0,
            stale_by: StaleCause::Append,
            lead: None,
            raw_checkpoints: 0,
            source,
            window: None,
            reservation: MemoryReservation::untracked(),
        };
        namespace::validate_schema(&live)?;
        Ok(live)
    }

    /// Wrap a pure tabular [`DataFrame`] with a bounded [`WindowState`].
    #[doc(hidden)]
    pub fn with_window(frame: DataFrame, window: WindowState) -> Result<Self> {
        let mut live = Self::new(frame)?;
        live.window = Some(window);
        Ok(live)
    }

    /// Number of rows currently held by the underlying frame.
    #[inline]
    pub fn height(&self) -> usize {
        self.frame.height()
    }

    /// Number of columns currently held by the underlying frame.
    #[inline]
    pub fn width(&self) -> usize {
        self.frame.width()
    }

    /// Allocated capacity in bytes currently held by this live frame
    /// (distinct underlying and retained lead columns, index, source directory,
    /// and per-column continuation state, checkpoints, and anchors).
    #[doc(hidden)]
    pub fn retained_bytes(&self) -> u128 {
        let mut total = if let Some(lead) = &self.lead {
            volas_core::distinct_column_bytes(
                self.frame.columns().iter().chain(lead.columns()),
                Column::allocated_bytes,
            )
            .saturating_add(self.frame.index().allocated_bytes())
            .saturating_add(lead.metadata_bytes())
        } else {
            self.frame.allocated_bytes()
        };
        total = total.saturating_add(self.source.allocated_bytes());
        for meta in self.computed.values() {
            total = total.saturating_add(meta.retained_bytes());
        }
        total
    }

    /// Bytes currently reserved by this live frame's RAII reservation handle
    /// (excluding `StateShare` allocations separately tracked by the budget ledger).
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
    }

    pub(crate) fn source_allocated_bytes(&self) -> u128 {
        self.source.allocated_bytes()
    }

    pub(crate) fn computed_retained_bytes(&self, name: &str) -> u128 {
        self.computed.get(name).map_or(0, ComputedMeta::retained_bytes)
    }

    /// Bytes of this frame's continuation state exclusively charged to `budget`
    /// via RAII `StateShare` credits (never deducting shares inherited from a
    /// live parent via `try_clone` or `slice_rows`).
    pub(super) fn budget_owned_state_bytes(&self, budget: &MemoryBudget) -> u128 {
        self.computed
            .values()
            .map(|meta| meta.charged_state_bytes(budget))
            .fold(0u128, u128::saturating_add)
    }

    /// Resize this live frame's RAII reservation on `budget` to `bytes`
    /// (excluding `StateShare` bytes already exclusively charged to `budget`).
    pub(crate) fn try_resize_reservation(
        &mut self,
        budget: &mut MemoryBudget,
        bytes: u128,
        role: &'static str,
    ) -> Result<()> {
        let owned_state = self.budget_owned_state_bytes(budget);
        let target = bytes.saturating_sub(owned_state);
        self.reservation.try_resize(budget, self.height(), target, role)
    }

    /// Infallibly shrink this live frame's RAII reservation to `bytes` after an
    /// operation completes or rolls back partially.
    pub(crate) fn commit_reservation(&mut self, budget: &MemoryBudget, bytes: u128) {
        let owned = self.budget_owned_state_bytes(budget);
        let target = bytes.saturating_sub(owned);
        debug_assert!(
            target <= self.reservation.bytes(),
            "reservation under-estimated: target {target} > reserved {}",
            self.reservation.bytes()
        );
        self.reservation.shrink_to(target);
    }

    /// Admit a reservation up to `upper_bytes` on `budget` before running `op`,
    /// shrinking to exact `retained_bytes()` on `Ok` and restoring the prior
    /// reservation (including cross-budget reservations) on `Err`.
    pub(crate) fn with_atomic_reservation<T, F>(
        &mut self, budget: &mut MemoryBudget, upper_bytes: u128, role: &'static str, op: F,
    ) -> Result<T>
    where F: FnOnce(&mut Self, &mut MemoryBudget) -> Result<T> {
        self.with_atomic_reservation_for(budget, self.height(), upper_bytes, role, op)
    }

    pub(crate) fn with_atomic_reservation_for<T, F>(
        &mut self, budget: &mut MemoryBudget, count: usize, upper_bytes: u128, role: &'static str, op: F,
    ) -> Result<T>
    where F: FnOnce(&mut Self, &mut MemoryBudget) -> Result<T> {
        let owned_before = self.budget_owned_state_bytes(budget);
        let target = upper_bytes.saturating_sub(owned_before);
        if self.reservation.is_tracked_by(budget) {
            let prev_bytes = self.reservation.bytes();
            if target > prev_bytes {
                self.reservation.try_resize(budget, count, target, role)?;
            }
            match op(self, budget) {
                Ok(out) => {
                    let after = self.retained_bytes();
                    let owned_after = self.budget_owned_state_bytes(budget);
                    let final_target = after.saturating_sub(owned_after);
                    let admitted_total = upper_bytes
                        .max(prev_bytes.saturating_add(owned_before))
                        .saturating_add(owned_after.saturating_sub(owned_before));
                    debug_assert!(
                        after <= admitted_total,
                        "reservation under-estimated: after {after} > admitted {admitted_total} (upper {upper_bytes}, prev {prev_bytes}, owned {owned_before}->{owned_after})"
                    );
                    if final_target > self.reservation.bytes() {
                        let _ = self.reservation.try_resize(budget, self.height(), final_target, role);
                    } else {
                        self.reservation.shrink_to(final_target);
                    }
                    Ok(out)
                }
                Err(err) => {
                    self.reservation.shrink_to(prev_bytes);
                    Err(err)
                }
            }
        } else {
            let mut staged = MemoryReservation::try_reserve(budget, count, target, role)?;
            match op(self, budget) {
                Ok(out) => {
                    let after = self.retained_bytes();
                    let owned_after = self.budget_owned_state_bytes(budget);
                    let final_target = after.saturating_sub(owned_after);
                    let admitted_total = upper_bytes
                        .saturating_add(owned_after.saturating_sub(owned_before));
                    debug_assert!(
                        after <= admitted_total,
                        "staged reservation under-estimated: after {after} > admitted {admitted_total} (upper {upper_bytes}, owned {owned_before}->{owned_after})"
                    );
                    if final_target > staged.bytes() {
                        let _ = staged.try_resize(budget, self.height(), final_target, role);
                    } else {
                        staged.shrink_to(final_target);
                    }
                    self.reservation = staged;
                    Ok(out)
                }
                Err(err) => {
                    drop(staged);
                    Err(err)
                }
            }
        }
    }

    pub(super) fn sync_reservation(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        let retained = self.retained_bytes();
        self.try_resize_reservation(budget, retained, "live frame")
    }

    pub(super) fn clone_untracked_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let mut computed = SeededHashMap::default();
        for (k, v) in &self.computed {
            computed.insert(Arc::clone(k), v.forked_in(self.origin, budget)?);
        }
        Ok(Self {
            frame: self.frame.try_clone()?,
            computed,
            first_computed: self.first_computed,
            origin: self.origin,
            stale_by: self.stale_by,
            lead: self.lead.clone(),
            raw_checkpoints: self.raw_checkpoints,
            source: self.source.fork(),
            window: self.window.clone(),
            reservation: MemoryReservation::untracked(),
        })
    }

    /// Fallible clone sharing copy-on-write column buffers and forking continuation state
    /// within `budget`. Reserves the cloned frame's full resident footprint conservatively
    /// on `budget`; dropping the clone refunds its reservation automatically.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if cloning frame metadata or continuation state exceeds `budget`.
    pub fn try_clone(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let mut cloned = budget.transient(|scope| self.clone_untracked_in(scope))?;
        for meta in cloned.computed.values_mut() {
            meta.anchors.forked_state = Anchors::FORKED_ALL;
        }
        cloned.sync_reservation(budget)?;
        Ok(cloned)
    }

    /// Install a bounded [`WindowState`] on this live frame, recording any
    /// already-cached computed columns as declared if `window.declared()` is empty.
    #[doc(hidden)]
    pub fn set_window(&mut self, mut window: WindowState) {
        if window.declared().is_empty() && !self.computed.is_empty() {
            let cached: Vec<String> = self
                .frame
                .names()
                .iter()
                .filter(|n| self.is_computed(n))
                .cloned()
                .collect();
            window.set_declared(cached);
        }
        self.window = Some(window);
    }

    /// Record a canonical declared column name on this frame's bounded window.
    #[doc(hidden)]
    pub fn declare_window_column(&mut self, canonical: String) {
        if let Some(window) = &mut self.window {
            window.add_declared(canonical);
        }
    }

    /// Keep only window declarations whose cached column is still computed on this frame.
    #[doc(hidden)]
    pub fn prune_window_declarations(&mut self) {
        let Some(mut window) = self.window.take() else {
            return;
        };
        window.retain_declared(|name| self.is_computed(name));
        self.window = Some(window);
    }

    /// Visible `(start, len)` row range within the physical frame.
    #[inline]
    pub fn logical_range(&self) -> (usize, usize) {
        match &self.window {
            Some(w) => w.logical_range(self.frame.height()),
            None => (0, self.frame.height()),
        }
    }

    /// Physical start row of the currently retained window and lookback margin.
    #[doc(hidden)]
    #[inline]
    pub fn retained_start(&self) -> usize {
        self.window.as_ref().map_or(0, |w| {
            self.frame.height().saturating_sub(w.window_and_margin())
        })
    }

    /// Whether every declared column on a bounded window has warmed up by the first
    /// visible row (always `true` for an unbounded frame).
    pub fn is_warmed(&self) -> bool {
        let Some(w) = &self.window else {
            return true;
        };
        let first_visible = self.origin + self.logical_range().0;
        w.declared()
            .iter()
            .all(|name| self.computed_warmed_at(name, first_visible))
    }

    /// Borrow the underlying [`DataFrame`], including any cached computed columns.
    #[inline]
    pub fn frame(&self) -> &DataFrame {
        &self.frame
    }

    /// Consume this live frame and return its underlying [`DataFrame`].
    #[inline]
    pub fn into_frame(self) -> DataFrame {
        self.frame
    }

    /// Absolute row index of row `0` in the current physical frame.
    #[inline]
    pub fn origin(&self) -> usize {
        self.origin
    }

    #[doc(hidden)]
    #[inline]
    pub fn window(&self) -> Option<&WindowState> {
        self.window.as_ref()
    }

    /// Whether this live frame currently holds any cached computed columns.
    #[inline]
    pub fn has_computed(&self) -> bool {
        !self.computed.is_empty()
    }

    /// Whether `name` is currently a cached computed column on this live frame.
    #[inline]
    pub fn is_computed(&self, name: &str) -> bool {
        self.computed.contains_key(name)
    }

    #[doc(hidden)]
    #[inline]
    pub fn is_computed_at(&self, pos: usize) -> bool {
        self.frame
            .names()
            .get(pos)
            .is_some_and(|name| self.computed.contains_key(name.as_str()))
    }

    pub(super) fn check_computed_positions(&self) -> Result<()> {
        WindowState::admit_origin(self.origin, self.frame.height(), true)?;
        Ok(())
    }

    pub(super) fn set_computed_column(
        &mut self,
        name: &str,
        values: Column,
        computed: (Ast, Reach, Arc<str>, IndicatorOptions),
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.check_computed_positions()?;
        if let Some(pos) = self.frame.column_pos(name) {
            self.replace_column_role(pos, name, Some(values), Some(computed), 0, budget)
        } else {
            self.frame.set_column(name, values)?;
            self.record_computed(name, computed);
            Ok(())
        }
    }

    fn source_for_selection(
        &self,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        origin: usize,
        height: usize,
        lead_rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<generation::SourceDirectory> {
        let retained = origin.saturating_sub(lead_rows)..origin + height;
        let hidden = computed
            .values()
            .flat_map(|meta| meta.checkpoint.iter().chain(&meta.pending))
            .map(|point| point.source_rows());
        self.source.select(retained, hidden, budget)
    }

    /// Derive a contiguous slice `[start, end)` continuing this frame's series within `budget`.
    ///
    /// Bounds are clamped to frame height (`start = start.min(height)`, `end = end.clamp(start, height)`),
    /// matching frame-level slice semantics.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Memory`] if slicing or retaining lead history exceeds `budget`, or
    /// any checkpoint retention error when sealing recursive history at the slice boundary.
    pub fn slice_rows(
        &self,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        self.slice_rows_with_updates(start, end, Vec::new(), budget)
    }

    pub(super) fn prepare_continued_columns(
        &self,
        start: usize,
        end: usize,
        updates: Vec<(String, CompactionCheckpoint)>,
        budget: &mut volas_core::BudgetScope<'_>,
    ) -> Result<ContinuedColumns> {
        let new_origin = self.origin + start;
        let new_height = end - start;

        let mut update_map: Option<SeededHashMap<String, CompactionCheckpoint>> =
            if updates.is_empty() {
                None
            } else {
                let mut map = SeededHashMap::default();
                volas_core::reserve_row_storage(updates.len(), "compaction checkpoints", |n| {
                    map.try_reserve(n)
                })?;
                for (name, update) in updates {
                    map.insert(name, update);
                }
                Some(map)
            };

        let held = self.origin.saturating_sub(self.lead_rows());
        let earliest = retention_earliest(held, new_origin);
        let mut next_computed = SeededHashMap::default();
        let mut staged_anchors: Vec<(Arc<str>, Vec<Checkpoint>)> = Vec::new();
        if !self.computed.is_empty() {
            volas_core::reserve_row_storage(self.computed.len(), "computed metadata", |n| {
                next_computed.try_reserve(n)
            })?;
        }
        for (name, meta) in &self.computed {
            let valid = meta.valid_rows.saturating_sub(start).min(new_height);
            let mut record = meta.forked_in(self.origin, budget)?;
            record.valid_rows = valid;
            if self.origin + meta.valid_rows != new_origin + valid || valid == 0 {
                record.state = None;
                record.state_before_last = None;
                record.state_bindings = None;
            } else if valid == 1 {
                record.state_before_last = None;
            }
            let (anchors, anchor) = if new_height > 0 {
                meta.anchors.selection_in(
                    new_origin,
                    new_origin + new_height,
                    new_origin.checked_sub(1),
                    budget,
                )?
            } else {
                (Anchors::default(), None)
            };
            record.anchors = anchors;
            record.checkpoint = self.selection_point_in(
                record
                    .checkpoint
                    .filter(|p| p.position() < new_origin + new_height),
                new_origin + new_height,
                new_height > 0,
                budget,
            )?;
            if let Some(update) = update_map
                .as_mut()
                .and_then(|map| map.remove(name.as_ref()))
            {
                match update {
                    CompactionCheckpoint::PromotePending { at } => {
                        let promoted = match record
                            .pending
                            .as_ref()
                            .filter(|p| p.position() == at)
                            .cloned()
                        {
                            Some(point) => Some(point),
                            None => match self.computed_pending_checkpoint(name.as_ref(), at) {
                                Some(cp) => Some(CheckpointRef::admit_owned(
                                    cp.try_clone_in(budget)?,
                                    0,
                                    budget,
                                )?),
                                None => None,
                            },
                        };
                        if let Some(point) = promoted {
                            record.checkpoint_lead_rows = point.lead_rows_required(&meta.directive)?;
                            record.checkpoint = Some(point);
                            record.pending = None;
                            record.lost = None;
                        }
                    }
                    CompactionCheckpoint::Set(Ok(cp)) => {
                        record.checkpoint_lead_rows = cp.lead_rows_required(&meta.directive)?;
                        record.checkpoint = Some(CheckpointRef::admit_staged(cp, budget)?);
                        record.pending = None;
                        record.lost = None;
                    }
                    CompactionCheckpoint::Set(Err(why)) => {
                        record.checkpoint = None;
                        record.checkpoint_lead_rows = 0;
                        record.pending = None;
                        record.lost = why;
                    }
                }
            } else if start > 0
                && new_height > 0
                && self.needs_retention_checkpoint(meta)
                && meta.since < new_origin
            {
                let own = record
                    .checkpoint
                    .as_ref()
                    .filter(|cp| cp.position() < new_origin)
                    .cloned();
                let reusable = if meta.reach.history.recursive() {
                    self.reusable_retention_checkpoint(meta, own, anchor, held, earliest)
                } else {
                    None
                };
                if let Some((point, lead_rows)) = reusable {
                    record.checkpoint_lead_rows = lead_rows;
                    record.checkpoint = Some(point);
                } else if meta.since < earliest || !meta.reach.history.recursive() {
                    match crate::replay::stage_checkpoint_for_retention_in(
                        self,
                        name,
                        new_origin - 1,
                        new_origin,
                        budget,
                    ) {
                        Ok(Some((cp, anchors))) => {
                            let lead_rows = cp.lead_rows_required(&meta.directive)?;
                            charge_staged_checkpoint_bytes(
                                Some(&cp),
                                &anchors,
                                budget,
                                "staged slice checkpoints",
                            )?;
                            record.checkpoint_lead_rows = lead_rows;
                            record.checkpoint = Some(CheckpointRef::admit_staged(cp, budget)?);
                            if !anchors.is_empty() {
                                volas_core::reserve_row_storage(1, "staged slice anchors", |n| {
                                    staged_anchors.try_reserve(n)
                                })?;
                                staged_anchors.push((Arc::clone(name), anchors));
                            }
                        }
                        Ok(None) => {}
                        Err(error) if crate::frame_runtime::error_allows_retained_restart(&error) => {
                            record.checkpoint = None;
                            record.checkpoint_lead_rows = 0;
                            record.pending = None;
                            record.lost = Some(error);
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            record.pending = self.selection_point_in(
                record
                    .pending
                    .filter(|p| p.position() < new_origin + new_height),
                new_origin + new_height,
                new_height > 0,
                budget,
            )?;
            record.first_present = record.first_present_before(new_origin + new_height);
            next_computed.insert(Arc::clone(name), record);
        }
        Ok((next_computed, staged_anchors))
    }

    pub(super) fn slice_rows_with_updates(
        &self,
        start: usize,
        end: usize,
        updates: Vec<(String, CompactionCheckpoint)>,
        budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let height = self.frame.height();
        let start = start.min(height);
        let end = end.clamp(start, height);
        let new_origin = self.origin + start;
        let new_height = end - start;

        let mut live = budget.transient(|scope| -> Result<Self> {
            let (next_computed, staged_anchors) =
                self.prepare_continued_columns(start, end, updates, scope)?;

            let use_float_slab = new_height > 0
                && self.frame.width() > 1
                && self
                    .frame
                    .columns()
                    .iter()
                    .all(|c| c.dtype() == volas_core::DType::F64 && !c.has_missing());

            let (sliced, lead, source, first_computed, refresh_first) = if use_float_slab {
                let lead_rows = self.copied_slab_lead_rows(start, &next_computed);
                let raw = self.frame.width() - next_computed.len();
                let total = new_height
                    .checked_mul(self.frame.width())
                    .and_then(|v| lead_rows.checked_mul(raw).and_then(|l| v.checked_add(l)))
                    .ok_or_else(|| {
                        volas_core::materialization::reservation_error(new_height, "float slab values")
                    })?;
                let mut mat = MaterializationPlan::new("frame slice bytes", new_height);
                let index_slot = mat.push(
                    self.frame.index().slice_buffer_kind(start, end),
                    volas_core::SharingMode::Owned,
                    volas_core::Lifetime::Persistent,
                );
                let slab_slot = mat.push(
                    volas_core::BufferKind::RawWords {
                        count: total,
                        elem_bytes: std::mem::size_of::<f64>(),
                    },
                    volas_core::SharingMode::Owned,
                    volas_core::Lifetime::Persistent,
                );
                let lead_plan = if lead_rows == 0 {
                    Some(self.plan_lead_before(start, &next_computed, &mut mat)?)
                } else {
                    None
                };
                let planned_lead = lead_plan
                    .as_ref()
                    .map_or(lead_rows, lead::LeadBeforePlan::rows);
                let source = self.source_for_selection(
                    &next_computed,
                    new_origin,
                    new_height,
                    planned_lead,
                    scope,
                )?;
                let mut admitted = mat.admit(scope)?;
                let (columns, copied_lead) = if lead_rows > 0 && self.first_computed == Some(raw) {
                    let (cols, lead) = self.copy_float_prefix_rows_admitted(
                        start..end,
                        raw,
                        lead_rows,
                        total,
                        &mut admitted,
                        slab_slot,
                    )?;
                    (cols, Some(lead))
                } else {
                    let mut values = admitted.alloc_vec::<f64>(slab_slot, total)?;
                    for col in self.frame.columns() {
                        values.extend_from_slice(&col.as_f64().expect("checked floats")[start..end]);
                    }
                    let (owner, lead) =
                        self.finish_copied_slab_lead(start, &next_computed, lead_rows, values);
                    let cols = self
                        .frame
                        .columns()
                        .iter()
                        .enumerate()
                        .map(|(i, col)| {
                            let range = i * new_height..(i + 1) * new_height;
                            let buffer = volas_core::Buffer::from_shared_known_range(
                                Arc::clone(&owner),
                                range,
                                col.known_has_nan() == Some(false),
                                col.known_input_fact(),
                            )
                            .expect("copied slab range");
                            Column::from_f64_buffer(buffer, volas_core::Validity::dense())
                                .expect("copied slab column")
                        })
                        .collect();
                    (cols, lead)
                };
                let index =
                    self.frame
                        .index()
                        .try_slice_admitted(start, end, &mut admitted, index_slot)?;
                let lead = match copied_lead {
                    Some(lead) => Some(lead),
                    None => self.execute_lead_before(
                        lead_plan.expect("lead planned when slab carries no lead"),
                        &next_computed,
                        &mut admitted,
                    )?,
                };
                admitted.finish();
                let sliced = self.frame.same_schema(columns, index)?;
                (sliced, lead, source, self.first_computed, false)
            } else {
                let mut mat = MaterializationPlan::new("live slice lead", new_height);
                let lead_plan = self.plan_lead_before(start, &next_computed, &mut mat)?;
                let lead_rows = lead_plan.rows();

                // Admit the combined visible slice and lead history footprint before allocating either.
                let slice_bytes = self.frame.slice_footprint(start, end, 0, false);
                scope.check_transient(
                    new_height,
                    slice_bytes.saturating_add(mat.peak_bytes()),
                    "frame slice bytes",
                )?;

                let sliced =
                    self.frame
                        .slice_rows_in_budget(start, end, SliceMode::ReadOnly, scope)?;
                let mut admitted = mat.admit(scope)?;
                let lead = self.execute_lead_before(lead_plan, &next_computed, &mut admitted)?;
                admitted.finish();

                let source = self.source_for_selection(
                    &next_computed,
                    new_origin,
                    new_height,
                    lead_rows,
                    scope,
                )?;
                (sliced, lead, source, None, true)
            };

            for (name, anchors) in staged_anchors {
                self.keep_staged_anchors_in(&name, anchors, scope)?;
            }
            let mut live = Self {
                frame: sliced,
                computed: SeededHashMap::default(),
                first_computed,
                origin: new_origin,
                stale_by: self.stale_by,
                lead,
                raw_checkpoints: 0,
                source,
                window: None,
                reservation: MemoryReservation::untracked(),
            };
            live.replace_computed(next_computed);
            for meta in live.computed.values_mut() {
                meta.anchors.forked_state = Anchors::FORKED_ALL;
            }
            if refresh_first {
                live.refresh_first_computed();
            }
            Ok(live)
        })?;
        live.sync_reservation(budget)?;
        Ok(live)
    }

    /// Recompute the stale tail of cached directive columns on this live frame.
    ///
    /// When `only` is `Some(name)`, only that cached column is refreshed; when `None`,
    /// every stale cached column is refreshed. Each column refresh is a single
    /// transaction: either its updated values and continuation state are published
    /// together, or the column is left unchanged. Resizes this frame's RAII
    /// reservation on `budget` to its post-refresh retained bytes before publishing
    /// each refreshed column.
    ///
    /// # Errors
    ///
    /// Returns an error if evaluating a stale directive fails (for example due to
    /// numeric overflow, precision loss, NaN policy, or missing history/checkpoint
    /// state) or if `budget` refuses an allocation.
    pub fn refresh_cached(
        &mut self,
        only: Option<&str>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let window = self.cache_window();
        crate::frame_runtime::refresh_cached(self, only, window, budget).1
    }

    /// Refresh stale cached columns on this live frame, returning whether any column
    /// was published alongside the refresh result.
    #[doc(hidden)]
    pub fn refresh_cached_reporting(
        &mut self,
        only: Option<&str>,
        budget: &mut MemoryBudget,
    ) -> (bool, Result<()>) {
        let window = self.cache_window();
        crate::frame_runtime::refresh_cached(self, only, window, budget)
    }

    /// Replay a cached directive column from its retained checkpoint or frame history.
    #[doc(hidden)]
    pub fn replay_cached(
        &mut self,
        name: &str,
        node: &Ast,
        range: (usize, usize, usize),
        pending: Option<usize>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let needed = self
            .retained_bytes()
            .saturating_sub(self.budget_owned_state_bytes(budget));
        if !self.reservation.is_tracked_by(budget) {
            budget.check_transient(self.height(), needed, "checkpoint replay publication")?;
        }
        let mut next = budget.transient(|scope| -> Result<Self> {
            let mut candidate = self.clone_untracked_in(scope)?;
            crate::frame_runtime::replay_cached_live(
                &mut candidate,
                name,
                node,
                range,
                pending,
                scope,
            )?;
            Ok(candidate)
        })?;
        next.reservation.release();
        self.commit_staged_candidate(next, budget)
    }

    /// Evaluate and install a directive as a cached computed column on this live frame.
    /// Admits and resizes this frame's RAII reservation on `budget` before publishing;
    /// on any error, `self` and `budget` are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`VolasError::Overflow`] if `self.origin() + self.height()` exceeds `2^53`,
    /// [`VolasError::Value`] if the column conflicts with active continuation history or window
    /// bounds, [`VolasError::Memory`] if allocation exceeds `budget`, or any directive binding or
    /// evaluation error.
    pub fn install_computed(
        &mut self,
        name: &str,
        ast: Ast,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        crate::frame_runtime::install_computed_live(self, name, ast, options, budget)
    }

    /// Execute a bound directive over `data` starting at `self.origin() + offset`.
    #[doc(hidden)]
    pub fn execute_at(
        &self,
        data: &DataFrame,
        offset: usize,
        node: &Ast,
        options: IndicatorOptions,
        resident: u128,
    ) -> Result<Column> {
        crate::frame_runtime::execute_at_in(
            self,
            data,
            offset,
            node,
            options,
            resident,
            &mut MemoryBudget::host_default(),
        )
    }
}
