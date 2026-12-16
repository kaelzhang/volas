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
pub(crate) mod computed;
mod derive;
mod generation;
mod history;
#[cfg(test)]
#[path = "active_boundary_tests.rs"]
pub(crate) mod active_boundary_fixtures;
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
#[doc(hidden)]
pub use self::generation::ObservationGeneration;
pub use self::history::StageHistory;
pub use self::history::{
    AnchorView, Anchors, CarriedStates, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef,
    CompactionCheckpoint, History, Reach, ANCHOR_CHUNK_POINTS, ANCHOR_SPACING,
};
pub(crate) use self::lead::lead_frame_in;
pub use self::publish::{CachePublication, CacheStates, RawCheckpointRebind};
pub use self::service::{CachedColumn, ResolvedColumn, ServiceError};
pub use self::snapshot::{BoundStateWords, Carried, ComputedContinuation, LiveContinuation};
pub use self::state_buffer::{StateBuffer, StateSnapshot};
pub use self::window::BoundRejection;
#[doc(hidden)]
pub use self::window::{
    BoundRejectionKind, BoundedError, BoundedLookback, BoundedOptions, DeclarableConflict, DeclarableConflictKind,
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
    pub(super) forked_anchors: bool,
    pub(super) lost: Option<VolasError>,
    pub(super) first_present: Option<std::num::NonZeroUsize>,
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
    let resolve = |name: &str| namespace::data_column_label(frame, name, true).map(str::to_owned);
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

    /// Adopt an independently retained projection and transfer any reservation
    /// the caller already holds for its storage.
    #[doc(hidden)]
    pub fn from_projected_in(
        frame: DataFrame, credit: Option<MemoryReservation>, budget: &mut MemoryBudget,
    ) -> Result<Self> {
        let mut live = Self::new(frame)?;
        live.adopt_reservation(credit, budget)?;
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
    pub fn retained_bytes_in(&self, budget: &mut MemoryBudget) -> Result<u128> {
        let data = self.storage_bytes_in(budget)?;
        Self::retained_from_storage(data, self.lead.as_ref(), &self.source, &self.computed, budget)
    }

    fn storage_bytes_in(&self, budget: &mut MemoryBudget) -> Result<u128> {
        let columns = self.frame.columns().iter().chain(self.lead.iter().flat_map(lead::Lead::columns));
        DataFrame::allocated_storage_bytes_in_budget(columns, Some(self.frame.index()), budget)
    }

    pub(crate) fn materialized_lead_bytes(&self, budget: &mut MemoryBudget) -> Result<u128> {
        if self.reservation.is_tracked_by(budget) {
            return Ok(0);
        }
        Ok(self.retained_bytes_in(budget)?.saturating_add(lead::lead_frame_metadata_bytes(self.width())))
    }

    fn retained_components<'a>(
        columns: impl IntoIterator<Item = &'a Column>,
        index: &'a volas_core::Index,
        lead: Option<&'a lead::Lead>,
        source: &generation::SourceDirectory,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        budget: &mut MemoryBudget,
    ) -> Result<u128> {
        let columns = columns.into_iter().chain(lead.into_iter().flat_map(lead::Lead::columns));
        let data = DataFrame::allocated_storage_bytes_in_budget(columns, Some(index), budget)?;
        Self::retained_from_storage(data, lead, source, computed, budget)
    }

    fn retained_from_storage(
        data: u128,
        lead: Option<&lead::Lead>,
        source: &generation::SourceDirectory,
        computed: &SeededHashMap<Arc<str>, ComputedMeta>,
        budget: &MemoryBudget,
    ) -> Result<u128> {
        let checkpoints = ComputedMeta::checkpoints_bytes(computed.values(), budget, None, |_| true)?;
        Ok(computed.values().fold(
            data.saturating_add(source.allocated_bytes())
                .saturating_add(lead.map_or(0, lead::Lead::metadata_bytes))
                .saturating_add(checkpoints),
            |bytes, meta| bytes.saturating_add(meta.retained_endpoints()),
        ))
    }

    /// Bytes currently reserved by this live frame's RAII reservation handle
    /// (excluding `StateShare` allocations separately tracked by the budget ledger).
    #[doc(hidden)]
    pub fn reservation_bytes(&self) -> u128 {
        self.reservation.bytes()
    }

    /// Bytes of this frame's continuation state exclusively charged to `budget`
    /// via RAII `StateShare` credits (never deducting shares inherited from a
    /// live parent via `try_clone` or `slice_rows`).
    pub(super) fn budget_owned_state_bytes(&self, budget: &MemoryBudget) -> Result<u128> {
        Self::computed_credit(&self.computed, budget, budget)
    }

    fn computed_credit(
        computed: &SeededHashMap<Arc<str>, ComputedMeta>, budget: &MemoryBudget, workspace: &MemoryBudget,
    ) -> Result<u128> {
        let checkpoints = ComputedMeta::checkpoints_bytes(computed.values(), workspace, Some(budget), |_| true)?;
        Ok(computed.values().map(|meta| meta.credited_endpoints(budget))
            .fold(checkpoints, u128::saturating_add))
    }

    /// Prepare on an operation-local ledger, then settle before landing the result.
    pub(crate) fn with_staged_reservation<P, T>(
        &mut self,
        budget: &mut MemoryBudget,
        (count, peak_bytes, final_bytes): (usize, u128, u128),
        role: &'static str,
        prepare: impl FnOnce(&mut Self, &mut MemoryBudget) -> Result<P>,
        publish: impl FnOnce(&mut Self, P) -> T,
    ) -> Result<T> {
        let owned = self.budget_owned_state_bytes(budget)?;
        let resident = self.retained_bytes_in(budget)?.saturating_sub(owned);
        let stage = self.reservation.stage_growth(
            budget, count, peak_bytes.saturating_sub(owned), role,
        )?;
        let mut mutation = stage.mutation_budget(budget, resident);
        let prepared = prepare(self, &mut mutation)?;
        self.reservation.commit_stage(stage, final_bytes, count, role)?;
        Ok(publish(self, prepared))
    }

    /// Attach the reservation for an independently retained derivative.
    pub(crate) fn finalize_derived(
        &mut self, budget: &mut volas_core::MemoryBudget,
    ) -> volas_core::Result<()> {
        self.note_append();
        self.sync_reservation(budget)
    }

    pub(super) fn adopt_reservation(
        &mut self,
        incoming: Option<volas_core::materialization::MemoryReservation>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        if let Some(incoming) = incoming.filter(|incoming| incoming.is_tracked_by(budget)) {
            if self.reservation.bytes() != 0 {
                return Err(VolasError::Value("live frame already has a reservation".into()));
            }
            self.reservation = incoming;
        }
        let owed = self.retained_bytes_in(budget)?.saturating_sub(self.budget_owned_state_bytes(budget)?);
        let bytes = if self.reservation.is_tracked_by(budget) {
            owed.max(self.reservation.covered_bytes(budget))
        } else {
            owed
        };
        self.reservation.try_resize(budget, self.height(), bytes, "live frame")
    }

    pub(super) fn sync_reservation(&mut self, budget: &mut MemoryBudget) -> Result<()> {
        let owed = self.retained_bytes_in(budget)?.saturating_sub(self.budget_owned_state_bytes(budget)?);
        self.reservation.try_resize(budget, self.height(), owed, "live frame")
    }

    fn fork_computed_in(
        &self,
        inherited: bool,
        budget: &mut MemoryBudget,
    ) -> Result<SeededHashMap<Arc<str>, ComputedMeta>> {
        let mut computed = SeededHashMap::default();
        volas_core::reserve_row_storage(self.computed.len(), "computed columns", |count| {
            computed.try_reserve(count)
        })?;
        for (name, meta) in &self.computed {
            computed.insert(Arc::clone(name), meta.forked_in(self.origin, inherited, budget)?);
        }
        Ok(computed)
    }

    pub(super) fn clone_untracked_in(&self, budget: &mut MemoryBudget) -> Result<Self> {
        let computed = self.fork_computed_in(true, budget)?;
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
        let mut workspace = budget.workspace("live clone").sub_budget(self.height(), 0)?;
        let mut cloned = workspace.transient(|scope| self.clone_untracked_in(scope))?;
        cloned.finalize_derived(budget)?;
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

    /// Start a new series from selected columns, transferring this consumed
    /// frame's reservation to the buffers retained by the projection.
    #[doc(hidden)]
    pub fn into_projection(mut self, names: &[String], budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        let frame = self.frame.project_in_budget(names, 0, self.height(), &mut scope)?;
        let credit = std::mem::replace(&mut self.reservation, MemoryReservation::untracked());
        drop(self);
        let mut projected = Self::new(frame)?;
        projected.reservation = credit;
        projected.sync_reservation(&mut scope)?;
        Ok(projected)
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
            let writer = self.prepare_anchor_writer(Some(&computed), budget)?;
            self.frame.set_column_in_budget(name, values, budget)?;
            self.record_computed(name, computed, writer);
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
            .flat_map(|point| point.source_ranges());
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
        independent: bool,
        updates: Vec<(String, CompactionCheckpoint)>,
        uncovered_source: u128,
        budget: &mut volas_core::BudgetScope<'_>,
    ) -> Result<SeededHashMap<Arc<str>, ComputedMeta>> {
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
        if !self.computed.is_empty() {
            volas_core::reserve_row_storage(self.computed.len(), "computed metadata", |n| {
                next_computed.try_reserve(n)
            })?;
        }
        for (name, meta) in &self.computed {
            let valid = meta.valid_rows.saturating_sub(start).min(new_height);
            let mut record = meta.clone();
            if independent {
                record.mark_forked();
            }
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
            record.forked_anchors = anchors.has_snapshot() && (independent || meta.forked_anchors);
            record.anchors = if meta.anchors.has_writer() && !anchors.has_snapshot() {
                Anchors::with_writer_in(new_origin, new_height, budget)?
            } else {
                anchors
            };
            let checkpoint = self.selection_point_in(
                record
                    .checkpoint.take()
                    .filter(|p| p.position() < new_origin + new_height),
                new_origin + new_height,
                new_height > 0,
                budget,
            )?;
            let checkpoint = checkpoint.ok_or_else(|| record.lost.take());
            record.land_active_checkpoint(checkpoint, record.checkpoint_lead_rows);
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
                            let lead_rows = point.lead_rows_required(&meta.directive)?;
                            record.land_active_checkpoint(Ok(point), lead_rows);
                            record.pending = None;
                        }
                    }
                    CompactionCheckpoint::Set(Ok(cp)) => {
                        let lead_rows = cp.lead_rows_required(&meta.directive)?;
                        let point = CheckpointRef::admit_staged(cp, budget)?;
                        if record.pending.as_ref().is_some_and(|pending| pending.position() <= point.position()) {
                            record.pending = None;
                        }
                        record.land_active_checkpoint(Ok(point), lead_rows);
                    }
                    CompactionCheckpoint::Set(Err(why)) => {
                        record.land_active_checkpoint(Err(why), 0);
                    }
                }
            } else if start > 0
                && new_height > 0
                && self.needs_retention_checkpoint(meta, new_origin, budget)?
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
                    record.land_active_checkpoint(Ok(point), lead_rows);
                } else if meta.since < earliest || !meta.reach.history.recursive() {
                    let staged = budget.transient(|scope| {
                        scope.charge_persistent(self.height(), uncovered_source, "slice checkpoint source")?;
                        self.stage_checkpoint_for_retention_in(name, new_origin - 1, new_origin, scope)
                    });
                    match staged {
                        Ok(Some((cp, mut anchors))) => {
                            self.validate_checkpoint(meta, &cp)?;
                            anchors.retain(|point| point.at >= new_origin && point.at < new_origin + new_height - 1);
                            let lead_rows = cp.lead_rows_required(&meta.directive)?;
                            history::charge_staged_checkpoint_bytes(
                                Some(&cp),
                                &anchors,
                                budget,
                                "staged slice checkpoints",
                            )?;
                            let checkpoint = CheckpointRef::admit_staged(cp, budget)?;
                            record.land_active_checkpoint(Ok(checkpoint), lead_rows);
                            for point in &anchors {
                                self.validate_checkpoint(meta, point)?;
                                self.check_anchor_endpoint(point)?;
                            }
                            record.anchors.keep_staged_in(anchors, budget)?;
                        }
                        Ok(None) => {}
                        Err(error) if crate::frame_runtime::error_allows_retained_restart(&error) => {
                            record.land_active_checkpoint(Err(Some(error)), 0);
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            if meta.reach.history == History::Window
                && record.checkpoint.as_ref().is_some_and(|point| {
                    point.state.is_none()
                        && point.binding().covered.end < new_origin.saturating_sub(meta.reach.lead())
                })
            {
                let lost = record.lost.take();
                record.land_active_checkpoint(Err(lost), 0);
            }
            record.pending = self.selection_point_in(
                record
                    .pending
                    .filter(|p| p.position() < new_origin + new_height),
                new_origin + new_height,
                new_height > 0,
                budget,
            )?;
            record.restore_first_present(record.first_present_before(new_origin + new_height));
            next_computed.insert(Arc::clone(name), record);
        }
        Ok(next_computed)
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

        let uncovered_source = self.uncovered_resident_in(budget)?;
        let mut workspace = budget.workspace("live row selection").sub_budget(new_height, 0)?;
        let mut live = workspace.transient(|scope| -> Result<Self> {
            let next_computed =
                self.prepare_continued_columns(start, end, true, updates, uncovered_source, scope)?;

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
                        volas_core::materialization::capacity_overflow("float slab values")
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
                let sliced = self.frame.same_schema(columns, volas_core::index::SharedIndex::try_new(index)?)?;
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
            if refresh_first {
                live.refresh_first_computed();
            }
            Ok(live)
        })?;
        live.finalize_derived(budget)?;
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
        self.refresh_cached_reporting(only, budget).1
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
        let result = crate::frame_runtime::refresh_cached(self, only, window, budget);
        self.note_append();
        result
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
}
