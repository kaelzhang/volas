//! Application service operations on [`LiveFrame`]: directive resolution, caching,
//! projection, write transactions with [`FormingBar`] follow, and window compaction.

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::{
    Column, DataFrame, MemoryBudget, PhysicalRow, Result, Series, VolasError,
};

use crate::operands::Frame;
use crate::types::Ast;

use super::publish::CacheChange;
use super::state_buffer::CarriedState;
use super::transaction::{FrameTransaction, InPlaceOutcome};
use super::{
    namespace, CheckpointBinding, DirectiveError, LiveFrame, ServiceError,
};

mod writes;

/// RAII rollback guard for the single-row in-place step fast path in
/// [`LiveFrame::with_series`]. Restores all 8 carried-state metadata fields and
/// the target cell if stepping falls back, errors, or the materialization
/// callback fails.
struct InPlaceStepGuard<'a> {
    live: &'a mut LiveFrame,
    name: String,
    pos: Option<usize>,
    row: PhysicalRow,
    prev_cell: Option<volas_core::Scalar>,
    valid_rows: usize,
    first_present: Option<std::num::NonZeroUsize>,
    state: Option<Arc<CarriedState>>,
    state_binding: Option<CheckpointBinding>,
    state_before_last: Option<Arc<CarriedState>>,
    state_before_last_binding: Option<CheckpointBinding>,
    spare_state: Option<Arc<CarriedState>>,
    spare_binding: Option<CheckpointBinding>,
    prev_anchors: Option<super::Anchors>,
    armed: bool,
}

impl<'a> InPlaceStepGuard<'a> {
    fn capture(live: &'a mut LiveFrame, name: &str) -> Option<Self> {
        let m = live.computed.get(name)?;
        let pos = live.frame.column_pos(name);
        let row = PhysicalRow(live.height().saturating_sub(1));
        let prev_cell = pos.filter(|_| live.height() > 0).map(|p| {
            let col = &live.frame.columns()[p];
            if col.is_valid(row.as_usize()) {
                col.numeric_scalar_at(row.as_usize())
                    .unwrap_or_else(|_| volas_core::Scalar::NA(col.dtype()))
            } else {
                volas_core::Scalar::NA(col.dtype())
            }
        });
        let valid_rows = m.valid_rows;
        let first_present = m.first_present;
        let state = m.state.clone();
        let state_binding = m.state_binding.clone();
        let state_before_last = m.state_before_last.clone();
        let state_before_last_binding = m.state_before_last_binding.clone();
        let spare_state = m.spare_state.clone();
        let spare_binding = m.spare_binding.clone();
        Some(Self {
            live,
            name: name.to_owned(),
            pos,
            row,
            prev_cell,
            valid_rows,
            first_present,
            state,
            state_binding,
            state_before_last,
            state_before_last_binding,
            spare_state,
            spare_binding,
            prev_anchors: None,
            armed: true,
        })
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for InPlaceStepGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let (Some(p), Some(cell)) = (self.pos, self.prev_cell) {
            let _ = self
                .live
                .frame
                .try_set_scalar_in_place(p, self.row.as_usize(), cell);
        }
        if let Some(m) = self.live.computed.get_mut(self.name.as_str()) {
            m.valid_rows = self.valid_rows;
            m.first_present = self.first_present;
            m.state = self.state.take();
            m.state_binding = self.state_binding.take();
            m.state_before_last = self.state_before_last.take();
            m.state_before_last_binding = self.state_before_last_binding.take();
            m.spare_state = self.spare_state.take();
            m.spare_binding = self.spare_binding.take();
            if let Some(anchors) = self.prev_anchors.take() {
                m.anchors = anchors;
            }
        }
    }
}

/// A requested column or directive label resolved against a [`LiveFrame`].
enum ResolvedColumn {
    /// An existing physical column: plain data or a cached directive under its canonical name.
    Column(String),
    /// A new directive: original text, bound AST, and its canonical storage label.
    New {
        text: String,
        directive: Arc<Ast>,
        storage: String,
    },
}

/// Result of materializing or caching a directive column on a [`LiveFrame`].
pub(super) enum CachedColumn {
    /// Installed or already present in the frame under this column name.
    Frame(String),
}

impl LiveFrame {
    /// Resolve `name` against this live frame without mutating it.
    fn resolve_name(&self, name: &str) -> std::result::Result<ResolvedColumn, ServiceError> {
        if self.frame.has_column(name) {
            return Ok(ResolvedColumn::Column(name.to_owned()));
        }
        if let Some(actual) = namespace::data_column_label(self, name, false) {
            return Ok(ResolvedColumn::Column(actual.to_owned()));
        }
        let parsed = crate::parse(name)?;
        let bound = super::bind_live_frame(self, &parsed)?;
        let storage = crate::stringify(&bound);
        if self.is_computed(&storage) {
            return Ok(ResolvedColumn::Column(storage));
        }
        Ok(ResolvedColumn::New {
            text: name.to_owned(),
            directive: Arc::new(bound),
            storage,
        })
    }

    /// An existing physical column named by exact label or an equivalent directive.
    /// Never computes; data columns take precedence over cached directives.
    pub fn column_name(&self, name: &str) -> Option<String> {
        match self.resolve_name(name).ok()? {
            ResolvedColumn::Column(actual) => Some(actual),
            ResolvedColumn::New { .. } => None,
        }
    }

    /// Column position by exact label (O(1)), data identity, or cached directive.
    #[inline]
    pub fn column_position(&self, name: &str) -> Result<usize> {
        if let Some(position) = self.frame.column_pos(name) {
            return Ok(position);
        }
        self.column_name(name)
            .and_then(|actual| self.frame.column_pos(&actual))
            .ok_or_else(|| VolasError::ColumnNotFound(name.to_string()))
    }

    /// Reject a request whose options conflict with an already cached directive column.
    pub fn require_cached_options(
        &self,
        name: &str,
        requested: IndicatorOptions,
    ) -> std::result::Result<(), ServiceError> {
        if self.is_computed(name)
            && self
                .computed_options(name)
                .is_some_and(|opts| opts != requested)
        {
            return Err(DirectiveError::Directive(format!(
                "cached directive {name:?} has different options; rebuild its declaration or use another name"
            ))
            .into());
        }
        Ok(())
    }

    /// Prepare a refresh change for cached column `name`, restarting from the
    /// physical frame without expired lead rows on a windowed finite directive
    /// when a recoverable error occurred in retained lead history.
    pub(super) fn prepare_refresh(
        &self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Option<CacheChange>, ServiceError> {
        match crate::frame_runtime::prepare_refresh_change(self, name, budget) {
            Ok(change) => Ok(change),
            Err(ServiceError::Core(err))
                if self.window().is_some()
                    && self.lead_rows() > 0
                    && crate::frame_runtime::error_allows_retained_restart(&err)
                    && self.computed.get(name).is_some_and(|meta| {
                        !meta.reach.history.recursive()
                            && self.visible_view().phys_start().as_usize() <= meta.reach.lookback
                    }) =>
            {
                let mut probe = self.clone_untracked(budget)?;
                probe.lead = None;
                crate::frame_runtime::prepare_refresh_change(&probe, name, budget)
            }
            Err(err) => Err(err),
        }
    }

    /// Install a computed directive column atomically under `name`.
    pub fn install_computed(
        &mut self,
        name: &str,
        directive: Ast,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        let mut tx = FrameTransaction::begin(self, budget)?;
        let install =
            crate::frame_runtime::prepare_install_change(tx.candidate(), &directive, options, budget)?;
        tx.stage_cache(name, CacheChange::Install(install), budget)?;
        let _ = tx.publish();
        Ok(())
    }

    pub fn with_series<R, E>(
        &mut self,
        request: &str,
        options: Option<IndicatorOptions>,
        budget: &mut MemoryBudget,
        map_error: impl FnOnce(ServiceError) -> E,
        materialize: impl FnOnce(&Series, &mut MemoryBudget) -> std::result::Result<R, E>,
    ) -> std::result::Result<(R, bool), E> {
        enum Failure<E> {
            Service(ServiceError),
            Materialize(E),
        }

        let run = || -> std::result::Result<(R, bool), Failure<E>> {
            let resolved = self
                .resolve_name(request)
                .map_err(|error| Failure::Service(error.map_missing_input()))?;
            if let ResolvedColumn::Column(name) = &resolved {
                if let Some(requested) = options {
                    self.require_cached_options(name, requested)
                        .map_err(Failure::Service)?;
                }
            }
            let effective_options = options.unwrap_or_default();

            if let ResolvedColumn::Column(name) = &resolved {
                if !self.stale_computed_names().any(|stale| stale == name) {
                    let _leases = {
                        let mut scope = budget.scope();
                        self.admit_storage_in(&mut scope)
                            .map_err(|e| Failure::Service(e.into()))?;
                        scope.commit_leased().map_err(|e| Failure::Service(e.into()))?
                    };
                    let series = self
                        .present_series(CachedColumn::Frame(name.clone()), budget)
                        .map_err(|e| Failure::Service(e.into()))?;
                    let out = materialize(&series, budget).map_err(Failure::Materialize)?;
                    return Ok((out, false));
                }
                if let Some(mut guard) = InPlaceStepGuard::capture(self, name) {
                    if let InPlaceOutcome::Stepped {
                        outcome,
                        prev_anchors,
                    } = guard
                        .live
                        .try_step_single_row_in_place(name, budget)
                        .map_err(Failure::Service)?
                    {
                        guard.prev_anchors = prev_anchors;
                        let series = guard
                            .live
                            .present_series(CachedColumn::Frame(name.clone()), budget)
                            .map_err(|e| Failure::Service(e.into()))?;
                        let out =
                            materialize(&series, budget).map_err(Failure::Materialize)?;
                        guard.disarm();
                        return Ok((out, outcome.changed));
                    }
                    // Guard drops armed on FallbackToTransaction, restoring any touched fields.
                }
            }

            let mut tx = FrameTransaction::begin(self, budget).map_err(Failure::Service)?;
            let cached = match resolved {
                ResolvedColumn::Column(name) => {
                    if tx.candidate().is_computed(&name) {
                        if let Some(change) =
                            tx.candidate()
                                .prepare_refresh(&name, budget)
                                .map_err(Failure::Service)?
                        {
                            tx.stage_cache(&name, change, budget)
                                .map_err(Failure::Service)?;
                        }
                    }
                    CachedColumn::Frame(name)
                }
                ResolvedColumn::New {
                    text,
                    directive,
                    storage,
                } => {
                    tx.candidate()
                        .check_bound_admission(&directive, &text)
                        .map_err(|e| Failure::Service(e.into()))?;
                    let install = crate::frame_runtime::prepare_install_change(
                        tx.candidate(),
                        &directive,
                        effective_options,
                        budget,
                    )
                    .map_err(Failure::Service)?;
                    tx.stage_cache(&storage, CacheChange::Install(install), budget)
                        .map_err(Failure::Service)?;
                    CachedColumn::Frame(storage)
                }
            };
            let series = tx
                .candidate()
                .present_series(cached, budget)
                .map_err(|e| Failure::Service(e.into()))?;
            let out = materialize(&series, budget).map_err(Failure::Materialize)?;
            let outcome = tx.publish();
            Ok((out, outcome.changed))
        };

        match run() {
            Ok(output) => Ok(output),
            Err(Failure::Service(error)) => Err(map_error(error)),
            Err(Failure::Materialize(error)) => Err(error),
        }
    }

    fn present_series(&self, cached: CachedColumn, budget: &mut MemoryBudget) -> Result<Series> {
        let CachedColumn::Frame(name) = cached;
        let view = self.visible_view();
        if view.is_full_physical_frame() {
            self.frame.series(name)
        } else {
            let phys = view.phys_range();
            self.project(std::slice::from_ref(&name), phys.start, phys.end, budget)?
                .series(name)
        }
    }

    /// Evaluate visible rows and leave the output funded on the caller's operation scope.
    pub fn evaluate_visible_in_budget(
        &self,
        directive: &str,
        bound: Option<&crate::Ast>,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Column, ServiceError> {
        let owned;
        let bound = match bound {
            Some(bound) => bound,
            None => {
                let parsed = crate::parse(directive)?;
                owned = super::bind_live_frame(self, &parsed)?;
                &owned
            }
        };
        let storage = crate::stringify(bound);
        if self.is_computed(&storage) {
            self.require_cached_options(&storage, options)?;
        }
        self.check_bound_admission(bound, directive)?;
        let _leases = {
            let mut scope = budget.scope();
            self.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let view = self.visible_view();
        let start = view.phys_start().as_usize();
        let len = view.height();
        if self.window().is_some() {
            crate::exec::validate_clocks(self.frame(), options, bound.node())
                .map_err(ServiceError::map_missing_input)?;
            crate::exec::validate_visible_indicator_inputs(
                self.frame(),
                bound.node(),
                start..start + len,
                self.origin(),
            )
            .map_err(ServiceError::map_missing_input)?;
        }
        let combined = if self.window().is_some() && self.lead_rows() > 0 {
            Some(super::lead::lead_frame_in(self, budget)?)
        } else {
            None
        };
        let (df, eval_origin) = match &combined {
            Some(df) => (df, self.retained_start()),
            None => (self.frame(), self.origin()),
        };
        let eval_frame = Frame::new(df)
            .with_origin(eval_origin)
            .with_source(Some(self.source_view()))
            .with_options(options);
        let full = match crate::exec::execute_frame_in(eval_frame, bound, budget) {
            Ok(col) => col,
            Err(ServiceError::Core(err))
                if self.window().is_some()
                    && crate::frame_runtime::error_allows_retained_restart(&err) =>
            {
                let reach = crate::lookback::reach(bound);
                let (restart_rel, sub) = crate::frame_runtime::restart_retained_fallback(
                    self,
                    bound,
                    reach,
                    options,
                    true,
                    err,
                    budget,
                )?;
                let visible_offset = start - restart_rel;
                let result = if visible_offset == 0 && len == sub.len() {
                    sub
                } else {
                    crate::exec::slice_operand(&sub, visible_offset, visible_offset + len, budget)?
                };
                return Ok(result);
            }
            Err(err) => return Err(err.map_missing_input()),
        };
        let visible_offset = (self.origin() + start) - eval_origin;
        let result = if visible_offset == 0 && len == full.len() {
            full
        } else {
            crate::exec::slice_operand(&full, visible_offset, visible_offset + len, budget)?
        };
        Ok(result)
    }

    /// Resolve, validate (including bounded-window admission), compute, cache, refresh,
    /// and project a list of column/directive names over this frame's logical row range.
    pub(super) fn materialize_projection(
        &mut self,
        list: &[String],
        options: Option<IndicatorOptions>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(DataFrame, bool), ServiceError> {
        let resolved = {
            let mut scope = budget.scope();
            let resolved = {
                let mut sink = scope.sink("resolved projection columns");
                let mut resolved = sink.vec::<ResolvedColumn>(list.len())?;
                for name in list {
                    let entry = self
                        .resolve_name(name)
                        .map_err(ServiceError::map_missing_input)?;
                    resolved.try_push(entry, &mut sink)?;
                }
                resolved
            };
            scope.commit();
            resolved
        };
        for entry in resolved.as_slice() {
            if let ResolvedColumn::New {
                text, directive, ..
            } = entry
            {
                self.check_bound_admission(directive, text)?;
            }
        }
        if let Some(requested) = options {
            for entry in resolved.as_slice() {
                if let ResolvedColumn::Column(name) = entry {
                    self.require_cached_options(name, requested)?;
                }
            }
        }
        let effective_options = options.unwrap_or_default();
        let names = {
            let mut scope = budget.scope();
            let names = {
                let mut sink = scope.sink("resolved projection columns");
                let mut names = sink.vec::<String>(list.len())?;
                for entry in resolved.as_slice() {
                    let name = match entry {
                        ResolvedColumn::Column(name) | ResolvedColumn::New { storage: name, .. } => name,
                    };
                    names.try_push(name.clone(), &mut sink)?;
                }
                names
            };
            scope.commit();
            names
        };
        namespace::validate_data_names(names.as_slice().iter().map(String::as_str))?;
        let changes_cache = resolved
            .as_slice()
            .iter()
            .any(|entry| matches!(entry, ResolvedColumn::New { .. }))
            || self
                .stale_computed_names()
                .any(|stale| names.as_slice().iter().any(|name| name == stale));
        let phys = self.visible_view().phys_range();
        if !changes_cache {
            let projected = self.project(names.as_slice(), phys.start, phys.end, budget)?;
            drop(names);
            drop(resolved);
            return Ok((projected, false));
        }

        let mut tx = FrameTransaction::begin(self, budget)?;
        let (resolved_vec, _resolved_owner) = resolved.into_parts();
        for entry in resolved_vec {
            if let ResolvedColumn::New {
                directive, storage, ..
            } = entry
            {
                let install = crate::frame_runtime::prepare_install_change(
                    tx.candidate(),
                    &directive,
                    effective_options,
                    budget,
                )?;
                if namespace::identity_owner(tx.candidate(), &storage).is_none() {
                    tx.stage_cache(&storage, CacheChange::Install(install), budget)?;
                }
            }
        }
        drop(_resolved_owner);
        for name in names.as_slice() {
            if tx.candidate().is_computed(name) {
                if let Some(change) = tx.candidate().prepare_refresh(name, budget)? {
                    tx.stage_cache(name, change, budget)?;
                }
            }
        }
        let projected =
            tx.candidate()
                .frame
                .project_in_budget(names.as_slice(), phys.start, phys.end, budget)?;
        let outcome = tx.publish();
        drop(names);
        Ok((projected, outcome.changed))
    }

    /// Compact the physical head once row count reaches the window's drop bound.
    pub fn maybe_compact(&mut self, budget: &mut MemoryBudget) -> Result<bool> {
        let Some(w) = self.window() else {
            return Ok(false);
        };
        if let Some(keep) = w.compaction_keep(self.height()) {
            self.compact_to(keep, budget)?;
            return Ok(true);
        }
        Ok(false)
    }
}
