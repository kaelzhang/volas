//! Application service operations on [`LiveFrame`]: directive resolution, caching,
//! projection, write transactions with [`FormingBar`] follow, and window compaction.

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget};
use volas_core::index::SharedIndex;
use volas_core::{Column, DataFrame, Result, Series, VolasError};

use crate::operands::Frame;
use crate::types::Ast;

use super::publish::CacheChange;
use super::transaction::{FrameTransaction, InPlaceOutcome, InPlaceStepGuard};
use super::{namespace, DirectiveError, LiveFrame, ServiceError};

mod writes;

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
        budget: &MemoryBudget,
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
                let mut probe = self.clone_for_transaction(budget)?;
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
        self.install_computed_funded(name, directive, options, budget)
    }

    pub(super) fn install_computed_funded(
        &mut self,
        name: &str,
        directive: Ast,
        options: IndicatorOptions,
        budget: &MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        let mut tx = FrameTransaction::begin(self, budget)?;
        let install = crate::frame_runtime::prepare_install_change(
            tx.candidate(),
            &directive,
            options,
            budget,
        )?;
        tx.stage_cache(name, CacheChange::Install(install), budget)?;
        let _ = tx.publish_in(budget)?;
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
            // Fast path: exact existing physical column name avoids allocating an
            // owned `String` during resolution and avoids re-hashing `column_pos`.
            let resolved = if let Some(pos) = self.frame.column_pos(request) {
                if let Some(requested) = options {
                    let col_name = self.frame.names()[pos].as_str();
                    self.require_cached_options(col_name, requested)
                        .map_err(Failure::Service)?;
                }
                let is_stale = self
                    .computed
                    .get(self.frame.names()[pos].as_str())
                    .is_some_and(|meta| meta.valid_rows < self.height());
                if !is_stale {
                    let _leases = self
                        .admit_on(budget, "live frame storage")
                        .map_err(|e| Failure::Service(e.into()))?;
                    let series = self
                        .present_series_at(pos, budget)
                        .map_err(|e| Failure::Service(e.into()))?;
                    let out = materialize(&series, budget).map_err(Failure::Materialize)?;
                    return Ok((out, false));
                }
                let pre_leases = if self.needs_step_admission(budget) {
                    Some(
                        self.admit_on(budget, "live frame step")
                            .map_err(|e| Failure::Service(e.into()))?,
                    )
                } else {
                    None
                };
                let mut guard = InPlaceStepGuard::new(self);
                if let Some(backup_idx) = guard.capture_column(pos) {
                    if let InPlaceOutcome::Stepped {
                        outcome,
                        prev_anchors,
                        reused_state,
                        reused_binding,
                        owner_changed,
                    } = guard
                        .live
                        .try_step_single_row_in_place_at(pos, budget)
                        .map_err(Failure::Service)?
                    {
                        guard.record_stepped(
                            backup_idx,
                            prev_anchors,
                            reused_state,
                            reused_binding,
                        );
                        let staged_leases = guard
                            .live
                            .stage_in_place_step_leases(budget, pre_leases, owner_changed)
                            .map_err(|e| Failure::Service(e.into()))?;
                        let series = guard
                            .live
                            .present_series_at(pos, budget)
                            .map_err(|e| Failure::Service(e.into()))?;
                        let out = materialize(&series, budget).map_err(Failure::Materialize)?;
                        guard.live.commit_staged_step_leases(staged_leases);
                        guard.disarm();
                        return Ok((out, outcome.changed));
                    }
                    // Guard drops armed on FallbackToTransaction, restoring any touched fields.
                }
                drop(guard);
                drop(pre_leases);
                ResolvedColumn::Column(self.frame.names()[pos].clone())
            } else {
                let resolved = self
                    .resolve_name(request)
                    .map_err(|error| Failure::Service(error.map_missing_input()))?;
                if let ResolvedColumn::Column(name) = &resolved {
                    if let Some(requested) = options {
                        self.require_cached_options(name, requested)
                            .map_err(Failure::Service)?;
                    }
                    let is_stale = self
                        .computed
                        .get(name.as_str())
                        .is_some_and(|meta| meta.valid_rows < self.height());
                    if !is_stale {
                        let _leases = self
                            .admit_on(budget, "live frame storage")
                            .map_err(|e| Failure::Service(e.into()))?;
                        let series = self
                            .present_series(name.clone(), budget)
                            .map_err(|e| Failure::Service(e.into()))?;
                        let out = materialize(&series, budget).map_err(Failure::Materialize)?;
                        return Ok((out, false));
                    }
                    if let Some(pos) = self.frame.column_pos(name) {
                        let pre_leases = if self.needs_step_admission(budget) {
                            Some(
                                self.admit_on(budget, "live frame step")
                                    .map_err(|e| Failure::Service(e.into()))?,
                            )
                        } else {
                            None
                        };
                        let mut guard = InPlaceStepGuard::new(self);
                        if let Some(backup_idx) = guard.capture_column(pos) {
                            if let InPlaceOutcome::Stepped {
                                outcome,
                                prev_anchors,
                                reused_state,
                                reused_binding,
                                owner_changed,
                            } = guard
                                .live
                                .try_step_single_row_in_place_at(pos, budget)
                                .map_err(Failure::Service)?
                            {
                                guard.record_stepped(
                                    backup_idx,
                                    prev_anchors,
                                    reused_state,
                                    reused_binding,
                                );
                                let staged_leases = guard
                                    .live
                                    .stage_in_place_step_leases(budget, pre_leases, owner_changed)
                                    .map_err(|e| Failure::Service(e.into()))?;
                                let series = guard
                                    .live
                                    .present_series_at(pos, budget)
                                    .map_err(|e| Failure::Service(e.into()))?;
                                let out =
                                    materialize(&series, budget).map_err(Failure::Materialize)?;
                                guard.live.commit_staged_step_leases(staged_leases);
                                guard.disarm();
                                return Ok((out, outcome.changed));
                            }
                            // Guard drops armed on FallbackToTransaction, restoring any touched fields.
                        }
                        drop(guard);
                        drop(pre_leases);
                    }
                }
                resolved
            };
            let effective_options = options.unwrap_or_default();

            let mut tx = FrameTransaction::begin(self, budget).map_err(Failure::Service)?;
            let name = match resolved {
                ResolvedColumn::Column(name) => {
                    if tx.candidate().is_computed(&name) {
                        if let Some(change) = tx
                            .candidate()
                            .prepare_refresh(&name, budget)
                            .map_err(Failure::Service)?
                        {
                            tx.stage_cache(&name, change, budget)
                                .map_err(Failure::Service)?;
                        }
                    }
                    name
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
                    storage
                }
            };
            let series = tx
                .candidate()
                .present_series(name, budget)
                .map_err(|e| Failure::Service(e.into()))?;
            let out = materialize(&series, budget).map_err(Failure::Materialize)?;
            let outcome = tx.publish_in(budget).map_err(Failure::Service)?;
            Ok((out, outcome.changed))
        };

        match run() {
            Ok(output) => Ok(output),
            Err(Failure::Service(error)) => Err(map_error(error)),
            Err(Failure::Materialize(error)) => Err(error),
        }
    }

    fn present_series(&self, name: String, budget: &MemoryBudget) -> Result<Series> {
        let view = self.visible_view();
        if view.is_full_physical_frame() {
            self.frame.series(name)
        } else {
            let phys = view.phys_range();
            let col = self
                .frame
                .column(&name)?
                .slice_in_budget(phys.start, phys.end, budget)?;
            let index = SharedIndex::try_new_funded(
                self.frame.index().slice_funded(phys.start, phys.end, budget)?,
            )?;
            Series::new(Some(name), col, index)
        }
    }

    fn present_series_at(&self, pos: usize, budget: &MemoryBudget) -> Result<Series> {
        let view = self.visible_view();
        if view.is_full_physical_frame() {
            Ok(self.frame.series_at(pos))
        } else {
            let phys = view.phys_range();
            let col = self.frame.columns()[pos].slice_in_budget(phys.start, phys.end, budget)?;
            let index = SharedIndex::try_new_funded(
                self.frame.index().slice_funded(phys.start, phys.end, budget)?,
            )?;
            Series::new(Some(self.frame.names()[pos].clone()), col, index)
        }
    }

    /// Evaluate visible rows and leave the output funded on the caller's budget.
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
        let _leases = self.admit_on(budget, "live frame storage")?;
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
        budget: &MemoryBudget,
    ) -> std::result::Result<(DataFrame, bool), ServiceError> {
        let mut res = budget.try_reserve(0, "resolved projection columns")?;
        let mut resolved =
            try_alloc_exact_vec::<ResolvedColumn>(list.len(), &mut res, "resolved projection columns")?;
        for name in list {
            let entry = self
                .resolve_name(name)
                .map_err(ServiceError::map_missing_input)?;
            resolved.push(entry);
        }
        for entry in &resolved {
            if let ResolvedColumn::New {
                text, directive, ..
            } = entry
            {
                self.check_bound_admission(directive, text)?;
            }
        }
        if let Some(requested) = options {
            for entry in &resolved {
                if let ResolvedColumn::Column(name) = entry {
                    self.require_cached_options(name, requested)?;
                }
            }
        }
        let effective_options = options.unwrap_or_default();
        let mut names =
            try_alloc_exact_vec::<String>(list.len(), &mut res, "resolved projection columns")?;
        for entry in &resolved {
            let name = match entry {
                ResolvedColumn::Column(name) | ResolvedColumn::New { storage: name, .. } => name,
            };
            names.push(name.clone());
        }
        namespace::validate_data_names(names.iter().map(String::as_str))?;
        let changes_cache = resolved
            .iter()
            .any(|entry| matches!(entry, ResolvedColumn::New { .. }))
            || self
                .stale_computed_names()
                .any(|stale| names.iter().any(|name| name == stale));
        let phys = self.visible_view().phys_range();
        if !changes_cache {
            let projected = self.project_funded(&names, phys.start, phys.end, budget)?;
            drop(names);
            drop(resolved);
            drop(res);
            return Ok((projected, false));
        }

        let mut tx = FrameTransaction::begin(self, budget)?;
        for entry in resolved.drain(..) {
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
        drop(resolved);
        for name in &names {
            if tx.candidate().is_computed(name) {
                if let Some(change) = tx.candidate().prepare_refresh(name, budget)? {
                    tx.stage_cache(name, change, budget)?;
                }
            }
        }
        let projected =
            tx.candidate()
                .frame
                .project_funded(&names, phys.start, phys.end, budget)?;
        let outcome = tx.publish_in(budget)?;
        drop(names);
        drop(res);
        Ok((projected, outcome.changed))
    }

    /// Compact the physical head once row count reaches the window's drop bound.
    pub fn maybe_compact(&mut self, budget: &mut MemoryBudget) -> Result<bool> {
        self.maybe_compact_funded(budget)
    }

    pub(super) fn maybe_compact_funded(&mut self, budget: &MemoryBudget) -> Result<bool> {
        let Some(w) = self.window() else {
            return Ok(false);
        };
        if let Some(keep) = w.compaction_keep(self.height()) {
            self.compact_to_in(keep, budget)?;
            return Ok(true);
        }
        Ok(false)
    }
}
