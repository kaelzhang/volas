//! Application service operations on [`LiveFrame`]: directive resolution, caching,
//! projection, write transactions with [`FormingBar`] follow, and window compaction.

use std::{borrow::Cow, sync::Arc};

use volas_compute::IndicatorOptions;
use volas_core::{CellWrite, Column, DataFrame, IndexKind, MemoryBudget, Result, Series, VolasError};
use volas_time::FormingBar;

use crate::frame_runtime::{CacheWindow, PreparedCache};
use crate::types::Ast;

use super::{namespace, BoundRejection, LiveFrame};

/// Structured error returned by [`LiveFrame::materialize_refresh`] and [`LiveFrame::project_columns`].
#[doc(hidden)]
#[derive(Debug)]
pub enum ServiceError {
    Bound(BoundRejection),
    Core(VolasError),
}

impl From<BoundRejection> for ServiceError {
    fn from(rejection: BoundRejection) -> Self {
        Self::Bound(rejection)
    }
}

impl From<VolasError> for ServiceError {
    fn from(err: VolasError) -> Self {
        Self::Core(err)
    }
}

impl From<ServiceError> for VolasError {
    fn from(err: ServiceError) -> Self {
        match err {
            ServiceError::Bound(rejection) => rejection.into(),
            ServiceError::Core(err) => err,
        }
    }
}

/// A requested column or directive label resolved against a [`LiveFrame`].
pub enum ResolvedColumn {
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
pub enum CachedColumn {
    /// Installed or already present in the frame under this column name.
    Frame(String),
    /// Computed without modifying the frame because another column owns the canonical identity.
    Detached(String, Column),
}

fn retain_projection_name(name: Cow<'_, str>, budget: &mut volas_core::BudgetScope<'_>) -> Result<String> {
    let role = "projection name bytes";
    let text = match name {
        Cow::Owned(name) => {
            budget.charge_persistent(name.len(), name.capacity() as u128, role)?;
            return Ok(name);
        }
        Cow::Borrowed(text) => text,
    };
    let mut out = String::new();
    budget.reserve_text(&mut out, text.len(), 0, role)?;
    budget.charge_persistent(text.len(), out.capacity() as u128, role)?;
    out.push_str(text);
    Ok(out)
}

impl LiveFrame {
    /// Window parameters for cache refresh when this frame is bounded.
    pub(crate) fn cache_window(&self) -> Option<CacheWindow> {
        self.window().map(|w| CacheWindow {
            retained_start: self.retained_start(),
            visible_start: self.logical_range().0,
            capacity: w.capacity(),
        })
    }

    /// Resolve `name` against this live frame without mutating it.
    #[doc(hidden)]
    pub fn resolve_name(&self, name: &str) -> Result<ResolvedColumn> {
        self.resolve_name_with(name, |text| Ok(text.into_owned()))
    }

    fn resolve_name_with(
        &self,
        name: &str,
        mut retain: impl FnMut(Cow<'_, str>) -> Result<String>,
    ) -> Result<ResolvedColumn> {
        if self.frame.has_column(name) {
            return Ok(ResolvedColumn::Column(retain(Cow::Borrowed(name))?));
        }
        if let Some(actual) = namespace::data_column_label(self, name, false) {
            return Ok(ResolvedColumn::Column(retain(Cow::Borrowed(actual))?));
        }
        let parsed = crate::parse(name)?;
        let bound = super::bind_live_frame(self, &parsed)?;
        let storage = retain(Cow::Owned(crate::stringify(&bound)))?;
        if self.is_computed(&storage) {
            return Ok(ResolvedColumn::Column(storage));
        }
        Ok(ResolvedColumn::New {
            text: retain(Cow::Borrowed(name))?,
            directive: Arc::new(bound),
            storage,
        })
    }

    /// An existing physical column named by exact label or an equivalent directive.
    /// Never computes; data columns take precedence over cached directives.
    #[doc(hidden)]
    pub fn column_name(&self, name: &str) -> Option<String> {
        match self.resolve_name(name).ok()? {
            ResolvedColumn::Column(actual) => Some(actual),
            ResolvedColumn::New { .. } => None,
        }
    }

    /// Column position by exact label (O(1)), data identity, or cached directive.
    #[doc(hidden)]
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
    #[doc(hidden)]
    pub fn require_cached_options(&self, name: &str, requested: IndicatorOptions) -> Result<()> {
        if self.is_computed(name)
            && self
                .computed_options(name)
                .is_some_and(|opts| opts != requested)
        {
            return Err(VolasError::Directive(format!(
                "cached directive {name:?} has different options; rebuild its declaration or use another name"
            )));
        }
        Ok(())
    }

    pub(crate) fn cache_prepared_in(
        &mut self,
        prepared: PreparedCache,
        budget: &mut MemoryBudget,
    ) -> Result<(CachedColumn, bool)> {
        if namespace::identity_owner(self, prepared.name()).is_some() {
            let (name, col) = prepared.into_values();
            return Ok((CachedColumn::Detached(name, col), false));
        }
        let name = prepared.publish_in(self, budget)?;
        Ok((CachedColumn::Frame(name), true))
    }

    /// Compute and cache a new bound directive on this frame within `budget`.
    /// Returns the cached handle and whether this frame was mutated.
    #[doc(hidden)]
    pub fn cache_new(
        &mut self,
        storage: &str,
        node: &Ast,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> Result<(CachedColumn, bool)> {
        let prepared = budget.transient(|scope| {
            PreparedCache::prepare_in(self, node, storage, self.retained_start(), options, scope)
        })?;
        self.cache_prepared_in(prepared, budget)
    }

    /// Present a single read before publishing any new or refreshed cache entry.
    #[doc(hidden)]
    pub fn materialize_refresh_with<T, E>(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
        present: impl FnOnce(&Self, CachedColumn, &mut MemoryBudget) -> std::result::Result<T, E>,
        map_err: impl FnMut(ServiceError) -> E,
    ) -> std::result::Result<(T, bool), E> {
        let mut map_err = map_err;
        let resolved = self.resolve_name(name).map_err(|e| map_err(e.into()))?;
        self.materialize_resolved_with(resolved, budget, present, map_err)
    }

    /// Present a Series to a holder whose fallible setup can finish before it
    /// receives the Series. A full-height cache read can then refresh its sole
    /// writable view before publishing a snapshot of the refreshed column.
    #[doc(hidden)]
    pub fn materialize_series_with<T, E>(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
        prepare: impl FnOnce() -> std::result::Result<T, E>,
        set_series: impl FnOnce(&mut T, Series),
        mut map_err: impl FnMut(ServiceError) -> E,
    ) -> std::result::Result<(T, bool), E> {
        let resolved = self.resolve_name(name).map_err(|e| map_err(e.into()))?;
        if let ResolvedColumn::Column(name) = &resolved {
            if self.logical_range() == (0, self.height()) {
                let position = self.require_column_pos(name).map_err(|e| map_err(e.into()))?;
                let mut holder = prepare()?;
                let changed = if self.stale_computed_names().any(|stale| stale == name) {
                    let (changed, result) = self.refresh_cached_reporting(Some(name), budget);
                    result.map_err(|e| map_err(e.into()))?;
                    changed
                } else {
                    false
                };
                set_series(&mut holder, self.frame.series_at(position));
                return Ok((holder, changed));
            }
        }
        let mut holder = prepare()?;
        let (series, changed) = self.materialize_resolved_with(
            resolved,
            budget,
            |live, cached, scope| live.present_series(cached, scope).map_err(ServiceError::from),
            |error| error,
        ).map_err(map_err)?;
        set_series(&mut holder, series);
        Ok((holder, changed))
    }

    #[doc(hidden)]
    pub fn present_series(&self, cached: CachedColumn, budget: &mut MemoryBudget) -> Result<Series> {
        match cached {
            CachedColumn::Frame(name) => {
                let (start, len) = self.logical_range();
                if (start, len) == (0, self.height()) {
                    self.frame.series(name)
                } else {
                    self.project(std::slice::from_ref(&name), start, start + len, budget)?.series(name)
                }
            }
            CachedColumn::Detached(name, col) => self.present_detached(name, col, budget),
        }
    }

    fn materialize_resolved_with<T, E>(
        &mut self,
        resolved: ResolvedColumn,
        budget: &mut MemoryBudget,
        present: impl FnOnce(&Self, CachedColumn, &mut MemoryBudget) -> std::result::Result<T, E>,
        mut map_err: impl FnMut(ServiceError) -> E,
    ) -> std::result::Result<(T, bool), E> {
        match &resolved {
            ResolvedColumn::Column(name) if !self.stale_computed_names().any(|stale| stale == name) => {
                return budget.transient(|scope| present(self, CachedColumn::Frame(name.clone()), scope))
                    .map(|out| (out, false));
            }
            ResolvedColumn::New { text, directive, .. } => {
                self.check_bound_admission(directive, text).map_err(|e| map_err(e.into()))?;
            }
            _ => {}
        }
        self.with_cache_projection(
            budget,
            move |candidate, workspace, replaced, original, map_err| {
                let (cached, changed) = match resolved {
                    ResolvedColumn::Column(name) => {
                        let (changed, result) = candidate.refresh_cached_reporting(Some(&name), workspace);
                        result.map_err(|e| map_err(e.into()))?;
                        (CachedColumn::Frame(name), changed)
                    }
                    ResolvedColumn::New { directive, storage, .. } => candidate
                        .cache_new(&storage, &directive, IndicatorOptions::default(), workspace)
                        .map_err(|e| map_err(e.into()))?,
                };
                if changed {
                    original.admit_replaced_cache(candidate, replaced, workspace)
                        .map_err(|e| map_err(e.into()))?;
                }
                present(candidate, cached, workspace).map(|out| (out, changed))
            },
            map_err,
        )
    }

    /// Present a visible evaluation while its result and temporary inputs remain
    /// funded by the caller's scope.
    #[doc(hidden)]
    pub fn with_evaluated_visible_in<T, E>(
        &self,
        directive: &str,
        bound: Option<&crate::Ast>,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
        present: impl FnOnce(Column, &mut MemoryBudget) -> std::result::Result<T, E>,
        map_err: impl FnMut(ServiceError) -> E,
    ) -> std::result::Result<T, E> {
        budget.transient(|scope| {
            let col = self.evaluate_visible_in(directive, bound, options, scope).map_err(map_err)?;
            present(col, scope)
        })
    }

    /// Evaluate visible rows and leave the output funded on the caller's operation scope.
    #[doc(hidden)]
    pub fn evaluate_visible_in(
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
        let mut operation = budget.scope();
        self.admit_current_in(&mut operation)?;
        let (col, bytes) = operation.transient(|scope| -> Result<(Column, u128)> {
            let (start, len) = self.logical_range();
            if self.window().is_some() {
                crate::exec::validate_clocks(self.frame(), options, bound.node())?;
                crate::exec::validate_visible_indicator_inputs(
                    self.frame(), bound.node(), start..start + len, self.origin(),
                )?;
            }
            let (lead, offset) = self.visible_execution_input(bound, options, scope)?;
            let input = lead.as_ref().unwrap_or(self);
            let visible = start + self.origin() - input.origin();
            let slice = if offset == 0 {
                None
            } else {
                let workspace = scope.workspace("visible directive inputs");
                Some(input.frame().slice_data_for_execution(offset, input.height(), &workspace, 0)?)
            };
            let (data, bytes) = slice.as_ref().map_or((input.frame(), 0), |(data, bytes)| (data, *bytes));
            scope.charge_persistent(data.height(), bytes, "visible directive inputs")?;
            let mut output = scope.scope();
            let col = crate::frame_runtime::execute_at_in(input, data, offset, bound, options, 0, &mut output)?;
            let mut output_bytes = output.added_bytes();
            if output_bytes == 0 && (bytes != 0 || lead.is_some()) {
                output_bytes = col.allocated_bytes();
            }
            let start = visible - offset;
            if start == 0 && len == col.len() {
                return Ok((col, output_bytes));
            }
            let workspace = output.workspace("visible directive output");
            let result = crate::exec::slice_operand(&col, start, start + len, &workspace)?;
            let bytes = result.allocated_bytes();
            Ok((result, bytes))
        })?;
        operation.charge_persistent(col.len(), bytes, "visible directive output")?;
        operation.commit();
        Ok(col)
    }

    /// Resolve, validate (including bounded-window admission), compute, cache, refresh,
    /// and project a list of column/directive names over this frame's logical row range.
    /// Returns `(projected_frame, mutated)`.
    #[doc(hidden)]
    pub fn project_columns(
        &mut self,
        list: &[String],
        options: Option<IndicatorOptions>,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(DataFrame, bool), ServiceError> {
        let mut scope = budget.scope();
        let count = list.len();
        scope.charge_persistent(count, count as u128 * size_of::<ResolvedColumn>() as u128,
            "resolved projection columns")?;
        let mut resolved = volas_core::reserve_rows(count, "resolved projection columns")?;
        for name in list {
            resolved.push(self.resolve_name_with(name, |name| retain_projection_name(name, &mut scope))?);
        }
        for entry in &resolved {
            if let ResolvedColumn::New {
                text, directive, ..
            } = entry
            {
                self.check_bound_admission(directive, text)?;
            }
        }
        if let Some(options) = options {
            for entry in &resolved {
                if let ResolvedColumn::Column(name) = entry {
                    self.require_cached_options(name, options)?;
                }
            }
        }
        let options = options.unwrap_or_default();
        scope.charge_persistent(count, count as u128 * size_of::<String>() as u128, "projection names")?;
        let mut names = volas_core::reserve_rows(count, "projection names")?;
        for entry in &resolved {
            let name = match entry {
                ResolvedColumn::Column(name) | ResolvedColumn::New { storage: name, .. } => name,
            };
            names.push(retain_projection_name(Cow::Borrowed(name), &mut scope)?);
        }
        scope.mark_transient();
        namespace::validate_data_names(names.iter().map(String::as_str))?;
        let changes_cache = resolved.iter().any(|entry| matches!(entry, ResolvedColumn::New { .. }))
            || self.stale_computed_names().any(|stale| names.iter().any(|name| name == stale));
        let (start, len) = self.logical_range();
        if !changes_cache {
            let projected = self.project(&names, start, start + len, &mut scope)?;
            drop(names);
            drop(resolved);
            scope.commit();
            return Ok((projected, false));
        }
        let result = self.with_cache_projection(
            &mut scope,
            |candidate, workspace, replaced, original, _| {
                let mut mutated = false;
                for entry in resolved {
                    if let ResolvedColumn::New { directive, storage, .. } = entry {
                        let (_, changed) = candidate.cache_new(&storage, &directive, options, workspace)?;
                        if changed {
                            original.admit_replaced_cache(candidate, replaced, workspace)?;
                            mutated = true;
                        }
                    }
                }
                for name in &names {
                    let (published, result) = candidate.refresh_cached_reporting(Some(name), workspace);
                    result?;
                    if published {
                        original.admit_replaced_cache(candidate, replaced, workspace)?;
                        mutated = true;
                    }
                }
                let projected = candidate.frame.project_in_budget(&names, start, start + len, workspace)?;
                Ok((projected, mutated))
            },
            |error| error,
        )?;
        drop(names);
        scope.commit();
        Ok(result)
    }

    fn with_cache_projection<T, E, M>(
        &mut self,
        budget: &mut MemoryBudget,
        run: impl FnOnce(
            &mut Self,
            &mut MemoryBudget,
            &mut volas_core::materialization::MemoryReservation,
            &Self,
            &mut M,
        ) -> std::result::Result<(T, bool), E>,
        mut map_err: M,
    ) -> std::result::Result<(T, bool), E>
    where
        M: FnMut(ServiceError) -> E,
    {
        let role = "live column projection";
        let covered = self.reservation.covered_bytes(budget);
        let peak = covered + budget.remaining();
        let stage = self.reservation.stage_growth(budget, self.height(), peak, role)
            .map_err(|e| map_err(e.into()))?;
        let mut workspace = stage.mutation_budget(budget, 0);
        let (mut candidate, ()) = self.stage_mutation_in(&mut workspace, |_, _| Ok(()))
            .map_err(|e| map_err(e.into()))?;
        let mut replaced = volas_core::materialization::MemoryReservation::untracked();
        let (out, mutated) = run(&mut candidate, &mut workspace, &mut replaced, self, &mut map_err)?;
        if mutated {
            self.commit_staged_candidate(candidate, Some((stage, &mut workspace)), budget)
                .map_err(|e| map_err(e.into()))?;
        }
        Ok((out, mutated))
    }

    fn admit_replaced_cache(
        &self,
        candidate: &Self,
        replaced: &mut volas_core::materialization::MemoryReservation,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let bytes = self.projection_old_bytes(candidate, budget)?;
        replaced.try_resize(budget, candidate.height(), bytes, "live column projection")
    }

    /// Source allocations that the unpublished candidate has replaced remain
    /// alive until the snapshot and the new holder can be published together.
    fn projection_old_bytes(&self, candidate: &Self, budget: &mut MemoryBudget) -> Result<u128> {
        let old_columns = self.frame.columns().iter()
            .chain(self.lead.iter().flat_map(super::lead::Lead::columns));
        let current_columns = || candidate.frame.columns().iter()
            .chain(candidate.lead.iter().flat_map(super::lead::Lead::columns));
        let index = Some(self.frame.index().as_ref());
        let old_data = DataFrame::allocated_storage_bytes_in_budget(
            old_columns.chain(current_columns()), index, budget,
        )?.saturating_sub(DataFrame::allocated_storage_bytes_in_budget(current_columns(), index, budget)?);
        self.computed.iter().try_fold(old_data, |bytes, (name, old)| {
            let old_state = match candidate.computed.get(name) {
                Some(current) => old.retained_with(current, budget)?.saturating_sub(current.retained_bytes(budget)?),
                None => old.retained_bytes(budget)?,
            };
            Ok(bytes.saturating_add(old_state))
        })
    }

    /// Wrap a detached column computation into a [`Series`] over this frame's logical row range.
    #[doc(hidden)]
    pub fn present_detached(&self, name: String, col: Column, budget: &mut MemoryBudget) -> Result<Series> {
        let (data, index) = match self.window() {
            Some(_) => {
                let (start, len) = self.logical_range();
                let end = start + len;
                budget.transient(|scope| {
                    let mut plan = volas_core::MaterializationPlan::new("detached directive series", len);
                    let flags = (volas_core::SharingMode::Owned, volas_core::Lifetime::Persistent);
                    let values = plan.push(col.slice_buffer_kind(start, end, 0), flags.0, flags.1);
                    let index = self.frame.index();
                    let labels = plan.push(index.slice_buffer_kind(start, end), flags.0, flags.1);
                    scope.charge_persistent(col.len(), col.allocated_bytes(), "detached directive values")?;
                    let mut admitted = plan.admit(scope)?;
                    let col = col.slice_admitted(start, end, &mut admitted, values)?;
                    let index = index.try_slice_admitted(start, end, &mut admitted, labels)?;
                    admitted.finish();
                    Ok::<_, VolasError>((col, volas_core::index::SharedIndex::try_new(index)?))
                })?
            }
            None => (col, self.frame.index().clone()),
        };
        Series::new(Some(name), data, index)
    }

    /// Compact the physical head once row count reaches the window's drop bound.
    /// Returns whether compaction ran.
    #[doc(hidden)]
    pub fn maybe_compact_in(&mut self, budget: &mut MemoryBudget) -> Result<bool> {
        let Some(w) = self.window() else {
            return Ok(false);
        };
        if let Some(keep) = w.compaction_keep(self.height()) {
            self.compact_to(keep, budget)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Stage a [`FormingBar::follow`] transition from this frame's current forming row
    /// to `after` (or `empty_next`), leaving the caller's state untouched on error.
    pub(crate) fn stage_tf_follow(
        &self,
        tfs: &FormingBar,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<FormingBar> {
        budget.transient(|scope| {
            let before = self.height().checked_sub(1).map(|last| {
                self.data_slice_in_budget(last, last + 1, scope)
            }).transpose()?;
            let mut staged = tfs.try_clone(scope)?;
            staged.follow(before.as_ref(), after, empty_next, scope)?;
            Ok(staged)
        })
    }

    /// Fold incoming fine bars into a time-frame [`LiveFrame`] atomically.
    pub(crate) fn fold_append_in(
        &mut self,
        tf: &mut FormingBar,
        fine: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.check_data_rows(fine)?;
        let target_tz = match self.frame.index().kind() {
            IndexKind::Datetime(_, tz) => tz.clone(),
            _ => fine.index().tz(),
        };
        let target_index_name = self.frame.index().name().map(str::to_owned);
        tf.fold_batch_into(
            self,
            fine,
            &target_tz,
            target_index_name.as_deref(),
            budget,
            |inner, name, value| inner.check_history_integer(name, value),
            |inner, rows, replaces_forming, b| {
                if rows.height() > 0 {
                    inner.append_folded(rows, replaces_forming, b)?;
                }
                Ok(())
            },
            |e| e,
        )
    }

    /// Append (or fold, when `tf` is `Some`) `rows` onto this frame. Warm-up observation
    /// and drop-bound compaction are owned by [`LiveFrame::append_rows`] / [`LiveFrame::append_folded`].
    /// Returns whether the frame was mutated.
    #[doc(hidden)]
    pub fn append_rows_with_tf(
        &mut self,
        rows: &DataFrame,
        tf: Option<&mut FormingBar>,
        budget: &mut MemoryBudget,
    ) -> Result<bool> {
        if let Some(tf) = tf {
            self.fold_append_in(tf, rows, budget)?;
        } else {
            self.append_rows(rows, budget)?;
        }
        Ok(rows.height() != 0)
    }

    /// Validate whether a column assignment introducing `introduced` column names (and
    /// possibly adding rows to an empty frame) is permitted.
    #[doc(hidden)]
    pub fn admit_assignment(
        &self,
        introduced: &[&str],
        adds_rows: bool,
        has_tf: bool,
    ) -> Result<()> {
        if adds_rows
            && (has_tf
                || (self.window().is_some()
                    && !matches!(self.frame.index().kind(), IndexKind::Range { .. })))
        {
            return Err(VolasError::Value(
                "cannot add rows by assigning a column to this empty frame; append rows with a matching index"
                    .into(),
            ));
        }
        namespace::check_introduced_columns(self, introduced)
    }

    /// Atomically assign a whole column (visible rows on a bounded frame) with optional
    /// [`FormingBar`] follow, declaration pruning, warm-up observation, and compaction.
    #[doc(hidden)]
    pub fn assign_column_with_tf(
        &mut self,
        name: &str,
        values: Column,
        tf: Option<&mut Box<FormingBar>>,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let converts_cached_column = self.is_computed(name);
        let names = [name];
        let introduced = if converts_cached_column || !self.frame.has_column(name) {
            &names[..]
        } else {
            &[]
        };
        let adds_rows =
            self.frame.height() == 0 && self.frame.width() == 0 && !values.is_empty();
        self.admit_assignment(introduced, adds_rows, tf.is_some())?;
        let (next, staged_tf) = self.stage_mutation_in(budget, |next, scope| {
            let (col, protected_rows) = scope.transient(|prepare| next.prepare_whole_column_in(name, values, prepare))?;
            next.stage_data_column_in(name, col, protected_rows, scope)?;
            if converts_cached_column {
                next.prune_window_declarations();
            }
            next.observe_warmup(scope);
            if adds_rows {
                if let Some(keep) = next.window().and_then(|w| w.compaction_keep(next.height())) {
                    next.compact_to_untracked(keep, scope)?;
                }
            }
            let staged_tf = match tf.as_deref() {
                Some(tfs) => {
                    let after = next
                        .frame
                        .height()
                        .checked_sub(1)
                        .map(|last| next.data_slice_in_budget(last, last + 1, scope))
                        .transpose()?;
                    let empty_next = if next.frame.height() == 0 {
                        Some(next.data_slice_in_budget(0, 0, scope)?)
                    } else {
                        None
                    };
                    Some(self.stage_tf_follow(
                        tfs,
                        after.as_ref(),
                        empty_next.as_ref(),
                        scope,
                    )?)
                }
                None => None,
            };
            Ok(staged_tf)
        })?;
        self.commit_staged_candidate(next, None, budget)?;
        if let (Some(tfs), Some(staged)) = (tf, staged_tf) {
            **tfs = staged;
        }
        Ok(())
    }

    /// Atomically apply cell writes (in visible-row coordinates) with optional
    /// [`FormingBar`] follow, declaration pruning, and warm-up observation.
    /// Returns whether any row was written.
    #[doc(hidden)]
    pub fn write_cells_with_tf(
        &mut self,
        writes: Vec<(usize, Vec<usize>, Column)>,
        tf: Option<&mut Box<FormingBar>>,
        budget: &mut MemoryBudget,
    ) -> Result<bool> {
        let mut operation = budget.scope();
        let count = writes.len();
        operation.charge_persistent(count, count as u128 * (size_of::<CellWrite>() + size_of::<&str>()) as u128,
            "visible cell write directory")?;
        let budget = &mut *operation;
        let start = self.logical_range().0;
        let mut introduced = volas_core::reserve_rows(count, "visible cell write names")?;
        let mut has_rows = false;
        let mut translated = volas_core::reserve_rows(count, "visible cell writes")?;
        for (col, mut rows, values) in writes {
            let name = self.frame.names().get(col).ok_or_else(|| {
                VolasError::Shape(format!("cell write column {col} is outside the frame"))
            })?;
            if !rows.is_empty() {
                has_rows = true;
                if self.is_computed(name) {
                    introduced.push(name.as_str());
                }
                if start != 0 {
                    for r in &mut rows {
                        *r = r.checked_add(start).ok_or_else(|| {
                            VolasError::Shape("cell write row is outside the frame".into())
                        })?;
                    }
                }
            }
            translated.push(CellWrite { col, rows, values });
        }
        self.admit_assignment(&introduced, false, tf.is_some())?;
        let converts_cached_columns = !introduced.is_empty();
        if let Some(tfs) = tf {
            let staged = self.apply_prepared_cell_writes(translated, budget, |live, writes, scope| {
                let last = live.height().checked_sub(1);
                if last.is_some_and(|row| !live.may_change_data_row(writes, row)) {
                    return Ok(None);
                }
                scope.transient(|scope| {
                    let after = last
                        .map(|last| live.preview_prepared_row(writes, last, scope))
                        .transpose()?;
                    live.stage_tf_follow(tfs, after.as_ref(), None, scope).map(Some)
                })
            })?;
            if let Some(staged) = staged {
                **tfs = staged;
            }
        } else {
            self.apply_cell_writes(translated, budget)?;
        }
        if converts_cached_columns {
            self.prune_window_declarations();
        }
        if has_rows {
            self.observe_warmup(budget);
        }
        Ok(has_rows)
    }
}
