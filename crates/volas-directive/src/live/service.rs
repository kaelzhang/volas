//! Application service operations on [`LiveFrame`]: directive resolution, caching,
//! projection, write transactions with [`FormingBar`] follow, and window compaction.

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::{
    CastTarget, CellWrite, Column, DataFrame, IndexKind, MemoryBudget, Result, Series,
    VolasError,
};
use volas_time::{AggSpec, FormingBar, FormingEdit, TimeFrame};

use crate::operands::Frame;
use crate::types::Ast;

use super::publish::CacheChange;
use super::transaction::FrameTransaction;
use super::{namespace, LiveConflict, LiveFrame, ServiceError};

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
    fn resolve_name(&self, name: &str) -> Result<ResolvedColumn> {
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

    /// Prepare a refresh change for cached column `name`, restarting from the
    /// physical frame without expired lead rows on a windowed finite directive
    /// when a recoverable error occurred in retained lead history.
    pub(super) fn prepare_refresh_in(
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
                            && self.logical_range().0 <= meta.reach.lookback
                    }) =>
            {
                let mut probe = self.clone_untracked_in(budget)?;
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
        let mut scope = budget.scope();
        let mut tx = FrameTransaction::begin(self, &mut scope)?;
        let install =
            crate::frame_runtime::prepare_install_change(tx.candidate(), &directive, options, &mut scope)?;
        tx.stage_cache(name, CacheChange::Install(install), &mut scope)?;
        let _ = tx.publish();
        scope.commit();
        Ok(())
    }

    pub fn with_series<R, E>(
        &mut self,
        request: &str,
        options: Option<IndicatorOptions>,
        budget: &mut MemoryBudget,
        map_error: impl FnOnce(ServiceError) -> E,
        materialize: impl FnOnce(&Series, &mut MemoryBudget) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E> {
        enum Failure<E> {
            Service(ServiceError),
            Materialize(E),
        }

        let run = || -> std::result::Result<R, Failure<E>> {
            let resolved = self
                .resolve_name(request)
                .map_err(|error| Failure::Service(ServiceError::execution(error)))?;
            if let ResolvedColumn::Column(name) = &resolved {
                if let Some(requested) = options {
                    self.require_cached_options(name, requested)
                        .map_err(|error| Failure::Service(error.into()))?;
                }
            }
            let effective_options = options.unwrap_or_default();

            if let ResolvedColumn::Column(name) = &resolved {
                if !self.stale_computed_names().any(|stale| stale == name) {
                    let mut scope = budget.scope();
                    self.admit_storage_in(&mut scope)
                        .map_err(|e| Failure::Service(e.into()))?;
                    let series = self
                        .present_series(CachedColumn::Frame(name.clone()), &mut scope)
                        .map_err(|e| Failure::Service(e.into()))?;
                    let out = materialize(&series, &mut scope).map_err(Failure::Materialize)?;
                    scope.commit();
                    return Ok(out);
                }
                let mut scope = budget.scope();
                let rollback = self.computed.get(name.as_str()).map(|m| {
                    let pos = self.frame.column_pos(name);
                    let prev_cell = pos
                        .filter(|_| self.height() > 0)
                        .map(|p| self.frame.columns()[p].dtype())
                        .map(volas_core::Scalar::NA);
                    (
                        m.valid_rows,
                        m.first_present,
                        m.state.clone(),
                        m.state_binding.clone(),
                        m.state_before_last.clone(),
                        m.state_before_last_binding.clone(),
                        pos,
                        prev_cell,
                    )
                });
                if self
                    .try_step_single_row_in_place(name, &mut scope)
                    .map_err(Failure::Service)?
                    .is_some()
                {
                    let res = self
                        .present_series(CachedColumn::Frame(name.clone()), &mut scope)
                        .map_err(|e| Failure::Service(e.into()))
                        .and_then(|series| materialize(&series, &mut scope).map_err(Failure::Materialize));
                    match res {
                        Ok(out) => {
                            scope.commit();
                            return Ok(out);
                        }
                        Err(err) => {
                            if let Some((vr, fp, st, sb, sbl, sblb, pos, prev_cell)) = rollback {
                                if let (Some(p), Some(cell)) = (pos, prev_cell) {
                                    let last_row = self.height() - 1;
                                    if let Some(col) = self.frame.column_mut(p) {
                                        let _ = col.try_set_scalar_in_place(last_row, cell);
                                    }
                                }
                                if let Some(m) = self.computed.get_mut(name.as_str()) {
                                    m.valid_rows = vr;
                                    m.first_present = fp;
                                    m.state = st;
                                    m.state_binding = sb;
                                    m.state_before_last = sbl;
                                    m.state_before_last_binding = sblb;
                                }
                            }
                            return Err(err);
                        }
                    }
                }
            }

            let mut scope = budget.scope();
            let mut tx = FrameTransaction::begin(self, &mut scope).map_err(Failure::Service)?;
            let cached = match resolved {
                ResolvedColumn::Column(name) => {
                    if tx.candidate().is_computed(&name) {
                        if let Some(change) =
                            tx.candidate()
                                .prepare_refresh_in(&name, &mut scope)
                                .map_err(Failure::Service)?
                        {
                            tx.stage_cache(&name, change, &mut scope)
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
                        &mut scope,
                    )
                    .map_err(Failure::Service)?;
                    tx.stage_cache(&storage, CacheChange::Install(install), &mut scope)
                        .map_err(Failure::Service)?;
                    CachedColumn::Frame(storage)
                }
            };
            let series = tx
                .candidate()
                .present_series(cached, &mut scope)
                .map_err(|e| Failure::Service(e.into()))?;
            let out = materialize(&series, &mut scope).map_err(Failure::Materialize)?;
            let _ = tx.publish();
            scope.commit();
            Ok(out)
        };

        match run() {
            Ok(output) => Ok(output),
            Err(Failure::Service(error)) => Err(map_error(error)),
            Err(Failure::Materialize(error)) => Err(error),
        }
    }

    fn present_series(&self, cached: CachedColumn, budget: &mut MemoryBudget) -> Result<Series> {
        let CachedColumn::Frame(name) = cached;
        let (start, len) = self.logical_range();
        if (start, len) == (0, self.height()) {
            self.frame.series(name)
        } else {
            self.project(std::slice::from_ref(&name), start, start + len, budget)?
                .series(name)
        }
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
                owned = super::bind_live_frame(self, &parsed).map_err(ServiceError::execution)?;
                &owned
            }
        };
        let storage = crate::stringify(bound);
        if self.is_computed(&storage) {
            self.require_cached_options(&storage, options)?;
        }
        self.check_bound_admission(bound, directive)?;
        let mut scope = budget.scope();
        self.admit_storage_in(&mut scope)?;
        let (start, len) = self.logical_range();
        if self.window().is_some() {
            crate::exec::validate_clocks(self.frame(), options, bound.node())
                .map_err(ServiceError::execution)?;
            crate::exec::validate_visible_indicator_inputs(
                self.frame(),
                bound.node(),
                start..start + len,
                self.origin(),
            )
            .map_err(ServiceError::execution)?;
        }
        let combined = if self.window().is_some() && self.lead_rows() > 0 {
            Some(super::lead::lead_frame_in(self, &mut scope)?)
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
        let full = match crate::exec::execute_frame_in(eval_frame, bound, &mut scope) {
            Ok(col) => col,
            Err(err)
                if self.window().is_some()
                    && crate::frame_runtime::error_allows_retained_restart(&err) =>
            {
                let reach = crate::lookback::reach(bound);
                let restart_rel = start.saturating_sub(reach.lookback);
                if reach.history.recursive()
                    || (restart_rel == 0 && self.lead_rows() == 0)
                    || restart_rel >= self.height()
                {
                    return Err(ServiceError::execution(err));
                }
                let sliced = self.frame().slice_rows_in_budget(
                    restart_rel,
                    self.height(),
                    volas_core::SliceMode::ReadOnly,
                    &mut scope,
                )?;
                let restart_origin = self.origin() + restart_rel;
                let restart_frame = Frame::new(&sliced)
                    .with_origin(restart_origin)
                    .with_source(Some(self.source_view()))
                    .with_options(options);
                let sub = crate::exec::execute_frame_in(restart_frame, bound, &mut scope)
                    .map_err(ServiceError::execution)?;
                let visible_offset = start - restart_rel;
                let result = if visible_offset == 0 && len == sub.len() {
                    sub
                } else {
                    crate::exec::slice_operand(&sub, visible_offset, visible_offset + len, &mut scope)?
                };
                scope.commit();
                return Ok(result);
            }
            Err(err) => return Err(ServiceError::execution(err)),
        };
        let visible_offset = (self.origin() + start) - eval_origin;
        let result = if visible_offset == 0 && len == full.len() {
            full
        } else {
            crate::exec::slice_operand(&full, visible_offset, visible_offset + len, &mut scope)?
        };
        scope.commit();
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
        let mut scope = budget.scope();
        let workspace = scope.workspace("resolved projection columns");
        let mut resolved = workspace.vec::<ResolvedColumn>(list.len())?;
        for name in list {
            let entry = self
                .resolve_name(name)
                .map_err(ServiceError::execution)?;
            resolved.try_push(entry, &workspace)?;
        }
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
        let mut names = workspace.vec::<String>(list.len())?;
        for entry in resolved.as_slice() {
            let name = match entry {
                ResolvedColumn::Column(name) | ResolvedColumn::New { storage: name, .. } => name,
            };
            names.try_push(name.clone(), &workspace)?;
        }
        namespace::validate_data_names(names.as_slice().iter().map(String::as_str))?;
        let changes_cache = resolved
            .as_slice()
            .iter()
            .any(|entry| matches!(entry, ResolvedColumn::New { .. }))
            || self
                .stale_computed_names()
                .any(|stale| names.as_slice().iter().any(|name| name == stale));
        let (start, len) = self.logical_range();
        if !changes_cache {
            let projected = self.project(names.as_slice(), start, start + len, &mut scope)?;
            drop(names);
            drop(resolved);
            scope.commit();
            return Ok((projected, false));
        }

        let mut tx = FrameTransaction::begin(self, &mut scope)?;
        let (resolved_vec, _owner) = resolved.into_parts();
        for entry in resolved_vec {
            if let ResolvedColumn::New {
                directive, storage, ..
            } = entry
            {
                let install = crate::frame_runtime::prepare_install_change(
                    tx.candidate(),
                    &directive,
                    effective_options,
                    &mut scope,
                )?;
                if namespace::identity_owner(tx.candidate(), &storage).is_none() {
                    tx.stage_cache(&storage, CacheChange::Install(install), &mut scope)?;
                }
            }
        }
        for name in names.as_slice() {
            if tx.candidate().is_computed(name) {
                if let Some(change) = tx.candidate().prepare_refresh_in(name, &mut scope)? {
                    tx.stage_cache(name, change, &mut scope)?;
                }
            }
        }
        let projected =
            tx.candidate()
                .frame
                .project_in_budget(names.as_slice(), start, start + len, &mut scope)?;
        let outcome = tx.publish();
        drop(names);
        scope.commit();
        Ok((projected, outcome.changed))
    }

    /// Compact the physical head once row count reaches the window's drop bound.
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

    pub fn with_forming_bar(
        frame: DataFrame,
        forming: FormingBar,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Self, ServiceError> {
        let mut scope = budget.scope();
        let mut live = Self::new_in(frame, &mut scope)?;
        let workspace = scope.workspace("forming state validation");
        let mut record = workspace.vec(0)?;
        forming.encode_state(&mut record, &workspace)?;
        live.forming = Some(Box::new(FormingBar::restore(live.frame(), record.as_slice(), &mut scope)?));
        scope.commit();
        Ok(live)
    }

    pub fn attach_forming_bar(
        &mut self,
        interval: TimeFrame,
        spec: AggSpec,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        let mut scope = budget.scope();
        self.admit_storage_in(&mut scope)?;
        let data = self.data_frame_in(&mut scope)?;
        let forming = FormingBar::seeded(interval, spec, &data, &mut scope)?;
        let mut typed_frame = None;
        if self.height() == 0 {
            let needs_retype = self
                .frame
                .names()
                .iter()
                .zip(self.frame.columns())
                .any(|(name, col)| {
                    !self.is_computed(name)
                        && forming.spec().op_for(name).result_dtype(col.dtype()) != col.dtype()
                });
            if needs_retype {
                let mut cloned = self.frame.try_clone_in_budget(&mut scope)?;
                for pos in 0..cloned.width() {
                    let name = &self.frame.names()[pos];
                    if self.is_computed(name) {
                        continue;
                    }
                    let col = &self.frame.columns()[pos];
                    let target = forming.spec().op_for(name).result_dtype(col.dtype());
                    if target != col.dtype() {
                        let empty =
                            col.astype_in_budget(CastTarget::DType(target), &mut scope)?;
                        cloned.replace_column_at(pos, empty)?;
                    }
                }
                typed_frame = Some(cloned);
            }
        }
        drop(data);
        if let Some(frame) = typed_frame {
            self.frame = frame;
        }
        self.forming = Some(Box::new(forming));
        scope.commit();
        Ok(())
    }

    pub fn forming_bar(&self) -> Option<&FormingBar> {
        self.forming.as_deref()
    }

    pub fn append_rows(
        &mut self,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        self.check_data_rows(rows)?;
        let Some(mut forming) = self.forming.take() else {
            return self
                .append_physical_rows(rows, budget)
                .map_err(|error| self.append_error(error));
        };
        let tz = match self.frame.index().kind() {
            IndexKind::Datetime(_, tz) => tz.clone(),
            _ => rows.index().tz(),
        };
        let index_name = self.frame.index().name().map(str::to_owned);
        let mut scope = budget.scope();
        let result = (|| {
            let transition = forming.prepare(
                FormingEdit::Append {
                    fine: rows,
                    tz: &tz,
                    index_name: index_name.as_deref(),
                },
                |name, value| self.check_history_integer(name, value),
                &mut scope,
            )?;
            if let Some(folded) = transition.rows() {
                self.append_physical_folded(folded, transition.replaces_last(), &mut scope)
                    .map_err(|error| self.append_error(error))?;
            }
            transition.land();
            Ok(())
        })();
        self.forming = Some(forming);
        if result.is_ok() {
            scope.commit();
        }
        result
    }

    pub fn append_folded(
        &mut self,
        rows: &DataFrame,
        replace_last: bool,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        self.check_data_rows(rows)?;
        if self.forming.is_none() {
            return self
                .append_physical_folded(rows, replace_last, budget)
                .map_err(|error| self.append_error(error));
        }
        if rows.height() == 0 {
            return Ok(());
        }
        let forming_label = self
            .height()
            .checked_sub(1)
            .map(|last| self.frame.index().label_at(last));
        if forming_label.is_some()
            && (forming_label == Some(rows.index().label_at(0))) != replace_last
        {
            return Err(VolasError::Index(
                "folded append does not match the forming row label and replacement mode".into(),
            )
            .into());
        }
        let mut scope = budget.scope();
        let mut tx = FrameTransaction::begin(self, &mut scope)?;
        let append_res = tx
            .candidate_mut()
            .append_physical_folded(rows, replace_last, &mut scope);
        if let Err(error) = append_res {
            return Err(tx.target().append_error(error));
        }
        tx.candidate_mut().forming = if rows.height() == 1 && replace_last && forming_label.is_some()
        {
            tx.target().follow_forming(tx.candidate(), &mut scope)?.map(Box::new)
        } else {
            let data = tx.candidate().data_frame_in(&mut scope)?;
            let forming = tx.target().forming.as_ref().expect("forming bar checked");
            Some(Box::new(forming.reseeded(&data, &mut scope)?))
        };
        let _ = tx.publish();
        scope.commit();
        Ok(())
    }

    fn append_error(&self, error: VolasError) -> ServiceError {
        let margin_start = self
            .window()
            .map_or(0, |w| self.frame.height().saturating_sub(w.window_and_margin()));
        match error {
            VolasError::DuplicateIndexLabel { label, position }
                if (margin_start..self.logical_range().0).contains(&position) =>
            {
                ServiceError::Conflict(LiveConflict::RetainedLabel { label })
            }
            error => ServiceError::Core(error),
        }
    }

    pub fn admit_assignment(
        &self,
        introduced: &[&str],
        adds_rows: bool,
    ) -> std::result::Result<(), ServiceError> {
        if adds_rows
            && (self.forming.is_some()
                || (self.window().is_some()
                    && !matches!(self.frame.index().kind(), IndexKind::Range { .. })))
        {
            return Err(VolasError::Value(
                "cannot add rows by assigning a column to this empty frame; append rows with a matching index"
                    .into(),
            )
            .into());
        }
        namespace::check_introduced_columns(self, introduced)
    }

    pub fn assign_column(
        &mut self,
        name: &str,
        values: Column,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        let converts_cached_column = self.is_computed(name);
        let names = [name];
        let introduced = if converts_cached_column || !self.frame.has_column(name) {
            &names[..]
        } else {
            &[]
        };
        let adds_rows = self.height() == 0 && self.width() == 0 && !values.is_empty();
        self.admit_assignment(introduced, adds_rows)?;
        let mut scope = budget.scope();
        let mut tx = FrameTransaction::begin(self, &mut scope)?;
        let (col, protected_rows) = tx
            .candidate()
            .prepare_whole_column_in(name, values, &mut scope)?;
        tx.candidate_mut()
            .stage_data_column_in(name, col, protected_rows, &mut scope)?;
        tx.candidate_mut().prune_window_declarations();
        tx.candidate_mut().observe_warmup(&mut scope);
        if adds_rows {
            if let Some(keep) = tx
                .candidate()
                .window()
                .and_then(|window| window.compaction_keep(tx.candidate().height()))
            {
                tx.candidate_mut().compact_to(keep, &mut scope)?;
            }
        }
        let followed = tx.target().follow_forming(tx.candidate(), &mut scope)?;
        tx.candidate_mut().forming = followed.map(Box::new);
        let _ = tx.publish();
        scope.commit();
        Ok(())
    }

    fn follow_forming(
        &self,
        next: &Self,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Option<FormingBar>, ServiceError> {
        let Some(forming) = self.forming.as_ref() else {
            return Ok(None);
        };
        let mut scope = budget.scope();
        let before = self
            .height()
            .checked_sub(1)
            .map(|row| self.data_slice_in_budget(row, row + 1, &mut scope))
            .transpose()?;
        let after = next
            .height()
            .checked_sub(1)
            .map(|row| next.data_slice_in_budget(row, row + 1, &mut scope))
            .transpose()?;
        let empty_next = if next.height() == 0 {
            Some(next.data_slice_in_budget(0, 0, &mut scope)?)
        } else {
            None
        };
        let mut next_forming = forming.try_clone(&mut scope)?;
        next_forming
            .prepare(
                FormingEdit::Follow {
                    before: before.as_ref(),
                    after: after.as_ref(),
                    empty_next: empty_next.as_ref(),
                },
                |name, value| next.check_history_integer(name, value),
                &mut scope,
            )?
            .land();
        scope.commit();
        Ok(Some(next_forming))
    }

    pub fn clear_forming_bar(&mut self) {
        self.forming = None;
    }

    pub fn write_cells(
        &mut self,
        writes: &[CellWrite],
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(), ServiceError> {
        let (start, len) = self.logical_range();
        let mut scope = budget.scope();
        let workspace = scope.workspace("visible cell writes");
        let mut introduced = workspace.vec(writes.len())?;
        let mut physical = workspace.vec(writes.len())?;
        let mut positions = workspace.vec(writes.len())?;
        for write in writes {
            let name = self.frame.names().get(write.col).ok_or_else(|| {
                VolasError::Shape(format!("cell write column {} is outside the frame", write.col))
            })?;
            if write.rows.is_empty() {
                continue;
            }
            if self.is_computed(name) && !introduced.as_slice().contains(&name.as_str()) {
                introduced.try_push(name.as_str(), &workspace)?;
            }
            let mut rows = workspace.vec(write.rows.len())?;
            for &row in &write.rows {
                volas_core::bounds::check_pos(row, len, "row")?;
                rows.try_push(start + row, &workspace)?;
            }
            let (rows, owner) = rows.into_parts();
            positions.try_push(owner, &workspace)?;
            physical.try_push(
                CellWrite {
                    col: write.col,
                    rows,
                    values: write.values.clone(),
                },
                &workspace,
            )?;
        }
        self.admit_assignment(introduced.as_slice(), false)?;
        if physical.is_empty() {
            return Ok(());
        }
        let (physical, _directory) = physical.into_parts();
        let had_introduced = !introduced.is_empty();
        drop(introduced);
        let follows = self.forming.is_some()
            && (had_introduced
                || self
                    .height()
                    .checked_sub(1)
                    .is_some_and(|row| self.may_change_data_row(&physical, row)));
        if !follows && self.window.is_none() {
            self.apply_cell_writes(&physical, &mut scope)?;
            scope.commit();
            return Ok(());
        }
        let mut tx = FrameTransaction::begin(self, &mut scope)?;
        tx.candidate_mut()
            .apply_cell_writes(&physical, &mut scope)?;
        tx.candidate_mut().prune_window_declarations();
        tx.candidate_mut().observe_warmup(&mut scope);
        if follows {
            let followed = tx.target().follow_forming(tx.candidate(), &mut scope)?;
            tx.candidate_mut().forming = followed.map(Box::new);
        }
        let _ = tx.publish();
        scope.commit();
        Ok(())
    }
}
