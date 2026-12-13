//! Application service operations on [`LiveFrame`]: directive resolution, caching,
//! projection, write transactions with [`FormingBar`] follow, and window compaction.

use std::sync::Arc;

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
        if self.frame.has_column(name) {
            return Ok(ResolvedColumn::Column(name.to_string()));
        }
        if let Some(actual) = namespace::data_column_name(self, name, false) {
            return Ok(ResolvedColumn::Column(actual));
        }
        let parsed = crate::parse(name)?;
        let bound = super::bind_live_frame(self, &parsed)?;
        let storage = crate::stringify(&bound);
        if self.is_computed(&storage) {
            return Ok(ResolvedColumn::Column(storage));
        }
        Ok(ResolvedColumn::New {
            text: name.to_string(),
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
        let name = budget.transient(|scope| prepared.publish_in(self, scope))?;
        self.sync_reservation(budget)?;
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
        self.cache_new_in(storage, node, options, budget)
    }

    pub(crate) fn cache_new_in(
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

    /// Materialize a new directive or refresh a cached column within `budget`,
    /// enforcing bounded-window admission inside [`LiveFrame`].
    #[doc(hidden)]
    pub fn materialize_refresh(
        &mut self,
        name: &str,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<(CachedColumn, bool), ServiceError> {
        let resolved = self.resolve_name(name)?;
        match resolved {
            ResolvedColumn::Column(name) => {
                let (published, result) = self.refresh_cached_reporting(Some(&name), budget);
                result?;
                Ok((CachedColumn::Frame(name), published))
            }
            ResolvedColumn::New {
                text,
                directive,
                storage,
            } => {
                self.check_bound_admission(&directive, &text)?;
                Ok(self.cache_new(&storage, &directive, IndicatorOptions::default(), budget)?)
            }
        }
    }

    /// Evaluate `directive` over this frame's visible rows within `budget` without
    /// mutating the frame (enforcing bounded-window admission and cached options).
    #[doc(hidden)]
    pub fn evaluate_visible_in(
        &self,
        directive: &str,
        options: IndicatorOptions,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<Column, ServiceError> {
        let node = crate::parse(directive)?;
        let bound = super::bind_live_frame(self, &node)?;
        let storage = crate::stringify(&bound);
        if self.is_computed(&storage) {
            self.require_cached_options(&storage, options)?;
        }
        self.check_bound_admission(&bound, directive)?;
        budget.transient(|scope| {
            let start = self.retained_start();
            let col = if start == 0 {
                crate::frame_runtime::execute_at_in(self, &self.frame, 0, &bound, options, 0, scope)?
            } else {
                let ws = scope.workspace("frame slice");
                let (retained, resident) =
                    self.frame.slice_data_for_execution(start, self.frame.height(), &ws, 0)?;
                crate::frame_runtime::execute_at_in(self, &retained, start, &bound, options, resident, scope)?
            };
            let (visible_start, len) = self.logical_range();
            if self.window().is_some() {
                return Ok(col.slice(visible_start - start, visible_start - start + len)?);
            }
            Ok(col)
        })
    }

    /// Resolve every label in `list` without mutating this frame.
    #[doc(hidden)]
    pub fn resolve_names(&self, list: &[String]) -> Result<Vec<ResolvedColumn>> {
        list.iter().map(|n| self.resolve_name(n)).collect()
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
        let resolved = self.resolve_names(list)?;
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
        let names: Vec<String> = resolved
            .iter()
            .map(|r| match r {
                ResolvedColumn::Column(name) | ResolvedColumn::New { storage: name, .. } => {
                    name.clone()
                }
            })
            .collect();
        namespace::validate_data_names(names.iter().map(String::as_str))?;
        let retained = self.retained_start();
        let computed: Vec<PreparedCache> = budget.transient(|scope| -> Result<_> {
            let mut computed: Vec<PreparedCache> = Vec::new();
            for r in &resolved {
                if let ResolvedColumn::New {
                    directive,
                    storage,
                    ..
                } = r
                {
                    if !computed.iter().any(|c| c.name() == storage) {
                        computed.push(PreparedCache::prepare_in(
                            self,
                            directive,
                            storage,
                            retained,
                            options,
                            scope,
                        )?);
                    }
                }
            }
            Ok(computed)
        })?;
        let mut mutated = false;
        for c in computed {
            let (_, changed) = self.cache_prepared_in(c, budget)?;
            mutated |= changed;
        }
        for name in &names {
            let (published, result) = self.refresh_cached_reporting(Some(name), budget);
            mutated |= published;
            result?;
        }
        let (start, len) = self.logical_range();
        let projected = self.project(&names, start, start + len)?;
        Ok((projected, mutated))
    }

    /// Wrap a detached column computation into a [`Series`] over this frame's logical row range.
    #[doc(hidden)]
    pub fn present_detached(&self, name: String, col: Column) -> Result<Series> {
        let (data, index) = match self.window() {
            Some(_) => {
                let (start, len) = self.logical_range();
                (
                    col.slice(start, start + len)?,
                    Arc::new(self.frame.index().try_slice(start, start + len)?),
                )
            }
            None => (col, Arc::clone(self.frame.index())),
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
        if self.frame.height() >= w.drop_bound() {
            let keep = w.capacity();
            self.compact_to(keep, budget)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Stage a [`FormingBar::follow`] transition from this frame's current forming row
    /// to `after` (or `empty_next`), leaving the caller's state untouched on error.
    #[doc(hidden)]
    pub fn stage_tf_follow(
        &self,
        tfs: &FormingBar,
        after: Option<&DataFrame>,
        empty_next: Option<&DataFrame>,
        budget: &mut MemoryBudget,
    ) -> Result<Box<FormingBar>> {
        let before = self
            .frame
            .height()
            .checked_sub(1)
            .map(|last| self.data_slice(last, last + 1))
            .transpose()?;
        let mut staged = Box::new(tfs.clone());
        staged.follow(before.as_ref(), after, empty_next, budget)?;
        Ok(staged)
    }

    /// Fold incoming fine bars into a time-frame [`LiveFrame`] atomically.
    #[doc(hidden)]
    pub fn fold_append_in(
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
        let (col, protected_rows) =
            budget.transient(|scope| self.prepare_whole_column_in(name, values, scope))?;
        let names = [name];
        let introduced = if converts_cached_column || !self.frame.has_column(name) {
            &names[..]
        } else {
            &[]
        };
        let adds_rows =
            self.frame.height() == 0 && self.frame.width() == 0 && !col.is_empty();
        self.admit_assignment(introduced, adds_rows, tf.is_some())?;
        match tf {
            Some(tfs) => {
                let (mut next, staged_tf) = budget.transient(|scope| -> Result<_> {
                    let mut next = self.clone_untracked_in(scope)?;
                    next.set_data_column_in(name, col, protected_rows, scope)?;
                    next.reservation.release();
                    if converts_cached_column {
                        next.prune_window_declarations();
                    }
                    next.observe_warmup(scope);
                    if adds_rows {
                        if let Some(w) = next.window() {
                            if next.frame.height() >= w.drop_bound() {
                                let keep = w.capacity();
                                next.compact_to_untracked(keep, scope)?;
                            }
                        }
                    }
                    let after = next
                        .frame
                        .height()
                        .checked_sub(1)
                        .map(|last| next.data_slice(last, last + 1))
                        .transpose()?;
                    let empty_next = if next.frame.height() == 0 {
                        Some(next.data_frame()?)
                    } else {
                        None
                    };
                    let staged_tf = self.stage_tf_follow(
                        tfs,
                        after.as_ref(),
                        empty_next.as_deref(),
                        scope,
                    )?;
                    Ok((next, staged_tf))
                })?;
                next.reservation.release();
                self.commit_staged_candidate(next, budget)?;
                *tfs = staged_tf;
            }
            None => {
                self.set_data_column_in(name, col, protected_rows, budget)?;
                if converts_cached_column {
                    self.prune_window_declarations();
                }
                self.observe_warmup(budget);
                if adds_rows {
                    self.maybe_compact_in(budget)?;
                }
            }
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
        let start = self.logical_range().0;
        let mut introduced = Vec::new();
        let mut has_rows = false;
        let writes: Vec<CellWrite> = writes
            .into_iter()
            .map(|(col, mut rows, values)| {
                if !rows.is_empty() {
                    has_rows = true;
                    let name = self.frame.names()[col].as_str();
                    if self.is_computed(name) {
                        introduced.push(name);
                    }
                    if start != 0 {
                        for r in &mut rows {
                            *r += start;
                        }
                    }
                }
                CellWrite { col, rows, values }
            })
            .collect();
        self.admit_assignment(&introduced, false, tf.is_some())?;
        let converts_cached_columns = !introduced.is_empty();
        if let Some(tfs) = tf {
            let height = self.frame.height();
            let leaves_forming = height
                .checked_sub(1)
                .is_some_and(|last| !self.may_change_data_row(&writes, last));
            if !leaves_forming {
                let after = height
                    .checked_sub(1)
                    .map(|last| self.preview_data_row_after_in(&writes, last, budget))
                    .transpose()?;
                let staged_tf = self.stage_tf_follow(tfs, after.as_ref(), None, budget)?;
                self.apply_cell_writes(writes, budget)?;
                *tfs = staged_tf;
            } else {
                self.apply_cell_writes(writes, budget)?;
            }
        } else {
            self.apply_cell_writes(writes, budget)?;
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
