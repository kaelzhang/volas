//! Physical mutations on [`LiveFrame`]: row appends, folded appends, column writes,
//! cell writes, data projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::index::RowStride;
use volas_core::{
    CellWrite, Column, DataFrame, MemoryBudget, Result, SliceMode, VolasError,
};

use super::transaction::FrameTransaction;
use super::{LiveConflict, LiveFrame, ServiceError, StaleCause};

impl LiveFrame {
    /// Return a pure tabular view of this frame's data columns only (borrowed when
    /// no computed columns are cached).
    pub fn data_frame_in_budget(&self, budget: &mut MemoryBudget) -> Result<Cow<'_, DataFrame>> {
        if !self.has_computed() {
            return Ok(Cow::Borrowed(&self.frame));
        }
        self.project_data(0, self.height(), budget).map(Cow::Owned)
    }

    fn project_data(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let names = self
            .frame
            .names()
            .iter()
            .filter(|name| !self.is_computed(name));
        self.project_names(names, start, end, budget)
    }

    fn project_names<'a>(
        &self,
        names: impl Iterator<Item = &'a String> + Clone,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let count = names.clone().count();
        let kept = {
            let mut scope = budget.scope();
            let kept = {
                let mut sink = scope.sink("data column selection names");
                let mut kept = sink.vec::<String>(count)?;
                for name in names {
                    kept.try_push(name.clone(), &mut sink)?;
                }
                kept
            };
            scope.commit();
            kept
        };
        let projected = self
            .frame
            .project_in_budget(kept.as_slice(), start, end, budget)?;
        drop(kept);
        Ok(projected)
    }

    /// Slice `[start, end)` of this frame's data columns only as a fresh tabular [`DataFrame`].
    pub fn data_slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        if self.has_computed() {
            self.project_data(start, end, budget)
        } else {
            self.frame
                .slice_rows_in_budget(start, end, SliceMode::ReadOnly, budget)
        }
    }

    /// Gather non-computed columns at arbitrary row `positions`.
    pub fn take_data(
        &self,
        positions: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let input = self.data_frame_in_budget(budget)?;
        let result = input.take_in_budget(positions, budget)?;
        drop(input);
        Ok(result)
    }

    pub fn take_data_stride_in_budget(
        &self,
        stride: RowStride,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let input = self.data_frame_in_budget(budget)?;
        let result = input.take_data_stride_in_budget(stride, budget)?;
        drop(input);
        Ok(result)
    }

    /// Project `names` over rows `[start, end)` as a fresh tabular [`DataFrame`].
    pub fn project(
        &self,
        names: &[String],
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.frame.project_in_budget(names, start, end, budget)
    }

    /// Drop `names` from this live frame, demoting any cached column whose
    /// directive inputs are no longer present in the remaining schema to plain data.
    pub fn drop_columns(&self, names: &[&str], budget: &mut MemoryBudget) -> Result<Self> {
        let leases = {
            let mut scope = budget.scope();
            self.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let width = self.width();
        let mut dropped = {
            let mut scope = budget.scope();
            let dropped = {
                let mut sink = scope.sink("dropped column mask");
                let mut dropped = sink.vec::<bool>(width)?;
                for _ in 0..width {
                    dropped.try_push(false, &mut sink)?;
                }
                dropped
            };
            scope.commit();
            dropped
        };
        for name in names {
            if let Some(position) = self.frame.column_pos(name) {
                dropped.as_mut_slice()[position] = true;
            }
        }
        let keep = self
            .frame
            .names()
            .iter()
            .zip(dropped.as_slice())
            .filter_map(|(name, &drop)| (!drop).then_some(name));
        let next_frame = self.project_names(keep, 0, self.height(), budget)?;
        drop(dropped);

        let (surviving_computed, initial_source) = {
            let mut scope = budget.scope();
            let (surviving_computed, initial_source) = {
                let mut meta_sink = scope.sink("surviving computed metadata");
                let mut surviving_computed =
                    super::ComputedMap::with_capacity_in(self.computed.len(), &mut meta_sink)?;
                for n in next_frame.names() {
                    if let Some(meta) = self.computed.get(n.as_str()) {
                        if crate::exec_resume::history::inputs_present(&meta.directive, &next_frame) {
                            let forked = meta.fork_in(&mut meta_sink)?;
                            surviving_computed.try_insert(
                                Arc::from(n.as_str()),
                                forked,
                                &mut meta_sink,
                            )?;
                        }
                    }
                }
                let initial_source = self.source.fork_in(&mut meta_sink)?;
                (surviving_computed, initial_source)
            };
            scope.commit();
            (surviving_computed, initial_source)
        };

        let mut next = Self {
            forming: None,
            frame: next_frame,
            computed: surviving_computed,
            first_computed: None,
            origin: self.origin,
            stale_by: self.stale_by,
            lead: None,
            source: initial_source,
            window: self.window.clone(),
            serving_leases: super::LedgerLeases::from_one(budget.ledger().ledger_id(), leases),
            column_leases: super::ColumnLeases::default(),
        };
        next.refresh_first_computed();
        if !next.computed.is_empty() {
            next.lead = match &self.lead {
                Some(l) => l.over_in(&next, budget)?,
                None => None,
            };
            next.retrim_lead(budget)?;
        }
        let retained_start = next.retained_start();
        next.source = {
            let mut scope = budget.scope();
            let src = {
                let mut sink = scope.sink("source directory");
                self.source
                    .select_in(retained_start..next.origin + next.frame.height(), &mut sink)?
            };
            scope.commit();
            src
        };
        next.prune_window_declarations();
        Ok(next)
    }

    /// Check that `rows` contains no cached directive column names.
    pub(super) fn check_data_rows(&self, rows: &DataFrame) -> std::result::Result<(), ServiceError> {
        let cached: Vec<String> = rows
            .names()
            .iter()
            .filter(|n| self.is_computed(n))
            .cloned()
            .collect();
        if cached.is_empty() {
            return Ok(());
        }
        let data: Vec<String> = self
            .frame
            .names()
            .iter()
            .filter(|n| !self.is_computed(n))
            .cloned()
            .collect();
        Err(ServiceError::Conflict(
            LiveConflict::AppendIncludesCachedDirectiveColumns { cached, data },
        ))
    }

    fn validate_append_rows(&self, rows: &DataFrame) -> Result<()> {
        if self.has_retained_inputs() {
            for (name, col) in rows.names().iter().zip(rows.columns()) {
                self.check_lead_values(name, col, 0, col.len())?;
            }
        }
        Ok(())
    }

    pub(super) fn check_history_integer(&self, name: &str, value: i64) -> Result<()> {
        if let Some(lead_col) = self.lead.as_ref().and_then(|l| l.column(name)) {
            if lead_col.dtype().is_float() && !volas_core::numeric::in_f64_domain(value) {
                return Err(volas_core::numeric::err_precision_loss(
                    &value,
                    volas_core::numeric::ExactTarget::F64,
                ));
            }
        }
        Ok(())
    }

    /// Append `rows` to the physical frame within `budget`, respecting bounded-window
    /// label retention, advancing source generations, and marking cached columns stale.
    pub(super) fn append_physical_rows(
        &mut self,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.validate_append_rows(rows)?;
        self.append_physical_inner(rows, false, budget)
    }

    /// Append already-folded `rows` (optionally replacing the trailing row).
    pub(super) fn append_physical_folded(
        &mut self,
        rows: &DataFrame,
        replace_last: bool,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        self.validate_append_rows(rows)?;
        self.append_physical_inner(rows, replace_last, budget)
    }

    fn append_physical_inner(
        &mut self,
        rows: &DataFrame,
        force_replace_last: bool,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let ledger_id = budget.ledger().ledger_id();
        let leases = {
            let mut scope = budget.scope();
            self.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let (from, shown) = match self.window() {
            Some(w) => (
                self.frame.height().saturating_sub(w.window_and_margin()),
                self.visible_view().phys_start().as_usize(),
            ),
            None => (0, 0),
        };
        let (admitted_rows, leads, plan) =
            self.frame.plan_append_in_window(rows, from, shown, budget)?;
        let prev_height = self.frame.height();
        let compact = plan.compact_from();
        let added = plan.appended();
        let replaces = plan.replaces() || force_replace_last;
        let last_changed = replaces
            && prev_height > 0
            && self.incoming_last_row_changes(&admitted_rows, usize::from(leads));
        let kept_height = prev_height - compact;
        let new_height = kept_height
            .checked_add(added)
            .ok_or_else(|| VolasError::Overflow("column growth".into()))?;
        super::window::WindowState::admit_origin(
            self.origin + compact,
            new_height,
            self.has_computed(),
        )?;
        let drop_bound_keep = self
            .window()
            .filter(|_| rows.height() != 0)
            .and_then(|w| w.compaction_keep(new_height));

        if compact == 0 && drop_bound_keep.is_none() {
            if replaces && added == 0 && !last_changed && !self.has_computed() {
                self.serving_leases.set(ledger_id, leases);
                return Ok(());
            }
            // Non-compacting append: `prepare_row_append` stages any needed growth
            // before `.land()` mutates in place, keeping existing column storage
            // shared with held views without forcing a copy.
            let prev_end = self.origin + kept_height;
            let next_source = {
                let mut scope = budget.scope();
                let src = {
                    let mut sink = scope.sink("source directory");
                    let mut src = self.source.fork_in(&mut sink)?;
                    src.record_append_in(prev_end, added, last_changed, &mut sink)?;
                    src
                };
                scope.commit();
                src
            };
            let mut prepared_spares: Vec<(Arc<str>, Arc<super::state_buffer::CarriedState>, super::CheckpointBinding)> =
                Vec::new();
            if !(replaces && kept_height > 0) && added == 1 {
                let mut scope = budget.scope();
                {
                    let mut sink = scope.sink("step spare state");
                    for (name, meta) in self.computed.iter() {
                        if meta.spare_state.is_none() {
                            if let (Some(st), Some(b)) = (&meta.state, &meta.state_binding) {
                                if let Ok(forked) = st.fork(&mut sink) {
                                    prepared_spares.push((Arc::clone(name), Arc::new(forked), b.clone()));
                                }
                            }
                        }
                    }
                }
                scope.commit();
            }
            let prepared = self
                .frame
                .prepare_row_append(&admitted_rows, leads, plan, budget)?;
            prepared.land();
            self.source = next_source;
            self.serving_leases.set(ledger_id, leases);
            if self.stale_by != StaleCause::Write
                || self
                    .computed
                    .iter()
                    .all(|(_, meta)| meta.valid_rows >= kept_height)
            {
                self.stale_by = StaleCause::Append;
            }
            if replaces && kept_height > 0 {
                self.invalidate_computed_forming_row(kept_height - 1);
            } else {
                for (name, forked, b) in prepared_spares {
                    if let Some(meta) = self.computed.get_mut(&name) {
                        meta.spare_state = Some(forked);
                        meta.spare_binding = Some(b);
                    }
                }
            }
            self.clear_expired_finite_endpoints();
            self.observe_warmup(budget);
            return Ok(());
        }

        let mut tx = FrameTransaction::begin(self, budget)
            .map_err(|e| match e {
                ServiceError::Core(err) => err,
                other => VolasError::Value(other.to_string()),
            })?;
        let candidate = tx.candidate_mut();
        if compact > 0 {
            candidate.compact_to(kept_height, budget)?;
        }
        candidate
            .frame
            .prepare_row_append(&admitted_rows, leads, plan, budget)?
            .land();
        let prev_end = candidate.origin + kept_height;
        {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("source directory");
                candidate
                    .source
                    .record_append_in(prev_end, added, last_changed, &mut sink)?;
            }
            scope.commit();
        }
        if candidate.stale_by != StaleCause::Write
            || candidate
                .computed
                .iter()
                .all(|(_, meta)| meta.valid_rows >= kept_height)
        {
            candidate.stale_by = StaleCause::Append;
        }
        if replaces && kept_height > 0 {
            candidate.invalidate_computed_forming_row(kept_height - 1);
        } else if added == 1 {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("step spare state");
                for name in candidate.frame.names() {
                    if let Some(meta) = candidate.computed.get_mut(name.as_str()) {
                        if meta.spare_state.is_none() {
                            if let (Some(st), Some(b)) = (&meta.state, &meta.state_binding) {
                                if let Ok(forked) = st.fork(&mut sink) {
                                    meta.spare_state = Some(std::sync::Arc::new(forked));
                                    meta.spare_binding = Some(b.clone());
                                }
                            }
                        }
                    }
                }
            }
            scope.commit();
        }
        candidate.clear_expired_finite_endpoints();
        candidate.observe_warmup(budget);
        if let Some(keep) = drop_bound_keep {
            candidate.compact_to(keep, budget)?;
            candidate.clear_expired_finite_endpoints();
            candidate.observe_warmup(budget);
        }
        let _ = tx.publish();
        drop(leases);
        Ok(())
    }

    fn clear_expired_finite_endpoints(&mut self) {
        if self.window.is_none() {
            return;
        }
        let visible_start = self.visible_view().phys_start().as_usize();
        for name in self.frame.names() {
            if let Some(meta) = self.computed.get_mut(name.as_str()) {
                if !meta.reach.history.recursive()
                    && meta.valid_rows < visible_start.saturating_sub(meta.reach.lookback)
                {
                    meta.clear_endpoints();
                }
            }
        }
    }

    fn incoming_last_row_changes(&self, incoming: &DataFrame, leads: usize) -> bool {
        if incoming.height() == 0 || self.frame.height() == 0 {
            return false;
        }
        let last_row = self.frame.height() - 1;
        let incoming_row = leads.saturating_sub(1).min(incoming.height() - 1);
        for (name, col) in incoming.names().iter().zip(incoming.columns()) {
            let Some(existing) = self.frame.column(name).ok() else {
                continue;
            };
            if existing.is_valid(last_row) != col.is_valid(incoming_row) {
                return true;
            }
            if existing.is_valid(last_row) {
                let same = match (existing.view(), col.view()) {
                    (volas_core::ColumnView::F64(a, _), volas_core::ColumnView::F64(b, _)) => {
                        a.as_slice()[last_row].to_bits() == b.as_slice()[incoming_row].to_bits()
                    }
                    (volas_core::ColumnView::F32(a, _), volas_core::ColumnView::F32(b, _)) => {
                        a.as_slice()[last_row].to_bits() == b.as_slice()[incoming_row].to_bits()
                    }
                    (volas_core::ColumnView::I64(a, _), volas_core::ColumnView::I64(b, _)) => {
                        a.as_slice()[last_row] == b.as_slice()[incoming_row]
                    }
                    (volas_core::ColumnView::I32(a, _), volas_core::ColumnView::I32(b, _)) => {
                        a.as_slice()[last_row] == b.as_slice()[incoming_row]
                    }
                    (volas_core::ColumnView::Bool(a, _), volas_core::ColumnView::Bool(b, _)) => {
                        a.as_slice()[last_row] == b.as_slice()[incoming_row]
                    }
                    (volas_core::ColumnView::Str(a, _), volas_core::ColumnView::Str(b, _)) => {
                        a.get(last_row) == b.get(incoming_row)
                    }
                    (
                        volas_core::ColumnView::Datetime(a, _),
                        volas_core::ColumnView::Datetime(b, _),
                    ) => a.as_slice()[last_row] == b.as_slice()[incoming_row],
                    _ => false,
                };
                if !same {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn stage_data_column(
        &mut self,
        name: &str,
        col: Column,
        protected_rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let col_leases = {
            let mut scope = budget.scope();
            col.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        self.check_lead_values(name, &col, 0, col.len())?;
        let prev_height = self.frame.height();
        let existed = self.frame.has_column(name);
        let was_computed = self.is_computed(name);
        let trimmed_lead = if was_computed {
            if let Some(lead) = &self.lead {
                let want = super::lead::wanted_of(
                    self.computed
                        .iter()
                        .filter(|(k, _)| k.as_ref() != name)
                        .map(|(_, m)| m),
                    self.origin,
                );
                Some(lead.trimmed(want, budget)?)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(pos) = self.frame.column_pos(name) {
            self.frame.replace_column_at(pos, col)?;
        } else {
            super::append_frame_column_leased(&mut self.frame, name, col, budget)?;
        }
        self.column_leases.set(name, col_leases);
        if was_computed {
            self.computed.remove(name);
            self.refresh_first_computed();
            if let Some(next_lead) = trimmed_lead {
                self.lead = next_lead;
            }
        }
        let new_height = self.frame.height();
        if new_height > prev_height || (existed && new_height > protected_rows) {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("source directory");
                if new_height > prev_height {
                    self.source.record_append_in(
                        self.origin + prev_height,
                        new_height - prev_height,
                        false,
                        &mut sink,
                    )?;
                }
                if existed && new_height > protected_rows {
                    self.source.bump_range_in(
                        self.origin + protected_rows..self.origin + new_height,
                        &mut sink,
                    )?;
                }
            }
            scope.commit();
        }
        if existed && new_height > protected_rows {
            self.stale_by = StaleCause::Write;
            self.invalidate_all_computed_from(protected_rows);
        }
        Ok(())
    }

    pub(super) fn may_change_data_row(&self, writes: &[CellWrite], row: usize) -> bool {
        writes.iter().any(|w| {
            self.frame
                .names()
                .get(w.col)
                .is_some_and(|name| !self.is_computed(name))
                && w.rows.contains(&row)
        })
    }

    pub(super) fn apply_cell_writes(
        &mut self,
        writes: &[CellWrite],
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let ledger_id = budget.ledger().ledger_id();
        let leases = {
            let mut scope = budget.scope();
            self.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };

        let mut min_row: Option<usize> = None;
        let mut max_row: usize = 0;
        let mut demoted: Vec<String> = Vec::new();
        for write in writes {
            if write.rows.is_empty() {
                continue;
            }
            if let Some(name) = self.frame.names().get(write.col) {
                if self.is_computed(name) && !demoted.iter().any(|d| d == name) {
                    demoted.push(name.clone());
                }
            }
            for &row in &write.rows {
                min_row = Some(min_row.map_or(row, |m| m.min(row)));
                max_row = max_row.max(row);
            }
        }

        let has_retained = self.has_retained_inputs();
        let staged = self.frame.stage_cell_writes(writes, budget)?;
        // Validate lead and raw-checkpoint compatibility on staged columns before landing.
        if has_retained {
            for write in writes {
                if let Some(name) = staged.frame().names().get(write.col) {
                    let col = &staged.frame().columns()[write.col];
                    super::lead::check_retained_values(
                        self.lead.as_ref(),
                        &self.computed,
                        name,
                        col,
                        0,
                        col.len(),
                    )?;
                }
            }
        }
        let trimmed_lead = if !demoted.is_empty() {
            if let Some(lead) = &self.lead {
                let want = super::lead::wanted_of(
                    self.computed
                        .iter()
                        .filter(|(k, _)| !demoted.iter().any(|d| d == k.as_ref()))
                        .map(|(_, m)| m),
                    self.origin,
                );
                Some(lead.trimmed(want, budget)?)
            } else {
                None
            }
        } else {
            None
        };
        staged.land();

        for name in demoted {
            self.computed.remove(name.as_str());
        }
        if let Some(next_lead) = trimmed_lead {
            self.lead = next_lead;
        }
        if !self.computed.is_empty() {
            self.refresh_first_computed();
            self.prune_window_declarations();
        }
        if let Some(first) = min_row {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("source directory");
                self.source
                    .bump_range_in(self.origin + first..self.origin + max_row + 1, &mut sink)?;
            }
            scope.commit();
            self.stale_by = StaleCause::Write;
            self.invalidate_all_computed_from(first);
        }
        self.serving_leases.set(ledger_id, leases);
        Ok(())
    }
}
