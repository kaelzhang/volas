//! Physical mutations on [`LiveFrame`]: row appends, folded appends, column writes,
//! cell writes, data projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::index::RowStride;
use volas_core::{
    CellWrite, Column, DataFrame, MemoryBudget, Result, SeededHashMap, SliceMode, VolasError,
};

use super::transaction::FrameTransaction;
use super::{ComputedMeta, LiveConflict, LiveFrame, ServiceError, StaleCause};

impl LiveFrame {
    /// Return a pure tabular view of this frame's data columns only (borrowed when
    /// no computed columns are cached).
    pub fn data_frame_in(&self, budget: &mut MemoryBudget) -> Result<Cow<'_, DataFrame>> {
        if !self.has_computed() {
            return Ok(Cow::Borrowed(&self.frame));
        }
        self.project_data_in(0, self.height(), budget).map(Cow::Owned)
    }

    fn project_data_in(&self, start: usize, end: usize, budget: &mut MemoryBudget) -> Result<DataFrame> {
        let names = self
            .frame
            .names()
            .iter()
            .filter(|name| !self.is_computed(name));
        self.project_names_in(names, start, end, budget)
    }

    fn project_names_in<'a>(
        &self,
        names: impl Iterator<Item = &'a String> + Clone,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let count = names.clone().count();
        let mut scope = budget.scope();
        let workspace = scope.workspace("data column selection names");
        let mut kept = workspace.vec::<String>(count)?;
        for name in names {
            kept.try_push(name.clone(), &workspace)?;
        }
        let projected = self
            .frame
            .project_in_budget(kept.as_slice(), start, end, &mut scope)?;
        drop(kept);
        scope.commit();
        Ok(projected)
    }

    /// Slice `[start, end)` of this frame's data columns only as a fresh tabular [`DataFrame`].
    #[doc(hidden)]
    pub fn data_slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        if self.has_computed() {
            self.project_data_in(start, end, budget)
        } else {
            self.frame
                .slice_rows_in_budget(start, end, SliceMode::ReadOnly, budget)
        }
    }

    /// Gather non-computed columns at arbitrary row `positions`.
    #[doc(hidden)]
    pub fn take_data_in_budget(
        &self,
        positions: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let input = self.data_frame_in(&mut scope)?;
        let result = input.take_in_budget(positions, &mut scope)?;
        drop(input);
        scope.commit();
        Ok(result)
    }

    #[doc(hidden)]
    pub fn take_data_stride_in_budget(
        &self,
        stride: RowStride,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        let mut scope = budget.scope();
        let input = self.data_frame_in(&mut scope)?;
        let result = input.take_data_stride_in_budget(stride, &mut scope)?;
        drop(input);
        scope.commit();
        Ok(result)
    }

    /// Project `names` over rows `[start, end)` as a fresh tabular [`DataFrame`].
    #[doc(hidden)]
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
    #[doc(hidden)]
    pub fn drop_columns(&self, names: &[&str], budget: &mut MemoryBudget) -> Result<Self> {
        let mut scope = budget.scope();
        self.admit_storage_in(&mut scope)?;
        let width = self.width();
        let workspace = scope.workspace("dropped column mask");
        let mut dropped = workspace.vec::<bool>(width)?;
        for _ in 0..width {
            dropped.try_push(false, &workspace)?;
        }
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
        let next_frame = self.project_names_in(keep, 0, self.height(), &mut scope)?;
        drop(dropped);

        let mut surviving_computed: SeededHashMap<Arc<str>, ComputedMeta> = SeededHashMap::default();
        let meta_ws = scope.workspace("surviving computed metadata");
        for n in next_frame.names() {
            if let Some((key, meta)) = self.computed.get_key_value(n.as_str()) {
                if crate::exec_resume::history::inputs_present(&meta.directive, &next_frame) {
                    surviving_computed.insert(Arc::clone(key), meta.fork_in(&meta_ws)?);
                }
            }
        }

        let mut next = Self {
            forming: None,
            frame: next_frame,
            computed: surviving_computed,
            first_computed: None,
            origin: self.origin,
            stale_by: self.stale_by,
            lead: None,
            source: self.source.fork(),
            window: self.window.clone(),
        };
        next.refresh_first_computed();
        if !next.computed.is_empty() {
            next.lead = self.lead.as_ref().and_then(|l| l.over(&next));
            next.retrim_lead(&mut scope)?;
        }
        let retained_start = next.retained_start();
        next.source = self
            .source
            .select(retained_start..next.origin + next.frame.height());
        next.prune_window_declarations();
        scope.commit();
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
        let mut scope = budget.scope();
        self.admit_storage_in(&mut scope)?;
        let mut convert_bytes = 0u128;
        for (name, col) in rows.names().iter().zip(rows.columns()) {
            if let Ok(target) = self.frame.column(name) {
                if col.dtype() != target.dtype() {
                    convert_bytes = convert_bytes.saturating_add(
                        volas_core::na_storage_bytes(target.dtype(), rows.height()),
                    );
                }
            }
        }
        if convert_bytes > 0 {
            scope.check_transient(rows.height(), convert_bytes, "converted row columns")?;
        }
        let (from, shown) = match self.window() {
            Some(w) => (
                self.frame.height().saturating_sub(w.window_and_margin()),
                self.logical_range().0,
            ),
            None => (0, 0),
        };
        let (admitted_rows, leads, plan) =
            self.frame.plan_append_in_window(rows, from, shown, &mut scope)?;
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
                scope.commit();
                return Ok(());
            }
            // Non-compacting append: `prepare_row_append` stages any needed growth
            // before `.land()` mutates in place, keeping existing column storage
            // shared with held views without forcing a copy.
            let prev_end = self.origin + kept_height;
            let mut next_source = self.source.clone();
            next_source.record_append(prev_end, added, last_changed)?;
            let mut prepared_spares: Vec<(Arc<str>, Arc<super::state_buffer::CarriedState>, super::CheckpointBinding)> =
                Vec::new();
            if !(replaces && kept_height > 0) && added == 1 {
                let ws = scope.workspace("step spare state");
                for (name, meta) in &self.computed {
                    if meta.spare_state.is_none() {
                        if let (Some(st), Some(b)) = (&meta.state, &meta.state_binding) {
                            if let Ok(forked) = st.fork(&ws) {
                                prepared_spares.push((Arc::clone(name), Arc::new(forked), b.clone()));
                            }
                        }
                    }
                }
            }
            let prepared = self
                .frame
                .prepare_row_append(&admitted_rows, leads, plan, &mut scope)?;
            prepared.land();
            self.source = next_source;
            if self.stale_by != StaleCause::Write
                || self
                    .computed
                    .values()
                    .all(|meta| meta.valid_rows >= kept_height)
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
            self.observe_warmup(&mut scope);
            scope.commit();
            return Ok(());
        }

        let mut tx = FrameTransaction::begin(self, &mut scope)
            .map_err(|e| match e {
                ServiceError::Core(err) => err,
                other => VolasError::Value(other.to_string()),
            })?;
        let candidate = tx.candidate_mut();
        if compact > 0 {
            candidate.compact_to(kept_height, &mut scope)?;
        }
        candidate
            .frame
            .prepare_row_append(&admitted_rows, leads, plan, &mut scope)?
            .land();
        let prev_end = candidate.origin + kept_height;
        candidate.source.record_append(prev_end, added, last_changed)?;
        if candidate.stale_by != StaleCause::Write
            || candidate
                .computed
                .values()
                .all(|meta| meta.valid_rows >= kept_height)
        {
            candidate.stale_by = StaleCause::Append;
        }
        if replaces && kept_height > 0 {
            candidate.invalidate_computed_forming_row(kept_height - 1);
        } else if added == 1 {
            let ws = scope.workspace("step spare state");
            for meta in candidate.computed.values_mut() {
                if meta.spare_state.is_none() {
                    if let (Some(st), Some(b)) = (&meta.state, &meta.state_binding) {
                        if let Ok(forked) = st.fork(&ws) {
                            meta.spare_state = Some(std::sync::Arc::new(forked));
                            meta.spare_binding = Some(b.clone());
                        }
                    }
                }
            }
        }
        candidate.clear_expired_finite_endpoints();
        candidate.observe_warmup(&mut scope);
        if let Some(keep) = drop_bound_keep {
            candidate.compact_to(keep, &mut scope)?;
            candidate.clear_expired_finite_endpoints();
            candidate.observe_warmup(&mut scope);
        }
        let _ = tx.publish();
        scope.commit();
        Ok(())
    }

    fn clear_expired_finite_endpoints(&mut self) {
        if self.window.is_none() {
            return;
        }
        let visible_start = self.logical_range().0;
        for meta in self.computed.values_mut() {
            if !meta.reach.history.recursive()
                && meta.valid_rows < visible_start.saturating_sub(meta.reach.lookback)
            {
                meta.clear_endpoints();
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

    pub(super) fn stage_data_column_in(
        &mut self,
        name: &str,
        col: Column,
        protected_rows: usize,
        budget: &mut MemoryBudget,
    ) -> Result<()> {
        let mut scope = budget.scope();
        col.admit_storage_in(&mut scope)?;
        self.check_lead_values(name, &col, 0, col.len())?;
        let prev_height = self.frame.height();
        let existed = self.frame.has_column(name);
        let was_computed = self.is_computed(name);
        if was_computed {
            self.computed.remove(name);
            self.refresh_first_computed();
            self.retrim_lead(&mut scope)?;
        }
        if let Some(pos) = self.frame.column_pos(name) {
            self.frame.replace_column_at(pos, col)?;
        } else {
            self.frame.set_column_in_budget(name, col, &mut scope)?;
        }
        let new_height = self.frame.height();
        if new_height > prev_height {
            self.source.record_append(
                self.origin + prev_height,
                new_height - prev_height,
                false,
            )?;
        }
        if existed && new_height > protected_rows {
            self.source
                .bump_range(self.origin + protected_rows..self.origin + new_height)?;
            self.stale_by = StaleCause::Write;
            self.invalidate_all_computed_from(protected_rows);
        }
        scope.commit();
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
        let mut scope = budget.scope();
        self.admit_storage_in(&mut scope)?;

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
        let staged = self.frame.stage_cell_writes(writes, &mut scope)?;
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
                Some(lead.trimmed(want, &mut scope)?)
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
            self.source
                .bump_range(self.origin + first..self.origin + max_row + 1)?;
            self.stale_by = StaleCause::Write;
            self.invalidate_all_computed_from(first);
        }
        scope.commit();
        Ok(())
    }
}
