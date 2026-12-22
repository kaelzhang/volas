//! Physical mutations on [`LiveFrame`]: row appends, folded appends, column writes,
//! cell writes, data projections, and column drops.

use std::borrow::Cow;
use std::sync::Arc;

use volas_core::budget::{try_alloc_exact_vec, LeaseBag, MemoryBudget, OwnerDescriptor};
use volas_core::index::RowStride;
use volas_core::{CellWrite, Column, DataFrame, Result, SliceMode, VolasError};

use super::transaction::FrameTransaction;
use super::{LiveConflict, LiveFrame, ServiceError, StaleCause};

type PreparedSpare = (
    Arc<str>,
    Arc<super::state_buffer::CarriedState>,
    super::CheckpointBinding,
);

impl LiveFrame {
    /// Return a pure tabular view of this frame's data columns only (borrowed when
    /// no computed columns are cached).
    pub fn data_frame_in_budget(
        &self,
        budget: &mut MemoryBudget,
    ) -> Result<Cow<'_, DataFrame>> {
        self.data_frame_funded(budget)
    }

    pub(super) fn data_frame_funded(&self, budget: &MemoryBudget) -> Result<Cow<'_, DataFrame>> {
        if !self.has_computed() {
            return Ok(Cow::Borrowed(&self.frame));
        }
        self.project_data(0, self.height(), budget).map(Cow::Owned)
    }

    fn project_data(
        &self,
        start: usize,
        end: usize,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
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
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        let count = names.clone().count();
        let mut res = budget.try_reserve(0, "data column selection names")?;
        let mut kept =
            try_alloc_exact_vec::<String>(count, &mut res, "data column selection names")?;
        for name in names {
            kept.push(name.clone());
        }
        let projected = self.frame.project_funded(&kept, start, end, budget)?;
        drop(kept);
        drop(res);
        Ok(projected)
    }

    /// Slice `[start, end)` of this frame's data columns only as a fresh tabular [`DataFrame`].
    pub fn data_slice_in_budget(
        &self,
        start: usize,
        end: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.data_slice_funded(start, end, budget)
    }

    pub(super) fn data_slice_funded(
        &self,
        start: usize,
        end: usize,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        if self.has_computed() {
            self.project_data(start, end, budget)
        } else {
            self.frame
                .slice_rows_funded(start, end, SliceMode::ReadOnly, budget)
        }
    }

    /// Gather non-computed columns at arbitrary row `positions`.
    pub fn take_data(
        &self,
        positions: &[usize],
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.take_data_funded(positions, budget)
    }

    pub(super) fn take_data_funded(
        &self,
        positions: &[usize],
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        let input = self.data_frame_funded(budget)?;
        let result = input.take_funded(positions, budget)?;
        drop(input);
        Ok(result)
    }

    pub fn take_data_stride_in_budget(
        &self,
        stride: RowStride,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.take_data_stride_funded(stride, budget)
    }

    pub(super) fn take_data_stride_funded(
        &self,
        stride: RowStride,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        let input = self.data_frame_funded(budget)?;
        let result = input.take_data_stride_funded(stride, budget)?;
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
        self.project_funded(names, start, end, budget)
    }

    pub(super) fn project_funded(
        &self,
        names: &[String],
        start: usize,
        end: usize,
        budget: &MemoryBudget,
    ) -> Result<DataFrame> {
        self.frame.project_funded(names, start, end, budget)
    }

    /// Drop `names` from this live frame, demoting any cached column whose
    /// directive inputs are no longer present in the remaining schema to plain data.
    pub fn drop_columns(&self, names: &[&str], budget: &mut MemoryBudget) -> Result<Self> {
        self.drop_columns_funded(names, budget)
    }

    pub(super) fn drop_columns_funded(
        &self,
        names: &[&str],
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let _pre_leases = self.admit_on(budget, "drop columns source")?;
        let width = self.width();
        let mut mask_res = budget.try_reserve(0, "dropped column mask")?;
        let mut dropped = try_alloc_exact_vec::<bool>(width, &mut mask_res, "dropped column mask")?;
        dropped.resize(width, false);
        for name in names {
            if let Some(position) = self.frame.column_pos(name) {
                dropped[position] = true;
            }
        }
        let keep = self
            .frame
            .names()
            .iter()
            .zip(&dropped)
            .filter_map(|(name, &drop)| (!drop).then_some(name));
        let next_frame = self.project_names(keep, 0, self.height(), budget)?;
        drop(dropped);
        drop(mask_res);

        let mut meta_res = budget.try_reserve(0, "surviving computed metadata")?;
        let mut surviving_computed =
            super::ComputedMap::with_capacity_in(self.computed.len(), budget)?;
        for n in next_frame.names() {
            if let Some(meta) = self.computed.get(n.as_str()) {
                if crate::exec_resume::history::inputs_present(&meta.directive, &next_frame) {
                    let forked = meta.fork_in(&mut meta_res)?;
                    surviving_computed.try_insert(Arc::from(n.as_str()), forked, budget)?;
                }
            }
        }
        let initial_source = self.source.fork_in(&mut meta_res)?;
        drop(meta_res);

        let mut next = Self {
            forming: None,
            frame: next_frame,
            computed: surviving_computed,
            origin: self.origin,
            stale_by: self.stale_by,
            lead: None,
            source: initial_source,
            window: self
                .window
                .as_ref()
                .map(|w| volas_core::budget::try_box(w.as_ref().clone(), "window state"))
                .transpose()?,
            serving_leases: super::LedgerLeases::default(),
            column_leases: super::ColumnLeases::default(),
        };
        if !next.computed.is_empty() {
            next.lead = match &self.lead {
                Some(l) => l.over_in(&next, budget)?,
                None => None,
            };
            next.retrim_lead(budget)?;
        }
        let retained_start = next.retained_start();
        let mut src_res = budget.try_reserve(0, "source directory")?;
        next.source = self
            .source
            .select_in(retained_start..next.origin + next.frame.height(), &mut src_res)?;
        drop(src_res);
        next.prune_window_declarations_in(budget)?;
        let next_leases = next.admit_on(budget, "drop columns result")?;
        next.serving_leases.set(budget.ledger_id(), next_leases)?;
        drop(_pre_leases);
        Ok(next)
    }

    /// Check that `rows` contains no cached directive column names.
    pub(super) fn check_data_rows(&self, rows: &DataFrame) -> std::result::Result<(), ServiceError> {
        if !self.has_computed() || !rows.names().iter().any(|n| self.is_computed(n)) {
            return Ok(());
        }
        let cached: Vec<String> = rows
            .names()
            .iter()
            .filter(|n| self.is_computed(n))
            .cloned()
            .collect();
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
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.validate_append_rows(rows)?;
        self.append_physical_inner(rows, None, budget)
    }

    /// Append already-folded `rows` (optionally replacing the trailing row).
    pub(super) fn append_physical_folded(
        &mut self,
        rows: &DataFrame,
        replace_last: bool,
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.validate_append_rows(rows)?;
        self.append_physical_inner(rows, Some(replace_last), budget)
    }

    fn append_physical_inner(
        &mut self,
        rows: &DataFrame,
        expected_replace_last: Option<bool>,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let ledger_id = budget.ledger_id();
        let mut pre_frame_owners: Option<Vec<OwnerDescriptor>> = None;
        let pre_leases = if self.serving_leases.is_empty() && self.column_leases.is_empty() {
            super::with_owner_scratch(|owners| {
                self.frame.collect_owners(owners)?;
                let frame_count = owners.len();
                self.collect_non_frame_owners(owners)?;
                let leases =
                    LeaseBag::admit_owners(owners.iter().copied(), budget, "append target")?;
                if !leases.is_empty() {
                    let mut saved = Vec::new();
                    saved
                        .try_reserve_exact(frame_count)
                        .map_err(|_| VolasError::allocator_failure(frame_count, "append target"))?;
                    saved.extend_from_slice(&owners[..frame_count]);
                    pre_frame_owners = Some(saved);
                }
                Ok::<LeaseBag, VolasError>(leases)
            })?
        } else {
            let mut pre_owners = Vec::new();
            self.frame.collect_owners(&mut pre_owners)?;
            let pre_frame_owner_count = pre_owners.len();
            self.collect_non_frame_owners(&mut pre_owners)?;
            let leases =
                LeaseBag::admit_owners(pre_owners.iter().copied(), budget, "append target")?;
            pre_owners.truncate(pre_frame_owner_count);
            pre_frame_owners = Some(pre_owners);
            leases
        };
        let (from, shown) = match self.window() {
            Some(w) => (
                self.frame.height().saturating_sub(w.window_and_margin()),
                self.visible_view().phys_start().as_usize(),
            ),
            None => (0, 0),
        };
        let (admitted_rows, leads) =
            self.frame
                .admit_append_rows_funded(rows, from, shown, budget)?;
        let plan = self
            .frame
            .index()
            .admit_input(admitted_rows.index())?
            .row_plan(from, shown)?;
        if let Some(replace_last) = expected_replace_last {
            if rows.height() > 0 && plan.replaces() != replace_last {
                return Err(VolasError::Index(
                    "folded append does not match the forming row label and replacement mode"
                        .into(),
                ));
            }
        }
        let prev_height = self.frame.height();
        let compact = plan.compact_from();
        let added = plan.appended();
        let replaces = plan.replaces();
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
                self.serving_leases.set(ledger_id, pre_leases)?;
                return Ok(());
            }
            // Non-compacting append: `prepare_row_append_funded` stages any needed growth
            // before `.land()` mutates in place, keeping existing column storage
            // shared with held views without forcing a copy.
            let prev_end = self.origin + kept_height;
            let source_in_place = self
                .source
                .can_record_append_in_place(prev_end, added, last_changed);
            let next_source = if source_in_place {
                None
            } else {
                let mut src_res = budget.try_reserve(0, "source directory")?;
                let mut next = self.source.fork_in(&mut src_res)?;
                next.record_append_in(prev_end, added, last_changed, &mut src_res)?;
                drop(src_res);
                Some(next)
            };

            let inv_row = (replaces && kept_height > 0).then(|| kept_height - 1);
            let prepared_spares = if inv_row.is_none() && added == 1 {
                self.prepare_step_spares(budget)?
            } else {
                Vec::new()
            };
            let post_visible_start = self
                .window
                .as_ref()
                .map(|w| (kept_height + added).saturating_sub(w.window()));
            let any_finite_expires = post_visible_start.is_some()
                && self.computed.iter().any(|(_, meta)| {
                    meta.plan_invalidation(None, self.origin, post_visible_start)
                        .clears_existing_endpoints(meta)
                });
            let prepared = self
                .frame
                .prepare_row_append_funded(&admitted_rows, leads, plan, budget)?;
            // Fast path: when every existing owner already belongs to `ledger_id` (`pre_leases`
            // is empty) and no foreign serving or column leases exist on `self`, every newly
            // staged buffer is funded on `budget` (`ledger_id`) as well, so post-land leases are
            // guaranteed empty and no foreign lease pruning is required.
            if pre_leases.is_empty()
                && self.serving_leases.is_empty()
                && self.column_leases.is_empty()
            {
                prepared.land();
                if let Some(next_source) = next_source {
                    self.source = next_source;
                } else {
                    let ok = self
                        .source
                        .try_record_append_in_place(prev_end, added, last_changed);
                    debug_assert!(ok);
                }
            } else {
                let mut post_owners = Vec::new();
                prepared.collect_post_land_owners(&mut post_owners)?;
                let steady_state_owners = source_in_place
                    && prepared_spares.is_empty()
                    && inv_row.is_none()
                    && !any_finite_expires
                    && pre_frame_owners
                        .as_deref()
                        .is_some_and(|pre| post_owners.as_slice() == pre);
                if steady_state_owners {
                    let next_serving_leases =
                        self.serving_leases.prepared_set(ledger_id, pre_leases)?;
                    prepared.land();
                    let ok = self
                        .source
                        .try_record_append_in_place(prev_end, added, last_changed);
                    debug_assert!(ok);
                    self.serving_leases = next_serving_leases;
                } else {
                    match &next_source {
                        Some(source) => source.collect_owners(&mut post_owners)?,
                        None => self.source.collect_owners(&mut post_owners)?,
                    }
                    if let Some(lead) = &self.lead {
                        lead.collect_owners(&mut post_owners)?;
                    }
                    if let Some(window) = &self.window {
                        window.collect_owners(&mut post_owners)?;
                    }
                    if let Some(forming) = &self.forming {
                        forming.collect_owners(&mut post_owners)?;
                    }
                    for (_, meta) in self.computed.iter() {
                        meta.collect_surviving_owners(
                            inv_row,
                            self.origin,
                            post_visible_start,
                            &mut post_owners,
                        )?;
                    }
                    for (name, forked, binding) in &prepared_spares {
                        let keeps_spare = self.computed.get(name.as_ref()).is_some_and(|meta| {
                            meta.plan_invalidation(inv_row, self.origin, post_visible_start)
                                .keeps_added_spare()
                        });
                        if keeps_spare {
                            forked.collect_owners(&mut post_owners)?;
                            binding.collect_owners(&mut post_owners)?;
                        }
                    }
                    let post_leases = LeaseBag::admit_owners(
                        post_owners.iter().copied(),
                        budget,
                        "append result",
                    )?;
                    let next_serving_leases = self.serving_leases.prepared_replace_surviving(
                        ledger_id,
                        post_leases,
                        &post_owners,
                    )?;
                    let next_col_leases = self
                        .column_leases
                        .retain_surviving(Some(ledger_id), &post_owners)?;
                    prepared.land();
                    if let Some(next_source) = next_source {
                        self.source = next_source;
                    } else {
                        let ok = self
                            .source
                            .try_record_append_in_place(prev_end, added, last_changed);
                        debug_assert!(ok);
                    }
                    self.serving_leases = next_serving_leases;
                    self.column_leases = next_col_leases;
                    drop(pre_leases);
                }
            }
            self.mark_stale_from_append(kept_height);
            self.install_step_spares(prepared_spares);
            self.apply_computed_invalidation(inv_row, post_visible_start);
            self.observe_warmup(budget);
            return Ok(());
        }

        let mut tx = FrameTransaction::begin(self, budget).map_err(|e| match e {
            ServiceError::Core(err) => err,
            other => VolasError::Value(other.to_string()),
        })?;
        let candidate = tx.candidate_mut();
        if compact > 0 {
            candidate.compact_to_in(kept_height, budget)?;
        }
        candidate
            .frame
            .prepare_row_append_funded(&admitted_rows, leads, plan, budget)?
            .land();
        let prev_end = candidate.origin + kept_height;
        {
            let mut src_res = budget.try_reserve(0, "source directory")?;
            candidate
                .source
                .record_append_in(prev_end, added, last_changed, &mut src_res)?;
            drop(src_res);
        }
        candidate.mark_stale_from_append(kept_height);
        let inv_row = (replaces && kept_height > 0).then(|| kept_height - 1);
        if inv_row.is_none() && added == 1 {
            let spares = candidate.prepare_step_spares(budget)?;
            candidate.install_step_spares(spares);
        }
        let post_visible_start = candidate
            .window
            .is_some()
            .then(|| candidate.visible_view().phys_start().as_usize());
        candidate.apply_computed_invalidation(inv_row, post_visible_start);
        candidate.observe_warmup(budget);
        if let Some(keep) = drop_bound_keep {
            candidate.compact_to_in(keep, budget)?;
            candidate.clear_expired_finite_endpoints();
            candidate.observe_warmup(budget);
        }
        let _ = tx.publish_in(budget).map_err(|e| match e {
            ServiceError::Core(err) => err,
            other => VolasError::Value(other.to_string()),
        })?;
        drop(pre_leases);
        Ok(())
    }

    fn mark_stale_from_append(&mut self, kept_height: usize) {
        if self.stale_by != StaleCause::Write
            || self
                .computed
                .iter()
                .all(|(_, meta)| meta.valid_rows >= kept_height)
        {
            self.stale_by = StaleCause::Append;
        }
    }

    fn prepare_step_spares(&self, budget: &MemoryBudget) -> Result<Vec<PreparedSpare>> {
        let needs_spare = self.computed.iter().any(|(_, meta)| {
            meta.spare_state.is_none() && meta.state.is_some() && meta.state_binding.is_some()
        });
        if !needs_spare {
            return Ok(Vec::new());
        }
        let mut prepared = Vec::new();
        let mut spare_res = budget.try_reserve(0, "step spare state")?;
        for (name, meta) in self.computed.iter() {
            if meta.spare_state.is_none() {
                if let (Some(st), Some(b)) = (&meta.state, &meta.state_binding) {
                    if let Ok(forked) = st.fork(&mut spare_res) {
                        prepared.push((Arc::clone(name), Arc::new(forked), b.clone()));
                    }
                }
            }
        }
        drop(spare_res);
        Ok(prepared)
    }

    fn install_step_spares(&mut self, spares: Vec<PreparedSpare>) {
        for (name, forked, binding) in spares {
            if let Some(meta) = self.computed.get_mut(name.as_ref()) {
                meta.spare_state = Some(forked);
                meta.spare_binding = Some(binding);
            }
        }
    }

    fn incoming_last_row_changes(&self, incoming: &DataFrame, leads: usize) -> bool {
        if incoming.height() == 0 || self.frame.height() == 0 {
            return false;
        }
        let last_row = self.frame.height() - 1;
        let incoming_row = leads.saturating_sub(1).min(incoming.height() - 1);
        for (name, existing) in self.frame.names().iter().zip(self.frame.columns()) {
            if self.is_computed(name) {
                continue;
            }
            let Ok(col) = incoming.column(name) else {
                if existing.is_valid(last_row) {
                    return true;
                }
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
        incoming
            .names()
            .iter()
            .any(|name| !self.frame.has_column(name))
    }

    pub(super) fn stage_data_column(
        &mut self,
        name: &str,
        col: Column,
        protected_rows: usize,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let col_leases = super::with_owner_scratch(|owners| {
            col.collect_owners(owners)?;
            LeaseBag::admit_owners(owners.iter().copied(), budget, "assigned column")
        })?;
        self.check_lead_values(name, &col, 0, col.len())?;
        let prev_height = self.frame.height();
        let existed = self.frame.has_column(name);
        let was_computed = self.is_computed(name);
        let dtype_changed = self
            .frame
            .column(name)
            .ok()
            .is_some_and(|c| c.dtype() != col.dtype());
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
        self.frame.set_column_funded(name, col, budget)?;
        self.column_leases.set(name, col_leases);
        if was_computed {
            self.computed.remove(name);
            if let Some(next_lead) = trimmed_lead {
                self.lead = next_lead;
            }
        }
        let new_height = self.frame.height();
        if new_height > prev_height || (existed && new_height > protected_rows) {
            let mut src_res = budget.try_reserve(0, "source directory")?;
            if new_height > prev_height {
                self.source.record_append_in(
                    self.origin + prev_height,
                    new_height - prev_height,
                    false,
                    &mut src_res,
                )?;
            }
            if existed && new_height > protected_rows {
                self.source.bump_range_in(
                    self.origin + protected_rows..self.origin + new_height,
                    &mut src_res,
                )?;
            }
            drop(src_res);
        }
        if existed && new_height > protected_rows {
            self.stale_by = StaleCause::Write;
            self.invalidate_all_computed_from(protected_rows);
        }
        if dtype_changed {
            for cname in self.frame.names() {
                if let Some(meta) = self.computed.get_mut(cname.as_str()) {
                    meta.clear_endpoints();
                }
            }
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

    /// Apply physical cell writes in place on a [`FrameTransaction`] candidate without
    /// acquiring/reconciling leases or pruning window declarations (both handled once by
    /// the enclosing transaction).
    pub(super) fn apply_cell_writes_uncommitted(
        &mut self,
        writes: &[CellWrite],
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.apply_cell_writes_core(writes, false, budget)
    }

    /// Apply physical cell writes directly to `self` with atomic pre-admission, window
    /// declaration pruning, and single-pass lease reconciliation.
    pub(super) fn apply_cell_writes(
        &mut self,
        writes: &[CellWrite],
        budget: &MemoryBudget,
    ) -> Result<()> {
        self.apply_cell_writes_core(writes, true, budget)
    }

    fn apply_cell_writes_core(
        &mut self,
        writes: &[CellWrite],
        reconcile_leases: bool,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let ledger_id = budget.ledger_id();
        let pre_leases = if reconcile_leases {
            Some(self.admit_on(budget, "write_cells target")?)
        } else {
            None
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
        let staged = self.frame.stage_cell_writes_funded(writes, budget)?;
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
        let next_window = if reconcile_leases {
            if let Some(window) = &self.window {
                let needs_prune = window.declared().iter().any(|name| {
                    !self.computed.contains_key(name.as_str())
                        || demoted.iter().any(|d| d == name)
                });
                if needs_prune {
                    let mut w = window.as_ref().clone();
                    w.retain_declared_in(
                        |name| {
                            self.computed.contains_key(name)
                                && !demoted.iter().any(|d| d.as_str() == name)
                        },
                        budget,
                    )?;
                    Some(volas_core::budget::try_box(w, "window state")?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let next_source = if let Some(first) = min_row {
            let mut src_res = budget.try_reserve(0, "source directory")?;
            let next = self.source.bumped_range_in(
                self.origin + first..self.origin + max_row + 1,
                &mut src_res,
            )?;
            drop(src_res);
            Some(next)
        } else {
            None
        };
        let staged_leases = if reconcile_leases {
            let mut post_owners = Vec::new();
            staged.collect_post_land_owners(&mut post_owners)?;
            match &next_source {
                Some(source) => source.collect_owners(&mut post_owners)?,
                None => self.source.collect_owners(&mut post_owners)?,
            }
            match &trimmed_lead {
                Some(Some(lead)) => lead.collect_owners(&mut post_owners)?,
                Some(None) => {}
                None => {
                    if let Some(lead) = &self.lead {
                        lead.collect_owners(&mut post_owners)?;
                    }
                }
            }
            match &next_window {
                Some(window) => window.collect_owners(&mut post_owners)?,
                None => {
                    if let Some(window) = &self.window {
                        window.collect_owners(&mut post_owners)?;
                    }
                }
            }
            if let Some(forming) = &self.forming {
                forming.collect_owners(&mut post_owners)?;
            }
            for (col_name, meta) in self.computed.iter() {
                if !demoted.iter().any(|d| d == col_name.as_ref()) {
                    meta.collect_surviving_owners(min_row, self.origin, None, &mut post_owners)?;
                }
            }
            let post_leases = LeaseBag::admit_owners(
                post_owners.iter().copied(),
                budget,
                "write_cells result",
            )?;
            let next_serving_leases = self.serving_leases.prepared_replace_surviving(
                ledger_id,
                post_leases,
                &post_owners,
            )?;
            let next_col_leases = self
                .column_leases
                .retain_surviving(Some(ledger_id), &post_owners)?;
            Some((next_serving_leases, next_col_leases))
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
        if let Some(window) = next_window {
            self.window = Some(window);
        }
        if let Some(next_source) = next_source {
            self.source = next_source;
        }
        if let Some(first) = min_row {
            self.stale_by = StaleCause::Write;
            self.invalidate_all_computed_from(first);
        }
        if let Some((next_serving_leases, next_col_leases)) = staged_leases {
            self.serving_leases = next_serving_leases;
            self.column_leases = next_col_leases;
        }
        drop(pre_leases);
        Ok(())
    }
}
