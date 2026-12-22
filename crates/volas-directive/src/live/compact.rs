//! Bounded-window compaction, warm-up observation, and slice-with-history retention.

use std::sync::Arc;

use volas_core::budget::{try_box, LeaseBag, MemoryBudget};
use volas_core::{Result, SliceMode};

use crate::operands::Frame;
use crate::replay::ReplayHistory;

use super::{ComputedMeta, LiveFrame};

impl LiveFrame {
    /// Compact the head of this frame down to the last `keep` rows, staging every
    /// carried-state column's checkpoint at the new head atomically before dropping rows.
    /// On any error, `self` and `budget` are unchanged.
    pub fn compact_to(&mut self, keep: usize, budget: &mut MemoryBudget) -> Result<()> {
        self.compact_to_in(keep, budget)
    }

    pub(super) fn compact_to_in(&mut self, keep: usize, budget: &MemoryBudget) -> Result<()> {
        let height = self.frame.height();
        if keep >= height {
            return Ok(());
        }
        let start = height - keep;
        let ledger_id = budget.ledger_id();
        let _pre_leases = self.admit_on(budget, "compact source")?;
        let mut next = self.slice_rows_core(start, height, SliceMode::LiveAppend, budget)?;
        let mut surviving_owners = Vec::new();
        next.collect_owners(&mut surviving_owners)?;
        if let Some(forming) = &self.forming {
            forming.collect_owners(&mut surviving_owners)?;
        }
        let post_leases = LeaseBag::admit_owners(
            surviving_owners.iter().copied(),
            budget,
            "compact result",
        )?;
        next.serving_leases.merge_surviving_from(
            &self.serving_leases,
            Some(ledger_id),
            &surviving_owners,
        )?;
        next.serving_leases.set(ledger_id, post_leases)?;
        next.column_leases = self
            .column_leases
            .retain_surviving(Some(ledger_id), &surviving_owners)?;
        next.forming = self.forming.take();
        *self = next;
        Ok(())
    }

    /// Observe warm-up checkpoints when a bounded frame is approaching compaction.
    pub(super) fn observe_warmup(&mut self, budget: &MemoryBudget) {
        if self.window.is_none() {
            return;
        }
        let height = self.frame.height();
        let cold_names: Vec<Arc<str>> = self
            .computed
            .iter()
            .filter(|(_, meta)| {
                meta.first_present.is_none()
                    && meta.valid_rows < height
                    && (meta.lost.is_none() || meta.reach.history != crate::spec::History::Recursive)
            })
            .map(|(name, _)| Arc::clone(name))
            .collect();
        for name in cold_names {
            if let Err(err) = self.refresh_cached_funded(Some(name.as_ref()), budget) {
                let recoverable = matches!(
                    &err,
                    super::ServiceError::Core(e)
                        if crate::frame_runtime::error_allows_retained_restart(e)
                );
                if recoverable && height > 1 {
                    let probe = self
                        .computed
                        .get(name.as_ref())
                        .filter(|m| m.first_present.is_none() && !m.reach.history.recursive())
                        .map(|m| (Arc::clone(&m.directive), m.options));
                    if let Some((directive, options)) = probe {
                        let mut lo = 0usize;
                        let mut hi = height;
                        let mut best: Option<volas_core::Column> = None;
                        while lo + 1 < hi {
                            let mid = lo + (hi - lo) / 2;
                            let ok = self
                                .frame
                                .slice_rows_funded(0, mid, SliceMode::ReadOnly, budget)
                                .map_err(super::ServiceError::from)
                                .and_then(|sliced| {
                                    let view = Frame::new(&sliced)
                                        .with_origin(self.origin)
                                        .with_options(options);
                                    crate::exec::execute_frame_in(view, &directive, budget)
                                });
                            match ok {
                                Ok(col) => {
                                    lo = mid;
                                    best = Some(col);
                                }
                                Err(_) => hi = mid,
                            }
                        }
                        if let Some(col) = best {
                            if let Some(meta) = self.computed.get_mut(name.as_ref()) {
                                meta.note_written(&col, self.origin, 0, col.len());
                            }
                        }
                    }
                }
            }
        }
    }

    fn preflight_slice_and_lead(
        &self,
        start: usize,
        end: usize,
        mode: SliceMode,
        budget: &MemoryBudget,
    ) -> Result<()> {
        let height = self.frame.height();
        let start = start.min(height);
        let end = end.min(height).max(start);
        let new_height = end - start;
        let new_origin = self.origin + start;
        if start == 0 || self.computed.is_empty() {
            return Ok(());
        }
        let want = self
            .computed
            .iter()
            .map(|(_, m)| m)
            .filter(|m| m.since < new_origin)
            .map(|m| {
                if new_height == 0 {
                    0
                } else if m.reach.history == super::History::Recursive
                    && m.lost.is_none()
                    && crate::exec_resume::states::can_carry(&m.directive, m.options)
                {
                    m.reach.resume.min(new_origin - m.since)
                } else {
                    super::lead::wanted_of(std::iter::once(m), new_origin)
                }
            })
            .max()
            .unwrap_or(0);
        let lead_bytes =
            super::lead::Lead::extended_from_frame_bytes(self.lead.as_ref(), self, start, want)?;
        if lead_bytes > 0 {
            let slice_bytes = if mode == SliceMode::ReadOnly && start == 0 && end == height {
                0u128
            } else {
                let spare = if mode == SliceMode::LiveAppend {
                    new_height
                } else {
                    0
                };
                self.frame
                    .columns()
                    .iter()
                    .fold(0u128, |acc, col| {
                        acc.saturating_add(col.slice_with_spare_bytes(start, end, spare))
                    })
                    .saturating_add(self.frame.index().slice_bytes(start, end))
            };
            let total = slice_bytes.saturating_add(lead_bytes);
            if total > 0 {
                let preflight = budget.try_reserve(total, "frame slice and lead bytes")?;
                drop(preflight);
            }
        }
        Ok(())
    }

    /// Slice physical rows `[start, end)` while retaining continuation checkpoints,
    /// lead history, and source generations for every cached computed column.
    pub(super) fn slice_rows_core(
        &self,
        start: usize,
        end: usize,
        mode: SliceMode,
        budget: &MemoryBudget,
    ) -> Result<Self> {
        let height = self.frame.height();
        let start = start.min(height);
        let end = end.min(height).max(start);
        let new_height = end - start;
        let new_origin = self.origin + start;

        self.preflight_slice_and_lead(start, end, mode, budget)?;
        let next_frame = self.frame.slice_rows_funded(start, end, mode, budget)?;

        let mut next_computed = super::ComputedMap::with_capacity_in(self.computed.len(), budget)?;
        let mut meta_res = budget.try_reserve(0, "sliced computed metadata")?;

        // Build lead+frame execution view once if any computed column needs a checkpoint.
        let mut combined_df = None;
        let mut full_df = None;
        for (name, meta) in self.computed.iter() {
            let mut next_meta = meta.fork_in(&mut meta_res)?;
            next_meta.valid_rows = meta.valid_rows.saturating_sub(start).min(new_height);

            // If we're slicing off the end, truncate endpoints/anchors/checkpoints past `new_origin + new_height`.
            let new_end = new_origin + new_height;
            if end < height
                || new_height == 0
                || next_meta.valid_rows == 0
                || next_meta.lost.is_some()
            {
                next_meta.clear_endpoints();
                if end < height || new_height == 0 {
                    next_meta.anchors.truncate_before(new_end);
                    if next_meta
                        .checkpoint
                        .as_ref()
                        .is_some_and(|cp| cp.at >= new_end)
                    {
                        next_meta.checkpoint = None;
                    }
                    if next_meta
                        .pending
                        .as_ref()
                        .is_some_and(|cp| cp.at >= new_end)
                    {
                        next_meta.pending = None;
                    }
                    if next_meta
                        .first_present_row()
                        .is_some_and(|row| row >= new_end)
                    {
                        next_meta.first_present = None;
                    }
                }
            } else if next_meta.valid_rows < 2 {
                next_meta.state_before_last = None;
                next_meta.state_before_last_binding = None;
            }
            if new_height == 0 {
                next_meta.since = new_origin;
                next_meta.first_present = None;
                next_meta.checkpoint = None;
                next_meta.pending = None;
                next_meta.anchors.clear();
                next_computed.try_insert(Arc::clone(name), next_meta, budget)?;
                continue;
            }

            // If we dropped prefix rows past `meta.since`, stage a checkpoint at `new_origin - 1`
            // so future refreshes or writes can replay from the new head.
            // Finite-window directives whose retained lead already holds all `reach.lead()`
            // rows with no missing/NaN gaps do not need a redundant window checkpoint.
            let needs_checkpoint = !self.lead_covers_finite_window(meta, start, new_origin)
                && (crate::exec_resume::states::can_carry(&meta.directive, meta.options)
                    || meta.reach.lookback > 0);
            if start > 0 && new_origin > meta.since && needs_checkpoint {
                let target_at = new_origin - 1;
                let has_valid_cp = next_meta
                    .checkpoint
                    .as_ref()
                    .is_some_and(|cp| cp.at == target_at);
                if !has_valid_cp && next_meta.lost.is_none() {
                    let reused_endpoint = [
                        (&meta.state, &meta.state_binding),
                        (&meta.state_before_last, &meta.state_before_last_binding),
                    ]
                    .into_iter()
                    .find_map(|(st, b)| {
                        let (Some(st), Some(b)) = (st, b) else {
                            return None;
                        };
                        if b.covered.end == new_origin && self.source.proves_binding(b) {
                            let mut cp_b = b.clone();
                            cp_b.phase = super::CheckpointPhase::Closed;
                            super::Checkpoint::with_state(cp_b, Arc::clone(st)).ok()
                        } else {
                            None
                        }
                    });
                    if let Some(cp) = reused_endpoint {
                        let cp_ref = cp.try_new_ref(&mut meta_res, "sliced computed checkpoint")?;
                        next_meta.checkpoint = Some(cp_ref);
                    } else {
                        if combined_df.is_none() && self.lead_rows() > 0 {
                            combined_df =
                                Some(super::lead::lead_frame_prefix_in(self, start, budget)?);
                        }
                        let (rows_df, rows_origin) = match &combined_df {
                            Some(df) => (df, self.retained_start()),
                            None => (&self.frame, self.origin),
                        };
                        let rows_view = Frame::new(rows_df)
                            .with_origin(rows_origin)
                            .with_source(Some(self.source_view()))
                            .with_options(meta.options);
                        let target_view = Frame::live(self).with_options(meta.options);
                        let history = ReplayHistory {
                            node: &meta.directive,
                            since: meta.since,
                            anchors: meta.anchors.view(),
                            kept: meta.checkpoint.as_ref(),
                        };
                        match history.stage_at(rows_view, target_view, target_at, budget) {
                            Ok(Some(staged)) => {
                                next_meta.checkpoint = Some(
                                    staged
                                        .point
                                        .try_new_ref(&mut meta_res, "sliced computed checkpoint")?,
                                );
                                next_meta.anchors.merge_in(staged.anchors, &mut meta_res)?;
                            }
                            Ok(None) => {}
                            Err(super::ServiceError::Core(err))
                                if crate::frame_runtime::error_allows_retained_restart(&err)
                                    && !matches!(err, volas_core::VolasError::Shape(_)) =>
                            {
                                next_meta.lost = Some(super::LostError::Core(err));
                                next_meta.checkpoint = None;
                                next_meta.clear_endpoints();
                            }
                            Err(super::ServiceError::Directive(
                                super::DirectiveError::Directive(msg),
                            )) => {
                                next_meta.lost = Some(super::LostError::Directive(msg));
                                next_meta.checkpoint = None;
                                next_meta.clear_endpoints();
                            }
                            Err(super::ServiceError::Core(err)) => return Err(err),
                            Err(other) => {
                                return Err(volas_core::VolasError::Value(other.to_string()));
                            }
                        }
                    }
                }
            }

            let spacing = crate::exec_resume::plan::AnchorSchedule::new(&meta.directive).spacing;
            next_meta
                .anchors
                .retain_from(new_origin.saturating_sub(spacing));

            if start > 0 {
                let has_mavp = next_meta
                    .checkpoint
                    .as_ref()
                    .and_then(|cp| cp.state.as_ref())
                    .is_some_and(|s| s.has_mavp_covered())
                    || next_meta.state.as_ref().is_some_and(|s| s.has_mavp_covered())
                    || next_meta
                        .state_before_last
                        .as_ref()
                        .is_some_and(|s| s.has_mavp_covered())
                    || next_meta
                        .anchors
                        .iter()
                        .any(|a| a.state.as_ref().is_some_and(|s| s.has_mavp_covered()));
                if has_mavp {
                    if full_df.is_none() && self.lead_rows() > 0 {
                        full_df = Some(super::lead::lead_frame_in(self, budget)?);
                    }
                    let (retain_df, retain_origin) = match &full_df {
                        Some(df) => (df, self.retained_start()),
                        None => (&self.frame, self.origin),
                    };
                    let retain_view = Frame::new(retain_df)
                        .with_origin(retain_origin)
                        .with_source(Some(self.source_view()))
                        .with_options(meta.options);
                    let retain_arc = |arc: &mut Arc<super::state_buffer::CarriedState>,
                                      budget: &MemoryBudget|
                     -> Result<()> {
                        if !arc.has_mavp_covered() {
                            return Ok(());
                        }
                        let mut fork_res = budget.try_reserve(0, "MAVP prefix retention")?;
                        let mut forked = arc.fork(&mut fork_res)?;
                        drop(fork_res);
                        crate::exec_resume::states::retain_mavp_prefix(
                            retain_view,
                            &meta.directive,
                            &mut forked,
                            new_origin,
                            budget,
                        )
                        .map_err(|err| match err {
                            super::ServiceError::Core(core) => core,
                            other => volas_core::VolasError::Value(other.to_string()),
                        })?;
                        *arc = Arc::new(forked);
                        Ok(())
                    };
                    if let Some(st) = &mut next_meta.state {
                        retain_arc(st, budget)?;
                    }
                    if let Some(st) = &mut next_meta.state_before_last {
                        retain_arc(st, budget)?;
                    }
                    if let Some(cp_arc) = &mut next_meta.checkpoint {
                        if cp_arc.state.as_ref().is_some_and(|s| s.has_mavp_covered()) {
                            let mut cp = (**cp_arc).clone();
                            if let Some(st) = &mut cp.state {
                                retain_arc(st, budget)?;
                            }
                            *cp_arc = cp.try_new_ref(&mut meta_res, "MAVP checkpoint retention")?;
                        }
                    }
                    // Ephemeral anchors would otherwise duplicate the full retained MAVP prefix;
                    // `checkpoint`, `state`, and `state_before_last` cover all resumption points.
                    next_meta.anchors.clear();
                }
            }

            next_computed.try_insert(Arc::clone(name), next_meta, budget)?;
        }

        let next_lead = if start > 0 && !next_computed.is_empty() {
            self.extend_lead_on_drop(start, &next_computed, new_origin, new_height, budget)?
        } else if !next_computed.is_empty() {
            self.lead.clone()
        } else {
            None
        };
        let retained_start =
            new_origin.saturating_sub(next_lead.as_ref().map_or(0, super::lead::Lead::len));
        let next_source = self
            .source
            .select_in(retained_start..new_origin + new_height, &mut meta_res)?;
        for name in next_frame.names() {
            if let Some(meta) = next_computed.get_mut(name.as_str()) {
                meta.trim_generations(retained_start, &mut meta_res)?;
            }
        }
        drop(meta_res);

        let mut next = Self {
            frame: next_frame,
            forming: None,
            computed: next_computed,
            first_computed: None,
            origin: new_origin,
            stale_by: self.stale_by,
            lead: next_lead,
            source: next_source,
            window: self
                .window
                .as_ref()
                .map(|w| try_box(w.as_ref().clone(), "window state"))
                .transpose()?,
            serving_leases: super::LedgerLeases::default(),
            column_leases: super::ColumnLeases::default(),
        };
        next.refresh_first_computed();
        Ok(next)
    }

    fn lead_covers_finite_window(
        &self,
        meta: &ComputedMeta,
        start: usize,
        new_origin: usize,
    ) -> bool {
        if !matches!(
            meta.reach.history,
            crate::spec::History::Window | crate::spec::History::Accumulating
        ) || meta.reach.lead() == 0
        {
            return false;
        }
        let crate::types::Node::Command(cmd) = meta.directive.node() else {
            return false;
        };
        if !cmd
            .series
            .iter()
            .all(|arg| matches!(arg, crate::types::Node::Data(_)))
        {
            return false;
        }
        let want = meta.reach.lead().min(new_origin.saturating_sub(meta.since));
        let need_lead = want.saturating_sub(start);
        if need_lead > self.lead_rows() {
            return false;
        }
        let mut inputs = Vec::new();
        crate::exec_resume::history::input_names(meta.directive.node(), &mut inputs);
        if inputs.is_empty() {
            return false;
        }
        let is_dense_finite = |col: &volas_core::Column| -> bool {
            if col.has_missing() || col.has_nan() {
                return false;
            }
            if !col.dtype().is_float() {
                return true;
            }
            (0..col.len()).all(|row| col.cell_fact(row) == Ok(volas_core::missing::CellFact::Finite))
        };
        inputs.iter().all(|name| {
            let Ok(col) = self.frame.column(name) else {
                return false;
            };
            if !is_dense_finite(col) {
                return false;
            }
            if need_lead > 0 {
                let Some(lead_col) = self.lead.as_ref().and_then(|l| l.column(name)) else {
                    return false;
                };
                if !is_dense_finite(lead_col) {
                    return false;
                }
            }
            true
        })
    }
}
