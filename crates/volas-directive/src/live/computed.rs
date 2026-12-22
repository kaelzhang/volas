//! Cached computed column metadata and invalidation helpers.

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{MemoryReservation, OwnerDescriptor};
use volas_core::{Column, Result, VolasError};

use crate::types::Ast;

use super::state_buffer::CarriedState;
use super::{Anchors, CachedCodec, CheckpointBinding, ComputedMeta, LiveFrame, Reach};

fn build_cached_codec(directive: &Ast, options: IndicatorOptions) -> Option<CachedCodec> {
    let crate::types::Continuation::Own(cmd) = directive.continuation() else {
        return None;
    };
    crate::exec_resume::recurrence::typed_codec(&crate::exec_resume::bound(cmd), options)
        .ok()
        .flatten()
        .map(|(codec, clock)| CachedCodec { codec, clock })
}

/// Endpoint state transition chosen by [`InvalidationPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndpointRetention {
    /// Keep `state`, `state_before_last`, and `spare_state` (and bindings) untouched.
    KeepAll,
    /// Step back one row: move `state` -> `spare_state`, `state_before_last` -> `state`,
    /// and drop the previous `spare_state` (and corresponding bindings).
    StepBack,
    /// Clear all endpoint states and bindings (`state`, `state_before_last`, `spare_state`).
    ClearAll,
}

/// Single-source plan deciding which sub-structures of a [`ComputedMeta`] survive or
/// clear after an optional `invalidate_from(row, origin)` followed by an optional
/// bounded-window finite-endpoint expiration check at `post_visible_start`.
///
/// Both pre-land owner rehearsal (`collect_surviving_owners`, steady-state checks) and
/// post-land mutation (`apply_computed_invalidation`, `clear_expired_finite_endpoints`)
/// derive their actions from this plan so lease admission and state stay in lockstep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InvalidationPlan {
    valid_rows: usize,
    endpoints: EndpointRetention,
    clear_checkpoint: bool,
    anchors_before: Option<usize>,
    clear_lost: bool,
    clear_first_present: bool,
}

impl InvalidationPlan {
    /// Whether this plan clears any currently held endpoint state or binding on `meta`.
    #[inline]
    pub(super) fn clears_existing_endpoints(self, meta: &ComputedMeta) -> bool {
        self.endpoints == EndpointRetention::ClearAll && meta.has_any_endpoint()
    }

    /// Whether a newly prepared spare endpoint installed alongside this plan survives.
    #[inline]
    pub(super) fn keeps_added_spare(self) -> bool {
        self.endpoints == EndpointRetention::KeepAll
    }
}

impl ComputedMeta {
    pub(super) fn new(
        directive: Arc<Ast>,
        reach: Reach,
        options: IndicatorOptions,
        binding_key: Arc<str>,
        since: usize,
        valid_rows: usize,
    ) -> Self {
        let anchor_schedule = crate::exec_resume::plan::AnchorSchedule::new(&directive);
        let cached_codec = build_cached_codec(&directive, options);
        Self {
            directive,
            reach,
            options,
            binding_key,
            valid_rows,
            state: None,
            state_binding: None,
            state_before_last: None,
            state_before_last_binding: None,
            spare_state: None,
            spare_binding: None,
            since,
            checkpoint: None,
            anchors: Anchors::default(),
            lost: None,
            first_present: None,
            anchor_schedule,
            cached_codec,
        }
    }

    pub(super) fn first_present_row(&self) -> Option<usize> {
        self.first_present.map(|nz| nz.get() - 1)
    }

    pub(super) fn set_first_present(&mut self, row: Option<usize>) {
        self.first_present = row.and_then(|r| std::num::NonZeroUsize::new(r + 1));
    }

    pub(super) fn note_written(&mut self, col: &Column, origin: usize, from: usize, end: usize) {
        if self.first_present.is_some() {
            return;
        }
        for row in from..end.min(col.len()) {
            if col.is_valid(row) {
                self.set_first_present(Some(origin + row));
                break;
            }
        }
    }

    pub(super) fn attach_endpoints(
        &mut self,
        state: Option<(Arc<CarriedState>, CheckpointBinding)>,
        state_before_last: Option<(Arc<CarriedState>, CheckpointBinding)>,
    ) {
        match state {
            Some((s, b)) => {
                self.state = Some(s);
                self.state_binding = Some(b);
            }
            None => {
                self.state = None;
                self.state_binding = None;
            }
        }
        match state_before_last {
            Some((s, b)) => {
                self.state_before_last = Some(s);
                self.state_before_last_binding = Some(b);
            }
            None => {
                self.state_before_last = None;
                self.state_before_last_binding = None;
            }
        }
    }

    pub(super) fn clear_endpoints(&mut self) {
        self.state = None;
        self.state_binding = None;
        self.state_before_last = None;
        self.state_before_last_binding = None;
        self.spare_state = None;
        self.spare_binding = None;
    }

    fn has_any_endpoint(&self) -> bool {
        self.state.is_some()
            || self.state_before_last.is_some()
            || self.spare_state.is_some()
            || self.state_binding.is_some()
            || self.state_before_last_binding.is_some()
            || self.spare_binding.is_some()
    }

    /// Compute the exact post-invalidation / post-expiration retention plan for `self`
    /// without mutating any state.
    pub(super) fn plan_invalidation(
        &self,
        invalidate_from: Option<usize>,
        origin: usize,
        post_visible_start: Option<usize>,
    ) -> InvalidationPlan {
        let mut valid_rows = self.valid_rows;
        let mut endpoints = EndpointRetention::KeepAll;
        let mut clear_checkpoint = false;
        let mut anchors_before: Option<usize> = None;
        let mut clear_lost = false;
        let mut clear_first_present = false;

        if let Some(first_stale_row) = invalidate_from {
            if first_stale_row < self.valid_rows {
                valid_rows = first_stale_row;
                let abs = origin + first_stale_row;
                if abs == 0 {
                    endpoints = EndpointRetention::ClearAll;
                    clear_checkpoint = true;
                    anchors_before = Some(0);
                    clear_lost = true;
                    clear_first_present = true;
                } else {
                    // If only the very last row was invalidated and we have `state_before_last`,
                    // step back cleanly!
                    if let (Some(_), Some(prev_binding)) =
                        (&self.state_before_last, &self.state_before_last_binding)
                    {
                        if prev_binding.covered.end == abs {
                            endpoints = EndpointRetention::StepBack;
                        } else {
                            endpoints = EndpointRetention::ClearAll;
                        }
                    } else if self
                        .state_binding
                        .as_ref()
                        .is_some_and(|b| b.covered.end > abs)
                    {
                        endpoints = EndpointRetention::ClearAll;
                    }
                    if self.checkpoint.as_ref().is_some_and(|cp| cp.at >= abs) {
                        clear_checkpoint = true;
                    }
                    anchors_before = Some(abs);
                    if self.first_present_row().is_some_and(|r| r >= abs) {
                        clear_first_present = true;
                    }
                    if first_stale_row == 0 {
                        clear_lost = true;
                    }
                }
            }
        }

        if let Some(visible_start) = post_visible_start {
            if !self.reach.history.recursive()
                && valid_rows < visible_start.saturating_sub(self.reach.lookback)
            {
                endpoints = EndpointRetention::ClearAll;
            }
        }

        InvalidationPlan {
            valid_rows,
            endpoints,
            clear_checkpoint,
            anchors_before,
            clear_lost,
            clear_first_present,
        }
    }

    fn apply_invalidation(&mut self, plan: InvalidationPlan) {
        self.valid_rows = plan.valid_rows;
        match plan.endpoints {
            EndpointRetention::KeepAll => {}
            EndpointRetention::StepBack => {
                self.spare_state = self.state.take();
                self.spare_binding = self.state_binding.take();
                self.state = self.state_before_last.take();
                self.state_binding = self.state_before_last_binding.take();
            }
            EndpointRetention::ClearAll => {
                self.clear_endpoints();
            }
        }
        if plan.clear_checkpoint {
            self.checkpoint = None;
        }
        match plan.anchors_before {
            Some(0) => self.anchors.clear(),
            Some(abs) => self.anchors.truncate_before(abs),
            None => {}
        }
        if plan.clear_lost {
            self.lost = None;
        }
        if plan.clear_first_present {
            self.first_present = None;
        }
    }

    pub(super) fn fork_in(&self, res: &mut MemoryReservation) -> Result<Self> {
        Ok(Self {
            directive: Arc::clone(&self.directive),
            reach: self.reach,
            options: self.options,
            binding_key: Arc::clone(&self.binding_key),
            valid_rows: self.valid_rows,
            state: self.state.clone(),
            state_binding: self.state_binding.clone(),
            state_before_last: self.state_before_last.clone(),
            state_before_last_binding: self.state_before_last_binding.clone(),
            spare_state: None,
            spare_binding: None,
            since: self.since,
            checkpoint: self.checkpoint.clone(),
            anchors: self.anchors.fork_in(res)?,
            lost: self.lost.clone(),
            first_present: self.first_present,
            anchor_schedule: self.anchor_schedule,
            cached_codec: self.cached_codec.clone(),
        })
    }

    pub(super) fn trim_generations(
        &mut self,
        min_row: usize,
        res: &mut MemoryReservation,
    ) -> Result<()> {
        if let Some(binding) = &mut self.state_binding {
            binding
                .generations
                .trim_in(min_row, res, "trimmed binding generations")?;
        }
        if let Some(binding) = &mut self.state_before_last_binding {
            binding
                .generations
                .trim_in(min_row, res, "trimmed binding generations")?;
        }
        if let Some(cp) = &mut self.checkpoint {
            if cp
                .binding()
                .generations
                .as_slice()
                .first()
                .is_some_and(|s| s.rows.start < min_row)
            {
                let mut binding = cp.binding().clone();
                binding.generations.trim_in(
                    min_row,
                    res,
                    "trimmed computed checkpoint generations",
                )?;
                if let Ok(trimmed) = cp.with_binding(binding) {
                    *cp = trimmed.try_new_ref(res, "trimmed computed checkpoint")?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        self.collect_surviving_owners(None, 0, None, out)
    }

    /// Collect owners that will remain alive after an optional `invalidate_from(row, origin)`
    /// followed by optional `clear_expired_finite_endpoints` (with post-land `visible_start`).
    pub(super) fn collect_surviving_owners(
        &self,
        invalidate_from: Option<usize>,
        origin: usize,
        post_visible_start: Option<usize>,
        out: &mut Vec<OwnerDescriptor>,
    ) -> Result<()> {
        let plan = self.plan_invalidation(invalidate_from, origin, post_visible_start);
        self.collect_owners_for_plan(plan, out)
    }

    fn collect_owners_for_plan(
        &self,
        plan: InvalidationPlan,
        out: &mut Vec<OwnerDescriptor>,
    ) -> Result<()> {
        if matches!(
            plan.endpoints,
            EndpointRetention::KeepAll | EndpointRetention::StepBack
        ) {
            if let Some(state) = &self.state {
                state.collect_owners(out)?;
            }
            if let Some(binding) = &self.state_binding {
                binding.collect_owners(out)?;
            }
            if let Some(state) = &self.state_before_last {
                state.collect_owners(out)?;
            }
            if let Some(binding) = &self.state_before_last_binding {
                binding.collect_owners(out)?;
            }
        }
        if plan.endpoints == EndpointRetention::KeepAll {
            if let Some(state) = &self.spare_state {
                state.collect_owners(out)?;
            }
            if let Some(binding) = &self.spare_binding {
                binding.collect_owners(out)?;
            }
        }
        if !plan.clear_checkpoint {
            if let Some(cp) = &self.checkpoint {
                out.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "computed owner descriptors"))?;
                out.push(cp.descriptor());
                cp.collect_owners(out)?;
            }
        }
        match plan.anchors_before {
            Some(0) => {}
            Some(abs) => self.anchors.collect_owners_before(abs, out)?,
            None => self.anchors.collect_owners(out)?,
        }
        Ok(())
    }
}

impl LiveFrame {
    pub fn is_computed(&self, name: &str) -> bool {
        self.computed.contains_key(name)
    }

    pub(crate) fn has_computed(&self) -> bool {
        !self.computed.is_empty()
    }

    pub(crate) fn computed_options(&self, name: &str) -> Option<IndicatorOptions> {
        self.computed.get(name).map(|m| m.options)
    }

    pub(crate) fn computed_binding_key(&self, name: &str) -> Option<&str> {
        self.computed.get(name).map(|m| m.binding_key.as_ref())
    }

    pub fn stale_computed_names(&self) -> impl Iterator<Item = &str> {
        let height = self.height();
        self.frame.names().iter().map(String::as_str).filter(move |name| {
            self.computed
                .get(name)
                .is_some_and(|meta| meta.valid_rows < height)
        })
    }

    pub fn has_stale_computed(&self) -> bool {
        self.stale_computed_names().next().is_some()
    }

    pub fn computed_warmed_at(&self, name: &str, row: usize) -> bool {
        self.computed.get(name).is_some_and(|meta| {
            if meta.first_present_row().is_none_or(|first| first > row) || meta.lost.is_some() {
                return false;
            }
            if meta.reach.history != crate::spec::History::Recursive {
                return true;
            }
            let lead = self.lead_rows();
            let held = self.origin.saturating_sub(lead);
            let next = self.origin + meta.valid_rows;
            meta.since >= held
                || meta.checkpoint.as_ref().is_some_and(|point| {
                    point.position() + 1 >= held && point.position() < row.max(next)
                })
                || (meta.state.is_some() && meta.valid_rows + lead >= meta.reach.resume)
        })
    }

    pub(crate) fn require_computed(&self, name: &str) -> Result<&ComputedMeta> {
        self.computed
            .get(name)
            .ok_or_else(|| VolasError::Value(format!("column {name:?} is not a cached directive")))
    }

    pub(super) fn apply_computed_invalidation(
        &mut self,
        invalidate_from: Option<usize>,
        post_visible_start: Option<usize>,
    ) {
        if (invalidate_from.is_none() && post_visible_start.is_none()) || self.computed.is_empty() {
            return;
        }
        let origin = self.origin;
        for name in self.frame.names() {
            if let Some(meta) = self.computed.get_mut(name.as_str()) {
                let plan = meta.plan_invalidation(invalidate_from, origin, post_visible_start);
                meta.apply_invalidation(plan);
            }
        }
    }

    pub(super) fn invalidate_all_computed_from(&mut self, first_stale_row: usize) {
        self.apply_computed_invalidation(Some(first_stale_row), None);
    }

    pub(super) fn clear_expired_finite_endpoints(&mut self) {
        if self.window.is_none() {
            return;
        }
        let visible_start = self.visible_view().phys_start().as_usize();
        self.apply_computed_invalidation(None, Some(visible_start));
    }
}
