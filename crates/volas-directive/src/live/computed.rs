//! Cached computed column metadata and invalidation helpers.

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::budget::{MemoryReservation, OwnerDescriptor};
use volas_core::{Column, Result, VolasError};

use crate::types::Ast;

use super::state_buffer::CarriedState;
use super::{Anchors, CheckpointBinding, ComputedMeta, LiveFrame, Reach};

impl ComputedMeta {
    pub(super) fn new(
        directive: Arc<Ast>,
        reach: Reach,
        options: IndicatorOptions,
        binding_key: Arc<str>,
        since: usize,
        valid_rows: usize,
    ) -> Self {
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
            pending: None,
            anchors: Anchors::default(),
            lost: None,
            first_present: None,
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

    pub(super) fn invalidate_from(&mut self, first_stale_row: usize, origin: usize) {
        if first_stale_row < self.valid_rows {
            self.valid_rows = first_stale_row;
            let abs = origin + first_stale_row;
            if abs == 0 {
                self.clear_endpoints();
                self.checkpoint = None;
                self.pending = None;
                self.anchors.clear();
                self.lost = None;
                self.first_present = None;
            } else {
                // If only the very last row was invalidated and we have `state_before_last`,
                // step back cleanly!
                if let (Some(prev), Some(prev_binding)) = (
                    self.state_before_last.take(),
                    self.state_before_last_binding.take(),
                ) {
                    if prev_binding.covered.end == abs {
                        self.spare_state = self.state.take();
                        self.spare_binding = self.state_binding.take();
                        self.state = Some(prev);
                        self.state_binding = Some(prev_binding);
                    } else {
                        self.clear_endpoints();
                    }
                } else if self
                    .state_binding
                    .as_ref()
                    .is_some_and(|b| b.covered.end > abs)
                {
                    self.clear_endpoints();
                }
                if self.checkpoint.as_ref().is_some_and(|cp| cp.at >= abs) {
                    self.checkpoint = None;
                }
                if self.pending.as_ref().is_some_and(|cp| cp.at >= abs) {
                    self.pending = None;
                }
                self.anchors.truncate_before(abs);
                if self.first_present_row().is_some_and(|r| r >= abs) {
                    self.first_present = None;
                }
                if first_stale_row == 0 {
                    self.lost = None;
                }
            }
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
            pending: self.pending.clone(),
            anchors: self.anchors.fork_in(res)?,
            lost: self.lost.clone(),
            first_present: self.first_present,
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
        if let Some(cp) = &mut self.pending {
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
                    "trimmed pending checkpoint generations",
                )?;
                if let Ok(trimmed) = cp.with_binding(binding) {
                    *cp = trimmed.try_new_ref(res, "trimmed pending checkpoint")?;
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
        let mut valid_rows = self.valid_rows;
        let mut keep_state = true;
        let mut keep_before_last = true;
        let mut keep_spare = true;
        let mut keep_state_as_spare = false;
        let mut keep_checkpoint = true;
        let mut keep_pending = true;
        let mut anchors_before: Option<usize> = None;

        if let Some(first_stale_row) = invalidate_from {
            if first_stale_row < self.valid_rows {
                valid_rows = first_stale_row;
                let abs = origin + first_stale_row;
                if abs == 0 {
                    keep_state = false;
                    keep_before_last = false;
                    keep_spare = false;
                    keep_checkpoint = false;
                    keep_pending = false;
                    anchors_before = Some(0);
                } else {
                    if let (Some(_), Some(prev_binding)) =
                        (&self.state_before_last, &self.state_before_last_binding)
                    {
                        if prev_binding.covered.end == abs {
                            // `state` moves to `spare_state`, `state_before_last` moves to `state`,
                            // and old `spare_state` is dropped.
                            keep_spare = false;
                            keep_state_as_spare = true;
                        } else {
                            keep_state = false;
                            keep_before_last = false;
                            keep_spare = false;
                        }
                    } else if self
                        .state_binding
                        .as_ref()
                        .is_some_and(|b| b.covered.end > abs)
                    {
                        keep_state = false;
                        keep_before_last = false;
                        keep_spare = false;
                    }
                    if self.checkpoint.as_ref().is_some_and(|cp| cp.at >= abs) {
                        keep_checkpoint = false;
                    }
                    if self.pending.as_ref().is_some_and(|cp| cp.at >= abs) {
                        keep_pending = false;
                    }
                    anchors_before = Some(abs);
                }
            }
        }

        if let Some(visible_start) = post_visible_start {
            if !self.reach.history.recursive()
                && valid_rows < visible_start.saturating_sub(self.reach.lookback)
            {
                keep_state = false;
                keep_before_last = false;
                keep_spare = false;
                keep_state_as_spare = false;
            }
        }

        if keep_state || keep_state_as_spare {
            if let Some(state) = &self.state {
                state.collect_owners(out)?;
            }
            if let Some(binding) = &self.state_binding {
                binding.collect_owners(out)?;
            }
        }
        if keep_before_last {
            if let Some(state) = &self.state_before_last {
                state.collect_owners(out)?;
            }
            if let Some(binding) = &self.state_before_last_binding {
                binding.collect_owners(out)?;
            }
        }
        if keep_spare {
            if let Some(state) = &self.spare_state {
                state.collect_owners(out)?;
            }
            if let Some(binding) = &self.spare_binding {
                binding.collect_owners(out)?;
            }
        }
        if keep_checkpoint {
            if let Some(cp) = &self.checkpoint {
                out.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "computed owner descriptors"))?;
                out.push(cp.descriptor());
                cp.collect_owners(out)?;
            }
        }
        if keep_pending {
            if let Some(cp) = &self.pending {
                out.try_reserve(1)
                    .map_err(|_| VolasError::allocator_failure(1, "computed owner descriptors"))?;
                out.push(cp.descriptor());
                cp.collect_owners(out)?;
            }
        }
        match anchors_before {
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

    pub(crate) fn refresh_first_computed(&mut self) {
        self.first_computed = self
            .frame
            .names()
            .iter()
            .position(|name| self.computed.contains_key(name.as_str()));
    }

    pub(crate) fn require_computed(&self, name: &str) -> Result<&ComputedMeta> {
        self.computed
            .get(name)
            .ok_or_else(|| VolasError::Value(format!("column {name:?} is not a cached directive")))
    }

    pub(super) fn invalidate_computed_forming_row(&mut self, row: usize) {
        let origin = self.origin;
        for name in self.frame.names() {
            if let Some(meta) = self.computed.get_mut(name.as_str()) {
                meta.invalidate_from(row, origin);
            }
        }
    }

    pub(super) fn invalidate_all_computed_from(&mut self, first_stale_row: usize) {
        let origin = self.origin;
        for name in self.frame.names() {
            if let Some(meta) = self.computed.get_mut(name.as_str()) {
                meta.invalidate_from(first_stale_row, origin);
            }
        }
    }
}
