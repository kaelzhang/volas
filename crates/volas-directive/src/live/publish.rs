//! Typed cache transitions (`CacheInstall`, `CacheAdvance`, `CacheRebind`, `CacheChange`)
//! staged through [`super::transaction::FrameTransaction`].

use std::sync::Arc;

use volas_compute::IndicatorOptions;
use volas_core::column::ColumnSegment;
use volas_core::{Column, MemoryBudget, VolasError};

use crate::types::Ast;

use super::state_buffer::CarriedState;
use super::{
    Anchors, Checkpoint, CheckpointBinding, CheckpointRef, ComputedMeta, LiveFrame, Reach,
    ServiceError,
};

/// Install a new cached directive column on a [`LiveFrame`].
pub(crate) struct CacheInstall {
    pub(crate) values: Column,
    pub(crate) directive: Ast,
    pub(crate) reach: Reach,
    pub(crate) options: IndicatorOptions,
    pub(crate) binding_key: Arc<str>,
    pub(crate) since: usize,
    pub(crate) state: Option<(Arc<CarriedState>, CheckpointBinding)>,
    pub(crate) state_before_last: Option<(Arc<CarriedState>, CheckpointBinding)>,
    pub(crate) anchors: Vec<Checkpoint>,
}

/// Advance an existing cached directive column under the same verified binding.
pub(crate) struct CacheAdvance {
    pub(crate) from: usize,
    pub(crate) tail: Column,
    pub(crate) binding_key: Arc<str>,
    pub(crate) since: usize,
    pub(crate) state: Option<(Arc<CarriedState>, CheckpointBinding)>,
    pub(crate) state_before_last: Option<(Arc<CarriedState>, CheckpointBinding)>,
    pub(crate) anchors: Vec<Checkpoint>,
    pub(crate) pending: Option<Option<CheckpointRef>>,
    pub(crate) replace_anchors: bool,
}

/// Rebind an existing cached directive column to a newly verified binding and values.
pub(crate) struct CacheRebind {
    pub(crate) previous_binding_key: Arc<str>,
    pub(crate) new_binding_key: Arc<str>,
    pub(crate) values: Column,
    pub(crate) since: usize,
    pub(crate) state: Option<(Arc<CarriedState>, CheckpointBinding)>,
    pub(crate) state_before_last: Option<(Arc<CarriedState>, CheckpointBinding)>,
    pub(crate) anchors: Vec<Checkpoint>,
    pub(crate) checkpoint: Option<CheckpointRef>,
    pub(crate) pending: Option<CheckpointRef>,
}

/// All cache mutations flow through these four typed transitions.
#[allow(clippy::large_enum_variant, dead_code)]
pub(crate) enum CacheChange {
    Install(CacheInstall),
    Advance(CacheAdvance),
    Rebind(CacheRebind),
    Invalidate { first_stale_row: usize },
}

impl LiveFrame {
    pub(super) fn apply_cache_change(
        &mut self,
        name: &str,
        change: CacheChange,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<bool, ServiceError> {
        match change {
            CacheChange::Install(install) => self.stage_install(name, install, budget),
            CacheChange::Advance(advance) => self.stage_advance(name, advance, budget),
            CacheChange::Rebind(rebind) => self.stage_rebind(name, rebind, budget),
            CacheChange::Invalidate { first_stale_row } => {
                let Some(meta) = self.computed.get_mut(name) else {
                    return Ok(false);
                };
                let prev = meta.valid_rows;
                meta.invalidate_from(first_stale_row, self.origin);
                Ok(meta.valid_rows != prev)
            }
        }
    }

    fn stage_install(
        &mut self,
        name: &str,
        install: CacheInstall,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<bool, ServiceError> {
        let CacheInstall {
            values,
            directive,
            reach,
            options,
            binding_key,
            since,
            state,
            state_before_last,
            anchors,
        } = install;
        let directive = if directive.frame_bound {
            directive
        } else {
            super::bind_live_frame(self, &directive)?
        };
        if since > self.origin || values.len() != self.frame.height() {
            return Err(VolasError::Shape("computed values do not cover the frame".into()).into());
        }
        if self
            .computed_binding_key(name)
            .is_some_and(|key| key != binding_key.as_ref())
        {
            return Err(
                VolasError::Value("cache installation requires an explicit rebind".into()).into(),
            );
        }
        let end = self
            .origin
            .checked_add(values.len())
            .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;
        self.verify_endpoints(
            &binding_key,
            options,
            since,
            end,
            values.len(),
            state.as_ref(),
            state_before_last.as_ref(),
        )?;
        self.verify_checkpoints(&anchors, &binding_key, options, since, end)?;

        let val_leases = {
            let mut scope = budget.scope();
            values.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let history = {
            let mut scope = budget.scope();
            let h = {
                let mut sink = scope.sink("installed cache anchors");
                Anchors::from_checkpoints(anchors, &mut sink)?
            };
            scope.commit();
            h
        };

        if let Some(pos) = self.frame.column_pos(name) {
            self.frame.replace_column_at(pos, values)?;
        } else {
            super::append_frame_column_leased(&mut self.frame, name, values, budget)?;
        }
        let pos = self.frame.require_column_pos(name)?;
        let mut meta = ComputedMeta::new(
            Arc::new(directive),
            reach,
            options,
            binding_key,
            since,
            self.frame.height(),
        );
        meta.attach_endpoints(state, state_before_last);
        meta.anchors = history;
        meta.note_written(&self.frame.columns()[pos], self.origin, 0, self.frame.height());
        {
            let mut scope = budget.scope();
            {
                let mut sink = scope.sink("computed metadata");
                self.computed.try_insert(Arc::from(name), meta, &mut sink)?;
            }
            scope.commit();
        }
        self.column_leases.set(name, val_leases);
        self.refresh_first_computed();
        Ok(true)
    }

    fn stage_advance(
        &mut self,
        name: &str,
        advance: CacheAdvance,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<bool, ServiceError> {
        let CacheAdvance {
            from,
            tail,
            binding_key,
            since,
            state,
            state_before_last,
            anchors,
            pending,
            replace_anchors,
        } = advance;
        let meta = self.require_computed(name)?;
        if meta.binding_key != binding_key {
            return Err(VolasError::Value(
                "cache advance binding does not match installed directive".into(),
            )
            .into());
        }
        let height = self.frame.height();
        let end_rel = from
            .checked_add(tail.len())
            .filter(|&end| end <= height)
            .ok_or_else(|| VolasError::Shape("computed rows are outside the frame".into()))?;
        let end_abs = self
            .origin
            .checked_add(end_rel)
            .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;
        if tail.is_empty() {
            if state.is_some() || state_before_last.is_some() || !anchors.is_empty() {
                return Err(VolasError::Value(
                    "an empty computed range cannot publish continuation records".into(),
                )
                .into());
            }
            if let Some(None) = pending {
                self.computed.get_mut(name).expect("checked above").pending = None;
            }
            return Ok(false);
        }
        let options = meta.options;
        self.verify_endpoints(
            &binding_key,
            options,
            since,
            end_abs,
            end_rel,
            state.as_ref(),
            state_before_last.as_ref(),
        )?;
        self.verify_checkpoints(&anchors, &binding_key, options, since, end_abs)?;

        let pos = self.frame.require_column_pos(name)?;
        let tail_leases = {
            let mut scope = budget.scope();
            tail.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let mut scope = budget.scope();
        let existing = &self.frame.columns()[pos];
        let next_col = if from == 0 && end_rel == height {
            tail
        } else {
            let mut sink = scope.sink("cache advance join");
            if end_rel == height {
                volas_core::column::join::join_segments_in(
                    &[
                        ColumnSegment::Slice(existing, 0..from),
                        ColumnSegment::Slice(&tail, 0..tail.len()),
                    ],
                    &mut sink,
                )?
            } else {
                volas_core::column::join::join_segments_in(
                    &[
                        ColumnSegment::Slice(existing, 0..from),
                        ColumnSegment::Slice(&tail, 0..tail.len()),
                        ColumnSegment::Slice(existing, end_rel..height),
                    ],
                    &mut sink,
                )?
            }
        };
        let meta = self.computed.get_mut(name).expect("checked above");
        {
            let mut sink = scope.sink("cache advance anchors");
            if replace_anchors {
                meta.anchors = Anchors::from_checkpoints(anchors, &mut sink)?;
            } else {
                meta.anchors.merge_in(anchors, &mut sink)?;
            }
        }
        self.frame.replace_column_at(pos, next_col)?;
        meta.since = since;
        meta.valid_rows = end_rel;
        meta.attach_endpoints(state, state_before_last);
        if let Some(pending) = pending {
            meta.pending = pending;
        }
        meta.lost = None;
        meta.note_written(&self.frame.columns()[pos], self.origin, from, end_rel);
        scope.commit();
        self.column_leases.set(name, tail_leases);
        Ok(true)
    }

    fn stage_rebind(
        &mut self,
        name: &str,
        rebind: CacheRebind,
        budget: &mut MemoryBudget,
    ) -> std::result::Result<bool, ServiceError> {
        let CacheRebind {
            previous_binding_key,
            new_binding_key,
            values,
            since,
            state,
            state_before_last,
            anchors,
            checkpoint,
            pending,
        } = rebind;
        let meta = self.require_computed(name)?;
        if meta.binding_key != previous_binding_key {
            return Err(VolasError::Value(
                "cache rebind outgoing binding does not match installed directive".into(),
            )
            .into());
        }
        let height = self.frame.height();
        if since > self.origin || values.len() != height {
            return Err(VolasError::Shape("rebound values do not cover the frame".into()).into());
        }
        let current_key = self.source_view().key_for(&meta.directive)?;
        if current_key != new_binding_key {
            return Err(VolasError::Value(
                "cache rebind new binding does not match current source schema".into(),
            )
            .into());
        }
        let options = meta.options;
        let end = self
            .origin
            .checked_add(height)
            .ok_or_else(|| VolasError::Overflow("computed column extent".into()))?;
        self.verify_endpoints(
            &new_binding_key,
            options,
            since,
            end,
            height,
            state.as_ref(),
            state_before_last.as_ref(),
        )?;
        self.verify_checkpoints(&anchors, &new_binding_key, options, since, end)?;

        let pos = self.frame.require_column_pos(name)?;
        let val_leases = {
            let mut scope = budget.scope();
            values.admit_storage_in(&mut scope)?;
            scope.commit_leased()?
        };
        let mut scope = budget.scope();
        let history = {
            let mut sink = scope.sink("cache rebind anchors");
            Anchors::from_checkpoints(anchors, &mut sink)?
        };
        self.frame.replace_column_at(pos, values)?;

        let meta = self.computed.get_mut(name).expect("checked above");
        meta.binding_key = new_binding_key;
        meta.since = since;
        meta.valid_rows = height;
        meta.attach_endpoints(state, state_before_last);
        meta.anchors = history;
        meta.checkpoint = checkpoint;
        meta.pending = pending;
        meta.lost = None;
        if !(meta.first_present_row().is_some_and(|r| r < self.origin)
            && since < self.origin
            && crate::exec_resume::history::same_binding_lineage(
                &previous_binding_key,
                &meta.binding_key,
            ))
        {
            meta.first_present = None;
        }
        meta.note_written(&self.frame.columns()[pos], self.origin, 0, height);
        scope.commit();
        self.column_leases.set(name, val_leases);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_endpoints(
        &self,
        binding_key: &str,
        options: IndicatorOptions,
        since: usize,
        end: usize,
        valid_rows: usize,
        state: Option<&(Arc<CarriedState>, CheckpointBinding)>,
        state_before_last: Option<&(Arc<CarriedState>, CheckpointBinding)>,
    ) -> std::result::Result<(), ServiceError> {
        let check = |s: &CarriedState, b: &CheckpointBinding, expected_end: usize| {
            if !b.same_history(binding_key, options, since)
                || b.covered.end != expected_end
                || s.next_row() != expected_end
                || !self.source.proves_binding(b)
            {
                return Err(ServiceError::Core(VolasError::Value(
                    "endpoint state binding does not match directive history".into(),
                )));
            }
            Ok(())
        };
        if let Some((s, b)) = state {
            if valid_rows == 0 {
                return Err(VolasError::Value("empty column cannot carry endpoint state".into()).into());
            }
            check(s, b, end)?;
        }
        if let Some((s, b)) = state_before_last {
            if valid_rows < 2 || state.is_none() {
                return Err(VolasError::Value("penultimate state requires at least two valid rows".into()).into());
            }
            check(s, b, end - 1)?;
        }
        Ok(())
    }

    fn verify_checkpoints(
        &self,
        anchors: &[Checkpoint],
        binding_key: &str,
        options: IndicatorOptions,
        since: usize,
        end: usize,
    ) -> std::result::Result<(), ServiceError> {
        for point in anchors {
            let b = point.binding();
            if !b.same_history(binding_key, options, since)
                || b.covered.end > end
                || !self.source.proves_binding(b)
            {
                return Err(VolasError::Value(
                    "anchor checkpoint binding does not match directive history".into(),
                )
                .into());
            }
        }
        Ok(())
    }
}
